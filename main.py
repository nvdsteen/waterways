"""Build a GeoPackage of navigable water polygons (GRB WTZ) for the QC land check.

WTZ polygons are kept when a WLAS segment with CATC in `selection.catc_values`
(0 = bevaarbaar) runs through them for at least `min_overlap_m`. Optionally,
wide water bodies without such a segment (e.g. harbour docks) are added by a
width/area test. Runs once: skipped when the output exists unless output.force.
"""

import io
import logging
import time
from pathlib import Path

import geopandas as gpd
import hydra
import numpy as np
import pandas as pd
import requests
import shapely
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from pyproj import CRS
from pyproj.transformer import TransformerGroup

log = logging.getLogger(__name__)

FES_NS = 'xmlns:fes="http://www.opengis.net/fes/2.0" xmlns:gml="http://www.opengis.net/gml/3.2"'


def build_filter(cfg: DictConfig, catc_values=None) -> str | None:
    """FES 2.0 filter. BBOX goes inside the filter: WFS forbids BBOX + FILTER params together."""
    parts = []
    if catc_values:
        eqs = "".join(
            "<fes:PropertyIsEqualTo><fes:ValueReference>CATC</fes:ValueReference>"
            f"<fes:Literal>{v}</fes:Literal></fes:PropertyIsEqualTo>"
            for v in catc_values
        )
        parts.append(eqs if len(catc_values) == 1 else f"<fes:Or>{eqs}</fes:Or>")
    if cfg.area.bbox is not None:
        minx, miny, maxx, maxy = cfg.area.bbox
        parts.append(
            "<fes:BBOX><gml:Envelope "
            f'srsName="{cfg.wfs.srs}"><gml:lowerCorner>{minx} {miny}</gml:lowerCorner>'
            f"<gml:upperCorner>{maxx} {maxy}</gml:upperCorner></gml:Envelope></fes:BBOX>"
        )
    if not parts:
        return None
    body = parts[0] if len(parts) == 1 else f"<fes:And>{''.join(parts)}</fes:And>"
    return f"<fes:Filter {FES_NS}>{body}</fes:Filter>"


def fetch_layer(cfg: DictConfig, typename: str, catc_values=None) -> gpd.GeoDataFrame:
    """Download all features of a WFS layer, paging until the server returns an empty page."""
    params = {
        "service": "WFS",
        "version": cfg.wfs.version,
        "request": "GetFeature",
        "typeNames": typename,
        "outputFormat": cfg.wfs.output_format,
        "srsName": cfg.wfs.srs,
        "count": cfg.wfs.page_size,
    }
    if cfg.wfs.sort_by:
        params["sortBy"] = cfg.wfs.sort_by
    fes = build_filter(cfg, catc_values if cfg.wfs.server_side_filter else None)
    if fes:
        params["FILTER"] = fes

    pages, start = [], 0
    with requests.Session() as session:
        while True:
            params["startIndex"] = start
            r = session.get(cfg.wfs.url, params=params, timeout=cfg.wfs.timeout_s)
            r.raise_for_status()
            if b"ExceptionReport" in r.content[:2000]:
                raise RuntimeError(f"WFS error for {typename}:\n{r.text[:2000]}")
            page = gpd.read_file(io.BytesIO(r.content))
            if page.empty:
                break
            pages.append(page)
            start += len(page)  # not page_size: the server may cap the page length
            log.info("%s: %d features so far", typename, start)

    if not pages:
        raise RuntimeError(f"No features returned for {typename}; check typename/bbox/filter.")
    gdf = pd.concat(pages, ignore_index=True)
    # GeoJSON may not carry the requested CRS reliably; coordinates are in srsName.
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry").set_crs(cfg.wfs.srs, allow_override=True)
    if "OIDN" in gdf.columns and gdf["OIDN"].duplicated().any():
        log.warning("%s: duplicate OIDN after paging; consider setting wfs.sort_by", typename)
        gdf = gdf.drop_duplicates("OIDN")
    return gdf


def select_by_catc(wtz, wlas, catc_values, min_overlap_m) -> pd.Index:
    """Index of WTZ polygons crossed by a qualifying WLAS segment for >= min_overlap_m."""
    wlas = wlas[pd.to_numeric(wlas["CATC"], errors="coerce").isin(list(catc_values))]
    pairs = gpd.sjoin(wtz[["geometry"]], wlas[["geometry"]], predicate="intersects")
    if pairs.empty:
        return pd.Index([])
    poly = wtz.geometry.loc[pairs.index].values
    line = wlas.geometry.loc[pairs["index_right"]].values
    overlap = shapely.length(shapely.intersection(poly, line))
    return pd.Index(pairs.index[overlap >= min_overlap_m].unique())


def select_by_width(wtz, exclude, min_area_m2, min_width_m, simplify_m) -> pd.Index:
    """Index of polygons with area >= min_area_m2 that fit a circle of diameter min_width_m."""
    cand = wtz.drop(index=exclude)
    cand = cand[cand.area >= min_area_m2]  # cheap prefilter, removes most polygons
    if cand.empty:
        return pd.Index([])
    geom = shapely.make_valid(cand.geometry.values)
    if simplify_m > 0:
        geom = shapely.simplify(geom, simplify_m)
    core = shapely.buffer(geom, -min_width_m / 2, quad_segs=2)
    return cand.index[~shapely.is_empty(core)]


def best_transformer(src, dst, max_accuracy_m):
    """Most accurate available operation; refuses ballpark or worse than max_accuracy_m."""
    tg = TransformerGroup(src, dst, always_xy=True)
    usable = [t for t in tg.transformers if t.accuracy is not None and 0 <= t.accuracy <= max_accuracy_m]
    if not usable:
        raise RuntimeError(
            f"No transformation {src}->{dst} with accuracy <= {max_accuracy_m} m available. "
            f"Missing grids? {[op.name for op in tg.unavailable_operations]}"
        )
    t = min(usable, key=lambda t: t.accuracy)
    log.info("Using transformation: %s (accuracy %s m)", t.description, t.accuracy)
    return t


def reproject(gdf, dst, max_accuracy_m):
    t = best_transformer(gdf.crs, dst, max_accuracy_m)

    def fn(coords):
        x, y = t.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y])

    out = gdf.copy()
    out["geometry"] = shapely.transform(gdf.geometry.values, fn)
    return out.set_crs(CRS.from_user_input(dst), allow_override=True)


@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    out_path = Path(to_absolute_path(cfg.output.path))
    if out_path.exists() and not cfg.output.force:
        log.info("%s exists; nothing to do (set output.force=true to rebuild).", out_path)
        return

    t0 = time.perf_counter()
    wlas = fetch_layer(cfg, cfg.wfs.wlas_typename, catc_values=list(cfg.selection.catc_values))
    wtz = fetch_layer(cfg, cfg.wfs.wtz_typename)
    log.info("Downloaded %d WLAS, %d WTZ in %.0f s", len(wlas), len(wtz), time.perf_counter() - t0)

    wlas = wlas[pd.to_numeric(wlas["CATC"], errors="coerce").isin(list(cfg.selection.catc_values))]
    keep = select_by_catc(wtz, wlas, cfg.selection.catc_values, cfg.selection.min_overlap_m)
    wtz["selection"] = None
    wtz.loc[keep, "selection"] = "catc"
    log.info("WTZ selected by CATC: %d", len(keep))

    wf = cfg.selection.width_fallback
    if wf.enabled:
        t1 = time.perf_counter()
        wide = select_by_width(wtz, keep, wf.min_area_m2, wf.min_width_m, wf.simplify_m)
        wtz.loc[wide, "selection"] = "width"
        log.info("WTZ added by width fallback: %d (%.1f s)", len(wide), time.perf_counter() - t1)

    result = wtz[wtz["selection"].notna()].copy()

    # Write to a temp file and rename, so an interrupted run never looks "done".
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.gpkg")
    tmp.unlink(missing_ok=True)
    L = cfg.output.layers
    result.to_file(tmp, layer=L.wtz_native, driver="GPKG")
    wlas.to_file(tmp, layer=L.wlas_native, driver="GPKG")
    reproject(result, cfg.output.target_crs, cfg.output.max_transform_accuracy_m).to_file(
        tmp, layer=L.wtz_target, driver="GPKG"
    )
    tmp.replace(out_path)
    log.info("Wrote %d polygons to %s in %.0f s total", len(result), out_path, time.perf_counter() - t0)


if __name__ == "__main__":
    main()