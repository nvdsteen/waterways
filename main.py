"""Build GeoPackages of water polygons for the QC land check, one file per source.

Sources (pick with `sources` in the config):

flanders: GRB WTZ polygons are kept when a WLAS segment with CATC in
  `selection.catc_values` (0 = bevaarbaar) runs through them for at least
  `min_overlap_m`. Optionally, wide water bodies without such a segment (e.g.
  harbour docks) are added by a width/area test. Configured under `flanders`.
netherlands: polygons from the KRW surface water bodies file (INSPIRE GML,
  PDOK), optionally filtered with an OGR SQL `where`. Configured under
  `netherlands`.

Each source runs once: skipped when its output exists unless its output.force.
Source and licence information from `<source>.output.metadata` is stored in
the GeoPackage metadata (GDAL metadata items, gpkg_contents.description).
"""

import io
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import hydra
import numpy as np
import pandas as pd
import pyogrio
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


def connected_to(wtz, seeds, candidates, max_gap_m) -> pd.Index:
    """Candidates linked to the seed polygons, directly or via other candidates.

    Grows outward from the seeds: docks touching a canal, then docks touching
    those docks, etc. Isolated water bodies (ponds, lakes) are never reached.
    """
    added, frontier, remaining = pd.Index([]), pd.Index(seeds), pd.Index(candidates)
    while len(frontier) and len(remaining):
        pairs = gpd.sjoin(
            wtz.loc[remaining, ["geometry"]], wtz.loc[frontier, ["geometry"]],
            predicate="dwithin", distance=max_gap_m,
        )
        frontier = pairs.index.unique()
        added = added.union(frontier)
        remaining = remaining.difference(frontier)
    return added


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


def metadata_kwargs(meta, **extra) -> dict:
    """to_file() kwargs that store source/licence info in the GeoPackage.

    Items go into gpkg_metadata as GDAL metadata (dataset and layer level; shown
    by `ogrinfo`), and SOURCE + LICENSE also into gpkg_contents.description. No metadata configured = plain to_file() call.
    """
    if not meta:
        return {}
    items = {str(k).upper(): str(v) for k, v in meta.items() if v not in (None, "")}
    items.update({k.upper(): str(v) for k, v in extra.items() if v is not None})
    desc = " | ".join(items[k] for k in ("SOURCE", "LICENSE") if k in items)
    kw = {"engine": "pyogrio", "dataset_metadata": items, "layer_metadata": items}
    if desc:
        kw["layer_options"] = {"DESCRIPTION": desc}
    return kw


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_flanders(cfg: DictConfig) -> None:
    """cfg = the `flanders` section of the config."""
    out_path = Path(to_absolute_path(cfg.output.path))
    if out_path.exists() and not cfg.output.force:
        log.info("%s exists; nothing to do (set flanders.output.force=true to rebuild).", out_path)
        return

    t0 = time.perf_counter()
    retrieved = now_utc()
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
        if wf.connected_only:
            n = len(wide)
            wide = connected_to(wtz, keep, wide, wf.max_gap_m)
            log.info("Width fallback: %d of %d wide polygons connected to navigable water", len(wide), n)
        wtz.loc[wide, "selection"] = "width"
        log.info("WTZ added by width fallback: %d (%.1f s)", len(wide), time.perf_counter() - t1)

    result = wtz[wtz["selection"].notna()].copy()

    # Write to a temp file and rename, so an interrupted run never looks "done".
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.gpkg")
    tmp.unlink(missing_ok=True)
    mkw = metadata_kwargs(cfg.output.get("metadata"), retrieved=retrieved, url=cfg.wfs.url)
    # Each layer is optional: leave it out of output.layers (or set it to null) to skip it.
    L = cfg.output.layers
    written = []
    if L.get("wtz_native"):
        result.to_file(tmp, layer=L.wtz_native, driver="GPKG", **mkw)
        written.append(L.wtz_native)
    if L.get("wlas_native"):
        wlas.to_file(tmp, layer=L.wlas_native, driver="GPKG", **mkw)
        written.append(L.wlas_native)
    if L.get("wtz_target"):
        reproject(result, cfg.output.target_crs, cfg.output.max_transform_accuracy_m).to_file(
            tmp, layer=L.wtz_target, driver="GPKG", **mkw
        )
        written.append(L.wtz_target)
    if not written:
        raise ValueError("output.layers names no layer to write")
    log.info("Layers written: %s", ", ".join(written))
    tmp.replace(out_path)
    log.info("Wrote %d polygons to %s in %.0f s total", len(result), out_path, time.perf_counter() - t0)


def download(url: str, dest: Path, timeout_s: float) -> None:
    """Stream url to dest via a .part file, so a broken download is never reused."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout_s) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    part.replace(dest)
    # GDAL caches the GML schema in a .gfs file next to the GML; a stale one can hide fields.
    dest.with_suffix(".gfs").unlink(missing_ok=True)
    log.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)


def flatten_lists(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """GML can yield list-valued fields (repeated elements); GeoPackage cannot store lists."""
    for col in gdf.columns.drop(gdf.geometry.name):
        if gdf[col].dtype == object and gdf[col].map(lambda v: isinstance(v, (list, tuple, np.ndarray))).any():
            gdf[col] = gdf[col].map(
                lambda v: "; ".join(map(str, v)) if isinstance(v, (list, tuple, np.ndarray)) else v
            )
    return gdf


def build_netherlands(nl: DictConfig) -> None:
    """nl = the `netherlands` section of the config."""
    out_path = Path(to_absolute_path(nl.output.path))
    if out_path.exists() and not nl.output.force:
        log.info("%s exists; nothing to do (set netherlands.output.force=true to rebuild).", out_path)
        return

    t0 = time.perf_counter()
    src = Path(to_absolute_path(nl.local_path))
    if nl.url and (nl.output.force or not src.exists()):
        download(nl.url, src, nl.timeout_s)
    elif src.exists():
        log.info("Using local copy %s (re-downloaded only with netherlands.output.force=true)", src)
    else:
        raise FileNotFoundError(f"{src} does not exist and netherlands.url is not set")
    retrieved = datetime.fromtimestamp(src.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")

    log.info("Layers in %s: %s", src.name, [tuple(x) for x in pyogrio.list_layers(src)])
    gdf = gpd.read_file(
        src,
        engine="pyogrio",
        layer=nl.layer,
        where=nl.where,
        bbox=tuple(nl.bbox) if nl.bbox is not None else None,
        **dict(nl.get("read_options") or {}),
    )
    log.info("Read %d features; columns: %s", len(gdf), ", ".join(map(str, gdf.columns)))
    if gdf.crs is None:
        if not nl.source_crs:
            raise ValueError(f"{src} has no CRS; set netherlands.source_crs")
        gdf = gdf.set_crs(nl.source_crs)
    elif nl.source_crs:
        gdf = gdf.set_crs(nl.source_crs, allow_override=True)
    log.info("Source CRS: %s", gdf.crs.to_string())

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if nl.polygons_only:
        is_poly = gdf.geom_type.isin(["Polygon", "MultiPolygon"])
        if (~is_poly).any():
            log.info("Dropping non-polygon features: %s", gdf.loc[~is_poly].geom_type.value_counts().to_dict())
        gdf = gdf[is_poly]
    if gdf.empty:
        raise RuntimeError("No features left for netherlands; check layer/where/bbox.")
    result = flatten_lists(gdf.copy())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.gpkg")
    tmp.unlink(missing_ok=True)
    mkw = metadata_kwargs(nl.output.get("metadata"), retrieved=retrieved, url=nl.url)
    # Each layer is optional: leave it out of netherlands.output.layers (or set it to null) to skip it.
    L = nl.output.layers
    written = []
    if L.get("native"):
        result.to_file(tmp, layer=L.native, driver="GPKG", **mkw)
        written.append(L.native)
    if L.get("target"):
        reproject(result, nl.output.target_crs, nl.output.max_transform_accuracy_m).to_file(
            tmp, layer=L.target, driver="GPKG", **mkw
        )
        written.append(L.target)
    if not written:
        raise ValueError("netherlands.output.layers names no layer to write")
    log.info("Layers written: %s", ", ".join(written))
    tmp.replace(out_path)
    log.info("Wrote %d polygons to %s in %.0f s total", len(result), out_path, time.perf_counter() - t0)


BUILDERS = {"flanders": build_flanders, "netherlands": build_netherlands}


@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    sources = list(cfg.get("sources") or ["flanders"])
    unknown = [s for s in sources if s not in BUILDERS]
    if unknown:
        raise ValueError(f"Unknown source(s) {unknown}; choose from {list(BUILDERS)}")
    for name in sources:
        log.info("=== %s ===", name)
        if name not in cfg:
            raise ValueError(f"Source {name!r} is listed in `sources` but has no `{name}:` section")
        BUILDERS[name](cfg[name])


if __name__ == "__main__":
    main()
