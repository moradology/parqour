#!/usr/bin/env python3
"""End-to-end GeoParquet oracle: GeoPandas / GDAL writers vs mini-parquet's spatial pruning.

Real GeoPandas `to_parquet` files (and GDAL `ogr2ogr` output when `ogr2ogr` is on PATH) are
opened by `examples/geo_oracle_probe`. For every file and geometry column:

* the reported GeoParquet metadata (primary column, CRS state, encoding, geometry types,
  covering bbox) is checked against what the writer was asked to produce;
* every WKB value's envelope decoded by mini-parquet equals Shapely's bounds;
* every row-group bound is sound (contains all member geometries; "empty" only when no
  non-empty geometry exists);
* for many query boxes, the row groups pruned by mini-parquet are compared with a full
  external Shapely scan: a pruned row group containing any geometry that intersects the
  query is a false exclusion and fails the run.

Run (after `cargo build --example geo_oracle_probe`):
    uv run --with geopandas --with pyarrow --with shapely tests/oracle/geo_oracle.py
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

PROBE = os.environ.get("MINI_PARQUET_GEO_PROBE") or (
    Path(__file__).resolve().parents[2] / "target/debug/examples/geo_oracle_probe"
)
ROWS_PER_GROUP = 40


def probe(path, column=None, queries=()):
    cmd = [str(PROBE)]
    if column:
        cmd += ["--column", column]
    for q in queries:
        cmd += ["--query", ",".join(repr(float(v)) for v in q)]
    result = subprocess.run(cmd + [str(path)], capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(f"probe failed on {path}: {result.stderr.strip()}")
    return json.loads(result.stdout)


# ---------------------------------------------------------------- data generation

def cluster(rng, cx, cy, spread, n, kinds=("point", "line", "poly")):
    out = []
    for i in range(n):
        x, y = cx + rng.uniform(-spread, spread), cy + rng.uniform(-spread, spread)
        kind = kinds[i % len(kinds)]
        r = spread * 0.05
        if kind == "point":
            out.append(Point(x, y))
        elif kind == "line":
            out.append(LineString([(x, y), (x + r, y + r), (x + 2 * r, y - r)]))
        else:
            out.append(Polygon([(x, y), (x + 2 * r, y), (x + 2 * r, y + 2 * r), (x, y + 2 * r)]))
    return out


def clustered(centers, spread, seed, n=ROWS_PER_GROUP, **kw):
    rng = np.random.default_rng(seed)
    geoms = []
    for cx, cy in centers:
        geoms += cluster(rng, cx, cy, spread, n, **kw)
    return geoms


DISJOINT = [(-120, 35), (10, 50), (100, -20), (150, 60)]
OVERLAPPING = [(0, 0), (6, 4), (3, 8), (9, 1)]


# ---------------------------------------------------------------- ground truth

def split_query(q, geographic):
    """Query boxes for a (possibly antimeridian-wrapping) query; west > east wraps."""
    w, s, e, n = q
    if geographic and w > e:
        return [box(w, s, 180, n), box(-180, s, e, n)]
    return [box(w, s, e, n)]


def envelope_overlap(b, q, geographic):
    if b is None:
        return False
    w, s, e, n = q
    if b[3] < s or n < b[1]:
        return False
    if geographic and w > e:
        return b[2] >= w or b[0] <= e
    return not (b[2] < w or e < b[0])


def shrink(env, ulps=4):
    if env is None:
        return None
    lo, hi = list(env[:2]), list(env[2:])
    for _ in range(ulps):
        lo = [np.nextafter(v, np.inf) for v in lo]
        hi = [np.nextafter(v, -np.inf) for v in hi]
    return (lo[0], lo[1], hi[0], hi[1]) if lo[0] <= hi[0] and lo[1] <= hi[1] else None


def rg_slices(path):
    md = pq.read_metadata(path)
    start = 0
    for i in range(md.num_row_groups):
        n = md.row_group(i).num_rows
        yield start, start + n
        start += n


def contains(bound, env, geographic):
    w, s, e, n = bound
    if env[1] < s or env[3] > n:
        return False
    if w <= e:
        return w <= env[0] and env[2] <= e
    return geographic and (env[0] >= w or env[2] <= e)


def make_queries(truth_bounds, geographic, rng):
    """Boxes derived from row-group envelopes (touching/inside/outside) plus random ones."""
    known = [b for b in truth_bounds if b is not None]
    qs = []
    for w, s, e, n in known:
        dx, dy = max(e - w, 1e-6), max(n - s, 1e-6)
        qs += [(w, s, e, n), (w, s, w, s), (e, n, e, n),             # exact, corner points
               (e, s, e + dx, n), (w - dx, s, w, n),                  # touching edges
               (e + dx * 1e-9 + 1e-9, s, e + dx, n),                  # just outside
               (w + dx * .25, s + dy * .25, w + dx * .75, s + dy * .75)]
    if known:
        allb = np.array(known)
        lo, hi = allb[:, :2].min(0), allb[:, 2:].max(0)
        span = hi - lo
        qs.append((lo[0], lo[1], hi[0], hi[1]))
        for _ in range(40):
            a = lo - span * .1 + rng.random(2) * span * 1.2
            b = a + rng.random(2) * span * .4
            qs.append((a[0], a[1], b[0], b[1]))
    if geographic:
        qs += [(170, -10, -170, 10), (175, -90, -175, 90), (-180, -90, 180, 90)]
    out = []
    for q in qs:
        if geographic:  # keep geographic queries within valid lon/lat
            q = (max(-180., min(180., q[0])), max(-90., min(90., q[1])),
                 max(-180., min(180., q[2])), max(-90., min(90., q[3])))
        out.append(tuple(float(v) for v in q))
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- checks

class Suite:
    def __init__(self):
        self.failures, self.ran, self.stats = [], 0, []

    def run(self, name, fn):
        self.ran += 1
        try:
            note = fn()
        except Exception as err:  # noqa: BLE001 - report every failing case
            self.failures.append(f"{name}: {type(err).__name__}: {err}")
            print(f"FAIL {name}: {err}")
        else:
            print(f"ok   {name}" + (f"  ({note})" if note else ""))


def check_column(path, column, series, geographic, rng, *, expect_wkb=True, expect_known=False,
                 expect_pruning=False, label=""):
    """Compare mini-parquet's view of one geometry column against a Shapely scan."""
    slices = list(rg_slices(path))
    geoms = list(series)
    truth_env, truth_geoms = [], []
    for a, b in slices:
        present = [g for g in geoms[a:b] if g is not None]
        truth_geoms.append(present)
        nonempty = [g for g in present if not g.is_empty]
        truth_env.append(tuple(shapely.total_bounds(nonempty)) if nonempty else None)
    queries = make_queries(truth_env, geographic, rng)
    doc = probe(path, column, queries)
    assert doc["column"] == column, doc["column"]
    assert doc["num_row_groups"] == len(slices), "row group count"

    if expect_wkb:
        assert doc["encoding"] == "WKB", f"encoding {doc['encoding']!r}"
        for rg, items in enumerate(doc["envelopes"]):
            assert isinstance(items, list), f"rg {rg}: {items}"
            assert len(items) == len(truth_geoms[rg]), f"rg {rg}: value count {len(items)}"
            for g, item in zip(truth_geoms[rg], items):
                assert "error" not in item, f"rg {rg}: {item}"
                want = None if g.is_empty else tuple(shapely.bounds(g))
                got = None if item["bounds"] is None else tuple(item["bounds"])
                assert got == want, f"rg {rg}: envelope {got} != shapely {want}"
                if want and g.has_z:
                    zs = shapely.get_coordinates(g, include_z=True)[:, 2]
                    assert item["z"] == [zs.min(), zs.max()], f"rg {rg}: z {item['z']}"

    # Soundness of per-row-group and file bounds.
    unknown = 0
    for rg, b in enumerate(doc["rg_bounds"]):
        if b == "unknown":
            unknown += 1
            assert not expect_known, f"rg {rg}: expected a known bound"
        elif b == "empty":
            assert truth_env[rg] is None, f"rg {rg}: marked empty but holds geometry"
        else:
            if truth_env[rg] is not None:
                assert contains(b, truth_env[rg], geographic), f"rg {rg}: bound {b} !⊇ {truth_env[rg]}"
    fb = doc["file_bounds"]
    if isinstance(fb, list):
        # The header bbox is the writer's claim (GeoPandas can be off by an ulp); allow 4 ulps.
        slack = [np.nextafter(fb[0], -np.inf), np.nextafter(fb[1], -np.inf),
                 np.nextafter(fb[2], np.inf), np.nextafter(fb[3], np.inf)]
        for _ in range(3):
            slack = [np.nextafter(slack[0], -np.inf), np.nextafter(slack[1], -np.inf),
                     np.nextafter(slack[2], np.inf), np.nextafter(slack[3], np.inf)]
        for env in truth_env:
            assert env is None or contains(slack, env, geographic), f"file bound {fb} !⊇ {env}"
    elif fb == "empty":
        assert all(e is None for e in truth_env), "file bound empty but data exists"

    # Zero false exclusions versus the full external scan.
    pruned_total = 0
    for res in doc["queries"]:
        q = res["query"]
        boxes = split_query(q, geographic)
        pruned = set(res["pruned_rgs"])
        pruned_total += len(pruned)
        for rg in pruned:
            hit_env = envelope_overlap(truth_env[rg], q, geographic)
            hit_true = any(g.intersects(bx) for g in truth_geoms[rg] for bx in boxes)
            assert not hit_env and not hit_true, (
                f"FALSE EXCLUSION rg {rg} query {q}: envelope_hit={hit_env} geometry_hit={hit_true}")
        if res["file_pruned"]:
            # The header bbox is the writer's claim and GeoPandas can be an ulp tight (see
            # above), so only demand soundness against envelopes shrunk by a few ulps.
            for rg in range(len(truth_geoms)):
                assert not envelope_overlap(shrink(truth_env[rg]), q, geographic), \
                    f"file falsely pruned for {q}"
    if expect_pruning:
        assert pruned_total > 0, "expected the covering bbox to prune something"
    return doc, f"{label}rgs={len(slices)} unknown={unknown} queries={len(queries)} pruned={pruned_total}"


def crs_ok(doc, expect):
    state = doc["crs_state"]
    if expect == "unknown":
        assert state["state"] == "unknown", state
    elif expect == "wgs84":
        assert state["state"] in ("default_crs84", "declared"), state
        assert state["state"] == "default_crs84" or state["wgs84"], state
    else:
        assert state["state"] == "declared", state
        assert state["authority"] == "EPSG" and state["code"] == expect, state


# ---------------------------------------------------------------- cases

def geopandas_cases(tmp, rng):
    def write(name, gdf, **kw):
        path = os.path.join(tmp, f"{name}.parquet")
        gdf.to_parquet(path, row_group_size=ROWS_PER_GROUP, **kw)
        return path

    for covering in (True, False):
        tag = "covering" if covering else "no-covering"
        for layout, centers in (("disjoint", DISJOINT), ("overlapping", OVERLAPPING)):
            gdf = gpd.GeoDataFrame({"v": range(len(centers) * ROWS_PER_GROUP)},
                                   geometry=clustered(centers, 5 if layout == "overlapping" else 8, 1),
                                   crs="EPSG:4326")
            path = write(f"{layout}-{tag}", gdf, write_covering_bbox=covering)

            def case(path=path, gdf=gdf, covering=covering, layout=layout):
                doc, note = check_column(
                    path, "geometry", gdf.geometry, True, rng)
                assert doc["has_bbox_cols"] == covering, f"has_bbox_cols={doc['has_bbox_cols']}"
                assert doc["primary_column"] == "geometry"
                crs_ok(doc, "wgs84")
                assert doc["edges"] == "Planar", doc["edges"]
                assert set(doc["geometry_types"]) <= {"Point", "LineString", "Polygon"}, doc["geometry_types"]
                return note
            yield f"geopandas/{layout}/{tag}", case

    # CRS states.
    for label, crs, expect, geographic in [("missing", None, "unknown", False),
                                           ("epsg4326", "EPSG:4326", "wgs84", True),
                                           ("epsg3857", "EPSG:3857", 3857, False),
                                           ("utm33n", "EPSG:32633", 32633, False)]:
        centers = DISJOINT if geographic or crs is None else [
            (x * 100_000, y * 100_000) for x, y in DISJOINT]
        if crs == "EPSG:32633":
            centers = [(300_000 + i * 150_000, 4_000_000 + i * 120_000) for i in range(4)]
        spread = 8 if geographic or crs is None else 20_000
        gdf = gpd.GeoDataFrame(geometry=clustered(centers, spread, 3), crs=crs)
        path = write(f"crs-{label}", gdf, write_covering_bbox=True)

        def case(path=path, gdf=gdf, expect=expect, geographic=geographic, crs=crs):
            doc, note = check_column(path, "geometry", gdf.geometry, geographic, rng,
                                     )
            crs_ok(doc, expect)
            return note
        yield f"geopandas/crs/{label}", case

    # Two geometry columns with different clustering: no cross-contamination.
    n = ROWS_PER_GROUP * 4
    g1 = clustered(DISJOINT, 8, 5)
    g2 = clustered(list(reversed(OVERLAPPING)), 2, 6)
    gdf = gpd.GeoDataFrame({"id": range(n), "geom2": gpd.GeoSeries(g2, crs="EPSG:4326")},
                           geometry=g1, crs="EPSG:4326")
    path = write("two-geoms", gdf, write_covering_bbox=True)

    def case():
        rows = []
        docs = {}
        for col, series in (("geometry", gdf.geometry), ("geom2", gdf["geom2"])):
            docs[col], note = check_column(path, col, series, True, rng, label=f"{col}: ")
            rows.append(note)
        default = probe(path)
        assert default["primary_column"] == "geometry" and default["column"] == "geometry"
        assert default["rg_bounds"] == docs["geometry"]["rg_bounds"], "default != for_column(geometry)"
        assert sorted(default["columns"]) == ["geom2", "geometry"], default["columns"]
        # PyArrow omits nan_count so row-group bounds are all `unknown` here; the declared
        # per-column header bboxes still must not bleed into each other.
        assert docs["geometry"]["declared_bbox"] != docs["geom2"]["declared_bbox"], "bbox cross-contaminated"
        assert docs["geometry"]["file_bounds"] != docs["geom2"]["file_bounds"], "file bounds cross-contaminated"
        return "; ".join(rows)
    yield "geopandas/two-geometry-columns", case

    # Empty and null geometries (including whole-null and whole-empty row groups).
    geoms = clustered(DISJOINT[:2], 8, 7)
    geoms[3] = None
    geoms[5] = Point()
    geoms[7] = Polygon()
    geoms[ROWS_PER_GROUP + 1] = None
    geoms += [None] * ROWS_PER_GROUP + [Point(), LineString()] * (ROWS_PER_GROUP // 2)
    geoms += clustered([(30, -30)], 4, 8)
    gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
    for covering in (True, False):
        path = write(f"empty-null-{covering}", gdf, write_covering_bbox=covering)

        def case(path=path, gdf=gdf, covering=covering):
            doc, note = check_column(path, "geometry", gdf.geometry, True, rng)
            rgs = doc["rg_bounds"]
            assert rgs[2] in ("empty", "unknown") and rgs[3] in ("empty", "unknown"), rgs
            return note
        yield f"geopandas/empty-null/covering={covering}", case

    # Z dimension and antimeridian geometries.
    zgeoms = [shapely.force_3d(g, z=float(i % 7)) for i, g in enumerate(clustered(DISJOINT[:2], 8, 9))]
    gdf = gpd.GeoDataFrame(geometry=zgeoms, crs="EPSG:4326")
    path = write("z", gdf, write_covering_bbox=True)

    def case(path=path, gdf=gdf):
        doc, note = check_column(path, "geometry", gdf.geometry, True, rng)
        assert any(t.endswith(" Z") for t in doc["geometry_types"]), doc["geometry_types"]
        return note
    yield "geopandas/z", case

    anti = [Point(179.5, 10), Point(-179.5, -10), box(170, 0, 180, 5), box(-180, 0, -170, 5),
            MultiPolygon([box(175, 20, 180, 25), box(-180, 20, -175, 25)]),
            LineString([(179, 40), (180, 41)]), LineString([(-180, 42), (-179, 43)])]
    anti += clustered([(0, 0)], 5, 10, n=ROWS_PER_GROUP - len(anti))
    anti += clustered([(60, 30)], 5, 11)
    gdf = gpd.GeoDataFrame(geometry=anti, crs="EPSG:4326")
    path = write("antimeridian", gdf, write_covering_bbox=True)
    yield "geopandas/antimeridian", lambda path=path, gdf=gdf: check_column(
        path, "geometry", gdf.geometry, True, rng)[1]

    # GeoArrow encodings: must still open, report the native encoding, and never falsely prune.
    for name, geoms, enc in [
            ("point", [Point(x, x / 2) for x in np.linspace(-170, 170, 120)], "point"),
            ("polygon", clustered(DISJOINT, 8, 12, kinds=("poly",)), "polygon"),
            ("linestring", clustered(DISJOINT, 8, 13, kinds=("line",)), "linestring")]:
        gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
        try:
            path = write(f"geoarrow-{name}", gdf, geometry_encoding="geoarrow", write_covering_bbox=True)
        except Exception as err:  # noqa: BLE001 - older GeoPandas lacks geoarrow
            print(f"skip geopandas/geoarrow/{name}: {err}")
            continue

        def case(path=path, gdf=gdf, enc=enc):
            doc, note = check_column(path, "geometry", gdf.geometry, True, rng, expect_wkb=False)
            assert doc["encoding"] == enc, f"encoding {doc['encoding']!r}, expected {enc!r}"
            return note
        yield f"geopandas/geoarrow/{name}", case


def ewkb_m_case(tmp, rng):
    """Hand-built ISO WKB with M ordinates (Shapely has no M): envelope m-range must match."""
    def point_m(x, y, m):
        return struct.pack("<BIddd", 1, 2001, x, y, m)

    def line_zm(pts):
        body = b"".join(struct.pack("<dddd", *p) for p in pts)
        return struct.pack("<BII", 1, 3002, len(pts)) + body
    values = [point_m(1, 2, 10), point_m(-3, 4, -5), line_zm([(0, 0, 1, 2), (5, 6, 3, 4)])]
    path = os.path.join(tmp, "m.parquet")
    geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": {
        "encoding": "WKB", "geometry_types": ["Point M", "LineString ZM"]}}}
    table = pa.table({"geometry": pa.array(values, pa.binary())}).replace_schema_metadata(
        {"geo": json.dumps(geo)})
    pq.write_table(table, path)

    def case():
        doc = probe(path)
        items = doc["envelopes"][0]
        assert [i["bounds"] for i in items] == [[1, 2, 1, 2], [-3, 4, -3, 4], [0, 0, 5, 6]], items
        assert [i["m"] for i in items] == [[10, 10], [-5, -5], [2, 4]], items
        assert items[2]["z"] == [1, 3], items
        assert doc["crs_state"]["state"] == "default_crs84", doc["crs_state"]
        return "M/ZM envelopes"
    yield "handcrafted/m-dimension", case


def own_writer_cases(tmp, rng):
    """mini-parquet's writer records nan_count, so its bboxes are provable and pruning is real.

    GeoPandas/GDAL/PyArrow omit `nan_count` (PARQUET-2249), which mini-parquet deliberately
    treats as "NaNs may be present"; this case guarantees pruning is exercised end to end.
    """
    emit = os.environ.get("MINI_PARQUET_EMIT") or (
        Path(__file__).resolve().parents[2] / "target/debug/examples/writer_interop_emit")
    if not os.path.exists(emit):
        print("skip own-writer pruning: writer_interop_emit not built")
        return
    out = os.path.join(tmp, "emit")
    subprocess.run([str(emit), out], check=True, capture_output=True)
    path = os.path.join(out, "geo_v1_1.parquet")

    def case():
        read = gpd.read_parquet(path)
        doc, note = check_column(path, "geometry", read.geometry, True, rng,
                                 expect_pruning=True)
        # Row group 1 pairs [10..11] with [-0.5..0.5]: independent min/max statistics cannot
        # enclose it, so `unknown` there is the sound answer. The other groups must be provable.
        known = [b for b in doc["rg_bounds"] if isinstance(b, list)]
        assert len(known) >= 2, doc["rg_bounds"]
        return note
    yield "mini-parquet-writer/geo_v1_1", case


# ---------------------------------------------------------------- GDAL

def gdal_has_parquet():
    out = subprocess.run(["ogr2ogr", "--formats"], capture_output=True, text=True).stdout
    return "Parquet" in out


def gdal_cases(tmp, rng):
    if not shutil.which("ogr2ogr"):
        print("skip GDAL cases: ogr2ogr not on PATH")
        return
    if not gdal_has_parquet():
        print("skip GDAL cases: ogr2ogr lacks the Parquet driver")
        return
    gdf = gpd.GeoDataFrame({"v": range(4 * ROWS_PER_GROUP)}, geometry=clustered(DISJOINT, 8, 21),
                           crs="EPSG:4326")
    src = os.path.join(tmp, "gdal_src.geojson")
    gdf.to_file(src, driver="GeoJSON")
    modes = {
        "wkb": ["-lco", "GEOMETRY_ENCODING=WKB", "-lco", "WRITE_COVERING_BBOX=NO"],
        "wkb+covering": ["-lco", "GEOMETRY_ENCODING=WKB", "-lco", "WRITE_COVERING_BBOX=YES"],
        "geoarrow": ["-lco", "GEOMETRY_ENCODING=GEOARROW", "-lco", "WRITE_COVERING_BBOX=YES"],
        "native-geo-types": ["-lco", "GEOMETRY_ENCODING=WKB", "-lco", "WRITE_COVERING_BBOX=YES",
                             "-lco", "USE_PARQUET_GEO_TYPES=YES"],
    }
    for mode, opts in modes.items():
        out = os.path.join(tmp, f"gdal-{mode}.parquet")
        cmd = ["ogr2ogr", "-f", "Parquet", out, src, "-nln", "layer",
               "-lco", f"ROW_GROUP_SIZE={ROWS_PER_GROUP}", *opts]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode:
            print(f"skip gdal/{mode}: ogr2ogr rejected options: {res.stderr.strip()[:200]}")
            continue

        def case(out=out, mode=mode):
            read = gpd.read_parquet(out)
            column = read.geometry.name
            doc, note = check_column(out, column, read.geometry, True, rng,
                                     expect_wkb=not mode.startswith("geoarrow"))
            return note
        yield f"gdal/{mode}", case


def main():
    if not os.path.exists(PROBE):
        sys.exit(f"missing {PROBE}; run `cargo build --example geo_oracle_probe` first")
    suite = Suite()
    rng = np.random.default_rng(2024)
    with tempfile.TemporaryDirectory() as tmp:
        for gen in (geopandas_cases(tmp, rng), ewkb_m_case(tmp, rng),
                    own_writer_cases(tmp, rng), gdal_cases(tmp, rng)):
            for name, fn in gen:
                suite.run(name, fn)
    print(f"\ngeopandas {gpd.__version__}, shapely {shapely.__version__}, pyarrow {pa.__version__}: "
          f"{suite.ran} cases, {len(suite.failures)} failures")
    for f in suite.failures:
        print("  -", f)
    sys.exit(1 if suite.failures else 0)


if __name__ == "__main__":
    main()
