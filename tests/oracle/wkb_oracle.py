#!/usr/bin/env python3
"""Run with uv run --with shapely --with duckdb tests/oracle/wkb_oracle.py."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import duckdb
import shapely

try:
    from osgeo import gdal, ogr
except ImportError:
    ogr = None

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("Point", "LineString", "Polygon", "MultiPoint", "MultiLineString",
         "MultiPolygon", "GeometryCollection")


def cli(mode, lines=()):
    run = subprocess.run(
        ["cargo", "run", "--quiet", "--all-features", "--example", "wkb_oracle_cli", "--", mode],
        cwd=ROOT, input="".join(line + "\n" for line in lines), text=True,
        stdout=subprocess.PIPE, check=True,
    )
    return [json.loads(line) for line in run.stdout.splitlines()]


def extent(values):
    finite = [v for v in values if math.isfinite(v)]
    return [min(finite), max(finite)] if finite else None


def describe(g):
    z, m = bool(g.has_z), bool(g.has_m)
    points = shapely.get_coordinates(g, include_z=z, include_m=m).tolist()
    # A mixed-dimensional collection has NaN placeholders for absent axes.
    return dict(bounds=None if g.is_empty else list(g.bounds),
                z=extent(p[2] for p in points) if z else None,
                m=extent(p[-1] for p in points) if m else None,
                geospatial_types=[1 + KINDS.index(g.geom_type) + 1000*z + 2000*m],
                vertices=len(points), empty=bool(g.is_empty),
                coordinates=[[v if math.isfinite(v) else None for v in p] for p in points])


def check(label, got, expected):
    for key, value in expected.items():
        if got[key] != value:
            raise ValueError(f"{label} {key}: got {got[key]!r}, expected {value!r}")


def outer_srid(data):
    order = "little" if data[0] == 1 else "big"
    code = int.from_bytes(data[1:5], order)
    if code & 0x20000000:
        return int.from_bytes(data[5:9], order)
    return None


class DuckSpatial:
    def __init__(self):
        self.db = duckdb.connect()
        try:
            self.db.execute("LOAD spatial")
        except duckdb.Error:
            self.db.execute("INSTALL spatial")
            self.db.execute("LOAD spatial")

    def geometry(self, value):
        constructor = "ST_GeomFromText(?)" if isinstance(value, str) else "ST_GeomFromWKB(?::BLOB)"
        data, box, empty = self.db.execute(
            f"SELECT ST_AsWKB(g), ST_Extent(g), ST_IsEmpty(g) FROM (SELECT {constructor} AS g)",
            [value],
        ).fetchone()
        result = describe(shapely.from_wkb(bytes(data)))
        result.update(bounds=None if empty else [box[k] for k in ("min_x", "min_y", "max_x", "max_y")],
                      empty=empty)
        return bytes(data), result


def ogr_export(value):
    if isinstance(value, str):
        g = ogr.CreateGeometryFromWkt(value)
    elif outer_srid(value) is not None:
        # The CSV vector driver's geometry column accepts PostGIS hex EWKB,
        # including its SRID field. The ISO-only Python WKB entry point rejects it.
        path = "/vsimem/wkb_oracle.csv"
        gdal.FileFromMemBuffer(path, f"id,wkb\n1,{value.hex()}\n")
        try:
            ds = gdal.OpenEx(path, gdal.OF_VECTOR, open_options=["GEOM_POSSIBLE_NAMES=wkb"])
            feature = ds.GetLayer().GetNextFeature()
            g = feature.GetGeometryRef()
            if g is not None:
                g = g.Clone()
        finally:
            gdal.Unlink(path)
    else:
        g = ogr.CreateGeometryFromWkb(value)
    if g is None:
        raise ValueError("OGR could not parse geometry")
    data = bytes(g.ExportToIsoWkb())
    xmin, xmax, ymin, ymax = g.GetEnvelope()
    return data, None if g.IsEmpty() else [xmin, ymin, xmax, ymax], bool(g.IsEmpty())


def ogr_geometry(value):
    data, bounds, empty = ogr_export(value)
    result = describe(shapely.from_wkb(data))
    result.update(bounds=bounds, empty=empty)
    return data, result


def wkts():
    for suffix in ("", " Z", " M", " ZM"):
        def vertex(x, y):
            return " ".join(map(str, [x, y] + ([x+7] if "Z" in suffix else [])
                                    + ([y-42] if "M" in suffix else [])))

        a, b, c, d = [vertex(*xy) for xy in [(-179.75, -3.125), (179.5, -3.125),
                                              (179.5, 42.5), (-179.75, 42.5)]]
        h, i, j = [vertex(*xy) for xy in [(1, 1), (1, 3), (3, 1)]]
        polygon = f"(({a},{b},{c},{d},{a}),({h},{i},{j},{h}))"
        line = f"({a},{b},{c})"
        point = f"({b})"
        for kind, body in zip(KINDS, [point, line, polygon, f"(({a}),({c}))",
                                     f"({line},({c},{b}))", f"({polygon})",
                                     f"(POINT{suffix} {point},LINESTRING{suffix} {line})"], strict=True):
            yield f"{kind}{suffix} {body}"
        yield f"POINT{suffix} EMPTY"
    for kind in KINDS[1:]:
        yield f"{kind} EMPTY"


def check_mini(batch):
    rows = cli("--decode-stdin", (data.hex() for _, data, _, _ in batch))
    for (label, data, truth, srid), row in zip(batch, rows, strict=True):
        if not row["ok"]:
            raise ValueError(f"{label}: {row}")
        expected = {k: v for k, v in truth.items() if k != "coordinates"}
        check(label, dict(row, empty=row["vertices"] == 0),
              dict(expected, srid=srid, consumed=len(data)))
    return rows


def geos_geometry(value):
    g = shapely.from_wkt(value) if isinstance(value, str) else shapely.from_wkb(value)
    return shapely.to_wkb(g, include_srid=True), describe(g)


def corpus(engines):
    batch = []
    for wkt in wkts():
        g = shapely.from_wkt(wkt)
        truth = describe(g)
        for order in (0, 1):
            for srid in (None, 4326):
                geom = shapely.set_srid(g, srid) if srid else g
                data = shapely.to_wkb(geom, byte_order=order, include_srid=bool(srid),
                                      flavor="extended" if srid else "iso")
                batch.append((f"GEOS order={order} srid={srid} {wkt}", data, truth, srid))
        for name, engine in engines.items():
            if name == "GEOS":
                continue
            data, observed = engine(wkt)
            check(f"{name} {wkt}", observed, truth)
            batch.append((f"{name} {wkt}", data, truth, None))
    check_mini(batch)

    rows = cli("--emit-corpus")
    expected_codes = {band + kind for band in (0, 1000, 2000, 3000) for kind in range(1, 8)}
    if {r["expected_types"][0] for r in rows if r["expected_coordinates"]} != expected_codes:
        raise ValueError("incomplete mini-parquet corpus")
    for row in rows:
        data = bytes.fromhex(row["hex"])
        truth = dict(bounds=row["expected_bounds"], z=row["expected_z"], m=row["expected_m"],
                     geospatial_types=row["expected_types"], coordinates=row["expected_coordinates"],
                     vertices=len(row["expected_coordinates"]), empty=not row["expected_coordinates"])
        check(row["name"], {"srid": outer_srid(data)}, {"srid": row["srid"]})
        for name, engine in engines.items():
            encoded, observed = engine(data)
            check(f"{name} {row['name']}", observed, truth)
            if name == "GEOS":
                check(row["name"], {"srid": outer_srid(encoded)}, {"srid": row["srid"]})
    print(f"{len(batch)} external payloads → mini-parquet; {len(rows)} mini-parquet payloads → "
          + ", ".join(engines))


def compare(value, engines):
    # Display every engine even when an earlier one rejects the input.
    results, errors, batch = {}, [], []
    for name, engine in engines.items():
        try:
            encoded, result = engine(value)
            results[name] = dict(result, srid=outer_srid(encoded))
            batch.append((name, encoded, result, outer_srid(encoded)))
        except Exception as e:
            errors.append(f"{name}: {e}")
    data = value if isinstance(value, bytes) else (batch[0][1] if batch else None)
    if data is not None:
        row, = cli("--decode-stdin", [data.hex()])
        results["mini-parquet"] = row
    if results:
        fields = ("geospatial_types", "bounds", "z", "m", "vertices", "srid", "error")
        table = [["field", *results]]
        for field in fields:
            if any(field in result for result in results.values()):
                table.append([field, *(json.dumps(result[field]) if field in result else "—"
                                       for result in results.values())])
        widths = [max(map(len, col)) for col in zip(*table)]
        for cells in table:
            print("  ".join(cell.ljust(width) for cell, width in zip(cells, widths)))
    if errors:
        raise ValueError("\n".join(errors))
    truth = {k: v for k, v in results["GEOS"].items() if k != "srid"}
    for name in engines:
        check(name, results[name], truth)
    srid = outer_srid(data)
    check_mini([("input", data, truth, srid), *batch])
    if srid is not None and srid != 0:
        check("GEOS SRID", {"srid": outer_srid(batch[0][1])}, {"srid": srid})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wkt")
    group.add_argument("--hex")
    args = parser.parse_args()
    engines = {"GEOS": geos_geometry, "DuckDB": DuckSpatial().geometry}
    if ogr is not None:
        gdal.UseExceptions()
        ogr.UseExceptions()
        engines["OGR"] = ogr_geometry
    print(f"GEOS {shapely.geos_version_string} / Shapely {shapely.__version__}, DuckDB {duckdb.__version__}, "
          + (f"GDAL {gdal.VersionInfo('RELEASE_NAME')}"
             if ogr is not None else "OGR unavailable"))
    if args.wkt is not None or args.hex is not None:
        compare(args.wkt if args.hex is None else bytes.fromhex(args.hex), engines)
    else:
        corpus(engines)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, duckdb.Error, shapely.errors.ShapelyError) as exc:
        sys.exit(str(exc))
