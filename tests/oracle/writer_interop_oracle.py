#!/usr/bin/env python3
"""Reverse-direction oracle: files written by mini-parquet, read by PyArrow and DuckDB.

`examples/writer_interop_emit` writes a corpus (every ColumnData type, nulls, signed zeros,
every codec, multiple row groups, GeoParquet V1_1 / Native2_0 / Dual) plus a manifest of the
exact expected values. PyArrow and DuckDB each read every file independently; values are
compared bit-exactly (floats by IEEE bits), along with row counts, codec, signed-zero
statistics, `ColumnChunk.file_offset`, and GeoParquet metadata.

Run:  cargo build --example writer_interop_emit
      uv run --no-project --with pyarrow==26.0.1 --with duckdb python tests/oracle/writer_interop_oracle.py
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EMIT = os.environ.get("MINI_PARQUET_EMIT") or os.path.join(ROOT, "target", "debug", "examples", "writer_interop_emit")

PYARROW_CODEC = {"LZ4_RAW": "LZ4"}
F32_NAN, F64_NAN = 0x7FC00000, 0x7FF8000000000000


def f32_bits(v):
    return None if v is None else struct.unpack("<I", struct.pack("<f", v))[0]


def f64_bits(v):
    return None if v is None else struct.unpack("<Q", struct.pack("<d", v))[0]


def norm(kind, v):
    """Map a value read from a reader onto the manifest's representation."""
    if v is None:
        return None
    if kind == "float":
        return F32_NAN if math.isnan(v) else f32_bits(v)
    if kind == "double":
        return F64_NAN if math.isnan(v) else f64_bits(v)
    if kind == "binary":
        return bytes(v).hex()
    return v


def norm_expected(kind, vals):
    if kind == "float":
        return [F32_NAN if v is not None and (v & 0x7F800000) == 0x7F800000 and v & 0x7FFFFF else v for v in vals]
    if kind == "double":
        return [F64_NAN if v is not None and (v & 0x7FF0000000000000) == 0x7FF0000000000000 and v & 0xFFFFFFFFFFFFF else v for v in vals]
    return vals


def check_columns(reader, spec, rows):
    """rows: {column: [values]} where bbox columns are lists of 4-tuples."""
    errs = []
    for col in spec["columns"]:
        name, kind = col["name"], col["kind"]
        got = rows.get(name)
        if got is None:
            errs.append(f"{reader}: missing column {name!r}")
            continue
        if kind == "bbox":
            got = [[f64_bits(x) for x in b] for b in got]
            want = col["values"]
        else:
            got = [norm(kind, v) for v in got]
            want = norm_expected(kind, col["values"])
        if got != want:
            bad = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            errs.append(f"{reader}: column {name!r} row {bad}: got={got[bad:bad+1]} want={want[bad:bad+1]} (len {len(got)} vs {len(want)})")
    return errs


def pyarrow_rows(path):
    table = pq.read_table(path)
    rows = {}
    for name in table.column_names:
        arr = table.column(name).combine_chunks()
        if pa.types.is_struct(arr.type):
            parts = [arr.field(f).to_pylist() for f in ("xmin", "ymin", "xmax", "ymax")]
            rows[name] = list(zip(*parts))
        else:
            rows[name] = arr.to_pylist()
    return rows, table.num_rows


def duckdb_rows(path):
    con = duckdb.connect()
    cur = con.execute("SELECT * FROM read_parquet(?)", [path])
    names = [d[0] for d in cur.description]
    types = [str(d[1]) for d in cur.description]
    data = cur.fetchall()
    rows = {}
    for i, (name, t) in enumerate(zip(names, types)):
        vals = [r[i] for r in data]
        if t.startswith("STRUCT"):
            vals = [tuple(v[f] for f in ("xmin", "ymin", "xmax", "ymax")) for v in vals]
        rows[name] = vals
    return rows, len(data), dict(zip(names, types))


def check_stats_and_footer(path, spec, errs):
    pf = pq.ParquetFile(path)
    md = pf.metadata
    if md.num_rows != spec["rows"]:
        errs.append(f"pyarrow: num_rows {md.num_rows} != {spec['rows']}")
    if md.num_row_groups != spec["row_groups"]:
        errs.append(f"pyarrow: row groups {md.num_row_groups} != {spec['row_groups']}")
    for rg in range(md.num_row_groups):
        for c in range(md.num_columns):
            chunk = md.row_group(rg).column(c)
            # PyArrow names LZ4_RAW (id 7) plain "LZ4".
            if chunk.compression != PYARROW_CODEC.get(spec["codec"], spec["codec"]):
                errs.append(f"pyarrow: rg{rg} col{c} codec {chunk.compression} != {spec['codec']}")
            if chunk.file_offset != 0:
                errs.append(f"pyarrow: rg{rg} col{c} file_offset {chunk.file_offset} != 0")
    return md


def check_signed_zero(path, errs):
    md = pq.ParquetFile(path).metadata
    for c in range(md.num_columns):
        col = md.row_group(0).column(c)
        name = col.path_in_schema
        stem, width = name.rsplit("_", 1)
        bits = f32_bits if width == "f32" else f64_bits
        st = col.statistics
        if st is None or not st.has_min_max:
            errs.append(f"pyarrow: {name} has no min/max statistics")
            continue
        pack = (lambda v: f32_bits(v)) if width == "f32" else (lambda v: f64_bits(v))
        neg0, pos0 = bits(-0.0), bits(0.0)
        if stem == "minus_one_to_neg":
            ok = (pack(st.min), pack(st.max)) == (pack(-1.0), pos0)
        elif stem in ("pos", "neg"):
            ok = (pack(st.min), pack(st.max)) == (neg0, pos0)
        else:
            ok = (pack(st.min), pack(st.max)) == (neg0, pack(1.0))
        if not ok:
            errs.append(f"pyarrow: {name} stats min={st.min!r}/max={st.max!r} are not canonical signed zero")
    # DuckDB must also read the file cleanly.
    con = duckdb.connect()
    con.execute("SELECT * FROM read_parquet(?)", [path]).fetchall()


def check_geo(path, spec, errs):
    md = pq.ParquetFile(path).metadata
    kv = md.metadata or {}
    raw = kv.get(b"geo")
    if spec["geo_json"]:
        if raw is None:
            errs.append("pyarrow: missing 'geo' key-value metadata")
        else:
            geo = json.loads(raw)
            col = geo["columns"]["geometry"]
            if geo["primary_column"] != "geometry" or col["encoding"] != "WKB":
                errs.append(f"geo json primary/encoding wrong: {geo}")
            if col.get("covering", {}).get("bbox", {}).get("xmin") != ["bbox", "xmin"]:
                errs.append(f"geo json covering wrong: {col.get('covering')}")
            for got, want in zip(col["bbox"], spec["bounds"]):
                if got != want:
                    errs.append(f"geo json bbox {col['bbox']} != {spec['bounds']}")
                    break
    elif raw is not None:
        errs.append("native-only file unexpectedly carries 'geo' metadata")
    # Bounds from the bbox covering column statistics across row groups.
    mins, maxs = [math.inf] * 2, [-math.inf] * 2
    names = [md.row_group(0).column(c).path_in_schema for c in range(md.num_columns)]
    for rg in range(md.num_row_groups):
        for field, axis, is_max in (("xmin", 0, False), ("ymin", 1, False), ("xmax", 0, True), ("ymax", 1, True)):
            st = md.row_group(rg).column(names.index(f"bbox.{field}")).statistics
            if is_max:
                maxs[axis] = max(maxs[axis], st.max)
            else:
                mins[axis] = min(mins[axis], st.min)
    if [mins[0], mins[1], maxs[0], maxs[1]] != spec["bounds"]:
        errs.append(f"bbox covering statistics {[mins[0], mins[1], maxs[0], maxs[1]]} != {spec['bounds']}")
    if spec["native"]:
        schema = pq.ParquetFile(path).schema
        leaf = next(schema.column(i) for i in range(len(schema.names)) if schema.column(i).name == "geometry")
        lt = str(leaf.logical_type)
        if "Geometry" not in lt and "geometry" not in lt.lower():
            errs.append(f"pyarrow: native geometry logical type missing, got {lt}")


def main():
    if not os.path.exists(EMIT):
        sys.exit(f"missing {EMIT}; run `cargo build --example writer_interop_emit` first")
    failures, ran = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([EMIT, tmp], check=True)
        manifest = json.load(open(os.path.join(tmp, "manifest.json")))
        for spec in manifest["files"]:
            path = os.path.join(tmp, spec["file"])
            errs = []
            ran += 1
            try:
                check_stats_and_footer(path, spec, errs)
                rows, n = pyarrow_rows(path)
                if n != spec["rows"]:
                    errs.append(f"pyarrow: row count {n} != {spec['rows']}")
                errs += check_columns("pyarrow", spec, rows)
                drows, dn, _ = duckdb_rows(path)
                if dn != spec["rows"]:
                    errs.append(f"duckdb: row count {dn} != {spec['rows']}")
                if spec["kind"] == "geo":
                    # DuckDB may surface native GEOMETRY as a non-bytes type; compare the rest.
                    drop = {"geometry"} if spec["native"] else set()
                    sub = dict(spec, columns=[c for c in spec["columns"] if c["name"] not in drop])
                    errs += check_columns("duckdb", sub, drows)
                    check_geo(path, spec, errs)
                else:
                    errs += check_columns("duckdb", spec, drows)
                if spec["file"] == "signed_zero.parquet":
                    check_signed_zero(path, errs)
            except Exception as e:  # report and continue with the next file
                errs.append(f"{type(e).__name__}: {e}")
            print(f"{'FAIL' if errs else 'ok  '} {spec['file']}")
            failures += [f"{spec['file']}: {e}" for e in errs]
    print(f"\npyarrow {pa.__version__} / duckdb {duckdb.__version__}: {ran} files, {len(failures)} failures")
    for f in failures:
        print("  -", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
