#!/usr/bin/env python3
"""Differential oracle: mini-parquet's reader vs. PyArrow (Apache Arrow C++ parquet).

PyArrow writes a matrix of files (codec x data-page version x encoding x nulls x
multiple row groups x nested struct). Each file is read back by PyArrow (ground truth)
and by `examples/parquet_oracle_dump` (mini-parquet); decoded values and null validity
must match exactly. Encodings mini-parquet documents as unsupported must fail with an
explicit "unsupported" error rather than wrong data.

Run:  uv run --no-project --with pyarrow==26.0.1 python tests/oracle/pyarrow_oracle.py
"""
import json
import math
import os
import random
import subprocess
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DUMP = os.environ.get("MINI_PARQUET_DUMP") or os.path.join(ROOT, "target", "debug", "examples", "parquet_oracle_dump")
N = 3000


def build_table(seed=7):
    rnd = random.Random(seed)

    def nullable(gen, p=0.15):
        return [None if rnd.random() < p else gen(i) for i in range(N)]

    words = ["alpha", "beta", "gamma", "δelta", "", "s3://bucket/assets/a.tif", "s3://bucket/assets/b.tif"]
    xmin = [rnd.uniform(-180, 170) for _ in range(N)]
    ymin = [rnd.uniform(-90, 80) for _ in range(N)]
    f64 = [rnd.uniform(-1e6, 1e6) for _ in range(N)]
    f64[5], f64[6], f64[7] = float("nan"), float("inf"), float("-inf")
    return pa.table({
        "b": pa.array(nullable(lambda i: rnd.random() < 0.5), pa.bool_()),
        "i32": pa.array(nullable(lambda i: rnd.randint(-2**31, 2**31 - 1)), pa.int32()),
        "i64": pa.array(nullable(lambda i: rnd.randint(-2**63, 2**63 - 1)), pa.int64()),
        "ts": pa.array([1_700_000_000_000 + i * 1000 + rnd.randint(0, 3) for i in range(N)], pa.int64()),
        "u32": pa.array(nullable(lambda i: rnd.randint(0, 2**32 - 1)), pa.uint32()),
        "u64": pa.array(nullable(lambda i: rnd.randint(0, 2**64 - 1)), pa.uint64()),
        "f32": pa.array(nullable(lambda i: rnd.uniform(-1e3, 1e3)), pa.float32()),
        "f64": pa.array(f64, pa.float64()),
        "s": pa.array(nullable(lambda i: rnd.choice(words) + str(rnd.randint(0, 20))), pa.string()),
        "url": pa.array([f"https://example.com/items/{i // 7}/asset-{i}.tif" for i in range(N)], pa.string()),
        "bin": pa.array(nullable(lambda i: bytes(rnd.getrandbits(8) for _ in range(rnd.randint(0, 12)))), pa.binary()),
        "bbox": pa.StructArray.from_arrays(
            [pa.array(xmin, pa.float64()), pa.array(ymin, pa.float64()),
             pa.array([x + 1 for x in xmin], pa.float64()), pa.array([y + 1 for y in ymin], pa.float64())],
            names=["xmin", "ymin", "xmax", "ymax"]),
    })


def flatten(table):
    """Return {dotted_name: [python values]} using the dump's canonical encoding."""
    out = {}

    def add(name, arr):
        if pa.types.is_struct(arr.type):
            for f in arr.type:
                add(f"{name}.{f.name}", arr.field(f.name))
            return
        out[name] = [canon(v) for v in arr.to_pylist()]

    for name in table.column_names:
        add(name, table.column(name).combine_chunks())
    return out


def canon(v):
    if isinstance(v, float):
        if math.isnan(v):
            return {"__float__": "NaN"}
        if math.isinf(v):
            return {"__float__": "Inf" if v > 0 else "-Inf"}
    if isinstance(v, bytes):
        return {"__bytes_hex__": v.hex()}
    return v



def run_dump(path):
    p = subprocess.run([DUMP, path], capture_output=True, text=True)
    return p


CODECS = ["NONE", "SNAPPY", "GZIP", "ZSTD", "BROTLI"]
INT_COLS = ["i32", "i64", "ts", "u32", "u64"]
FLOAT_COLS = ["f32", "f64", "bbox.xmin", "bbox.ymin", "bbox.xmax", "bbox.ymax"]
STR_COLS = ["s", "url", "bin"]

# (name, writer kwargs). `column_encoding` entries are per-column.
def cases():
    for codec in CODECS:
        for ver in ("1.0", "2.4", "2.6"):
            for dp in ("1.0", "2.0"):
                yield (f"plain-dict/{codec}/format{ver}/pages{dp}", dict(
                    compression=codec, version=ver, data_page_version=dp, use_dictionary=True), False)
                yield (f"plain-nodict/{codec}/format{ver}/pages{dp}", dict(
                    compression=codec, version=ver, data_page_version=dp, use_dictionary=False), False)
    for dp in ("1.0", "2.0"):
        for codec in ("NONE", "ZSTD"):
            base = dict(compression=codec, data_page_version=dp, use_dictionary=False)
            yield (f"delta-binary-packed/{codec}/pages{dp}", dict(
                base, column_encoding={c: "DELTA_BINARY_PACKED" for c in INT_COLS}), False)
            yield (f"delta-length-byte-array/{codec}/pages{dp}", dict(
                base, column_encoding={c: "DELTA_LENGTH_BYTE_ARRAY" for c in STR_COLS}), False)
            yield (f"delta-byte-array/{codec}/pages{dp}", dict(
                base, column_encoding={c: "DELTA_BYTE_ARRAY" for c in STR_COLS}), False)
            yield (f"rle-bool/{codec}/pages{dp}", dict(
                base, column_encoding={"b": "RLE"}), False)
            yield (f"small-pages/{codec}/pages{dp}", dict(
                compression=codec, data_page_version=dp, use_dictionary=["s", "bin"],
                data_page_size=512, write_batch_size=100), False)
            # BYTE_STREAM_SPLIT: README lists it as unsupported -> must error, never mis-decode.
            yield (f"byte-stream-split/{codec}/pages{dp}", dict(
                base, column_encoding={c: "BYTE_STREAM_SPLIT" for c in FLOAT_COLS}), True)


def main():
    if not os.path.exists(DUMP):
        sys.exit(f"missing {DUMP}; run `cargo build --example parquet_oracle_dump` first")
    table = build_table()
    failures, ran = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for idx, (name, kwargs, expect_unsupported) in enumerate(cases()):
            path = os.path.join(tmp, f"case{idx}.parquet")
            kwargs = dict(kwargs)
            kwargs.setdefault("row_group_size", 1100)  # 3 row groups
            pq.write_table(table, path, **kwargs)
            truth = flatten(pq.read_table(path))  # pyarrow round trip, not the in-memory source
            ran += 1
            p = run_dump(path)
            if expect_unsupported:
                if p.returncode == 0 or "nsupported" not in p.stderr:
                    failures.append(f"{name}: expected explicit Unsupported error, got rc={p.returncode} {p.stderr[:200]!r}")
                continue
            if p.returncode != 0:
                failures.append(f"{name}: mini-parquet failed: {p.stderr.strip()[:300]}")
                continue
            got = json.loads(p.stdout)
            if got["num_rows"] != N:
                failures.append(f"{name}: num_rows {got['num_rows']} != {N}")
            if got["num_row_groups"] != pq.ParquetFile(path).num_row_groups:
                failures.append(f"{name}: row group count mismatch")
            cols = {c["name"]: c["values"] for c in got["columns"]}
            if set(cols) != set(truth):
                failures.append(f"{name}: column set {sorted(cols)} != {sorted(truth)}")
                continue
            for col, expected in truth.items():
                if cols[col] != expected:
                    bad = next(i for i, (a, b) in enumerate(zip(cols[col], expected)) if a != b)
                    failures.append(f"{name}: column {col!r} row {bad}: mini-parquet={cols[col][bad]!r} pyarrow={expected[bad]!r}")
            print(f"ok   {name}" if not any(f.startswith(name + ":") for f in failures) else f"FAIL {name}")
    print(f"\npyarrow {pa.__version__}: {ran} cases, {len(failures)} failures")
    for f in failures:
        print("  -", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
