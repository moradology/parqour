#!/usr/bin/env python3
"""Differential oracle: parqour's reader vs. PyArrow (Apache Arrow C++ parquet).

PyArrow writes a matrix of files (codec x data-page version x encoding x nulls x
multiple row groups x nested struct). Each file is read back by PyArrow (ground truth)
and by `examples/parquet_oracle_dump` (parqour); decoded values and null validity
must match exactly.

Run:  uv run --no-project --with 'numpy>=2' --with pyarrow==26.0.1 python tests/oracle/pyarrow_oracle.py
"""
import os
import random
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from contract import DUMP, compare_file, run_dump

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
        "fixed5": pa.array(nullable(lambda i: bytes(rnd.getrandbits(8) for _ in range(5))), pa.binary(5)),
        "bbox": pa.StructArray.from_arrays(
            [pa.array(xmin, pa.float64()), pa.array(ymin, pa.float64()),
             pa.array([x + 1 for x in xmin], pa.float64()), pa.array([y + 1 for y in ymin], pa.float64())],
            names=["xmin", "ymin", "xmax", "ymax"]),
        "list_i32": pa.array(
            nullable(lambda i: [None if rnd.random() < 0.2 else rnd.randint(-1000, 1000) for _ in range(rnd.randint(0, 4))]),
            pa.list_(pa.int32()),
        ),
        "map_str_i32": pa.array(
            nullable(lambda i: [(f"k{j}", None if j == 1 else i + j) for j in range(rnd.randint(0, 3))]),
            pa.map_(pa.string(), pa.int32()),
        ),
    })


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
                    compression=codec, version=ver, data_page_version=dp, use_dictionary=True))
                yield (f"plain-nodict/{codec}/format{ver}/pages{dp}", dict(
                    compression=codec, version=ver, data_page_version=dp, use_dictionary=False))
    for dp in ("1.0", "2.0"):
        for codec in ("NONE", "ZSTD"):
            base = dict(compression=codec, data_page_version=dp, use_dictionary=False)
            yield (f"delta-binary-packed/{codec}/pages{dp}", dict(
                base, column_encoding={c: "DELTA_BINARY_PACKED" for c in INT_COLS}))
            yield (f"delta-length-byte-array/{codec}/pages{dp}", dict(
                base, column_encoding={c: "DELTA_LENGTH_BYTE_ARRAY" for c in STR_COLS}))
            yield (f"delta-byte-array/{codec}/pages{dp}", dict(
                base, column_encoding={c: "DELTA_BYTE_ARRAY" for c in STR_COLS}))
            yield (f"rle-bool/{codec}/pages{dp}", dict(
                base, column_encoding={"b": "RLE"}))
            yield (f"small-pages/{codec}/pages{dp}", dict(
                compression=codec, data_page_version=dp, use_dictionary=["s", "bin"],
                data_page_size=512, write_batch_size=100))
            yield (f"byte-stream-split/{codec}/pages{dp}", dict(
                base, column_encoding={c: "BYTE_STREAM_SPLIT" for c in FLOAT_COLS + INT_COLS + ["fixed5"]}))


def main():
    if not os.path.exists(DUMP):
        sys.exit(f"missing {DUMP}; run `cargo build --example parquet_oracle_dump` first")
    table = build_table()
    failures, ran = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for idx, (name, kwargs) in enumerate(cases()):
            path = os.path.join(tmp, f"case{idx}.parquet")
            kwargs = dict(kwargs)
            kwargs.setdefault("row_group_size", 1100)  # 3 row groups
            pq.write_table(table, path, **kwargs)
            ran += 1
            try:
                compare_file(path)
            except AssertionError as err:
                failures.append(f"{name}: {err}")
                print(f"FAIL {name}")
            else:
                print(f"ok   {name}")

        path = os.path.join(tmp, "contract.parquet")
        edge = pa.table({
            "items": pa.array([[], None, [None], [1, None, 2]], pa.list_(pa.int32())),
            "a": pa.array([None, {"b": None}, {"b": 1}, {"b": 2}],
                          pa.struct([("b", pa.int32())])),
            "a.b": pa.array([2**53 + 1, -2**63, 0, 2**63 - 1], pa.int64()),
            "f32": pa.array([0, 1 << 31, 0x7fc01234, 0xffc00001], pa.uint32()).view(pa.float32()),
            "f64": pa.array([0, 1 << 63, 0x7ff8000000001234, 0xfff8000000000001],
                            pa.uint64()).view(pa.float64()),
            "legacy": pa.array([0, 1, None, 86_400_000_000_007], pa.timestamp("ns")),
        })
        pq.write_table(edge, path, row_group_size=2, use_dictionary=False,
                       use_deprecated_int96_timestamps=True)
        compare_file(path)
        compare_file(path, run_dump(path, "--path", "a.b"), 2)
        compare_file(path, run_dump(path, "--path", "a/b"), 1)
        compare_file(path, leaf_index=5)
        print("ok   v2 contract and projections")
    print(f"\npyarrow {pa.__version__}: {ran} cases, {len(failures)} failures")
    for f in failures:
        print("  -", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
