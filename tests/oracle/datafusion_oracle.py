#!/usr/bin/env python3
"""Conformance oracle: files written by DataFusion's Rust `arrow-rs` Parquet writer.

DataFusion `COPY (...) TO '...' STORED AS PARQUET OPTIONS (...)` writes a matrix of files
(codec x writer version x page/dictionary limits x statistics truncation x bloom filters).
For each file:

1. the effective wire metadata is read back with `pyarrow.parquet.read_metadata` and the
   requested options are asserted to be in force (so the case really exercises what its
   name claims), and
2. every leaf of every row group decoded by mini-parquet (`parquet_oracle_dump`) is compared
   to PyArrow ground truth through `contract.compare_file`.

Run (after `cargo build --example parquet_oracle_dump`):
    uv run --with datafusion --with pyarrow tests/oracle/datafusion_oracle.py
"""
import decimal
import os
import random
import sys
import tempfile

import datafusion
import pyarrow as pa
import pyarrow.parquet as pq

from contract import DUMP, compare_file

N = 6000
TRUNCATE = 16


def build_table(seed=11):
    rnd = random.Random(seed)

    def nullable(gen, p=0.15):
        return [None if rnd.random() < p else gen(i) for i in range(N)]

    f64 = [rnd.uniform(-1e6, 1e6) for _ in range(N)]
    f64[3], f64[4], f64[5] = float("nan"), float("inf"), float("-inf")
    dec = decimal.Decimal
    base_ts = 1_700_000_000_000_000
    structs = [None if rnd.random() < 0.1 else
               {"a": None if rnd.random() < 0.2 else rnd.randint(-99, 99),
                "b": None if rnd.random() < 0.2 else f"s{rnd.randint(0, 40)}"}
               for _ in range(N)]
    lists = [None if rnd.random() < 0.1 else
             [None if rnd.random() < 0.2 else rnd.randint(-5, 5) for _ in range(rnd.randint(0, 4))]
             for _ in range(N)]
    str_lists = [None if rnd.random() < 0.1 else
                 [f"x{rnd.randint(0, 9)}" for _ in range(rnd.randint(0, 3))] for _ in range(N)]
    struct_lists = [None if rnd.random() < 0.1 else
                    [{"k": rnd.randint(0, 9), "v": None if rnd.random() < 0.3 else rnd.random()}
                     for _ in range(rnd.randint(0, 3))] for _ in range(N)]
    return pa.table({
        "id": pa.array(range(N), pa.int64()),
        "i32": pa.array(nullable(lambda i: rnd.randint(-2**31, 2**31 - 1)), pa.int32()),
        "u16": pa.array(nullable(lambda i: rnd.randint(0, 65535)), pa.uint16()),
        "f32": pa.array(nullable(lambda i: rnd.uniform(-1e3, 1e3)), pa.float32()),
        "f64": pa.array(f64, pa.float64()),
        "flag": pa.array(nullable(lambda i: rnd.random() < 0.5), pa.bool_()),
        # High-cardinality: overflows a small dictionary page and falls back to PLAIN.
        "s_hi": pa.array([f"unique-value-{i:06d}-{rnd.getrandbits(32):08x}" for i in range(N)], pa.string()),
        "s_lo": pa.array(nullable(lambda i: rnd.choice(["alpha", "beta", "δelta", "", "gamma"])), pa.string()),
        # Longer than the statistics truncation length.
        "s_long": pa.array([("abcdefghij" * 6) + f"{rnd.randint(0, 999):03d}" for _ in range(N)], pa.string()),
        "bin": pa.array(nullable(lambda i: bytes(rnd.getrandbits(8) for _ in range(rnd.randint(0, 40)))), pa.binary()),
        "dec9": pa.array(nullable(lambda i: dec(rnd.randint(-10**9 + 1, 10**9 - 1)).scaleb(-2)), pa.decimal128(9, 2)),
        "dec18": pa.array(nullable(lambda i: dec(rnd.randint(-10**18 + 1, 10**18 - 1)).scaleb(-4)), pa.decimal128(18, 4)),
        "dec38": pa.array(nullable(lambda i: dec(rnd.randint(-10**37, 10**37)).scaleb(-10)), pa.decimal128(38, 10)),
        "ts_ms": pa.array(nullable(lambda i: base_ts // 1000 + i * 1000 + rnd.randint(0, 999)), pa.timestamp("ms", "UTC")),
        "ts_us": pa.array(nullable(lambda i: base_ts + i * 1_000_001), pa.timestamp("us")),
        "ts_ns": pa.array(nullable(lambda i: base_ts * 1000 + i * 1_000_000_007), pa.timestamp("ns", "UTC")),
        "d32": pa.array(nullable(lambda i: rnd.randint(-5000, 30000)), pa.date32()),
        "ints": pa.array(lists, pa.list_(pa.int32())),
        "strs": pa.array(str_lists, pa.list_(pa.string())),
        "st": pa.array(structs, pa.struct([("a", pa.int32()), ("b", pa.string())])),
        "sl": pa.array(struct_lists, pa.list_(pa.struct([("k", pa.int32()), ("v", pa.float64())]))),
    })


def stat_value_len(stats, attr):
    value = getattr(stats, attr)
    return len(value.encode() if isinstance(value, str) else value)


# (name, options, check(metadata) -> None). Options use DataFusion's `format.` prefix.
def cases():
    for codec, expect in [("uncompressed", "UNCOMPRESSED"), ("snappy", "SNAPPY"), ("gzip(6)", "GZIP"),
                          ("zstd(3)", "ZSTD"), ("brotli(4)", "BROTLI"), ("lz4_raw", ("LZ4_RAW", "LZ4"))]:  # PyArrow may label LZ4_RAW as LZ4
        for version in ("1.0", "2.0"):
            def check(md, expect=expect, version=version):
                expect = (expect,) if isinstance(expect, str) else expect
                assert_all_columns(md, lambda c: c.compression in expect, f"compression {expect}")
                assert_version(md, version)
            yield (f"codec/{codec}/writer{version}",
                   {"format.compression": codec, "format.writer_version": version,
                    "format.max_row_group_size": "2500"}, check)
    for version in ("1.0", "2.0"):
        def check(md, version=version):
            assert_version(md, version)
            assert md.num_row_groups > 1, "max_row_group_size should split the file"
        yield (f"small-pages/writer{version}",
               {"format.data_page_row_count_limit": "97", "format.write_batch_size": "50",
                "format.writer_version": version, "format.max_row_group_size": "2000"}, check)

        def check(md, version=version):
            assert_version(md, version)
            col = column(md, 0, "s_hi")
            assert col.has_dictionary_page, "dictionary page expected before fallback"
            encodings = set(col.encodings)
            assert "PLAIN" in encodings, f"expected dict -> PLAIN fallback, got {sorted(encodings)}"
            assert encodings & {"RLE_DICTIONARY", "PLAIN_DICTIONARY"}, sorted(encodings)
        yield (f"dict-fallback/writer{version}",
               {"format.dictionary_page_size_limit": "1024", "format.writer_version": version,
                "format.compression": "snappy"}, check)

        def check(md, version=version):
            assert_version(md, version)
            for rg in range(md.num_row_groups):
                stats = column(md, rg, "s_long").statistics
                assert stats is not None and stats.has_min_max
                for attr in ("min_raw", "max_raw") if hasattr(stats, "min_raw") else ("min", "max"):
                    assert stat_value_len(stats, attr) <= TRUNCATE, f"stat {attr} not truncated"
        yield (f"stats-truncate/writer{version}",
               {"format.statistics_truncate_length": str(TRUNCATE), "format.statistics_enabled": "chunk",
                "format.writer_version": version}, check)

        def check(md, version=version):
            assert_version(md, version)
            offsets = [getattr(column(md, 0, n), "bloom_filter_offset", None) for n in ("id", "s_lo")]
            if all(o is None for o in offsets):
                print("     (pyarrow does not expose bloom_filter_offset; skipped wire check)")
            else:
                assert all(o is not None and o > 0 for o in offsets), f"bloom filters missing: {offsets}"
        yield (f"bloom-filter/writer{version}",
               {"format.bloom_filter_on_write": "true", "format.writer_version": version}, check)

        def check(md, version=version):
            assert_version(md, version)
        yield (f"no-dictionary-no-stats/writer{version}",
               {"format.dictionary_enabled": "false", "format.statistics_enabled": "none",
                "format.writer_version": version, "format.compression": "zstd(1)"}, check)


def column(md, rg, name):
    group = md.row_group(rg)
    for i in range(group.num_columns):
        if group.column(i).path_in_schema == name:
            return group.column(i)
    raise AssertionError(f"column {name} not found")


def assert_all_columns(md, predicate, what):
    for rg in range(md.num_row_groups):
        for i in range(md.row_group(rg).num_columns):
            col = md.row_group(rg).column(i)
            assert predicate(col), f"{what}: rg {rg} {col.path_in_schema} -> {col.compression}"


def assert_version(md, version):
    # arrow-rs 1.0 writes format version 1 (v1 data pages); 2.0 writes version 2.
    allowed = ("1.0",) if version == "1.0" else ("2.4", "2.6")
    assert md.format_version in allowed, f"format_version {md.format_version!r} for writer {version}"


def sql_options(options):
    return ", ".join(f"'{k}' '{v}'" for k, v in options.items())


def main():
    if not os.path.exists(DUMP):
        sys.exit(f"missing {DUMP}; run `cargo build --example parquet_oracle_dump` first")
    table = build_table()
    ctx = datafusion.SessionContext()
    ctx.register_record_batches("src", [table.to_batches()])
    failures, ran = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for idx, (name, options, check) in enumerate(cases()):
            path = os.path.join(tmp, f"case{idx}.parquet")
            ran += 1
            try:
                ctx.sql(f"COPY (SELECT * FROM src ORDER BY id) TO '{path}' "
                        f"STORED AS PARQUET OPTIONS ({sql_options(options)})").collect()
                md = pq.read_metadata(path)
                check(md)
                compare_file(path)
            except Exception as err:  # noqa: BLE001 - report every failing case
                failures.append(f"{name}: {type(err).__name__}: {err}")
                print(f"FAIL {name}: {err}")
            else:
                print(f"ok   {name}  (created_by={md.created_by!r}, format={md.format_version}, "
                      f"row_groups={md.num_row_groups})")
    print(f"\ndatafusion {datafusion.__version__}, pyarrow {pa.__version__}: "
          f"{ran} cases, {len(failures)} failures")
    for f in failures:
        print("  -", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
