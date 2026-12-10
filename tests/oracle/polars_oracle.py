#!/usr/bin/env python3
"""Run with uv run --with polars --with pyarrow tests/oracle/polars_oracle.py."""
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import pyarrow.parquet as pq

from contract import CODEC_IDS, compare_file, configure_dump
from page_headers import data_pages

ROWS = 1024


def frame():
    def series(name, dtype, pattern):
        return pl.Series(name, [pattern[i % len(pattern)] for i in range(ROWS)], dtype=dtype)

    columns = []
    for bits in (8, 16, 32, 64):
        for signed in (True, False):
            prefix = "Int" if signed else "UInt"
            dtype = getattr(pl, f"{prefix}{bits}")
            maximum = (1 << (bits - int(signed))) - 1
            minimum = -maximum - 1 if signed else 0
            columns.append(series(str(dtype), dtype, [minimum, maximum, 1, None]))
    floats = [float("nan"), -0.0, 0.0, float("inf"), -float("inf"), None]
    names = ["red", None, "blue"]
    child = pl.Struct({"n": pl.Int64})
    columns.extend([
        series("f32", pl.Float32, floats), series("f64", pl.Float64, floats),
        series("flag", pl.Boolean, [True, False, None]),
        series("binary", pl.Binary, [b"", b"\xff\x00", None]),
        pl.Series("text", [f"{i:04d}-{'δ' * 64}" for i in range(ROWS)]),
        series("categorical", pl.Categorical, names),
        series("enum", pl.Enum(["blue", "red"]), names),
        series("date", pl.Int32, [-1, 0, None]).cast(pl.Date),
        series("time", pl.Int64, [1, None, 86_399_999_999_999]).cast(pl.Time),
        series("list_struct", pl.List(child), [None, [], [None, {"n": None}, {"n": 9}]]),
        series("struct_list", pl.Struct({"x": pl.List(pl.Int32)}),
               [None, {"x": None}, {"x": []}, {"x": [2, None, 4]}]),
        pl.Series("all_null", [None] * ROWS, dtype=pl.Int32),
    ])
    for unit in ("ms", "us", "ns"):
        columns.append(series(f"ts_{unit}", pl.Int64, [-1, 0, 1234567, None]).cast(pl.Datetime(unit)))
    return pl.DataFrame(columns)


def run(tmp):
    df = frame()
    for method in ("eager", "sink"):
        for codec, wire_id in (("zstd", 6), ("uncompressed", 0), ("snappy", 1),
                               ("gzip", 2), ("brotli", 4), ("lz4", 7)):
            path = tmp / f"{method}-{codec}.parquet"
            stats = method == "eager"
            options = dict(statistics=stats, row_group_size=256, data_page_size=512)
            if codec != "zstd":  # Exercise the writer's default.
                options["compression"] = codec
            if method == "eager":
                df.write_parquet(path, use_pyarrow=False, **options)
            else:
                df.lazy().sink_parquet(path, **options)
            meta = pq.read_metadata(path)
            assert meta.num_rows == ROWS and meta.num_row_groups > 1, path
            for rg in range(meta.num_row_groups):
                group = meta.row_group(rg)
                for i in range(group.num_columns):
                    col = group.column(i)
                    assert CODEC_IDS[col.compression] == wire_id, (path, col)
                assert group.column(0).is_stats_set == stats, path
            with path.open("rb") as stream:
                group = meta.row_group(0)
                text = next(group.column(i) for i in range(group.num_columns)
                            if group.column(i).path_in_schema == "text")
                pages = data_pages(stream, text)
                assert sum(pages.values()) > 1, (path, pages)
            compare_file(path)
            print(f"ok   {path.stem} (footer codec {wire_id}, text pages {dict(pages)})")
    path = tmp / "empty.parquet"
    df.clear().write_parquet(path, use_pyarrow=False)
    assert pq.read_metadata(path).num_rows == 0
    compare_file(path)
    path = tmp / "pyarrow-control.parquet"
    df.write_parquet(path, use_pyarrow=True)
    compare_file(path)
    print("ok   use_pyarrow=True control")


if __name__ == "__main__":
    configure_dump()
    with TemporaryDirectory() as directory:
        run(Path(directory))
