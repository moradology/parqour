#!/usr/bin/env python3
"""Legacy-writer compatibility oracle (#125).

Historical writers emit files that current PyArrow reads but that bend the format:

* pyarrow 6-11, DataPageV2 without statistics: `num_nulls = 0`; for lists, `num_rows =
  num_values` and pages split mid-row.
* polars 0.18 (arrow2): wrong DataPageV2 `num_nulls` on list columns.
* polars 0.19: the last bit-packed dictionary-index run stops after the final index's byte.
* fastparquet 0.8: `dictionary_page_offset == data_page_offset` for categoricals.

`generate DIR` runs under one legacy writer and writes its files to DIR, e.g.

    uv run --no-project --python 3.10 --with pyarrow==11.0.0 --with 'numpy<2' \\
        tests/oracle/legacy_writers_oracle.py generate DIR

`compare DIR` then runs under a current PyArrow and checks every file against parqour:

    uv run --no-project --python 3.12 --with pyarrow --with numpy \\
        tests/oracle/legacy_writers_oracle.py compare DIR
"""
import sys
from pathlib import Path


def generate_pyarrow(out):
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 200
    table = pa.table({
        "i": pa.array([None if k % 3 == 0 else k for k in range(n)], pa.int64()),
        "l": pa.array([None if k % 7 == 0 else [j if j % 2 else None for j in range(k % 9)]
                       for k in range(n)], pa.list_(pa.int32())),
        "m": pa.array([None if k % 4 == 0 else [(str(j), j) for j in range(k % 3)]
                       for k in range(n)], pa.map_(pa.string(), pa.int64())),
    })
    major = int(pa.__version__.split(".")[0])
    # Small write batches (pyarrow >= 7) give many V2 pages, so list rows straddle pages.
    batching = {"write_batch_size": 10} if major >= 7 else {}
    for stats in (False, True):
        pq.write_table(table, out / f"pyarrow{major}-v2-stats{int(stats)}.parquet",
                       data_page_version="2.0", write_statistics=stats, data_page_size=64,
                       use_dictionary=False, **batching)


def generate_polars(out):
    import polars as pl

    n = 5000
    frame = pl.DataFrame({
        "s": [None if k % 3 == 0 else f"cat{k % 37}" for k in range(n)],
        "l": [None if k % 5 == 0 else [None if j % 2 else j for j in range(k % 4)]
              for k in range(n)],
    })
    for stats in (False, True):
        frame.write_parquet(out / f"polars{pl.__version__}-stats{int(stats)}.parquet",
                            statistics=stats)


def generate_fastparquet(out):
    import fastparquet
    import pandas as pd

    frame = pd.DataFrame({"c": pd.Categorical(["a", "b", None, "a", "c"] * 20),
                          "x": range(100)})
    fastparquet.write(str(out / f"fastparquet{fastparquet.__version__}.parquet"), frame)


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    wrote = False
    for module, write in (("fastparquet", generate_fastparquet), ("polars", generate_polars),
                          ("pyarrow", generate_pyarrow)):
        try:
            __import__(module)
        except ImportError:
            continue
        write(out)
        wrote = True
        break  # One writer per environment; fastparquet/polars envs may also carry pyarrow.
    if not wrote:
        raise SystemExit("no legacy writer (pyarrow, polars or fastparquet) importable")


def compare(directory):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pyarrow.parquet as pq
    from contract import compare_file, configure_dump

    sys.argv[1:] = []  # configure_dump parses its own options.
    configure_dump()
    paths = sorted(directory.glob("*.parquet"))
    if not paths:
        raise SystemExit(f"no Parquet files in {directory}")
    for path in paths:
        meta = pq.read_metadata(path)
        if path.name.startswith("fastparquet"):
            column = meta.row_group(0).column(0)
            assert column.has_dictionary_page, path
            assert column.dictionary_page_offset == column.data_page_offset, (
                f"{path}: writer no longer shares the dictionary/data page offset")
        compare_file(path)
        print(f"ok   {path.name} [{meta.created_by}]")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "compare"):
        raise SystemExit(__doc__)
    {"generate": generate, "compare": compare}[sys.argv[1]](Path(sys.argv[2]))
