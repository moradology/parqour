#!/usr/bin/env python3
# /// script
# dependencies = ["fastparquet", "pandas>=2,<3", "pyarrow"]
# ///
"""Run with uv run --with fastparquet --with pandas --with pyarrow tests/oracle/fastparquet_oracle.py."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import fastparquet as fp
import pandas as pd
import pyarrow.parquet as pq

from contract import compare_file, configure_dump
from page_headers import data_pages

CODECS = {"one": "SNAPPY", "many": "GZIP", "stamp": "ZSTD", "_default": "UNCOMPRESSED"}


def frame():
    n = 64
    return pd.DataFrame({
        "one": pd.Categorical(["only"] * n),
        "many": pd.Categorical(["α", "beta", "gamma", ""] * (n // 4)),
        # Parquet STRING annotates variable-length BYTE_ARRAY. Store fixed-width
        # ASCII codes and arbitrary octets as two distinct fixed binary fields.
        "code": pd.Series(["NY", "KS"] * (n // 2), dtype=object),
        "octets": pd.Series([b"\x00\xff\x05", b"\xfe\x00\x01"] * (n // 2), dtype=object),
        "stamp": pd.date_range("1969-12-31", periods=n, freq="1234567ns").as_unit("ns"),
        "id": range(n),
    })


def write(path, df, **kwargs):
    fp.write(str(path), df, write_index=False, compression=CODECS,
             object_encoding={"code": "bytes", "octets": "bytes", "one": "utf8", "many": "utf8"},
             fixed_text={"code": 2, "octets": 3}, **kwargs)


def run(tmp, binary):
    df = frame()
    for version in (1, 2):
        fp.writer.DATAPAGE_VERSION = version
        for times in ("int64", "int96"):
            for nulls in (True, False, ["many", "stamp"]):
                name = f"v{version}-{times}-{nulls if isinstance(nulls, bool) else 'selected'}"
                path = tmp / f"{name}.parquet"
                data = df.copy()
                if nulls:
                    data.loc[::2, ["many", "stamp"]] = None
                write(path, data, times=times, has_nulls=nulls, row_group_offsets=[0, 16, 32])
                meta = pq.read_metadata(path)
                assert meta.num_rows == len(df) and meta.num_row_groups == 3, path
                for rg in range(meta.num_row_groups):
                    group = meta.row_group(rg)
                    for i in range(group.num_columns):
                        col = group.column(i)
                        field = col.path_in_schema
                        assert col.compression == CODECS.get(field, CODECS["_default"]), (path, field)
                        nullable = nulls if isinstance(nulls, bool) else field in nulls
                        assert meta.schema.column(i).max_definition_level == int(nullable), (path, field)
                        if field in ("one", "many"):
                            assert col.has_dictionary_page, (path, field)
                        if field == "stamp":
                            assert col.physical_type == times.upper(), path
                        if field in ("code", "octets"):
                            assert col.physical_type == "FIXED_LEN_BYTE_ARRAY", path
                with path.open("rb") as stream:
                    pages = data_pages(stream, meta.row_group(0).column(0))
                    assert {v for v, _ in pages} == {version}, (path, pages)
                compare_file(path)
                print(f"ok   {name}")
    empty = tmp / "empty.parquet"
    write(empty, df.iloc[:0])
    assert pq.read_metadata(empty).num_rows == 0
    compare_file(empty)

    hive = tmp / "hive"
    write(hive, df.assign(region=["east", "west"] * (len(df) // 2)), file_scheme="hive",
          partition_on=["region"], row_group_offsets=[0, 32])
    parts = sorted(hive.glob("region=*/*.parquet"))
    assert len(parts) > 1 and sum(pq.read_metadata(p).num_rows for p in parts) == len(df)
    for part in parts:
        compare_file(part)
    summary = hive / "_metadata"
    meta = pq.read_metadata(summary)
    external = {meta.row_group(rg).column(i).file_path for rg in range(meta.num_row_groups)
                for i in range(meta.num_columns)}
    assert external == {p.relative_to(hive).as_posix() for p in parts}
    import json
    result = subprocess.run([binary, "--mode", "v2", summary], text=True, capture_output=True, check=True)
    doc = json.loads(result.stdout)
    errors = []
    if not doc.get("ok", True) and doc.get("error_kind") == "Unsupported":
        errors.append(doc["error"])
    for rg in doc.get("row_groups", ()):
        for leaf in rg.get("leaves", ()):
            if not leaf.get("ok", True) and leaf.get("error_kind") == "Unsupported":
                errors.append(leaf["error"])
    assert errors and any(
        f"external file '{p}'" in err or "external" in err.lower()
        for p in external
        for err in errors
    ), (summary, doc)
    print(f"ok   {len(parts)} Hive parts and external metadata diagnostic")


if __name__ == "__main__":
    dump = configure_dump()
    with TemporaryDirectory() as directory:
        run(Path(directory), dump)
