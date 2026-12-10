#!/usr/bin/env python3
"""Run with uv run --with duckdb --with pyarrow tests/oracle/duckdb_oracle.py."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq

from contract import CODEC_IDS, compare_file, configure_dump
from page_headers import data_pages

ROWS = 4099
DATA = f"""
SELECT i, ((i + 65530) % 65536 - 32768)::INTEGER AS wrapping,
    sin(hash(i)::DOUBLE)::FLOAT AS f, cos(hash(i)::DOUBLE) AS d,
    ('key-' || i % 3) AS low_card, md5(i::VARCHAR) AS high_card,
    (i - 2050)::DECIMAL(12,2) AS price, (i - 2050)::DECIMAL(32,4) AS wide,
    md5(i::VARCHAR)::UUID AS uuid,
    TIMESTAMP '1969-12-31' + i * INTERVAL 1 MICROSECOND AS ts,
    TIMESTAMPTZ '2001-02-03 04:05:06+02' + i * INTERVAL 1 SECOND AS tz,
    CASE i % 3 WHEN 0 THEN NULL WHEN 1 THEN [] ELSE [i, NULL, i+1] END AS items,
    CASE i % 3 WHEN 0 THEN NULL WHEN 1 THEN map() ELSE map(['a','b'], [i,NULL]) END AS m,
    CASE WHEN i % 3 > 0 THEN struct_pack(a := i, b := NULLIF(i % 2, 0)) END AS s
FROM range({ROWS}) t(i)
"""


def copy(db, path, query, options=""):
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET{options})", [str(path)])


def run(db, tmp):
    db.execute("SET threads=1")
    path = tmp / "default.parquet"
    copy(db, path, DATA)
    compare_file(path)
    for version in ("V1", "V2"):
        for codec in ("UNCOMPRESSED", "SNAPPY", "GZIP", "ZSTD", "BROTLI", "LZ4_RAW"):
            path = tmp / f"{version}-{codec}.parquet"
            copy(db, path, DATA, f", PARQUET_VERSION {version}, COMPRESSION {codec}, ROW_GROUP_SIZE 2048")
            meta = pq.read_metadata(path)
            assert meta.num_rows == ROWS and meta.num_row_groups > 1, path
            group = meta.row_group(0)
            columns = {group.column(i).path_in_schema: group.column(i) for i in range(group.num_columns)}
            for rg in range(meta.num_row_groups):
                group = meta.row_group(rg)
                for i in range(group.num_columns):
                    assert CODEC_IDS[group.column(i).compression] == CODEC_IDS[codec.removesuffix("_RAW")], path
            assert {"PLAIN_DICTIONARY", "RLE_DICTIONARY"}.intersection(columns["low_card"].encodings), path
            if version == "V1":
                assert "PLAIN" in columns["high_card"].encodings, path
            if version == "V2":
                # Footer encodings describe a whole chunk. Inspect value encoding
                # IDs on actual data pages to prove the adaptive paths ran.
                with path.open("rb") as stream:
                    for name, encoding in (("f", 9), ("d", 9), ("i", 5), ("wrapping", 5)):
                        pages = data_pages(stream, columns[name])
                        assert any(enc == encoding for _, enc in pages), (path, name, pages)
            compare_file(path)
            print(f"ok   {path.stem}")
    # PyArrow 26.0.1 raises InitBlock EOF for DuckDB's INT32 MAX -> MIN
    # delta in V2. Read this file independently with DuckDB, in physical order.
    path = tmp / "int32-wrap.parquet"
    query = f"SELECT ((i + 4294967290) % 4294967296 - 2147483648)::INTEGER AS n FROM range({ROWS}) t(i)"
    copy(db, path, query, ", PARQUET_VERSION V2, ROW_GROUP_SIZE 2048")
    assert "DELTA_BINARY_PACKED" in pq.read_metadata(path).row_group(0).column(0).encodings
    reference = db.sql(
        "SELECT n FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number",
        params=[str(path)]).to_arrow_table()
    assert reference["n"].to_pylist() == [(i + 4294967290) % 2**32 - 2**31 for i in range(ROWS)]
    compare_file(path, reference_table=reference)
    print("ok   int32 wrap")

    path = tmp / "empty.parquet"
    copy(db, path, DATA + " LIMIT 0")
    assert pq.read_metadata(path).num_rows == 0
    compare_file(path)
    try:
        db.execute("LOAD spatial")
    except duckdb.Error as error:
        print(f"skip spatial: {error}")
        return
    for version in ("V1", "V2"):
        path = tmp / f"spatial-{version}.parquet"
        copy(db, path, "SELECT i, CASE WHEN i > 0 THEN ST_Point(i, -i) END AS geom FROM range(4) t(i)",
             f", GEOPARQUET_VERSION {version}")
        meta = pq.read_metadata(path)
        geo = json.loads(meta.metadata[b"geo"])
        assert geo["primary_column"] == "geom" and geo["columns"]["geom"]["encoding"] == "WKB"
        assert ("Geometry" in str(meta.schema.column(1).logical_type)) == (version == "V2")
        compare_file(path)
        print(f"ok   {path.stem}")


if __name__ == "__main__":
    configure_dump()
    with TemporaryDirectory() as directory, duckdb.connect() as db:
        run(db, Path(directory))
