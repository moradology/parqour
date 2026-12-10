#!/usr/bin/env python3
"""Verify physical streams and producer evidence for Hadoop compatibility fixtures."""
import hashlib
from pathlib import Path
import subprocess
import tempfile

import pyarrow.parquet as pq

from apache_corpus_oracle import arguments, load_corpus
from contract import build_physical_reference, check, compare_physical


# Engine/fixture origin and exact footer writer are separate. In particular,
# the Impala project's indexed files use the Hive writer, and its nested
# examples use parquet-avro. alltypes_plain was written by Impala itself.
FIXTURES = [
    ("Spark 3.4.3", "parquet-mr version 1.13.1 (build db4183109d5b734ec5930d870cdae161e408ddba)",
     ["int96_from_spark"]),
    ("Spark", "parquet-mr version 1.8.2 (build c6522788629e590a53eb79874b95f6c3ff11f16c)",
     ["fixed_length_decimal", "fixed_length_decimal_legacy", "int32_decimal", "int64_decimal"]),
    ("Hive 2.1.1-cdh6.x-SNAPSHOT (Impala page-index fixtures)",
     "parquet-mr version 1.12.0-SNAPSHOT (build 6901a2040848c6b37fa61f4b0a76246445f396db)",
     ["alltypes_tiny_pages", "alltypes_tiny_pages_plain"]),
    ("Impala", "impala version 1.3.0-INTERNAL (build 8a48ddb1eff84592b3fc06bc6f51ec120e1fffc9)",
     ["alltypes_plain", "alltypes_dictionary"]),
    ("parquet-avro (Impala schema)",
     "parquet-mr version 1.8.0 (build 0fda28af84b9746396014ad6a415b90592a98b3b)",
     ["nullable.impala", "nonnullable.impala"]),
    ("parquet-avro", "parquet-mr version 1.14.3 (build b5e376a2caee767a11e75b783512b14cf8ca90ec)",
     ["old_list_structure"]),
    ("parquet-java", "parquet-mr version 1.10.0 (build 031a6654009e3b82020012a18434c582bd74c73a)",
     ["delta_byte_array"]),
    ("parquet-rs", "parquet-rs version 53.2.0", ["repeated_primitive_no_list", "map_no_value"]),
    ("HVR", "HVR 5.3.0/9 (linux_glibc2.5-x64-64bit)", ["byte_array_decimal"]),
    ("Arrow C++ (modern decimal control)", "parquet-cpp-arrow version 16.0.0-SNAPSHOT",
     ["byte_stream_split_extended.gzip"]),
]

# Copied byte-for-byte from apache/spark at ef3a47038606ea426c15844b0400f5141acd5108,
# sql/core/src/test/resources/test-data/. The footer records Spark's calendar policy.
SPARK_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/hadoop"
SPARK_TIMESTAMP_HASHES = {
    "micros": "a3775d1352d25845f2abc6fb740643aa9710d9dabbf1323e58765a6af04d94de",
    "millis": "a2c1aac67b9a2f5a3e269a84b442c93c94c4d05a48e0ff688bf285f7f8830067",
}


def verify_fixture(path, reference, engine, writer):
    doc = compare_physical(path, reference)
    meta = pq.read_metadata(path)
    check(meta.created_by, writer, f"{path.name} upstream writer")
    check(doc["created_by"], writer, f"{path.name} mini-parquet writer")
    kv = meta.metadata or {}
    if engine.startswith("Spark"):
        check(b"org.apache.spark.sql.parquet.row.metadata" in kv, True, "Spark SQL schema")
    if engine.startswith("parquet-avro"):
        check(b"parquet.avro.schema" in kv, True, "Avro schema")
    if path.stem == "int96_from_spark":
        check(kv[b"org.apache.spark.version"], b"3.4.3", "Spark version")
        # Producer's microsecond timestamps from int96_from_spark.md, including
        # year 290000. Spark adds the Julian epoch offset in a signed long
        # before splitting days and microseconds (JVM division truncates to
        # zero). The final fixture value wraps during that addition.
        micros = [1704141296123456, 1704070800000000, 253402225200000000,
                  1735599600000000, None, 9089380393200000000]
        expected = []
        for value in micros:
            if value is not None:
                day_us = 86_400_000_000
                julian_us = (value + 2440588 * day_us + 2**63) % 2**64 - 2**63
                day = abs(julian_us) // day_us
                if julian_us < 0:
                    day = -day
                nanos = (julian_us - day * day_us) * 1000
                raw = nanos.to_bytes(8, "little", signed=True) + day.to_bytes(4, "little", signed=True)
                expected.append({"int96_hex": raw.hex()})
        leaf = doc["row_groups"][0]["leaves"][0]
        check(leaf["values"], expected, "Spark INT96 bytes")
        check(leaf["def_levels"], [1, 1, 1, 1, 0, 1], "Spark null slot")
    if path.stem == "fixed_length_decimal_legacy":
        leaf = doc["leaves"][0]
        check(leaf["logical_type"], None, "legacy converted-only annotation")
        check(leaf["converted_type"], 5, "DECIMAL converted type")
        check(leaf["decimal_params"], [13, 2], "legacy precision and scale")
    if engine.startswith("Hive"):
        check(kv[b"writer.model.name"], b"2.1.1-cdh6.x-SNAPSHOT", "Hive writer model")
        dictionary = path.stem == "alltypes_tiny_pages"
        pages = subprocess.check_output([reference, path, "--page-counts"], text=True)
        check(list(map(int, pages.split())), [325, 82, 325, 325, 325, 528, 325, 528, 974,
                                             352, 1055 if dictionary else 974, 325, 325],
              "indexed data pages per leaf")
        for i in range(meta.num_columns):
            col = meta.row_group(0).column(i)
            check(col.has_offset_index, True, "offset index")
            check(col.has_column_index, col.physical_type != "INT96", "column index")
            check("PLAIN_DICTIONARY" in col.encodings, dictionary and i >= 2, "dictionary encoding")
    print(f"{path.name}: {engine} | {writer}")
    return doc


def main():
    args = arguments()
    with tempfile.TemporaryDirectory() as tmp:
        data, _ = load_corpus(args.corpus_dir, tmp)
        reference = build_physical_reference(tmp)
        for engine, writer, names in FIXTURES:
            for name in names:
                verify_fixture(data / (name + ".parquet"), reference, engine, writer)
        for unit, digest in SPARK_TIMESTAMP_HASHES.items():
            path = SPARK_FIXTURES / f"before_1582_timestamp_{unit}_v3_2_0.snappy.parquet"
            check(hashlib.sha256(path.read_bytes()).hexdigest(), digest, path.name)
            kv = pq.read_metadata(path).metadata
            check(kv[b"org.apache.spark.version"], b"3.2.0", "Spark version")
            check(b"org.apache.spark.legacyDateTime" in kv, True, "legacy calendar marker")
            doc = verify_fixture(path, reference, "Spark 3.2.0",
                                 "parquet-mr version 1.12.1 (build 2a5c06c58fa987f85aa22170be14d927d5ff6e7d)")
            for leaf in doc["leaves"]:
                check(leaf["logical_type"], f"Timestamp {{ is_adjusted_to_utc: true, unit: {unit.title()} }}",
                      "timestamp annotation")


if __name__ == "__main__":
    main()
