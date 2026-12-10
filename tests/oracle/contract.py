"""Version 2 dump helpers for differential Parquet writer suites.

Paths are tuples of components during comparison. Level streams have one entry
per slot. The values stream contains only fully defined slots. Projections keep
the file's original leaf indexes.
"""
import json
import os
from pathlib import Path
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq


DUMP = os.environ.get("MINI_PARQUET_DUMP") or (
    Path(__file__).resolve().parents[2] / "target/debug/examples/parquet_oracle_dump"
)


def run_dump(path, *options):
    result = subprocess.run([DUMP, "--mode", "v2", *options, path],
                            capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(f"{path}: dump failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def leaf_fields(field, path):
    """Enumerate the leaves of structs and standard three-level LISTs."""
    if pa.types.is_struct(field.type):
        for child in field.type:
            yield from leaf_fields(child, path + (child.name,))
    elif pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
        child = field.type.value_field
        yield from leaf_fields(child, path + ("list", child.name))
    else:
        yield path


def decimal_storage(scalar, arrow_type, physical, type_length):
    """Unscaled decimal as stored in Parquet: INT32/INT64 value or big-endian FLBA/BYTE_ARRAY."""
    unscaled = int(scalar.as_py().scaleb(arrow_type.scale))
    if physical in ("INT32", "INT64"):
        return unscaled
    width = type_length or (unscaled.bit_length() // 8 + 1)
    return {"bytes_hex": unscaled.to_bytes(width, "big", signed=True).hex()}


def expected_stream(field, array, path, physical, type_length=None):
    """Walk one Arrow leaf, stopping at the first absent ancestor in each slot."""
    defs, reps, values = [], [], []

    def visit(field, array, i, rest, d, r, depth):
        scalar = array[i]
        if scalar.is_valid:
            d += int(field.nullable)
            if pa.types.is_struct(field.type):
                child = field.type.field(rest[0])
                visit(child, array.field(rest[0]), i, rest[1:], d, r, depth)
                return
            if pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
                items = scalar.values
                for j in range(len(items)):
                    visit(field.type.value_field, items, j, rest[2:], d + 1,
                          depth + 1 if j else r, depth + 1)
                if len(items):
                    return
            elif physical in ("FLOAT", "DOUBLE"):
                width = field.type.bit_width
                bits = array.view(pa.uint32() if width == 32 else pa.uint64())[i].as_py()
                values.append({f"f{width}_bits": bits})
            elif physical == "INT96":
                # Canonical INT96 timestamps representable at nanosecond resolution.
                # divmod keeps both the Julian day and the nanoseconds of day exact.
                if field.type != pa.timestamp("ns"):
                    raise AssertionError(f"expected nanosecond INT96 reference, got {field.type}")
                day, nanos = divmod(scalar.value, 86_400_000_000_000)
                raw = nanos.to_bytes(8, "little") + (day + 2440588).to_bytes(4, "little")
                values.append({"int96_hex": raw.hex()})
            elif pa.types.is_decimal(field.type):
                values.append(decimal_storage(scalar, field.type, physical, type_length))
            elif pa.types.is_temporal(field.type):
                values.append(scalar.value)  # storage integer, not datetime
            else:
                v = scalar.as_py()
                values.append({"bytes_hex": v.hex()} if isinstance(v, bytes) else v)
        defs.append(d)
        reps.append(r)

    for i in range(len(array)):
        visit(field, array, i, path[1:], 0, 0, 0)
    return {"def_levels": defs, "rep_levels": reps, "values": values}


def check(actual, expected, where):
    if type(actual) is not type(expected) or actual != expected:
        raise AssertionError(f"{where}: dump={actual!r}, expected={expected!r}")


def compare_file(path, doc=None, leaf_index=None):
    """Compare a full or projected dump to independent PyArrow row-group reads."""
    if doc is None:
        doc = run_dump(path) if leaf_index is None else run_dump(path, "--leaf", str(leaf_index))
    pf = pq.ParquetFile(path)
    check(doc["schema_version"], 2, "schema version")
    check(doc["num_rows"], pf.metadata.num_rows, "file row count")
    check(doc["num_row_groups"], pf.num_row_groups, "row group count")
    check(len(doc["row_groups"]), pf.num_row_groups, "row group records")

    schema = pf.schema_arrow
    paths = [p for f in schema for p in leaf_fields(f, (f.name,))]
    check(len(paths), len(pf.schema), "physical leaf count")
    indices = range(len(paths)) if leaf_index is None else [leaf_index]
    check(len(doc["leaves"]), len(indices), "schema leaf count")
    for i, leaf in zip(indices, doc["leaves"]):
        col = pf.schema.column(i)
        check(leaf["leaf_index"], i, "schema leaf index")
        check(tuple(leaf["path"]), paths[i], "schema path")
        check(leaf["physical_type"], col.physical_type, paths[i])
        if col.physical_type == "FIXED_LEN_BYTE_ARRAY":
            check(leaf["type_length"], col.length, paths[i])
        check(leaf["max_def_level"], col.max_definition_level, paths[i])
        check(leaf["max_rep_level"], col.max_repetition_level, paths[i])

    for rg, group in enumerate(doc["row_groups"]):
        table = pf.read_row_group(rg)
        check(group["rg_index"], rg, "row group index")
        check(group["num_rows"], table.num_rows, f"group {rg} rows")
        check(len(group["leaves"]), len(indices), f"group {rg} leaf count")
        for i, leaf in zip(indices, group["leaves"]):
            p = paths[i]
            where = f"group {rg} leaf {i} {p}"
            check(leaf["leaf_index"], i, where)
            check(tuple(leaf["path"]), p, where)
            check(leaf["ok"], True, f"{where} {leaf.get('error', '')}")
            col = pf.schema.column(i)
            check(leaf["max_def_level"], col.max_definition_level, where)
            check(leaf["max_rep_level"], col.max_repetition_level, where)
            array = table.column(p[0]).combine_chunks()
            expected = expected_stream(schema.field(p[0]), array, p, col.physical_type,
                                       col.length if col.physical_type == "FIXED_LEN_BYTE_ARRAY" else None)
            for key, stream in expected.items():
                actual = leaf[key]
                check(len(actual), len(stream), f"{where} {key} length")
                for slot, (a, b) in enumerate(zip(actual, stream)):
                    if type(a) is not type(b) or a != b:
                        check(a, b, f"{where} {key}[{slot}]")
