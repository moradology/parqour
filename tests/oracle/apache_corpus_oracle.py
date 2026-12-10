#!/usr/bin/env python3
"""Run every contract in the pinned apache/parquet-testing data directory."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import pyarrow.parquet as pq

from contract import build_physical_reference, check, compare_physical, run_dump


MANIFEST = Path(__file__).with_name("apache_corpus_manifest.json")
OUTCOMES = ("passed", "expected_crc_reject", "expected_encrypted_unsupported",
            "partial_sibling_pass", "expected_exception", "sidecar_ignored")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, help="local parquet-testing checkout")
    return parser.parse_args()


def load_corpus(checkout, scratch):
    manifest = json.loads(MANIFEST.read_text())
    if checkout is None:
        checkout = Path(scratch) / "parquet-testing"
        subprocess.run(["git", "init", "-q", checkout], check=True)
        subprocess.run(["git", "-C", checkout, "fetch", "--depth=1",
                        "https://github.com/apache/parquet-testing.git", manifest["commit"]],
                       check=True)
        subprocess.run(["git", "-C", checkout, "checkout", "--detach", manifest["commit"]],
                       check=True)
    data = checkout / "data"
    entries = {row["path"]: row for row in manifest["files"]}
    check(len(entries), len(manifest["files"]), "unique manifest paths")
    discovered = {p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file()}
    if discovered != entries.keys():
        raise AssertionError(f"unclassified={sorted(discovered - entries.keys())}, "
                             f"stale={sorted(entries.keys() - discovered)}")
    for name, row in entries.items():
        check(hashlib.sha256((data / name).read_bytes()).hexdigest(), row["sha256"], name)
    return data, entries


def check_error(doc, reject):
    check(doc["ok"], False, "expected rejection")
    for key in ("stage", "error_kind"):
        check(doc[key], reject[key], key)
    if reject["contains"] not in doc["error"]:
        raise AssertionError(f"expected {reject['contains']!r} in {doc['error']!r}")


def verify(path, entry, reference):
    outcome = entry["expected_outcome"]
    if outcome == "passed":
        compare_physical(path, reference)
        return
    if outcome == "sidecar_ignored":
        if path.suffix in (".parquet", ".encrypted"):
            raise AssertionError("Parquet fixture classified as sidecar")
        return
    if outcome not in OUTCOMES or not entry["reason"]:
        raise AssertionError(f"invalid manifest entry {entry}")
    reject = entry["reject"]
    doc = run_dump(path)
    if reject["leaves"] is None:
        check_error(doc, reject)
        return

    # Check each projected leaf and the full dump, including good siblings of
    # damaged chunks. Only open supported columns in the reference decoder.
    meta = pq.read_metadata(path)
    indices = set(range(meta.num_columns))
    bad = set(reject["leaves"])
    if not bad or not bad <= indices or not meta.num_row_groups:
        raise AssertionError("stale rejected leaf")
    check(doc["num_rows"], meta.num_rows, "rows")
    check(doc["num_row_groups"], meta.num_row_groups, "groups")
    check(len(doc["row_groups"]), meta.num_row_groups, "group records")
    check(len(doc["leaves"]), meta.num_columns, "schema")
    for rg, group in enumerate(doc["row_groups"]):
        check(group["rg_index"], rg, "row group")
        check(group["num_rows"], meta.row_group(rg).num_rows, "group rows")
        check(len(group["leaves"]), meta.num_columns, "group leaves")
    for i in sorted(indices):
        projected = run_dump(path, "--leaf", str(i))
        check(projected["leaves"], [doc["leaves"][i]], "projected schema")
        schema = projected["leaves"][0]
        check(schema["leaf_index"], i, "projected index")
        check(".".join(schema["path"]), meta.schema.column(i).path, "projected path")
        check(len(projected["row_groups"]), meta.num_row_groups, "projected groups")
        for rg, group in enumerate(projected["row_groups"]):
            leaf = doc["row_groups"][rg]["leaves"][i]
            check(group["leaves"], [leaf], "projected group leaf")
            check(leaf["leaf_index"], i, "leaf index")
            check(leaf["path"], schema["path"], "leaf path")
            if i in bad:
                check_error(leaf, reject)
        if i not in bad:
            compare_physical(path, reference, projected, i)


def main():
    args = arguments()
    counts = Counter()
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        data, entries = load_corpus(args.corpus_dir, tmp)
        reference = build_physical_reference(tmp)
        for name, entry in entries.items():
            try:
                verify(data / name, entry, reference)
            except Exception as err:
                failures.append(f"{name}: {type(err).__name__}: {err}")
            else:
                counts[entry["expected_outcome"]] += 1
    for outcome in OUTCOMES:
        print(f"{outcome:32} {counts[outcome]:4}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
