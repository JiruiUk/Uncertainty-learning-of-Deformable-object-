"""Verify that published estimates and confidence bounds match the source tables.

Run with Python 3 from any directory. This checks transcription and files,
without running simulation, posterior inference or bootstrap estimation.
"""
import csv
import hashlib
import json
from pathlib import Path


def triple(record):
    if isinstance(record, list):
        return tuple(record)
    bounds = record["ci95"] if "ci95" in record else record["ci"]
    return (record["mean"], *bounds)


def main():
    folder = Path(__file__).resolve().parent
    hashes = json.loads((folder / "sha256.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        data = (folder / name).read_bytes()
        if name.endswith((".json", ".csv")):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"File does not match the release: {name}")
    cache = {}
    with (folder / "estimates.csv").open(encoding="utf-8", newline="") as f:
        entries = list(csv.DictReader(f))
    if not entries:
        raise ValueError("No estimates to check")
    for row in entries:
        name = row["source"]
        if name not in hashes:
            raise ValueError(f"Missing source hash: {name}")
        if name not in cache:
            cache[name] = json.loads((folder / name).read_text(encoding="utf-8"))
        item = cache[name]
        for key in row["field"].split("."):
            item = item[key]
        estimate = tuple(float(row[k]) for k in ("mean", "low95", "high95"))
        if triple(item) != estimate:
            raise ValueError(f"Mismatch in {name}, field {row['field']}")
    print(f"Verified {len(hashes)} files and {len(entries)} estimates with both bounds.")


if __name__ == "__main__":
    main()
