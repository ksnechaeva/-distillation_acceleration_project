#!/usr/bin/env python3
"""Build the optional training TSV from the two source files in docs/research.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from distil_accel.data import load_tsv
from distil_accel.patterns import pattern_routes

ROOT = Path(__file__).resolve().parents[1]
MISHRA_SHA256 = "9bbf3188fdad81495d8e82825648b9b63b53fc86841a3d26c02629990b233cc3"
IMC_SHA256 = "1bbd1e9e82c3ea023112207b80da268a5c4a07d2353c2b0898360ab037fa9a64"
IMC_CATEGORIES = ("banking", "delivery", "government", "others", "spam", "telecom")


def normalized_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def verify_source(path: Path, sha256: str) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != sha256:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mishra_zip", type=Path)
    parser.add_argument("imc_csv", type=Path)
    parser.add_argument("--uci", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/route_extra.tsv")
    args = parser.parse_args()

    verify_source(args.mishra_zip, MISHRA_SHA256)
    verify_source(args.imc_csv, IMC_SHA256)
    seen = {normalized_key(row.text) for row in load_tsv(args.uci)}
    selected: list[tuple[str, str]] = []

    with ZipFile(args.mishra_zip) as archive:
        with archive.open("Dataset_5971.csv") as member:
            rows = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig", newline=""))
            for row in rows:
                text = " ".join(row["TEXT"].split())
                key = normalized_key(text)
                if not key or key in seen:
                    continue
                seen.add(key)
                label = row["LABEL"].strip().casefold()
                routes = pattern_routes(text)
                if label == "ham" and {"url", "numeric"}.intersection(routes):
                    selected.append(("ham", text))
                elif label in {"spam", "smishing"} and routes == ["semantic"]:
                    selected.append(("spam", text))
    mishra_count = len(selected)

    by_category: dict[str, list[str]] = defaultdict(list)
    with args.imc_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            category = row["scam_type"]
            if row["language"] != "English" or category not in IMC_CATEGORIES:
                continue
            text = " ".join(row["text"].split())
            key = normalized_key(text)
            if len(text.split()) < 5 or key in seen or any(mark in text for mark in "[]□�"):
                continue
            if pattern_routes(text) == ["semantic"]:
                by_category[category].append(text)
                seen.add(key)

    rng = random.Random(42)
    for category in IMC_CATEGORIES:
        candidates = by_category[category]
        selected.extend(("spam", text) for text in rng.sample(candidates, min(10, len(candidates))))

    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerows(selected)
    print(f"{args.output}: {mishra_count} Mishra/Soni + {len(selected) - mishra_count} IMC 2025")
    print(dict(Counter(label for label, _ in selected)))


if __name__ == "__main__":
    main()
