#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/sms_spam_collection.zip"
OUTPUT = ROOT / "data/raw/SMSSpamCollection"


def main() -> None:
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL) as response, ARCHIVE.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"checksum mismatch: expected {SHA256}, got {digest}")
    with zipfile.ZipFile(ARCHIVE) as archive:
        member = next(name for name in archive.namelist() if name.endswith("SMSSpamCollection"))
        with archive.open(member) as source, OUTPUT.open("wb") as destination:
            shutil.copyfileobj(source, destination)
    print(f"Ready: {OUTPUT}")


if __name__ == "__main__":
    main()

