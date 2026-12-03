"""Download the Cricsheet IPL archive (one JSON file per match).

Why Cricsheet: it is free, openly licensed (ODC-BY), covers every IPL match since 2008,
and includes ball-by-ball data plus both playing XIs with stable player IDs. That is
what lets us rate the actual players on the field instead of just the team name.

Impact Player note (2023 onward): Cricsheet lists the substitute in `info.players`
(so a team can have 12 names) and records the swap inside a delivery as
`delivery["replacements"]["match"] = [{"in", "out", "reason": "impact_player", "team"}]`.
`ipl.ingest` relies on this.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

CRICSHEET_URL = "https://cricsheet.org/downloads/ipl_json.zip"
RAW_DIR = Path("data/raw/ipl_json")


def download(url: str = CRICSHEET_URL, dest: Path = RAW_DIR) -> int:
    """Fetch the zip and extract only the match JSON files. Returns how many were extracted."""
    with urllib.request.urlopen(url) as resp:
        payload = resp.read()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for name in z.namelist():
            if name.endswith(".json"):
                # Path(name).name flattens any folders inside the zip and blocks "../" paths.
                (dest / Path(name).name).write_bytes(z.read(name))
                count += 1
    return count


if __name__ == "__main__":
    print(f"extracted {download()} match files into {RAW_DIR}")
