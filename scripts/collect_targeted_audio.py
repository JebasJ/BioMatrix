"""Collect all new sessions for the three under-recognized Western Ghats birds."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .collect_western_ghats import ROOT, download
else:
    from collect_western_ghats import ROOT, download

TARGETS = ("Gracula indica", "Hypsipetes ganeesa", "Phylloscopus magnirostris")
SOURCE = "https://zenodo.org/records/16881041"


def session_key(name):
    parts = Path(name).stem.split("_")
    if Path(name).name != name or not name.endswith(".flac") or len(parts) < 4:
        raise ValueError(f"Unexpected Western Ghats filename: {name!r}")
    return parts[-3], parts[-2]


def reserved_sessions(root):
    files = set()
    for folder in ("audio", "audio_extra", "unlabelled", "external_test"):
        files.update(p.name for p in (root / folder).glob("*.flac"))
    files.update(json.loads((root / "external_test/selection.json").read_text()))
    files.update(json.loads((root / "supplemental_selection.json").read_text())["filenames"])
    with (root / "collected_annotations.csv").open() as handle:
        files.update(row["Filename"] for row in csv.DictReader(handle))
    return {session_key(name) for name in files}


def select(root):
    excluded = reserved_sessions(root)
    with (root / "species.csv").open() as handle:
        codes = {
            r["Species eBird Code"]
            for r in csv.DictReader(handle)
            if r["Scientific Name"] in TARGETS
        }
    with (root / "annotation.csv").open() as handle:
        return sorted(
            {
                r["Filename"]
                for r in csv.DictReader(handle)
                if r["Species eBird Code"] in codes
                and float(r["End Time (s)"]) > float(r["Start Time (s)"])
                and session_key(r["Filename"]) not in excluded
            }
        )


def main():
    out = ROOT / "targeted"
    out.mkdir(exist_ok=True)
    selection = out / "selection.json"
    names = select(ROOT)
    if not names:
        raise SystemExit("No new target sessions found")
    if selection.exists():
        if names != json.loads(selection.read_text())["filenames"]:
            raise SystemExit("Saved target selection differs from the current split or metadata")
    else:
        selection.write_text(
            json.dumps(
                {"source": SOURCE, "license": "CC BY 4.0", "targets": TARGETS, "filenames": names},
                indent=2,
            )
        )
    print(len(names), "files in", len({session_key(n) for n in names}), "sessions", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = pool.map(lambda f: download(f, "soundscape_data.zip", out), names)
        for i, result in enumerate(results, 1):
            print(i, "/", len(names), result, flush=True)
    if any(not (out / n).is_file() for n in names):
        raise SystemExit("Incomplete target collection. Rerun to resume.")


if __name__ == "__main__":
    main()
