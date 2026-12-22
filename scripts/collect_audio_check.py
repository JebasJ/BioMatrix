"""Reserve one previously unused Western Ghats session per eligible site by filename only."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .collect_targeted_audio import ROOT, SOURCE, session_key
    from .collect_western_ghats import download
else:
    from collect_targeted_audio import ROOT, SOURCE, session_key
    from collect_western_ghats import download

OUT = ROOT.parent / "expansion/datasets/session_check"
PLAN = OUT / "plan.json"


def choose(names, existing):
    def timestamp(name):
        return name.split("_", 3)[-1]

    names, existing = set(names), set(existing)
    seen = {session_key(name) for name in existing}
    used = {timestamp(name) for name in existing}
    duplicates = Counter(map(timestamp, names))
    pools = defaultdict(list)
    for name in sorted(names):
        site, date = session_key(name)
        if (
            (site, date) not in seen
            and timestamp(name) not in used
            and duplicates[timestamp(name)] == 1
        ):
            pools[site].append(name)
    return [
        min(pools[site], key=lambda n: hashlib.sha256(("2026:" + n).encode()).digest())
        for site in sorted(pools)
    ]


def reserve():
    with (ROOT / "annotation.csv").open() as handle:
        names = {row["Filename"] for row in csv.DictReader(handle)}
    existing = sorted(p.name for p in ROOT.glob("*/WGH_*.flac"))
    files = choose(names, existing)
    if not files:
        raise ValueError("No new sessions")
    plan = {"source": SOURCE, "license": "CC BY 4.0", "existing": existing, "files": files}
    if PLAN.exists() and json.loads(PLAN.read_text()) != plan:
        raise ValueError("Frozen session plan differs from inventory")
    if not PLAN.exists():
        PLAN.write_text(json.dumps(plan, indent=2) + "\n")
    return files


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    files = reserve()
    print("Frozen before download", len(files), flush=True)
    with ThreadPoolExecutor(3) as pool:
        for name in pool.map(lambda f: download(f, "soundscape_data.zip", OUT), files):
            if not name:
                raise RuntimeError("Download failed. Rerun to resume.")
            print("Collected", name, flush=True)
    hashes = {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in files}
    manifest = OUT / "sha256.json"
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError("Downloaded audio changed")
    manifest.write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
