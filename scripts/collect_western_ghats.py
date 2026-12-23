"""Download a deterministic, class-balanced subset of the Western Ghats audio archive.

Requires remotezip. The annotated and unlabelled source archives support byte ranges.
"""
import argparse
import csv
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile

from remotezip import RemoteZip, RemoteZipError

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'Western_Ghats'
BASE = 'https://zenodo.org/records/16881041/files/'
LOCAL = threading.local()


def choose_recordings(limit):
    with (ROOT / 'annotation.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    per_recording = defaultdict(Counter)
    totals = Counter()
    for row in rows:
        species = row['Species eBird Code']
        per_recording[row['Filename']][species] += 1
        totals[species] += 1
    target = {species for species, _ in totals.most_common(35)}
    selected = []
    coverage = Counter()
    for _ in range(min(limit, len(per_recording))):
        def score(filename):
            return sum(min(max(0, 100 - coverage[species]), count)
                       for species, count in per_recording[filename].items() if species in target)
        filename = max(sorted(per_recording), key=score)
        coverage.update(per_recording.pop(filename))
        selected.append(filename)
    return selected


def download(filename, archive_name, directory):
    output = directory / filename
    if output.exists():
        return filename
    for attempt in range(3):
        try:
            if getattr(LOCAL, 'archive', None) is None:
                LOCAL.archive = RemoteZip(BASE + archive_name + '?download=1', timeout=120,
                                          initial_buffer_size=262144)
            content = LOCAL.archive.read(filename)
            if not content.startswith(b'fLaC'):
                raise ValueError('Not a FLAC recording')
            temporary = output.with_suffix('.part')
            temporary.write_bytes(content)
            temporary.replace(output)
            return filename
        except (RemoteZipError, BadZipFile, KeyError, OSError, ValueError, EOFError) as exc:
            print(f'Retry {attempt + 1}: {filename}: {exc}', flush=True)
            archive = getattr(LOCAL, 'archive', None)
            if archive is not None:
                archive.close()
            LOCAL.archive = None
            time.sleep(3 * (attempt + 1))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=60)
    parser.add_argument('--unlabelled', action='store_true')
    args = parser.parse_args()
    archive = 'unlabeled_soundscape_data.zip' if args.unlabelled else 'soundscape_data.zip'
    directory = ROOT / ('unlabelled' if args.unlabelled else 'audio')
    directory.mkdir(parents=True, exist_ok=True)
    if args.unlabelled:
        with RemoteZip(BASE + archive + '?download=1', timeout=120, initial_buffer_size=1048576) as remote:
            names = sorted(name for name in remote.namelist() if name.endswith('.flac'))
            selected = [names[i * len(names) // args.count] for i in range(args.count)]
    else:
        selected = choose_recordings(args.count)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda name: download(name, archive, directory), selected))
    succeeded = [name for name in results if name is not None]
    print(f'Collected {len(succeeded)}/{len(selected)} {directory.name} recordings', flush=True)
    if not args.unlabelled:
        with (ROOT / 'annotation.csv').open(newline='') as handle:
            reader = csv.DictReader(handle)
            with (ROOT / 'collected_annotations.csv').open('w', newline='') as output:
                writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(row for row in reader if (directory / row['Filename']).exists())
    if len(succeeded) != len(selected):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
