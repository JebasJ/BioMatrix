"""Index extracted India Ecoacoustics archives using their stable recording identifiers."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'India_Ecoacoustics'


def index_archive(region, source, output_name):
    directory = ROOT / region
    if not directory.exists():
        return
    # Archive members and CSV metadata can use different leading sequence numbers.
    # The state, recording date and final identifier together identify the recording.
    paths = defaultdict(list)
    exact = {}
    for file in directory.rglob('*'):
        if not file.is_file():
            continue
        key = file.stem.partition('_')[2]
        if not key:
            continue
        relative = file.relative_to(ROOT)
        paths[key].append(relative)
        exact[file.stem] = relative
    with (ROOT / source).open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields = [field for field in reader.fieldnames if field != 'author_emails'] + ['local_file', 'recording_id']
        rows = []
        for row in reader:
            original_name = row['media_file_name']
            key = original_name.partition('_')[2]
            local_path = exact.get(original_name)
            if local_path is None and len(paths.get(key, [])) == 1:
                local_path = paths[key][0]
            if local_path is not None:
                row['local_file'] = str(local_path)
                row['recording_id'] = key
                rows.append(row)
    with (ROOT / output_name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    matched = len({row['local_file'] for row in rows})
    print(f'{region}: {matched}/{len(exact)} files indexed, {len(rows)} rows in {output_name}')


if __name__ == '__main__':
    index_archive('Goa', 'type_A_metadata.csv', 'collected_type_A_metadata.csv')
    index_archive('Goa', 'type_A_annotations.csv', 'collected_type_A_annotations.csv')
    index_archive('Tamil_Nadu', 'type_B_metadata.csv', 'collected_type_B_metadata.csv')
