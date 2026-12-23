"""Collect a bounded wildlife image sample and associated public species records."""
import argparse
import csv
import json
import math
import random
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / 'data'


def download_image(task):
    url, output, row = task
    if output.exists():
        return row
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as image:
                image.verify()
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix('.part')
            temporary.write_bytes(response.content)
            temporary.replace(output)
            return row
        except (requests.RequestException, OSError, ValueError) as exc:
            if attempt == 2:
                print(f'Image unavailable: {url}: {exc}', flush=True)
            time.sleep(attempt + 0.5)
    return None


def write_rows(path, rows, fields):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def camera_traps():
    root = DATA / 'WCS'
    with (
        zipfile.ZipFile(root / 'wcs_camera_traps.json.zip') as archive,
        archive.open('wcs_camera_traps.json') as file,
    ):
        metadata = json.load(file)
    candidates = {image['id']: image for image in metadata['images']
                  if image.get('country_code') in {'idn', 'lao'} and not image.get('corrupt')
                  and image.get('file_name', '').startswith(('animals/', 'empty/'))}
    categories = {item['id']: item['name'] for item in metadata['categories']}
    labels = defaultdict(set)
    for annotation in metadata['annotations']:
        if annotation['image_id'] in candidates:
            labels[annotation['image_id']].add(categories[annotation['category_id']])
    grouped = defaultdict(list)
    for image_id, image in candidates.items():
        if len(labels[image_id]) == 1:
            label = next(iter(labels[image_id]))
            if label == 'empty' or (len(label.split()) == 2 and not label.endswith(' sp')):
                grouped[label].append(image)
    preferred = ['empty', 'panthera tigris', 'panthera pardus', 'elephas maximus', 'rusa unicolor',
                 'sus scrofa', 'muntiacus muntjak', 'gallus gallus', 'ursus thibetanus']
    counts = {label: len({image['seq_id'] for image in group}) for label, group in grouped.items()}
    ranked = sorted(grouped, key=counts.__getitem__, reverse=True)
    chosen = list(dict.fromkeys([name for name in preferred if grouped[name]] + ranked))[:20]
    print('Camera classes:', chosen, flush=True)
    rng = random.Random(2026)
    tasks = []
    for label in chosen:
        images = grouped[label]
        rng.shuffle(images)
        seen = set()
        for image in images:
            if image['seq_id'] in seen:
                continue
            seen.add(image['seq_id'])
            relative = Path('images') / label.replace(' ', '_') / (image['id'] + '.jpg')
            row = {key: image.get(key) for key in ('id', 'seq_id', 'country_code', 'location', 'datetime', 'file_name')}
            if isinstance(row['datetime'], float) and math.isnan(row['datetime']):
                row['datetime'] = ''
            url = 'https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/' + image['file_name']
            row.update({'species': label, 'local_file': str(relative), 'url': url, 'license': 'CDLA Permissive 1.0', 'source': 'WCS Camera Traps / LILA BC'})
            tasks.append((url, root / relative, row))
            if len(seen) >= 55:
                break
    del metadata, candidates, grouped
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = [row for row in pool.map(download_image, tasks) if row]
    if rows:
        write_rows(root / 'collected_images.csv', rows, rows[0].keys())
    print('WCS images:', len(rows), 'classes:', Counter(row['species'] for row in rows), flush=True)


def species_names():
    base = DATA / 'Western_Ghats'
    with (base / 'annotation.csv').open(newline='') as file:
        counts = Counter(row['Species eBird Code'] for row in csv.DictReader(file))
    with (base / 'species.csv').open(newline='') as file:
        names = {row['Species eBird Code']: row['Scientific Name'] for row in csv.DictReader(file)}
    return [names[code] for code, _ in counts.most_common(30)]


def references():
    root = DATA / 'iNaturalist'
    root.mkdir(exist_ok=True)
    tasks = []
    for species in species_names():
        params = {'taxon_name': species, 'quality_grade': 'research', 'photo_license': 'cc0,cc-by',
                  'photos': 'true', 'per_page': 70, 'swlat': 8, 'swlng': 73, 'nelat': 21, 'nelng': 78}
        try:
            response = requests.get('https://api.inaturalist.org/v1/observations', params=params, timeout=40)
            response.raise_for_status()
            observations = response.json()['results']
            count = 0
            for observation in observations:
                if observation.get('taxon', {}).get('name') != species:
                    continue
                for photo in observation.get('photos', []):
                    if photo.get('license_code') not in ('cc0', 'cc-by') or not photo.get('url'):
                        continue
                    relative = Path('images') / species.replace(' ', '_') / f"{photo['id']}.jpg"
                    url = photo['url'].replace('/square.', '/medium.')
                    row = {'species': species, 'observation_id': observation['id'], 'observation_url': observation.get('uri'),
                           'photo_id': photo['id'], 'photo_url': url, 'attribution': photo.get('attribution'),
                           'license': photo['license_code'], 'observed_on': observation.get('observed_on'), 'local_file': str(relative)}
                    tasks.append((url, root / relative, row))
                    count += 1
                    break
                if count >= 40:
                    break
            print(f'iNaturalist {species}: {count} images queued', flush=True)
        except (requests.RequestException, KeyError) as exc:
            print(f'iNaturalist {species}: {exc}', flush=True)
        time.sleep(1)
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [row for row in pool.map(download_image, tasks) if row]
    if rows:
        write_rows(root / 'collected_images.csv', rows, rows[0].keys())
    print('iNaturalist reference images:', len(rows), flush=True)


def occurrences():
    root = DATA / 'GBIF'
    root.mkdir(exist_ok=True)
    fields = ['key', 'species', 'scientificName', 'taxonKey', 'eventDate', 'decimalLatitude', 'decimalLongitude',
              'coordinateUncertaintyInMeters', 'stateProvince', 'countryCode', 'basisOfRecord', 'occurrenceStatus',
              'datasetKey', 'license', 'references', 'publisher', 'recordedBy', 'rightsHolder']
    records = []
    for species in species_names():
        try:
            response = requests.get('https://api.gbif.org/v1/occurrence/search', params={
                'scientificName': species, 'country': 'IN', 'decimalLatitude': '8,21', 'decimalLongitude': '73,78',
                'hasCoordinate': 'true', 'limit': 100}, timeout=35)
            response.raise_for_status()
            rows = response.json()['results']
            records.extend(rows)
            print(f'GBIF {species}: {len(rows)} records', flush=True)
        except (requests.RequestException, KeyError) as exc:
            print(f'GBIF {species}: {exc}', flush=True)
    unique = {row['key']: row for row in records}
    write_rows(root / 'occurrences.csv', unique.values(), fields)
    print('GBIF distinct occurrences:', len(unique), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['wcs', 'inaturalist', 'gbif'])
    arguments = parser.parse_args()
    {'wcs': camera_traps, 'inaturalist': references, 'gbif': occurrences}[arguments.source]()
