import { fetchJSON, type Coordinates, type Species, type Photo } from './data';

const gbif = 'https://api.gbif.org/v1';
const inat = 'https://api.inaturalist.org/v1';
const wiki = 'https://en.wikipedia.org';
export interface Taxon {
  id: number; name: string; rank: string; ancestor_ids: number[];
  preferred_common_name?: string; iconic_taxon_name?: string; wikipedia_url?: string; wikipedia_summary?: string;
  default_photo?: { id: number; medium_url?: string; square_url?: string; attribution?: string; license_code?: string };
}
interface Taxonomy {
  key?: number; usageKey?: number; acceptedUsageKey?: number; acceptedKey?: number; canonicalName: string;
  kingdom?: string; rank?: string; class?: string; matchType?: string; vernacularName?: string;
}
export interface LiveAnimal { scientific: string; common: string; taxonClass: string; gbifKey?: number; taxon?: Taxon }
const request = <T>(url: string, signal: AbortSignal) => fetchJSON<T>(url, { signal }).catch(() => undefined);
const query = (params: Record<string, string>) => new URLSearchParams(params).toString();
const animal = (taxon: Taxon) => taxon.rank === 'species' && taxon.ancestor_ids.includes(1);
export const fromTaxon = (taxon: Taxon): LiveAnimal => ({
  scientific: taxon.name, common: taxon.preferred_common_name || taxon.name,
  taxonClass: taxon.iconic_taxon_name || 'Animalia', taxon,
});

export async function searchAnimals(term: string, signal: AbortSignal) {
  const [iNaturalist, catalog] = await Promise.all([
    request<{ results: Taxon[] }>(`${inat}/taxa/autocomplete?${query({ q: term, per_page: '8' })}`, signal),
    request<{ results: Taxonomy[] }>(`${gbif}/species/search?${query({ q: term, rank: 'SPECIES', limit: '6' })}`, signal),
  ]);
  const found = new Map<string, LiveAnimal>();
  for (const taxon of iNaturalist?.results.filter(animal) ?? []) found.set(taxon.name.toLowerCase(), fromTaxon(taxon));
  for (const item of catalog?.results ?? []) {
    if (item.kingdom !== 'Animalia' || !item.canonicalName) continue;
    const key = item.canonicalName.toLowerCase();
    if (!found.has(key)) found.set(key, {
      scientific: item.canonicalName, common: item.vernacularName || item.canonicalName,
      taxonClass: item.class || 'Animalia', gbifKey: item.acceptedKey ?? item.key,
    });
  }
  return [...found.values()];
}

export function animalPhoto(taxon?: Taxon): Photo | undefined {
  const photo = taxon?.default_photo;
  const src = photo?.medium_url || photo?.square_url;
  if (!photo || !src?.startsWith('https://')) return;
  return { src, thumb_src: photo.square_url, source: 'iNaturalist', local: false, url: `https://www.inaturalist.org/photos/${photo.id}`,
    license: photo.license_code || 'See photo page', attribution: photo.attribution || '' };
}

export async function nearbyObservations(id: number, [lon, lat]: Coordinates, month: number, signal: AbortSignal) {
  const result = await request<{ results: { geojson?: { coordinates?: Coordinates } }[] }>(
    `${inat}/observations?${query({
      taxon_id: String(id), lat: String(lat), lng: String(lon), radius: '50', month: String(month),
      verifiable: 'true', geo: 'true', order_by: 'distance', order: 'asc', per_page: '100',
    })}`, AbortSignal.any([signal, AbortSignal.timeout(6000)]));
  return result?.results.flatMap(({ geojson }) => {
    const point = geojson?.coordinates;
    return point?.length === 2 && point.every(Number.isFinite) ? [point] : [];
  }) ?? [];
}

interface Occurrence {
  key: number; decimalLatitude: number; decimalLongitude: number; stateProvince?: string; month?: number;
}

export function buildLiveSpecies(entry: LiveAnimal): Species {
  const photo = animalPhoto(entry.taxon);
  return {
    id: `live-${entry.scientific.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`, model_status: 'live_reference',
    common_name: entry.common, scientific_name: entry.scientific, taxon_class: entry.taxonClass,
    gbif_url: entry.gbifKey ? `https://www.gbif.org/species/${entry.gbifKey}` : undefined,
    iucn_code: null, summary: '', in_audio: false, in_vision: false, gallery: photo ? [photo] : [],
    geo: null, months: Array(12).fill(0), top_states: [],
  };
}

export async function enrichLiveAnimal(entry: LiveAnimal, signal: AbortSignal): Promise<Species> {
  const [match, details, occurrences] = await Promise.all([
    request<Taxonomy>(`${gbif}/species/match?${query({ name: entry.scientific, kingdom: 'Animalia' })}`, signal),
    entry.taxon ? request<{ results: Taxon[] }>(`${inat}/taxa/${entry.taxon.id}`, signal)
      : request<{ results: Taxon[] }>(`${inat}/taxa/autocomplete?${query({ q: entry.scientific, per_page: '8' })}`, signal),
    request<{ results: Occurrence[] }>(`${gbif}/occurrence/search?${query({
      scientificName: entry.scientific, country: 'IN', hasCoordinate: 'true', hasGeospatialIssue: 'false',
      occurrenceStatus: 'PRESENT', limit: '40',
    })}`, signal),
  ]);
  const taxon = details?.results.find(item => animal(item) && item.name.toLowerCase() === entry.scientific.toLowerCase()) ?? entry.taxon;
  const key = match?.matchType === 'EXACT' && match.kingdom === 'Animalia' ? match.acceptedUsageKey ?? match.usageKey : entry.gbifKey;
  const species = buildLiveSpecies({ ...entry, taxon, gbifKey: key });
  const title = (taxon?.wikipedia_url?.split('/wiki/')[1] || entry.scientific).replaceAll(' ', '_');
  const [conservation, summary] = await Promise.all([
    key ? request<{ code: string }>(`${gbif}/species/${key}/iucnRedListCategory`, signal) : undefined,
    request<{ extract?: string; content_urls?: { desktop: { page: string } } }>(`${wiki}/api/rest_v1/page/summary/${encodeURIComponent(decodeURIComponent(title))}`, signal),
  ]);
  const cachedSummary = taxon?.wikipedia_summary ? new DOMParser().parseFromString(taxon.wikipedia_summary, 'text/html').body.textContent : '';
  species.summary = summary?.extract || cachedSummary || '';
  species.wikipedia_url = summary?.content_urls?.desktop.page || taxon?.wikipedia_url;
  species.iucn_code = conservation?.code ?? null;
  const rows = occurrences?.results.filter(item => Number.isFinite(item.decimalLatitude) && Number.isFinite(item.decimalLongitude)) ?? [];
  const states = new Map<string, number>();
  for (const row of rows) {
    if (row.month && row.month >= 1 && row.month <= 12) species.months[row.month - 1]++;
    if (row.stateProvince) states.set(row.stateProvince, (states.get(row.stateProvince) ?? 0) + 1);
  }
  species.top_states = [...states].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([state, count]) => ({ state, count }));
  if (rows.length) {
    const median = (values: number[]) => {
      values.sort((a, b) => a - b);
      return (values[Math.floor((values.length - 1) / 2)] + values[Math.floor(values.length / 2)]) / 2;
    };
    species.geo = { source: 'GBIF India sample', count: rows.length,
      median: [median(rows.map(row => row.decimalLatitude)), median(rows.map(row => row.decimalLongitude))],
      points: rows.map(row => [row.decimalLatitude, row.decimalLongitude, 1, 0]),
    };
  }
  species.occurrences_checked = Boolean(occurrences);
  return species;
}
