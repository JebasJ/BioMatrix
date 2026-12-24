export type Coordinates = [longitude: number, latitude: number];
export type MapMode = 'Species' | 'Unknown' | 'Ghost Pop';
export type Verdict = 'known' | 'unknown' | 'ambiguous' | 'conflict' | 'noise';
export type Modality = 'audio' | 'image';

export interface Photo {
  src: string;
  thumb_src?: string;
  source: string;
  url: string;
  attribution: string;
  license: string;
  local: boolean;
  country?: string;
  origin?: string;
}

export interface Source { label: string; url: string }
export interface Species {
  id: string;
  model_status?: string;
  occurrences_checked?: boolean;
  common_name: string;
  scientific_name: string;
  synonym_aliases?: string[];
  taxon_class: string;
  iucn_code: string | null;
  summary: string;
  wikipedia_url?: string;
  gbif_url?: string;
  in_audio: boolean;
  in_vision: boolean;
  gallery: Photo[];
  field_signs?: {
    kind: string;
    track_title: string;
    tracks: string;
    scat: string;
    other_signs: string;
    activity: string;
    diet: string;
    habitat: string;
    look_alikes: string;
    sources: Source[];
  };
  geo: { source: string; count: number; median: [number, number]; points: [number, number, number, number][] } | null;
  top_states: { state: string; count: number }[];
  months: number[];
}

export interface Place { id: string; name: string; state: string; lat: number; lon: number }
export interface Atlas {
  species: Species[];
  preset_pins: Place[];
  eco_stations: { id: string; lat: number; lon: number; date: string; author: string }[];
}
export interface Sample {
  id: string;
  modality: Modality;
  source: string;
  split: string;
  labels: string[];
  kind: string;
  offset: number;
  duration: number | null;
  timestamp: string | null;
  latitude: number | null;
  longitude: number | null;
  license?: string;
  location_precision?: string | null;
}

export const verdicts: Record<Verdict, { label: string; color: string }> = {
  known: { label: 'Known', color: 'var(--sage)' },
  unknown: { label: 'Unfamiliar', color: 'var(--blue)' },
  ambiguous: { label: 'Ambiguous', color: 'var(--amber)' },
  conflict: { label: 'Conflict', color: 'var(--error)' },
  noise: { label: 'Noise', color: 'var(--error)' },
};

export async function fetchJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status}).`);
  }
  return response.json() as Promise<T>;
}

export const includeSample = (id: string) => !id.includes('WGH_0411');
export const mediaURL = (id: string) => `/api/media/${encodeURIComponent(id)}`;
export const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;
export const compact = (value: number) => value.toLocaleString('en-IN');
export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const matchesSpecies = (species: Species, label: string) =>
  [species.scientific_name, ...(species.synonym_aliases ?? [])].some(name => name.toLowerCase() === label.toLowerCase());

export function matchingPlaces(places: Place[], term: string) {
  return places.filter(place => `${place.name} ${place.state}`.toLowerCase().includes(term.trim().toLowerCase()));
}

export function parseCoordinates(value: string): Coordinates | undefined {
  const match = value.trim().match(/^([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*,\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))$/);
  if (!match) return;
  const [, lat, lon] = match.map(Number);
  if (Math.abs(lat) <= 90 && Math.abs(lon) <= 180) return [lon, lat];
}

export function formatCoordinates([lon, lat]: Coordinates) {
  return `${Math.abs(lat).toFixed(3)}°${lat < 0 ? 'S' : 'N'}, ${Math.abs(lon).toFixed(3)}°${lon < 0 ? 'W' : 'E'}`;
}

const radians = Math.PI / 180;
const earthRadius = 6371.0088;

export function haversine([lon, lat]: Coordinates, [otherLon, otherLat]: Coordinates) {
  const a = Math.sin((otherLat - lat) * radians / 2) ** 2
    + Math.cos(lat * radians) * Math.cos(otherLat * radians) * Math.sin((otherLon - lon) * radians / 2) ** 2;
  return 2 * earthRadius * Math.asin(Math.sqrt(Math.min(1, a)));
}

export function radiusRing([lon, lat]: Coordinates, distance: number): Coordinates[] {
  const angle = distance / earthRadius;
  const phi = lat * radians;
  return Array.from({ length: 97 }, (_, index) => {
    const bearing = index % 96 * Math.PI / 48;
    const targetLat = Math.asin(Math.sin(phi) * Math.cos(angle) + Math.cos(phi) * Math.sin(angle) * Math.cos(bearing));
    const offset = Math.atan2(Math.sin(bearing) * Math.sin(angle) * Math.cos(phi), Math.cos(angle) - Math.sin(phi) * Math.sin(targetLat));
    return [lon + offset / radians, targetLat / radians];
  });
}

export const sourceKind = (species: Species) => species.geo?.source.startsWith('Local') ? 'local_wg' : 'india_sample';
export const sourceLabel = (species: Species) => sourceKind(species) === 'local_wg' ? 'Local WG CSV' : 'GBIF India sample';
export const localPhotos = (species: Species) => species.gallery.filter(photo => photo.local && photo.src.startsWith('/species_thumbs/')).slice(0, 4);
export const speciesPhotos = (species: Species) => {
  const local = localPhotos(species);
  return local.length || !['catalog_reference', 'live_reference'].includes(species.model_status ?? '')
    ? local : species.gallery.filter(photo => photo.src.startsWith('https://')).slice(0, 4);
};
export const outsideGhats = (species: Species) => species.geo?.points.some(([lat, lon]) => lat > 21.2 || lat < 8 || lon > 78.6 || lon < 72.5);

export function exportJSON(name: string, value: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
