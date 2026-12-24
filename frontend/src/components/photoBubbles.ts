import { Marker, type GeoJSONSource, type Map, type MapGeoJSONFeature } from 'maplibre-gl';
import { speciesPhotos, type Coordinates, type Species } from '../data';

interface Candidate { coords: Coordinates; feature?: MapGeoJSONFeature; species?: Species; score: number }

export function addPhotoBubbles(map: Map, options: {
  species: Species[];
  selected: Species | null;
  verdict?: Coordinates;
  sheetOpen: boolean;
  onSelect: (species: Species, coords: Coordinates) => void;
}) {
  let disposed = false;
  let generation = 0;
  let timer = 0;
  let markers: Marker[] = [];
  let fingerprint = '';
  const byId = new globalThis.Map(options.species.map(item => [item.id, item]));
  const source = map.getSource('atlas') as GeoJSONSource;
  const layers = options.selected ? ['range-records'] : ['clusters', 'records'];
  const rank = (species: Species) => (speciesPhotos(species)[0]?.local ? 4 : speciesPhotos(species).length ? 2 : 0)
    + Number(species.in_audio || species.in_vision) + (species.taxon_class === 'Mammalia' ? 2 : 0);
  const clear = () => { markers.forEach(marker => marker.remove()); markers = []; };

  async function refresh() {
    const update = ++generation;
    const canvas = map.getCanvas();
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const mobile = width <= 650;
    const photoLimit = options.selected ? 3 : mobile ? 6 : 10;
    const candidates: Candidate[] = [];
    if (options.selected && options.verdict) candidates.push({ coords: options.verdict, species: options.selected, score: Number.MAX_SAFE_INTEGER });
    for (const feature of map.queryRenderedFeatures({ layers })) {
      if (feature.geometry.type !== 'Point') continue;
      candidates.push({ coords: feature.geometry.coordinates as Coordinates, feature,
        species: options.selected ?? byId.get(feature.properties.species),
        score: feature.properties.point_count ?? feature.properties.count ?? 1 });
    }
    const placed: { x: number; y: number; candidate: Candidate }[] = [];
    for (const candidate of candidates.sort((a, b) => b.score - a.score)) {
      const { x, y } = map.project(candidate.coords);
      const right = options.sheetOpen && !mobile ? 420 : 22;
      const bottom = options.sheetOpen && mobile ? height * 0.56 + 80 : 70;
      if (x < 430 && y < (mobile ? 142 : 165)) continue; // Reserve the Field Pulse pill and photo radius.
      if (x < 25 || x > width - right || y < 120 || y > height - bottom) continue;
      if (placed.some(other => Math.hypot(x - other.x, (y - other.y) * 0.9) < 58)) continue;
      placed.push({ x, y, candidate });
      if (placed.length >= photoLimit) break;
    }
    const choices = await Promise.all(placed.map(async ({ candidate }) => {
      if (candidate.species || !candidate.feature) return { candidate, members: candidate.species ? [candidate.species] : [] };
      const leaves = await source.getClusterLeaves(candidate.feature.properties.cluster_id, 48, 0).catch(() => []);
      const members = leaves.map(leaf => byId.get(leaf.properties?.species)).filter((item): item is Species => Boolean(item));
      return { candidate, members: members.sort((left, right) => rank(right) - rank(left)) };
    }));
    if (disposed || update !== generation) return;
    const used = new Set<string>();
    const representatives = choices.map(({ candidate, members }) => {
      const species = members.find(item => !used.has(item.id) && speciesPhotos(item).length) ?? members[0];
      if (species) used.add(species.id);
      return { ...candidate, species };
    });
    const next = representatives.map(({ coords, species }) => `${coords.join(',')}:${species?.id ?? ''}`).join('|');
    if (fingerprint === next) return;
    fingerprint = next;
    clear();
    for (const { coords, species } of representatives) {
      if (!species) continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `map-photo-bubble${options.selected ? ' selected' : ''}`;
      button.setAttribute('aria-label', `Open ${species.common_name} dossier`);
      const face = document.createElement('span');
      face.className = 'map-photo-face';
      const fallback = document.createElement('span');
      fallback.className = 'map-photo-fallback';
      fallback.setAttribute('aria-hidden', 'true');
      fallback.innerHTML = '<svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor"><path d="M12 11c-2.2 0-3 2.2-5.2 3.7-2.5 1.8-1.7 5.3 1 5.3 1.5 0 2.7-1 4.2-1s2.7 1 4.2 1c2.7 0 3.5-3.5 1-5.3C15 13.2 14.2 11 12 11Z"/><ellipse cx="4.6" cy="9.4" rx="2" ry="2.8" transform="rotate(-24 4.6 9.4)"/><ellipse cx="9.5" cy="6.4" rx="2" ry="2.8" transform="rotate(-12 9.5 6.4)"/><ellipse cx="14.5" cy="6.4" rx="2" ry="2.8" transform="rotate(12 14.5 6.4)"/><ellipse cx="19.4" cy="9.4" rx="2" ry="2.8" transform="rotate(24 19.4 9.4)"/></svg>';
      face.append(fallback);
      const photo = speciesPhotos(species)[0];
      if (photo) {
        const image = document.createElement('img');
        image.alt = '';
        image.decoding = 'async';
        image.addEventListener('error', () => image.remove(), { once: true });
        image.src = photo.thumb_src || photo.src;
        face.append(image);
      }
      button.append(face);
      button.addEventListener('click', event => {
        event.stopPropagation();
        options.onSelect(species, coords);
      });
      markers.push(new Marker({ element: button, anchor: 'bottom', opacityWhenCovered: 0.65, subpixelPositioning: true })
        .setLngLat(coords).addTo(map));
    }
  }

  const schedule = () => {
    clearTimeout(timer);
    timer = window.setTimeout(() => { void refresh(); }, 65);
  };
  map.on('moveend', schedule);
  map.on('sourcedata', schedule);
  schedule();
  return () => {
    disposed = true;
    clearTimeout(timer);
    map.off('moveend', schedule);
    map.off('sourcedata', schedule);
    clear();
  };
}
