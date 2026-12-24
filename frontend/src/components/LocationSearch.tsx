import { useEffect, useState } from 'react';
import { MapPin, Search, X } from 'lucide-react';
import { fetchJSON, matchingPlaces, parseCoordinates, type Place } from '../data';

interface GeoResult {
  id: number;
  name: string;
  admin1?: string;
  country?: string;
  latitude: number;
  longitude: number;
}

export function LocationSearch({ places, selected, latitude, longitude, onSelect }: {
  places: Place[]; selected: string; latitude: string; longitude: string; onSelect: (place?: Place) => void;
}) {
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const [remote, setRemote] = useState<{ term: string; matches: Place[]; failed?: boolean }>();
  const term = query.trim();
  const coordinates = parseCoordinates(term);
  const numeric = /^[\d+.,\s-]+$/.test(term);
  const lookup = open && term.length >= 2 && !numeric;

  useEffect(() => {
    if (!lookup) return;
    setRemote(undefined);
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      const timeout = window.setTimeout(() => controller.abort('timeout'), 7000);
      try {
        const { results } = await fetchJSON<{ results?: GeoResult[] }>(
          `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(term)}&count=5&language=en&format=json`,
          { signal: controller.signal });
        setRemote({ term, matches: (results ?? []).map(item => ({
          id: String(item.id), name: item.name, state: [item.admin1, item.country].filter(Boolean).join(', '),
          lat: item.latitude, lon: item.longitude,
        })) });
      } catch {
        if (!controller.signal.aborted || controller.signal.reason === 'timeout') setRemote({ term, matches: [], failed: true });
      } finally {
        clearTimeout(timeout);
      }
    }, 300);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [lookup, term]);

  const live = lookup && remote?.term === term ? remote : undefined;
  const options = coordinates
    ? [{ id: 'coords', name: 'Entered coordinates', lat: coordinates[1], lon: coordinates[0], state: '' }]
    : [...matchingPlaces(places, term).map(place => ({ ...place, state: [place.state, 'India'].filter(Boolean).join(', ') })), ...(live?.matches ?? [])];
  const message = numeric && !coordinates ? 'Enter latitude, longitude within valid ranges.'
    : lookup && !live ? 'Searching places…' : live?.failed ? 'Live search unavailable. Try atlas places or coordinates.'
    : !options.length ? (term.length < 2 ? 'Type at least two characters.' : 'No places found. Try coordinates.') : '';

  function choose(place?: Place) {
    onSelect(place);
    setQuery('');
    setOpen(false);
    setActive(0);
  }

  if (selected) return <div className="location-chip">
    <MapPin size={16} /><span><strong>{selected}</strong><small>{latitude}, {longitude}</small></span>
    <button type="button" className="clear-search" aria-label="Clear location" onClick={() => choose()}><X size={16} /></button>
  </div>;

  return <div className="location-search" onBlur={event => {
    if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }}>
    <div className="location-field">
      <Search size={16} />
      <input aria-label="Search location" placeholder="Search place or lat, lon" value={query} role="combobox"
        aria-controls="place-results" aria-expanded={open} aria-autocomplete="list"
        aria-activedescendant={open && options[active] ? `place-${active}` : undefined}
        onFocus={() => setOpen(true)} onClick={() => setOpen(true)}
        onChange={event => { setQuery(event.target.value); setOpen(true); setActive(0); }}
        onKeyDown={event => {
          if (event.key === 'Escape' && open) { event.stopPropagation(); setOpen(false); }
          if (event.key === 'Enter') {
            event.preventDefault();
            if (open && options[active]) choose(options[active]);
          }
          if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            event.preventDefault();
            setOpen(true);
            const index = Math.max(0, Math.min(options.length - 1, active + (event.key === 'ArrowDown' ? 1 : -1)));
            setActive(index);
            document.getElementById(`place-${index}`)?.scrollIntoView({ block: 'nearest' });
          }
        }} />
      {query && <button type="button" className="clear-search" aria-label="Clear location search" onClick={() => { setQuery(''); setActive(0); setOpen(false); }}><X size={15} /></button>}
    </div>
    {open && <div className="place-menu">
      <div id="place-results" role="listbox" aria-label="Matching locations">
        {options.map((place, index) => <button key={place.id} type="button" id={`place-${index}`} role="option"
          aria-selected={index === active} onMouseDown={event => event.preventDefault()} onClick={() => choose(place)}>
          <MapPin size={15} /><span><strong>{place.name}</strong>{place.state}</span>
          <small>{place.lat.toFixed(5)}, {place.lon.toFixed(5)}</small>
        </button>)}
      </div>
      {message && <p role="status">{message}</p>}
    </div>}
  </div>;
}
