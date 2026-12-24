import { useEffect, useState } from 'react';
import { fetchJSON, haversine, type Coordinates, type Species } from './data';
import type { Taxon } from './liveAnimals';

interface Weather {
  elevation: number;
  timezone: string;
  current: {
    time: string; temperature_2m: number; relative_humidity_2m: number; apparent_temperature: number;
    precipitation: number; rain: number; weather_code: number; cloud_cover: number;
    wind_speed_10m: number; wind_direction_10m: number; surface_pressure: number;
  };
  daily: { sunrise: string[]; sunset: string[]; uv_index_max: number[] };
}
interface Place { locality: string; city: string; principalSubdivision: string }
interface Counts { results: { count: number; taxon: Taxon }[] }

const cache = new Map<string, { expires: number; value: unknown }>();
const refresh = 15 * 60_000;

function useSource<T>(url?: string, timeout = 12000) {
  const [result, setResult] = useState<{ url: string; value: T | null }>();
  useEffect(() => {
    if (!url) return;
    const source = url;
    let controller: AbortController;
    let timer: number;
    async function load() {
      if (!navigator.onLine) {
        setResult({ url: source, value: null });
        return;
      }
      const cached = cache.get(source);
      if (cached && cached.expires > Date.now()) {
        setResult({ url: source, value: cached.value as T });
        timer = window.setTimeout(load, cached.expires - Date.now() + 1);
        return;
      }
      controller = new AbortController();
      const signal = controller.signal;
      const value = await fetchJSON<T>(source, { signal: AbortSignal.any([signal, AbortSignal.timeout(timeout)]) }).catch(() => null);
      if (signal.aborted) return;
      if (value) {
        cache.delete(source);
        if (cache.size >= 48) cache.delete(cache.keys().next().value!);
        cache.set(source, { value, expires: Date.now() + refresh });
      }
      setResult({ url: source, value });
      timer = window.setTimeout(load, value ? refresh : 60000);
    }
    function restart() {
      controller?.abort();
      clearTimeout(timer);
      timer = window.setTimeout(load, 300);
    }
    restart();
    window.addEventListener('online', restart);
    return () => {
      window.removeEventListener('online', restart);
      controller?.abort();
      clearTimeout(timer);
    };
  }, [url, timeout]);
  return result && result.url === url ? result.value : undefined;
}

function weatherURL([longitude, latitude]: Coordinates) {
  const lat = Number(latitude.toFixed(4));
  const lon = Number(longitude.toFixed(4));
  return `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,rain,weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,is_day,surface_pressure&daily=sunrise,sunset,uv_index_max&timezone=auto&forecast_days=1`;
}

export function useSiteWeather(coords?: Coordinates) {
  return useSource<Weather>(coords ? weatherURL(coords) : undefined, 5000);
}

export function weatherTelemetry(weather: Weather) {
  return {
    source: 'Open-Meteo current conditions' as const,
    temperature_c: weather.current.temperature_2m,
    humidity_pct: weather.current.relative_humidity_2m,
    wind_speed_kmh: weather.current.wind_speed_10m,
    precipitation_mm: weather.current.precipitation,
    cloud_cover_pct: weather.current.cloud_cover,
    rain_mm: weather.current.rain,
    surface_pressure_hpa: weather.current.surface_pressure,
    uv_index_max: weather.daily.uv_index_max[0],
    elevation_m: weather.elevation,
  };
}

export function cachedContextWeather(coords: Coordinates) {
  if (!navigator.onLine) return;
  const cached = cache.get(weatherURL(coords));
  if (cached && cached.expires > Date.now()) return weatherTelemetry(cached.value as Weather);
}

export function usePulse(coords: Coordinates) {
  const [longitude, latitude] = coords;
  const lat = Number(latitude.toFixed(4));
  const lon = Number(longitude.toFixed(4));
  const location = `latitude=${lat}&longitude=${lon}`;
  const weather = useSiteWeather(coords);
  const place = useSource<Place>(`https://api.bigdatacloud.net/data/reverse-geocode-client?${location}&localityLanguage=en`);
  const month = Number(weather?.current.time.slice(5, 7)) || new Date().getMonth() + 1;
  const counts = useSource<Counts>(`https://api.inaturalist.org/v1/observations/species_counts?lat=${lat}&lng=${lon}&radius=50&month=${month}&iconic_taxa=Aves,Mammalia,Reptilia,Amphibia&per_page=8&verifiable=true`);
  return { weather, place, counts, monthNumber: month, month: new Date(2000, month - 1).toLocaleString('en', { month: 'long' }) };
}

export const phases = ['Now', 'Dawn', 'Day', 'Dusk', 'Night'] as const;
type Phase = Exclude<typeof phases[number], 'Now'>;
const minutes = (iso: string) => Number(iso.slice(11, 13)) * 60 + Number(iso.slice(14, 16));
const clock = (minute: number) => new Date(minute * 60000).toISOString().slice(11, 16);

export function solarWindow({ current, daily }: Weather) {
  if (!daily.sunrise[0] || !daily.sunset[0]) return;
  const now = minutes(current.time);
  const rise = minutes(daily.sunrise[0]);
  const set = minutes(daily.sunset[0]);
  const phase: Phase = Math.abs(now - rise) <= 45 ? 'Dawn' : Math.abs(now - set) <= 45 ? 'Dusk'
    : now > rise && now < set ? 'Day' : 'Night';
  return { phase, rise: clock(rise), set: clock(set), chorus: `${clock(rise - 30)}–${clock(rise + 90)}` };
}

const patterns = { Night: /nocturnal/i, Day: /diurnal/i, Dawn: /crepuscular|dawn/i, Dusk: /crepuscular|dusk/i };
export function activeSpecies(species: Species[], coords: Coordinates, phase?: Phase) {
  const documented = species.filter(item => item.field_signs?.activity?.trim());
  const matches = documented.filter(item => phase && (/cathemeral/i.test(item.field_signs!.activity)
    || patterns[phase].test(item.field_signs!.activity))).map(item => ({
      item, distance: Math.min(...(item.geo?.points.map(([lat, lon]) => haversine(coords, [lon, lat])) ?? [])),
    })).sort((a, b) => a.distance - b.distance);
  const nearby = matches.filter(match => match.distance <= 100);
  return { total: documented.length, rows: (nearby.length >= 4 ? nearby : matches).slice(0, 6) };
}
