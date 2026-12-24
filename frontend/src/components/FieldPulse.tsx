import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Activity, AudioLines, CalendarDays, Clock, Droplet, Gauge, Leaf, Mic, Sunrise, Sunset, Wind, Bird, ChevronDown, Cloud, CloudDrizzle, CloudFog, CloudLightning, CloudRain, Moon, PawPrint, Radio, Snowflake, Sun, X } from 'lucide-react';
import { fetchJSON, matchesSpecies, speciesPhotos, type Coordinates, type Species } from '../data';
import { fromTaxon, type LiveAnimal } from '../liveAnimals';
import { activeSpecies, phases, solarWindow, usePulse } from '../fieldPulse';
import { Segmented } from './AtlasSheets';
import { useReport } from './ResearchSheets';
import './fieldPulse.css';

interface Ecology {
  occurrences: number; weather_days: number; species: number; scope: string;
  years: { year: string; count: number }[];
  acoustic_weather_correlations: { weather_variable: string; pearson_r: number; recording_days: number }[];
}
const labels: Record<string, string> = { temperature_2m_mean: 'Mean temp.', precipitation_sum: 'Precipitation',
  wind_speed_10m_max: 'Peak wind', relative_humidity_2m_mean: 'Mean humidity' };

function EcologyTab() {
  const report = useReport<Ecology>('/api/ecology');
  if (!report?.data) return <p>{report?.error ? 'Local ecology report unavailable' : 'Loading local report…'}</p>;
  const { occurrences, weather_days, species, scope, years, acoustic_weather_correlations: correlations } = report.data;
  const limit = Math.max(.2, ...correlations.map(row => Math.abs(row.pearson_r)));
  const peak = Math.max(1, ...years.map(row => row.count));
  return <>
    <span className="eyebrow">Western Ghats · Local archive</span>
    <h2>Acoustic richness & weather</h2>
    <p>Pearson r · {correlations[0]?.recording_days} recording days</p>
    <div className="pulse-bars">
      <div><span /><small><span>−{limit}</span><span>0</span><span>+{limit}</span></small></div>
      {correlations.map(({ weather_variable, pearson_r: r }) =>
        <div key={weather_variable}><span>{labels[weather_variable] || weather_variable}</span>
          <div className="pulse-axis"><i style={{ width: `${Math.abs(r) * 50 / limit}%`, [r < 0 ? 'right' : 'left']: '50%', background: r < 0 ? 'var(--blue)' : 'var(--sage)' }} /></div>
          <b>{r > 0 && '+'}{r.toFixed(3)}</b></div>)}
    </div>
    <p>Daily species counts from recordings show weak associations with weather. These observations cannot establish causation.</p>
    <section><h2>GBIF occurrence records</h2>
      <p>{occurrences.toLocaleString('en-US')} records · {species} species · {weather_days} archived weather days</p>
      <div className="pulse-bars">{years.map(({ year, count }) =>
        <div key={year}><span>{year}</span><div><i style={{ width: `${100 * count / peak}%` }} /></div><b>{count.toLocaleString('en-US')}</b></div>)}</div>
      <p>{scope}</p>
    </section>
  </>;
}

const ooty: Coordinates = [76.695, 11.4102];
function conditions(code: number, night: boolean) {
  if (code === 0 || code === 1) return { Icon: night ? Moon : Sun, text: code ? 'Mainly clear' : 'Clear' };
  if (code === 2 || code === 3) return { Icon: Cloud, text: code === 2 ? 'Partly cloudy' : 'Overcast' };
  if ([45, 48].includes(code)) return { Icon: CloudFog, text: 'Fog' };
  if (code >= 51 && code <= 57) return { Icon: CloudDrizzle, text: code >= 56 ? 'Freezing drizzle' : 'Drizzle' };
  if (code >= 61 && code <= 67) return { Icon: CloudRain, text: code >= 66 ? 'Freezing rain' : 'Rain' };
  if ([80, 81, 82].includes(code)) return { Icon: CloudRain, text: 'Showers' };
  if ([71, 73, 75, 77, 85, 86].includes(code)) return { Icon: Snowflake, text: 'Snow' };
  if ([95, 96, 99].includes(code)) return { Icon: CloudLightning, text: 'Thunderstorm' };
  return { Icon: Radio, text: 'Weather unavailable' };
}

function LocalTime({ zone }: { zone: string }) {
  const [time, setTime] = useState(() => new Date());
  useEffect(() => {
    const timer = window.setInterval(() => setTime(new Date()), 10000);
    return () => window.clearInterval(timer);
  }, []);
  return <div>{time.toLocaleTimeString('en-GB', { timeZone: zone, hour: '2-digit', minute: '2-digit' })}<p title={zone}>{new Intl.DateTimeFormat('en-IN', { timeZone: zone, timeZoneName: 'short' })
    .formatToParts(time).find(part => part.type === 'timeZoneName')?.value ?? zone}</p></div>;
}

function WildlifeList({ children }: { children: ReactNode }) {
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = list.current!;
    function updateFade() {
      node.classList.toggle('more', node.scrollHeight - node.scrollTop > node.clientHeight + 1);
    }
    const observer = new ResizeObserver(updateFade);
    observer.observe(node);
    observer.observe(node.firstElementChild!);
    node.addEventListener('scroll', updateFade);
    return () => {
      observer.disconnect();
      node.removeEventListener('scroll', updateFade);
    };
  }, []);
  return <div ref={list} className="pulse-list"><div>{children}</div></div>;
}

const icons = {
  Now: Clock, Wildlife: PawPrint, Ecology: Leaf, 'This Month': CalendarDays, Activity,
  Dawn: Sunrise, Day: Sun, Dusk: Sunset, Night: Moon,
};

function WildlifePhoto({ src, title, bird }: { src?: string; title?: string; bird: boolean }) {
  const [failed, setFailed] = useState<string>();
  const Animal = bird ? Bird : PawPrint;
  return src && failed !== src
    ? <img loading="lazy" src={src} alt="" title={title} onError={() => setFailed(src)} />
    : <Animal size={16} aria-hidden />;
}

interface Props {
  pin: Coordinates | null; species: Species[];
  onSelect: (item: Species) => void; onLive: (entry: LiveAnimal, local: Species | undefined, month: number) => void;
}
export function FieldPulse({ pin, species, onSelect, onLive }: Props) {
  const coords = pin ?? ooty;
  const [lon, lat] = coords;
  const { weather, place, counts, month, monthNumber } = usePulse(coords);
  const [open, setOpen] = useState(() => window.matchMedia('(min-width: 900px)').matches);
  const [closing, setClosing] = useState(false);
  function collapse() {
    setClosing(true);
    setOpen(false);
  }
  const [tab, setTab] = useState<'Now' | 'Wildlife' | 'Ecology'>('Now');
  const [wildlife, setWildlife] = useState<'This Month' | 'Activity'>('This Month');
  type Portraits = Record<string, { src: string; attribution: string }>;
  const [portraits, setPortraits] = useState<Portraits>({});
  useEffect(() => {
    const controller = new AbortController();
    fetchJSON<Portraits>('/data/activity_portraits.json', { signal: controller.signal })
      .then(setPortraits).catch(() => { /* Atlas thumbnails remain available offline. */ });
    return () => controller.abort();
  }, []);
  const [preview, setPreview] = useState<typeof phases[number]>('Now');
  const name = place?.locality || place?.city || (pin ? 'Dropped pin' : 'Ooty');
  const current = weather?.current;
  const solar = weather && solarWindow(weather);
  const PhaseIcon = solar && icons[solar.phase];
  const phase = preview === 'Now' ? solar?.phase : preview;
  const active = tab === 'Wildlife' && wildlife === 'Activity' ? activeSpecies(species, coords, phase) : undefined;
  const { Icon, text } = conditions(current?.weather_code ?? -1, solar?.phase === 'Night');
  const offline = 'Offline · local data only';
  const unavailable = weather === undefined ? 'Checking weather…' : counts || place ? 'Weather unavailable' : offline;
  const direction = current && ['N','NE','E','SE','S','SW','W','NW'][Math.round(current.wind_direction_10m / 45) % 8];
  const risks = current && [current.wind_speed_10m >= 15 && 'wind', current.precipitation > 0 && 'precipitation'].filter(Boolean);
  return <div className={`pulse ${open ? 'expanded' : ''}`}>
    <button className="pulse-pill glass" aria-expanded={open} aria-label="Open Field Pulse" onClick={() => { setClosing(false); setTab('Now'); setWildlife('This Month'); setPreview('Now'); setOpen(true); }}>
      <Icon size={15} /><strong>{name}</strong><span>· {current ? `${current.temperature_2m}°C · ${text} · ${current.relative_humidity_2m}% RH${solar ? ' · ' + solar.phase : ''}` : unavailable}</span><ChevronDown size={13} />
    </button>
    <div className="pulse-card glass" aria-hidden={!open} onTransitionEnd={event => { if (!open && event.propertyName === 'opacity') setClosing(false); }}>
      <header><strong><Radio size={16} /> Field Pulse</strong>
        <button className="icon-button" aria-label="Close Field Pulse" onClick={collapse}><X size={16} /></button>
        <Segmented icons={icons} label="Field Pulse view" options={['Now', 'Wildlife', 'Ecology'] as const} value={tab} onChange={setTab} />
      </header>
      {(open || closing) && <div className={`pulse-body pulse-${tab.toLowerCase()}`} key={tab}>
        {tab === 'Ecology' ? <EcologyTab /> : tab === 'Now' ? <>
          <section aria-label="Conditions">
            <div className="pulse-place"><h2>{[name, place?.principalSubdivision].filter(Boolean).join(', ')}</h2>
              {solar && PhaseIcon && <b><PhaseIcon size={14} aria-hidden />{solar.phase}</b>}</div>
            <p>{Math.abs(lat).toFixed(3)}°{lat < 0 ? 'S' : 'N'}, {Math.abs(lon).toFixed(3)}°{lon < 0 ? 'W' : 'E'} {weather && <>· {weather.elevation} m</>}</p>
            {current && weather ? <>
              <div className="pulse-temp"><Icon size={25} /><strong>{current.temperature_2m}°C</strong>
                <div>{text}<p>Feels like {current.apparent_temperature}°C</p></div>
                <LocalTime zone={weather.timezone} />
              </div>
              <div className="pulse-metrics">
                <div><p><Droplet size={14} aria-hidden />Humidity</p>{current.relative_humidity_2m}%</div>
                <div><p><Wind size={14} aria-hidden />Wind</p>{current.wind_speed_10m} km/h {direction}</div>
                <div title={`Rain: ${current.rain} mm`}><p><CloudRain size={14} aria-hidden />Precip.</p>{current.precipitation} mm</div>
              </div>
              <details>
                <summary>More telemetry <ChevronDown size={14} /></summary>
                <div className="pulse-metrics">
                  <div><p><Gauge size={14} aria-hidden />Pressure</p>{current.surface_pressure} hPa</div>
                  <div><p><Cloud size={14} aria-hidden />Cloud cover</p>{current.cloud_cover}%</div>
                  <div><p><Sun size={14} aria-hidden />Daily peak UV</p>{weather.daily.uv_index_max[0] ?? '—'}</div>
                </div>
              </details>
            </> : <p role="status">{unavailable}{place && ' · Location by BigDataCloud'}</p>}
          </section>
          {current && <><section className="pulse-window">
            <h2>Field window</h2>
            {solar && <><div><span><Sunrise size={14} aria-hidden />Sunrise <b>{solar.rise}</b></span><span><Sunset size={14} aria-hidden />Sunset <b>{solar.set}</b></span></div>
              <div className="pulse-chorus"><AudioLines size={14} aria-hidden />Dawn chorus estimate <b>{solar.chorus}</b></div></>}
            <p title="Noise risk at wind speeds ≥15 km/h or any precipitation"><Mic size={14} aria-hidden />Recording heuristic · {risks?.length ? `Noise risk from ${risks.join(' and ')}` : 'Light wind, no precipitation'}</p>
          </section>
          <footer>Open-Meteo · Updated {current.time.slice(11, 16)}{place && ' · BigDataCloud'}</footer></>}
        </> : <>
          <Segmented icons={icons} label="Wildlife view" options={['This Month', 'Activity'] as const} value={wildlife} onChange={setWildlife} />
          {wildlife === 'This Month' ? <>
            <h2>iNaturalist · 50 km</h2>
            <p>Verifiable observations for {month} across all years</p>
            <WildlifeList key="month">
              {!counts?.results.length && <p>{counts === undefined ? 'Loading…' : counts ? 'No matching records' : 'iNaturalist unavailable'}</p>}
              {counts?.results.map(({ count, taxon }) => {
                const animal = fromTaxon(taxon);
                const local = species.find(item => matchesSpecies(item, animal.scientific));
                const photo = taxon.default_photo;
                return <button className="pulse-row" key={taxon.id} onClick={() => onLive(animal, local, monthNumber)}>
                  <WildlifePhoto src={photo?.square_url} title={photo?.attribution} bird={animal.taxonClass === 'Aves'} />
                  <span>{animal.common}</span><b>{count}</b></button>;
              })}
            </WildlifeList>
          </> : <>
            <h2>{preview === 'Now' ? 'Active right now' : 'Preview'} {phase && '· ' + phase}</h2>
            <p>Time-of-day heuristic · Dawn and dusk span ±45 min around sunrise and sunset.</p>
            <Segmented icons={icons} label="Activity preview" options={phases} value={preview} onChange={setPreview} />
            <WildlifeList key={preview}>
              {!phase && <p>Local solar times unavailable. Choose a phase to preview.</p>}
              {active?.rows.map(({ item, distance }) => {
                const photo = speciesPhotos(item)[0] ?? item.gallery[0];
                const portrait = portraits[item.scientific_name];
                return <button key={item.id} className="pulse-row" title={item.field_signs?.activity} onClick={() => onSelect(item)}>
                  <WildlifePhoto src={portrait?.src || photo?.thumb_src || photo?.src} title={portrait?.attribution ?? photo?.attribution} bird={item.taxon_class === 'Aves'} />
                  <span>{item.common_name}</span><small>{distance <= 100 ? 'Record ≤100 km' : 'Broader atlas'}</small>
                </button>;
              })}
            </WildlifeList>
            <footer>Typical activity window · {active?.total} documented atlas profiles <span className="fp-nowrap">({species.length - (active?.total ?? 0)} undocumented excluded)</span></footer>
          </>}
        </>}
      </div>}
    </div>
  </div>;
}
