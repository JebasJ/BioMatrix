import { AudioInspector } from './AudioInspector';
import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type FormEvent, type KeyboardEvent } from 'react';
import { ArrowLeft, ArrowUpRight, AudioLines, Check, Download, Image as Picture, ScanLine, Upload, X, ChevronDown, MapPin, LoaderCircle, SlidersHorizontal } from 'lucide-react';
import {
  type Place, type Coordinates, type Modality, type Sample, type Species, type Verdict, exportJSON, formatCoordinates,
  matchesSpecies, mediaURL, parseCoordinates, percent, verdicts,
} from '../data';
import { EvidenceMedia, useEvidenceURL } from './media';

import { LocationSearch } from './LocationSearch';
import { AnalysisDetails, GlobalReview, type ContextCheck } from './AnalysisDetails';
import { cachedContextWeather, solarWindow, usePulse, useSiteWeather, weatherTelemetry } from '../fieldPulse';
import { analyze, analyzeCombined, classifyOutcome, matchFile, verdictFor, type AnalysisOptions, type Choice, type ContributingFile, type Inputs, type Result } from './analyzeRun';

export { matchFile };
export interface AnalyzeRequest { serial: number; sample?: Sample; files?: File[] }
type Mode = 'single' | 'batch';
type BatchMode = 'combine' | 'separate';
type BatchItem = { id: string; file: File; modality: Modality } & (
  { status: 'queued' | 'analyzing'; result?: never; error?: never; options?: never } |
  { status: 'completed'; result: Result; error?: never; options: AnalysisOptions } |
  { status: 'failed'; result?: never; error: string; options: AnalysisOptions }
);
const batchAccept = 'audio/*,image/*,.flac,.wav,.mp3,.m4a,.ogg,.opus,.aac,.aif,.aiff,.jpg,.jpeg,.png,.webp,.gif,.bmp,.tif,.tiff,.heic';
const canRun = (item: BatchItem) => item.status === 'queued' || item.status === 'failed';
const failureMessage = (failure: unknown) => failure instanceof Error ? failure.message : 'Analysis failed. Try again.';
const agreementLabels = { agree: 'Agree', partial: 'Partial', conflict: 'Conflict', unfamiliar: 'Unfamiliar', noise: 'Noise' } as const;
const WEATHER_BOUNDS = {
  temperature_c: { label: 'Temperature (°C)', min: -100, max: 70, placeholder: '19.2' },
  humidity_pct: { label: 'Humidity (%)', min: 0, max: 100, placeholder: '62' },
  wind_speed_kmh: { label: 'Wind (km/h)', min: 0, max: 500, placeholder: '5.0' },
  precipitation_mm: { label: 'Precip. (mm)', min: 0, max: 3000, placeholder: '0.0' },
  elevation_m: { label: 'Elevation (m)', min: -500, max: 9000, placeholder: '2235' },
} as const;
type WeatherField = keyof typeof WEATHER_BOUNDS;
const weatherFields = Object.keys(WEATHER_BOUNDS) as WeatherField[];
const settingsTabs = ['Location', 'Weather', 'Options'] as const;
type SettingsTab = typeof settingsTabs[number];
type SettingsError = { message: string } & (
  { tab: 'Location'; field: 'latitude' | 'longitude' } |
  { tab: 'Weather'; field: WeatherField }
);

function appendFiles(items: BatchItem[], files: File[]) {
  const ids = new Set(items.map(item => item.id));
  const added: BatchItem[] = [];
  for (const file of files) {
    const modality = matchFile(file);
    const id = JSON.stringify([file.name, file.size, file.lastModified]);
    if (!modality || ids.has(id)) continue;
    ids.add(id);
    added.push({ id, file, modality, status: 'queued' });
  }
  return added.length ? [...items, ...added] : items;
}

function summarize(items: BatchItem[]) {
  const counts = { Known: 0, 'Outside local': 0, Unfamiliar: 0, Noise: 0, Ambiguous: 0, Conflict: 0, Failed: 0 };
  for (const item of items) {
    if (item.result) counts[classifyOutcome(item.result.report.prediction)]++;
    if (item.status === 'failed') counts.Failed++;
  }
  return counts;
}

function ContributingRow({ item, file, atlas }: { item: ContributingFile; file?: File; atlas: Species[] }) {
  const thumbnail = useEvidenceURL(item.modality === 'image' ? file : undefined);
  const Icon = item.modality === 'image' ? Picture : AudioLines;
  const verdict = item.classification === 'unknown' ? 'Unfamiliar' : verdicts[item.classification].label;
  const local = item.top_candidate;
  const localName = local && (atlas.find(species => matchesSpecies(species, local.species))?.common_name ?? local.species);
  const match = item.global_top_match;
  return <li className="contributing-row">
    {thumbnail && <img className="contributing-thumbnail" src={thumbnail} alt="" />}
    <div className="contributing-file">
      <div className="contributing-name">
        <Icon size={14} aria-label={item.modality === 'image' ? 'Image' : 'Audio'} role="img" />
        <strong title={item.filename}>{item.filename}</strong>
        <span className="batch-status" data-category={verdict}>{verdict}</span>
      </div>
      <p>{percent(item.confidence, 0)} confidence · {percent(item.weight_share, 0)} weight</p>
      {localName && <p>Local <b>{localName}</b></p>}
      {match && <p>Global <b>{match.common_name || match.scientific_name}</b></p>}
      {item.excluded_as_noise && <span className="batch-status">Excluded (noise)</span>}
    </div>
  </li>;
}

function ContributingEvidence({ combined, atlas }: { combined: NonNullable<Result['combined']>; atlas: Species[] }) {
  const { summary, files } = combined;
  const agreement = agreementLabels[summary.agreement_status];
  return <section className="contributing-evidence" aria-labelledby="contributing-heading">
    <div className="contributing-heading">
      <h2 id="contributing-heading">Contributing evidence</h2>
      <span className="batch-status" data-category={agreement}>{agreement}</span>
    </div>
    <p>{summary.agreement_note}</p>
    <p className="contributing-counts">{summary.image_count} {summary.image_count === 1 ? 'image' : 'images'} · {summary.audio_count} audio · {summary.noise_filtered_count} noise excluded</p>
    {summary.image_count > 0 && summary.audio_count > 0 && <p className="contributing-counts">File weights are shown within each modality.</p>}
    <ul>
      {summary.per_file.map((item, index) => <ContributingRow key={index} item={item} file={files[index]?.file} atlas={atlas} />)}
    </ul>
  </section>;
}
function sampleName(sample: Sample, atlas: Species[]) {
  return sample.labels.map(label => atlas.find(item => matchesSpecies(item, label))?.common_name ?? label).join(' + ') || 'Empty frame';
}

function Slot({ modality, samples, choice, atlas, onChange, onBatch }: {
  modality: Modality; samples: Sample[]; choice?: Choice; atlas: Species[]; onChange: (choice?: Choice) => void;
  onBatch: (files: File[]) => void;
}) {
  const title = modality === 'audio' ? 'Audio' : 'Image';
  const [dragging, setDragging] = useState(false);
  return <section className={`input-slot ${dragging ? 'dragging' : ''}`}
    onDragOver={event => { event.preventDefault(); event.stopPropagation(); setDragging(true); }}
    onDragLeave={() => setDragging(false)}
    onDrop={event => {
      event.preventDefault();
      setDragging(false);
      const files = [...event.dataTransfer.files];
      if (files.length !== 1 || matchFile(files[0]) !== modality) return;
      event.stopPropagation();
      onChange({ type: 'file', value: files[0] });
    }}>
    <div className="slot-heading"><span>{modality === 'audio' ? <AudioLines size={16} /> : <Picture size={16} />}{title}</span>
    </div>
    <div className="sample-select"><select aria-label={`Choose ${modality} sample`} value={choice?.type === 'sample' ? choice.value.id : ''} onChange={event => {
      const sample = samples.find(item => item.id === event.target.value);
      onChange(sample ? { type: 'sample', value: sample } : undefined);
    }}>
      <option value="">{choice?.type === 'file' ? 'Use a sample instead…' : `Choose ${title.toLowerCase()} sample…`}</option>
      <optgroup label={`${modality === 'audio' ? 'Audio clips' : 'Camera images'} (${samples.length})`}>
        {samples.map(sample => <option key={sample.id} value={sample.id}>{sampleName(sample, atlas)} · {sample.source}</option>)}
      </optgroup>
    </select><ChevronDown size={15} aria-hidden /></div>
    <label className="upload-button"><Upload size={15} /> Upload<input type="file" multiple aria-label={`Upload ${modality}`} accept={`${modality}/*${modality === 'audio' ? ',.flac,.wav' : ''}`}
      onChange={event => {
        const files = [...(event.currentTarget.files ?? [])];
        event.currentTarget.value = '';
        if (files.length > 1) onBatch(files);
        else if (files.length === 1) onChange({ type: 'file', value: files[0] });
      }} /></label>
    {choice && <div className="selected-file">
      <span>{choice.type === 'file' ? choice.value.name : sampleName(choice.value, atlas)}</span>
      <button className="clear-search" aria-label={`Clear ${modality}`} type="button" onClick={() => onChange()}><X size={15} /></button>
    </div>}
  </section>;
}

const asChoice = (sample?: Sample): Choice | undefined => sample && ({ type: 'sample', value: sample });
const asMedia = (choice?: Choice) => choice?.type === 'file' ? choice.value : choice?.type === 'sample' ? mediaURL(choice.value.id) : undefined;

const contextStatuses = { supported: 'Supported', caution: 'Caution', unknown: 'Unavailable' } as const;

function ContextChecks({ checks }: { checks: ContextCheck[] }) {
  return <section className="context-checks">
    <h2>Context checks</h2>
    <ul>
      {checks.map(check => <li key={check.id}>
        <div className="context-check-heading">
          <h3>{check.label}</h3>
          <span data-status={check.status}>{contextStatuses[check.status]}</span>
        </div>
        <p>{check.summary}</p>
        {check.detail && <p className="context-check-detail">{check.detail}</p>}
        {check.status !== 'unknown' && <small>{check.source}</small>}
      </li>)}
    </ul>
  </section>;
}

interface EcologicalContext extends ReturnType<typeof weatherTelemetry> {
  place: string; observed_at_input: string | null; fetched_at: string; feels_like_c: number;
  wind_direction_deg: number; solar_phase: string | null; sunrise: string | null;
  sunset: string | null; dawn_chorus: string | null; note: 'Context only; does not alter calibrated model scores.';
}

function EcologicalContextCard({ result, classification, snapshot }: {
  result: Result & { coords: Coordinates }; classification: Verdict; snapshot: React.MutableRefObject<EcologicalContext | null>;
}) {
  const { weather, place } = usePulse(result.coords);
  const solar = weather ? solarWindow(weather) : undefined;
  const location = place?.locality || place?.city || place?.principalSubdivision || formatCoordinates(result.coords);
  const fetched = useRef<{ weather: typeof weather; at: string }>();
  useEffect(() => {
    if (!weather) { snapshot.current = null; return; }
    if (fetched.current?.weather !== weather) fetched.current = { weather, at: new Date().toISOString() };
    const sun = solarWindow(weather);
    snapshot.current = {
      ...weatherTelemetry(weather), place: location,
      observed_at_input: result.timestamp || null, fetched_at: fetched.current!.at,
      feels_like_c: weather.current.apparent_temperature, wind_direction_deg: weather.current.wind_direction_10m,
      solar_phase: sun?.phase ?? null,
      sunrise: weather.daily.sunrise[0] ?? null, sunset: weather.daily.sunset[0] ?? null,
      dawn_chorus: sun?.chorus ?? null, note: 'Context only; does not alter calibrated model scores.',
    };
  }, [weather, location, result.timestamp, snapshot]);
  return <section className="ecological-context">
    <div className="ecological-heading"><h2>Ecological context</h2><span>Current conditions</span></div>
    <p className="ecological-disclaimer">Context only · does not alter calibrated model scores.</p>
    {weather === undefined ? <p className="ecological-status">Loading live context…</p> : weather === null ?
      <p className="ecological-status">Live weather context unavailable offline.</p> : <>
        <p className="ecological-place"><MapPin size={13} /> {location} · {weather.elevation.toLocaleString()} m</p>
        <div className="ecological-grid">
          <div><span>Temperature</span><strong>{weather.current.temperature_2m}°C</strong><small>Feels like {weather.current.apparent_temperature}°C</small></div>
          <div><span>Humidity</span><strong>{weather.current.relative_humidity_2m}%</strong></div>
          <div><span>Wind</span><strong>{weather.current.wind_speed_10m} km/h</strong></div>
          <div><span>Precip.</span><strong>{weather.current.precipitation} mm</strong></div>
          <div><span>Solar phase</span><strong>{solar?.phase ?? 'Unavailable'}</strong>{solar && <small>Dawn chorus {solar.chorus}</small>}</div>
          {result.timestamp && <div><span>Observation time</span><strong>{result.timestamp.replace('T', ' ')}</strong><small>Weather is current, not historical</small></div>}
        </div>
        <details className="ecological-telemetry">
          <summary>More weather details <ChevronDown size={13} /></summary>
          <div className="ecological-grid">
            <div><span>Cloud cover</span><strong>{weather.current.cloud_cover}%</strong></div>
            <div><span>Rain</span><strong>{weather.current.rain} mm</strong></div>
            <div><span>Wind dir.</span><strong>{weather.current.wind_direction_10m}°</strong></div>
            <div><span>Pressure</span><strong>{weather.current.surface_pressure} hPa</strong></div>
            <div><span>UV max</span><strong>{weather.daily.uv_index_max[0] ?? 'Unavailable'}</strong></div>
            <div><span>Sunrise / Sunset</span><strong>{solar ? `${solar.rise} / ${solar.set}` : 'Unavailable'}</strong></div>
          </div>
        </details>
        {classification === 'noise' && (weather.current.wind_speed_10m >= 20 || weather.current.precipitation > 0) && <p className="ecological-note">Elevated wind or precipitation may contribute to background acoustic noise.</p>}
        {result.species?.field_signs?.activity && solar?.phase && <p className="ecological-note">Recorded activity: {result.species.field_signs.activity} · Current phase: {solar.phase}</p>}
      </>}
  </section>;
}

export function AnalyzeSheet({ places, request, atlas, samples, samplesError, pin, onResult, onSelect }: {
  places: Place[]; request: AnalyzeRequest; atlas: Species[]; samples: Sample[]; samplesError?: string; pin: Coordinates | null;
  onResult: (result: { coords?: Coordinates; color: string; species?: Species }) => void;
  onSelect: (species: Species) => void;
}) {
  const [inputs, setInputs] = useState<Inputs>({});
  const [mode, setMode] = useState<Mode>('single');
  const [batchMode, setBatchMode] = useState<BatchMode>('combine');
  const [batch, setBatch] = useState<BatchItem[]>([]);
  const [batchOptions, setBatchOptions] = useState<AnalysisOptions>();
  const [batchDragging, setBatchDragging] = useState(false);
  const [placeName, setPlaceName] = useState('');
  const [latitude, setLatitude] = useState('');
  const [longitude, setLongitude] = useState('');
  const [timestamp, setTimestamp] = useState('');
  const [manualWeather, setManualWeather] = useState<Partial<Record<WeatherField, string>>>({});
  const [globalModels, setGlobalModels] = useState(true);
  const [adaption, setAdaption] = useState(true);
  const [sensitivity, setSensitivity] = useState(false);
  const [locationOpen, setLocationOpen] = useState(Boolean(pin));
  const [settingsTab, setSettingsTab] = useState<SettingsTab>('Location');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | SettingsError>('');
  const [result, setResult] = useState<Result>();
  const settingsId = useId();
  const formRef = useRef<HTMLFormElement>(null);
  const usingPin = useRef(false);
  const activeRun = useRef<{ mode: Mode; controller: AbortController } | null>(null);
  const ecologicalContext = useRef<EcologicalContext | null>(null);
  const batchReturn = useRef<{ scroller: Element; top: number; rowId: string }>();
  const backButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (pin) {
      setLocationOpen(true);
    } else if (usingPin.current) {
      setPlaceName('');
      setLatitude('');
      setLongitude('');
      usingPin.current = false;
    }
  }, [pin, request]);
  useEffect(() => {
    if (request.sample) {
      stopRun();
      const sample = request.sample;
      setInputs({ [sample.modality]: asChoice(sample) });
      openMode('single');
    }
    if (request.files?.length) {
      if (request.files.filter(matchFile).length > 1) {
        addBatchFiles(request.files);
        return;
      }
      stopRun();
      const dropped: Inputs = {};
      request.files.forEach(file => {
        const modality = matchFile(file);
        if (modality) dropped[modality] = { type: 'file', value: file };
      });
      setInputs(previous => ({ ...previous, ...dropped }));
      openMode('single');
    }
  }, [request]);

  useEffect(() => () => activeRun.current?.controller.abort(), []);

  useLayoutEffect(() => {
    if (typeof error === 'string') return;
    const input = formRef.current?.elements.namedItem(error.field) as HTMLInputElement | null;
    input?.focus({ preventScroll: true });
    input?.scrollIntoView({ block: 'center' });
  }, [error]);

  useLayoutEffect(() => {
    if (result && mode === 'batch') backButton.current?.focus({ preventScroll: true });
    if (!result && batchReturn.current) {
      const { scroller, top, rowId } = batchReturn.current;
      batchReturn.current = undefined;
      scroller.scrollTop = top;
      document.getElementById(rowId)?.focus({ preventScroll: true });
    }
  }, [result, mode]);

  const audio = samples.filter(sample => sample.modality === 'audio');
  const images = samples.filter(sample => sample.modality === 'image');
  const audioURL = useEvidenceURL(asMedia(result?.inputs.audio));
  const imageURL = useEvidenceURL(asMedia(result?.inputs.image));
  const remaining = batch.filter(canRun);
  const hasFinished = batch.some(item => item.status === 'completed' || item.status === 'failed');
  const summary = summarize(batch);
  const activeCounts = Object.entries(summary).filter(([, count]) => count > 0);
  const combining = mode === 'batch' && batchMode === 'combine';
  const separate = mode === 'batch' && batchMode === 'separate';
  const batchDone = separate && !remaining.length && hasFinished;

  const coords = parseCoordinates(`${latitude}, ${longitude}`);
  // Prefetch while the form is open. Submitting only reads the cache.
  useSiteWeather(result ? undefined : coords);

  const pinApplied = Boolean(pin && placeName === 'Active pin' && latitude === pin[1].toFixed(5) && longitude === pin[0].toFixed(5));
  const hasLocation = Boolean(latitude.trim() || longitude.trim() || timestamp);
  const hasWeather = weatherFields.some(field => Boolean(manualWeather[field]));
  const locationError = typeof error !== 'string' && error.tab === 'Location' ? error : undefined;
  const weatherError = typeof error !== 'string' && error.tab === 'Weather' ? error : undefined;
  const errorId = `${settingsId}-error`;

  function changeLocation(lat: string, lon: string, name = '') {
    usingPin.current = false;
    setPlaceName(name);
    setLatitude(lat);
    setLongitude(lon);
    if (locationError) setError('');
  }

  function applyDroppedPin() {
    if (!pin) return;
    usingPin.current = true;
    setPlaceName('Active pin');
    setLatitude(pin[1].toFixed(5));
    setLongitude(pin[0].toFixed(5));
    if (locationError) setError('');
  }

  function moveSettingsTab(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const last = settingsTabs.length - 1;
    let next: number;
    switch (event.key) {
      case 'ArrowLeft': next = index === 0 ? last : index - 1; break;
      case 'ArrowRight': next = index === last ? 0 : index + 1; break;
      case 'Home': next = 0; break;
      case 'End': next = last; break;
      default: return;
    }
    event.preventDefault();
    event.currentTarget.parentElement?.querySelectorAll('button')[next]?.focus();
    setSettingsTab(settingsTabs[next]);
  }

  function showSettingsError(issue: SettingsError) {
    setLocationOpen(true);
    setSettingsTab(issue.tab);
    setError(issue);
  }

  function openMode(next: Mode) {
    setMode(next);
    setResult(undefined);
    setError('');
  }

  function addBatchFiles(files: File[]) {
    if (!files.some(matchFile) || (combining && activeRun.current)) return;
    if (activeRun.current?.mode === 'single') stopRun();
    if (mode === 'single') setBatchMode('combine');
    setBatch(items => appendFiles(items, files));
    openMode('batch');
  }

  function stopRun() {
    const current = activeRun.current;
    if (!current) return;
    activeRun.current = null;
    current.controller.abort();
    if (current.mode === 'batch') {
      setBatch(items => items.map(item => item.status === 'analyzing' ? { ...item, status: 'queued' } : item));
    }
    setBusy(false);
  }

  function showResult(next: Result) {
    ecologicalContext.current = null;
    setResult(next);
    onResult({ coords: next.coords, species: next.species, color: verdicts[verdictFor(next.report.prediction)].color });
  }

  function exportBatch() {
    exportJSON('biomatrix-batch.json', {
      exported_at: new Date().toISOString(),
      shared_options: batchOptions,
      summary,
      items: batch.map(item => {
        const prediction = item.result?.report.prediction;
        return {
          filename: item.file.name,
          modality: item.modality,
          status: item.status,
          category: prediction ? classifyOutcome(prediction) : item.status === 'failed' ? 'Failed' : null,
          verdict: prediction ? verdictFor(prediction) : null,
          confidence: prediction?.confidence ?? null,
          top_candidate: prediction?.candidates[0] ?? null,
          global_top_match: prediction?.modalities.find(sensor => sensor.modality === item.modality)?.global_matches?.[0] ?? null,
          report: item.result?.report ?? null,
          error: item.error ?? null,
          // Retried or newly added items can use different options from earlier results.
          ...(item.options && JSON.stringify(item.options) !== JSON.stringify(batchOptions) ? { options: item.options } : {}),
        };
      }),
    });
  }

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const ready = combining ? batch.length > 0 : separate ? remaining.length > 0 : Boolean(inputs.audio || inputs.image);
    if (activeRun.current || !ready) return;
    if ((latitude.trim() || longitude.trim()) && !coords) {
      showSettingsError({
        tab: 'Location',
        field: parseCoordinates(`${latitude}, 0`) ? 'longitude' : 'latitude',
        message: 'Enter a valid latitude and longitude together.',
      });
      return;
    }
    const weatherOverrides: Partial<Record<WeatherField, number>> = {};
    for (const field of weatherFields) {
      const input = event.currentTarget.elements.namedItem(field) as HTMLInputElement;
      const raw = input.value.trim();
      if (!raw && !input.validity.badInput) continue;
      const value = Number(raw);
      const { label, min, max } = WEATHER_BOUNDS[field];
      if (input.validity.badInput || !Number.isFinite(value) || value < min || value > max) {
        showSettingsError({ tab: 'Weather', field, message: `${label} must be a number between ${min} and ${max}.` });
        return;
      }
      weatherOverrides[field] = value;
    }
    const cachedWeather = coords ? cachedContextWeather(coords) : undefined;
    const options: AnalysisOptions = {
      coordinates: coords ?? null,
      location_note: coords ? 'Entered location' : null,
      timestamp: timestamp || null,
      context_weather: Object.keys(weatherOverrides).length ? {
        ...cachedWeather,
        ...weatherOverrides,
        source: cachedWeather ? 'Manual field input + Open-Meteo' : 'Manual field input',
      } : cachedWeather,
      use_pretrained_global: globalModels,
      use_adaption: adaption,
      sensitivity,
    };
    const controller = new AbortController();
    const { signal } = controller;
    activeRun.current = { mode, controller };
    setBusy(true);
    setError('');
    try {
      if (mode === 'single') {
        const next = await analyze(inputs, options, atlas, signal);
        if (!signal.aborted) showResult(next);
        return;
      }
      if (combining) {
        const next = await analyzeCombined(batch, options, atlas, signal);
        if (!signal.aborted) showResult(next);
        return;
      }
      setBatchOptions(options);
      for (const { id, file, modality } of remaining) {
        const item = { id, file, modality };
        const update = (next: BatchItem) => setBatch(items => items.map(row => row.id === id ? next : row));
        update({ ...item, status: 'analyzing' });
        try {
          const next = await analyze({ [modality]: { type: 'file', value: file } }, options, atlas, signal);
          if (signal.aborted) break;
          update({ ...item, status: 'completed', result: next, options });
        } catch (failure) {
          if (signal.aborted) break;
          const message = failureMessage(failure).trim().replace(/\s+/g, ' ') || 'Analysis failed. Try again.';
          const error = message.length > 160 ? `${message.slice(0, 159)}…` : message;
          update({ ...item, status: 'failed', error, options });
        }
      }
    } catch (failure) {
      if (!signal.aborted) setError(failureMessage(failure));
    } finally {
      if (!signal.aborted) {
        activeRun.current = null;
        setBusy(false);
      }
    }
  }

  if (result) {
    const { report, species, combined } = result;
    const { prediction, investigation } = report;
    const classification = verdictFor(prediction);
    const verdict = verdicts[classification];
    const remote = prediction.explanation_source?.startsWith('Adaption hosted model');
    const box = prediction.modalities.find(item => item.modality === 'image')?.regions?.reduce<{ box: number[]; confidence: number } | undefined>(
      (best, region) => !best || region.confidence > best.confidence ? region : best, undefined)?.box;
    const mask = result.requestedMask ? investigation.sensors.find(item => item.modality === 'image')?.sensitivity : undefined;
    const audioSensor = prediction.modalities.find(item => item.modality === 'audio');
    const vision = prediction.modalities.find(item => item.modality === 'image');
    const leader = prediction.candidates[0]?.species;
    const imageSample = report.samples.find(item => item.modality === 'image');
    const evidenceTitles: Record<Verdict, string> = {
      known: prediction.candidates[0]?.species ?? 'Observation',
      unknown: classifyOutcome(prediction) === 'Outside local' ? 'Outside local catalog' : 'Unfamiliar observation',
      ambiguous: 'Unresolved observation',
      conflict: combined ? 'Conflicting evidence' : 'Sensor disagreement',
      noise: 'Background signal',
    };
    return <>
      <button ref={backButton} className="text-button analyze-back" onClick={() => setResult(undefined)}><ArrowLeft size={15} /> {combined ? 'Back to files' : mode === 'batch' ? 'Back to batch' : 'Edit observation'}</button>
      <header className="sheet-heading result-heading">
        <div className="verdict-line"><span className="verdict" style={{ '--verdict': verdict.color } as CSSProperties}>{combined ? 'Combined observation' : 'Calibrated local'}: {verdict.label}</span><span className="confidence">{percent(prediction.confidence, 2)} <small>confidence</small></span></div>
        <h1>{species ? <button className="result-species" onClick={() => onSelect(species)}>{species.common_name} <ArrowUpRight size={18} /></button> : evidenceTitles[classification]}</h1>
        {species && <i className="scientific">{species.scientific_name}</i>}
        {result.coords && <p className="result-location">{result.locationNote} · <span className="coordinates">{formatCoordinates(result.coords)}</span></p>}
      </header>
      {combined && <ContributingEvidence combined={combined} atlas={atlas} />}
      {imageURL && <figure className="result-photo">
        <EvidenceMedia src={imageURL} modality="image" box={box} sensitivity={mask} />
        {imageSample && <figcaption>{[imageSample.source, imageSample.license].filter(Boolean).join(' · ')}</figcaption>}
      </figure>}
      {audioURL && <div className="audio-evidence">
        <AudioInspector key={audioURL} src={audioURL} noise={audioSensor?.noise_score ?? (!imageURL ? prediction.noise_score : undefined)} />
      </div>}
      {prediction.modalities.map(sensor => <GlobalReview key={sensor.modality} sensor={sensor} atlas={atlas} onSelect={onSelect} />)}
      {prediction.explanation && <section className="explanation">
        <h2>{remote ? 'Adaption AI Explanation' : 'Explanation'}</h2>
        <p>{leader ? prediction.explanation.split(leader).map((part, index) =>
          <span key={index}>{index > 0 && <i>{leader}</i>}{part}</span>) : prediction.explanation}</p>
        <small>{remote ? 'Adaption AI · grounded' : 'Local evidence'}{vision?.vision_class_count && <> · {vision.vision_class_count}-class {vision.vision_version}</>}</small>
      </section>}
      {!!investigation.context_checks?.length && <ContextChecks checks={investigation.context_checks} />}
      {result.coords && <EcologicalContextCard result={{ ...result, coords: result.coords }} classification={classification} snapshot={ecologicalContext} />}
      <AnalysisDetails report={report} atlas={atlas} adaption={result.adaption} />
      <button className="button secondary" onClick={() => exportJSON(combined ? 'biomatrix-combined-observation.json' : 'biomatrix-observation.json', { ...report, context_weather: result.contextWeather, map_location: result.coords ? { coordinates: result.coords, source: result.locationNote } : null, ecological_context: ecologicalContext.current })}><Download size={15} /> Export JSON</button>
    </>;
  }
  return <>
    <header className="sheet-heading"><span className="eyebrow"><ScanLine size={14} /> Observation</span><h1>Analyze</h1></header>
    <div className="analyze-tabs" role="group" aria-label="Analyze mode">
      <button type="button" aria-pressed={mode === 'single'} disabled={busy} onClick={() => openMode('single')}>Single</button>
      <button type="button" aria-pressed={mode === 'batch'} disabled={busy} onClick={() => openMode('batch')}>Batch</button>
    </div>
    <form ref={formRef} onSubmit={run} noValidate className="analyze-form" aria-busy={!separate && busy}>
      {mode === 'single' ? <>
        {samplesError && <p className="error">{samplesError}</p>}
        <Slot modality="audio" samples={audio} choice={inputs.audio} atlas={atlas} onBatch={addBatchFiles} onChange={choice => setInputs(prior => ({ ...prior, audio: choice }))} />
        <Slot modality="image" samples={images} choice={inputs.image} atlas={atlas} onBatch={addBatchFiles} onChange={choice => setInputs(prior => ({ ...prior, image: choice }))} />
      </> : <>
        <div className="analyze-tabs batch-tabs" role="group" aria-label="Batch mode">
          <button type="button" aria-pressed={combining} disabled={busy} onClick={() => { setBatchMode('combine'); setError(''); }}>Combine evidence</button>
          <button type="button" aria-pressed={separate} disabled={busy} onClick={() => { setBatchMode('separate'); setError(''); }}>Separate queue</button>
        </div>
        <div className="batch-drop" data-dragging={batchDragging} onDragOver={event => {
          if ((combining && busy) || !event.dataTransfer.types.includes('Files')) return;
          event.preventDefault();
          setBatchDragging(true);
        }} onDragLeave={event => {
          if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setBatchDragging(false);
        }} onDrop={event => {
          event.preventDefault();
          event.stopPropagation();
          setBatchDragging(false);
          addBatchFiles([...event.dataTransfer.files]);
        }}>
          <span>Drop audio or images</span>
          <label className="upload-button"><Upload size={15} /> Add files<input type="file" aria-label="Add files" multiple accept={batchAccept} disabled={combining && busy}
            onChange={event => {
              addBatchFiles([...(event.currentTarget.files ?? [])]);
              event.currentTarget.value = '';
            }} /></label>
        </div>
        {separate && batch.length > 0 && <ul className="batch-summary" aria-label="Batch summary" aria-live="polite">
          {activeCounts.map(([category, count]) => <li key={category} data-category={category}>
            <strong>{count}</strong> {category}
          </li>)}
          {!activeCounts.length && <li className="batch-summary-empty">No completed analyses yet</li>}
        </ul>}
        {batch.length > 0 && <ul className="batch-list" aria-label="Batch queue">
          {batch.map(item => {
            const Icon = item.modality === 'audio' ? AudioLines : Picture;
            const rowId = `batch-row-${encodeURIComponent(item.id)}`;
            const status = item.result ? classifyOutcome(item.result.report.prediction)
              : item.status === 'failed' ? 'Failed' : item.status === 'analyzing' ? 'Analyzing…' : 'Queued';
            return <li key={item.id} className="batch-item">
              <Icon size={16} aria-label={item.modality === 'audio' ? 'Audio' : 'Image'} role="img" />
              {separate && item.result ? <button type="button" className="batch-filename" id={rowId} title={item.file.name} onClick={event => {
                const scroller = event.currentTarget.closest('.sheet-scroll');
                if (scroller) {
                  batchReturn.current = { scroller, top: scroller.scrollTop, rowId };
                  scroller.scrollTop = 0;
                }
                showResult(item.result);
              }}><span>{item.file.name}</span><ArrowUpRight size={13} aria-hidden /></button>
                : <span className="batch-filename" title={item.file.name}>{item.file.name}</span>}
              {separate && <span className="batch-status" data-category={status} aria-live="polite">{status}</span>}
              {!busy && <button className="clear-search" type="button" aria-label={`Remove ${item.file.name}`} onClick={() => setBatch(items => items.filter(row => row.id !== item.id))}><X size={14} /></button>}
              {separate && item.error && <small className="batch-error" title={item.error}>{item.error}</small>}
            </li>;
          })}
        </ul>}
        {batch.length > 0 && <div className="batch-actions">
          <button className="button secondary batch-clear" type="button" disabled={busy} onClick={() => { setBatch([]); setBatchOptions(undefined); setError(''); }}>Clear</button>
          {separate && hasFinished && <button className="button secondary" type="button" disabled={busy} onClick={exportBatch}><Download size={15} /> Export batch JSON</button>}
        </div>}
      </>}
      <details className="disclosure" open={locationOpen} onToggle={event => setLocationOpen(event.currentTarget.open)}><summary><SlidersHorizontal size={15} />Advanced<ChevronDown size={15} /></summary>
        <fieldset className="disclosure-body" disabled={mode === 'batch' && busy}>
          <div className="analyze-tabs options-tabs" role="tablist" aria-label="Analysis settings">
            {settingsTabs.map((tab, index) => {
              const hasValues = (tab === 'Location' && hasLocation) || (tab === 'Weather' && hasWeather);
              return <button key={tab} type="button" role="tab" id={`${settingsId}-${tab}-tab`}
                aria-controls={`${settingsId}-${tab}-panel`} aria-selected={settingsTab === tab} tabIndex={settingsTab === tab ? 0 : -1}
                aria-description={hasValues ? 'Contains entered values' : undefined}
                onClick={() => setSettingsTab(tab)} onKeyDown={event => moveSettingsTab(event, index)}>
                {tab}{hasValues && <span className="options-tab-dot" aria-hidden="true" />}
              </button>;
            })}
          </div>
          <div className="options-panel" role="tabpanel" id={`${settingsId}-Location-panel`}
            aria-labelledby={`${settingsId}-Location-tab`} hidden={settingsTab !== 'Location'}>
            <LocationSearch places={places} selected={placeName} latitude={latitude} longitude={longitude}
              onSelect={place => changeLocation(place?.lat.toFixed(5) ?? '', place?.lon.toFixed(5) ?? '', place?.name)} />
            {pin && <button type="button" className="use-dropped-pin" disabled={pinApplied} onClick={applyDroppedPin}>
              {pinApplied ? <Check size={13} aria-hidden /> : <MapPin size={13} aria-hidden />}
              {pinApplied ? 'Dropped pin added' : 'Add current dropped pin'}
            </button>}
            <div className="coordinates-form">
              <label>Latitude<input name="latitude" inputMode="decimal" placeholder="11.410" value={latitude}
                aria-invalid={locationError?.field === 'latitude' || undefined} aria-describedby={locationError ? errorId : undefined}
                onChange={event => changeLocation(event.target.value, longitude)} /></label>
              <label>Longitude<input name="longitude" inputMode="decimal" placeholder="76.695" value={longitude}
                aria-invalid={locationError?.field === 'longitude' || undefined} aria-describedby={locationError ? errorId : undefined}
                onChange={event => changeLocation(latitude, event.target.value)} /></label>
              {locationError && <p className="error settings-error" id={errorId} role="alert">{locationError.message}</p>}
            </div>
            <label className="date-input">Observation time<input type="datetime-local" value={timestamp} onChange={event => setTimestamp(event.target.value)} /></label>
          </div>
          <div className="options-panel" role="tabpanel" id={`${settingsId}-Weather-panel`}
            aria-labelledby={`${settingsId}-Weather-tab`} hidden={settingsTab !== 'Weather'}>
            <div className="coordinates-form">
              {weatherFields.map(field => {
                const { label, min, max, placeholder } = WEATHER_BOUNDS[field];
                const invalid = weatherError?.field === field;
                return <div className={field === 'elevation_m' ? 'weather-elevation' : undefined} key={field}>
                  <label>{label}<input name={field} type="number" inputMode="decimal" step="any"
                    min={min} max={max} placeholder={placeholder} value={manualWeather[field] ?? ''}
                    aria-invalid={invalid || undefined} aria-describedby={invalid ? errorId : undefined}
                    onChange={event => {
                      setManualWeather({ ...manualWeather, [field]: event.target.value });
                      if (invalid) setError('');
                    }} /></label>
                  {invalid && <p className="error settings-error" id={errorId} role="alert">{weatherError.message}</p>}
                </div>;
              })}
            </div>
            {hasWeather && <button className="button secondary clear-weather" type="button" onClick={() => { setManualWeather({}); setError(''); }}>Clear weather</button>}
          </div>
          <div className="options-panel" role="tabpanel" id={`${settingsId}-Options-panel`}
            aria-labelledby={`${settingsId}-Options-tab`} hidden={settingsTab !== 'Options'}>
            <label className="switch-row"><span>Pretrained global models</span><input type="checkbox" checked={globalModels} onChange={event => setGlobalModels(event.target.checked)} /></label>
            <label className="switch-row"><span>Adaption AI explanation</span><input type="checkbox" checked={adaption} onChange={event => setAdaption(event.target.checked)} /></label>
            {!combining && <label className="switch-row"><span>Sensitivity mask</span><input type="checkbox" checked={sensitivity} onChange={event => setSensitivity(event.target.checked)} /></label>}
          </div>
        </fieldset>
      </details>
      {typeof error === 'string' && error && <p className="error" role="alert">{error}</p>}
      <div className="run-action">
        {separate && busy ? <button className="button primary" type="button" onClick={event => {
          event.preventDefault();
          stopRun();
        }}>
          <LoaderCircle className="analyze-spinner" size={17} aria-hidden /> Stop batch
        </button> : <button className="button primary" data-done={batchDone} type="submit" disabled={busy || (combining ? !batch.length : separate ? !remaining.length : !inputs.audio && !inputs.image)}>
          <span aria-hidden>{busy ? <LoaderCircle className="analyze-spinner" size={17} /> : batchDone ? <Check size={17} /> : <ScanLine size={17} />}</span>
          {mode === 'single' ? (busy ? 'Analyzing observation…' : 'Run Analysis')
            : combining ? (busy ? 'Combining evidence…' : `Combine & analyze (${batch.length})`)
            : batchDone ? 'Batch complete'
            : `${hasFinished ? 'Run remaining' : 'Run batch'} (${remaining.length})`}
        </button>}
      </div>
    </form>
  </>;
}
