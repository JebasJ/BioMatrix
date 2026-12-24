import { AudioInspector } from './AudioInspector';
import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from 'react';
import { ArrowLeft, ArrowUpRight, AudioLines, Check, Download, Image as Picture, ScanLine, Upload, X, ChevronDown, MapPin, LoaderCircle } from 'lucide-react';
import {
  type Place, type Coordinates, type Modality, type Sample, type Species, type Verdict, exportJSON, fetchJSON, formatCoordinates,
  matchesSpecies, mediaURL, parseCoordinates, percent, verdicts,
} from '../data';
import { EvidenceMedia, useEvidenceURL } from './media';

import { LocationSearch } from './LocationSearch';
import { AnalysisDetails, GlobalReview, type Analysis } from './AnalysisDetails';
import { solarWindow, usePulse } from '../fieldPulse';

type Choice = { type: 'file'; value: File } | { type: 'sample'; value: Sample };
interface Inputs { audio?: Choice; image?: Choice }
interface Result {
  report: Analysis;
  inputs: Inputs;
  species?: Species;
  coords?: Coordinates;
  locationNote?: string;
  timestamp?: string;
  adaption: boolean;
  requestedMask: boolean;
}
export interface AnalyzeRequest { serial: number; sample?: Sample; files?: File[] }
export const matchFile = (file: File): Modality | undefined => {
  if (file.type.startsWith('audio/') || /\.(wav|mp3|flac|m4a|ogg|opus|aac|aiff?)$/i.test(file.name)) return 'audio';
  if (file.type.startsWith('image/') || /\.(jpe?g|png|webp|gif|bmp|tiff?|heic)$/i.test(file.name)) return 'image';
};
function sampleName(sample: Sample, atlas: Species[]) {
  return sample.labels.map(label => atlas.find(item => matchesSpecies(item, label))?.common_name ?? label).join(' + ') || 'Empty frame';
}

function Slot({ modality, samples, choice, atlas, onChange }: {
  modality: Modality; samples: Sample[]; choice?: Choice; atlas: Species[]; onChange: (choice?: Choice) => void;
}) {
  const title = modality === 'audio' ? 'Audio' : 'Image';
  const [dragging, setDragging] = useState(false);
  return <section className={`input-slot ${dragging ? 'dragging' : ''}`}
    onDragOver={event => { event.preventDefault(); event.stopPropagation(); setDragging(true); }}
    onDragLeave={() => setDragging(false)}
    onDrop={event => {
      event.preventDefault();
      event.stopPropagation();
      setDragging(false);
      const file = [...event.dataTransfer.files].find(candidate => matchFile(candidate) === modality);
      if (file) onChange({ type: 'file', value: file });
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
    <label className="upload-button"><Upload size={15} /> Upload<input type="file" aria-label={`Upload ${modality}`} accept={`${modality}/*${modality === 'audio' ? ',.flac,.wav' : ''}`}
      onChange={event => {
        const file = event.target.files?.[0];
        if (file) onChange({ type: 'file', value: file });
        event.target.value = '';
      }} /></label>
    {choice && <div className="selected-file">
      <span>{choice.type === 'file' ? choice.value.name : sampleName(choice.value, atlas)}</span>
      <button className="clear-search" aria-label={`Clear ${modality}`} type="button" onClick={() => onChange()}><X size={15} /></button>
    </div>}
  </section>;
}

const asChoice = (sample?: Sample): Choice | undefined => sample && ({ type: 'sample', value: sample });
const asMedia = (choice?: Choice) => choice?.type === 'file' ? choice.value : choice?.type === 'sample' ? mediaURL(choice.value.id) : undefined;
const verdictFor = (prediction: Analysis['prediction']): Verdict => prediction.conflict ? 'conflict' : prediction.classification;
const coordsFromSample = (sample?: Sample): Coordinates | undefined => sample?.longitude != null && sample.latitude != null ? [sample.longitude, sample.latitude] : undefined;

interface EcologicalContext {
  source: 'Open-Meteo current conditions'; place: string; elevation_m: number; observed_at_input: string | null;
  fetched_at: string; temperature_c: number; feels_like_c: number; humidity_pct: number;
  wind_speed_kmh: number; precipitation_mm: number; solar_phase: string | null; sunrise: string | null;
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
      source: 'Open-Meteo current conditions', place: location, elevation_m: weather.elevation,
      observed_at_input: result.timestamp || null, fetched_at: fetched.current!.at,
      temperature_c: weather.current.temperature_2m, feels_like_c: weather.current.apparent_temperature,
      humidity_pct: weather.current.relative_humidity_2m, wind_speed_kmh: weather.current.wind_speed_10m,
      precipitation_mm: weather.current.precipitation, solar_phase: sun?.phase ?? null,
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
          <div><span>Temperature</span><strong>{weather.current.temperature_2m} °C</strong><small>Feels like {weather.current.apparent_temperature} °C</small></div>
          <div><span>Humidity</span><strong>{weather.current.relative_humidity_2m} %</strong></div>
          <div><span>Wind</span><strong>{weather.current.wind_speed_10m} km/h</strong></div>
          <div><span>Precip.</span><strong>{weather.current.precipitation} mm</strong></div>
          <div><span>Solar phase</span><strong>{solar?.phase ?? 'Unavailable'}</strong>{solar && <small>Dawn chorus {solar.chorus}</small>}</div>
          {result.timestamp && <div><span>Observation time</span><strong>{result.timestamp.replace('T', ' ')}</strong><small>Weather is current, not historical</small></div>}
        </div>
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
  const [placeName, setPlaceName] = useState('');
  const [latitude, setLatitude] = useState('');
  const [longitude, setLongitude] = useState('');
  const [timestamp, setTimestamp] = useState('');
  const [globalModels, setGlobalModels] = useState(true);
  const [adaption, setAdaption] = useState(true);
  const [sensitivity, setSensitivity] = useState(false);
  const [locationOpen, setLocationOpen] = useState(Boolean(pin));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Result>();
  const usingPin = useRef(false);
  const activeRun = useRef<AbortController | null>(null);
  const ecologicalContext = useRef<EcologicalContext | null>(null);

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
    activeRun.current?.abort();
    setBusy(false);
    if (request.sample) {
      const sample = request.sample;
      setInputs({ [sample.modality]: asChoice(sample) });
      setResult(undefined);
      setError('');
    }
    if (request.files?.length) {
      const dropped: Inputs = {};
      request.files.forEach(file => {
        const modality = matchFile(file);
        if (modality) dropped[modality] = { type: 'file', value: file };
      });
      setInputs(previous => ({ ...previous, ...dropped }));
      setResult(undefined);
      setError('');
    }
  }, [request]);

  useEffect(() => () => activeRun.current?.abort(), []);

  const audio = samples.filter(sample => sample.modality === 'audio');
  const images = samples.filter(sample => sample.modality === 'image');
  const audioURL = useEvidenceURL(asMedia(result?.inputs.audio));
  const imageURL = useEvidenceURL(asMedia(result?.inputs.image));

  const pinApplied = Boolean(pin && placeName === 'Active pin' && latitude === pin[1].toFixed(5) && longitude === pin[0].toFixed(5));

  function changeLocation(lat: string, lon: string, name = '') {
    usingPin.current = false;
    setPlaceName(name);
    setLatitude(lat);
    setLongitude(lon);
  }

  function applyDroppedPin() {
    if (!pin) return;
    usingPin.current = true;
    setPlaceName('Active pin');
    setLatitude(pin[1].toFixed(5));
    setLongitude(pin[0].toFixed(5));
  }

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || (!inputs.audio && !inputs.image)) return;
    const coords = latitude.trim() || longitude.trim() ? parseCoordinates(`${latitude}, ${longitude}`) : undefined;
    if ((latitude.trim() || longitude.trim()) && !coords) {
      setError('Enter a valid latitude and longitude together.');
      return;
    }
    const controller = new AbortController();
    activeRun.current = controller;
    setBusy(true);
    setError('');
    const data = new FormData();
    for (const modality of ['audio', 'image'] as const) {
      const choice = inputs[modality];
      if (choice?.type === 'file') data.append(modality, choice.value);
      if (choice?.type === 'sample') data.append(`${modality}_sample`, choice.value.id);
    }
    if (coords) {
      data.append('latitude', String(coords[1]));
      data.append('longitude', String(coords[0]));
    }
    if (timestamp) data.append('timestamp', timestamp);
    data.append('use_pretrained_global', String(globalModels));
    data.append('use_adaption', String(adaption));
    data.append('sensitivity', String(sensitivity));
    try {
      const report = await fetchJSON<Analysis>('/api/analyze', { method: 'POST', body: data, signal: controller.signal });
      const verdict = verdictFor(report.prediction);
      const leader = report.prediction.candidates[0]?.species;
      const species = leader && verdict === 'known' ? atlas.find(item => matchesSpecies(item, leader)) : undefined;
      const sample = report.samples.length === 1 && Number(Boolean(inputs.audio)) + Number(Boolean(inputs.image)) === 1 ? report.samples[0] : undefined;
      const sampleCoords = coordsFromSample(sample);
      const median = species?.geo?.median;
      const location: Coordinates | undefined = coords ?? sampleCoords ?? (median && [median[1], median[0]]);
      const locationNote = coords ? 'Entered location' : sampleCoords ? (sample?.location_precision === 'regional' ? 'Regional sample location' : 'Recorded sample location') : median ? 'Atlas median occurrence' : undefined;
      ecologicalContext.current = null;
      setResult({ report, inputs, species, coords: location, locationNote, timestamp: timestamp || undefined, adaption, requestedMask: sensitivity });
      onResult({ coords: location, species, color: verdicts[verdict].color });
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : 'Analysis failed. Try again.');
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  if (result) {
    const { report, species } = result;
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
      unknown: prediction.modalities.some(sensor => sensor.global_matches?.some(
        hit => hit.strong_match && !hit.in_trained_vocab,
      )) ? 'Outside local catalog' : 'Unfamiliar observation',
      ambiguous: 'Unresolved observation',
      conflict: 'Sensor disagreement',
      noise: 'Background signal',
    };
    return <>
      <button className="text-button analyze-back" onClick={() => setResult(undefined)}><ArrowLeft size={15} /> Edit observation</button>
      <header className="sheet-heading result-heading">
        <div className="verdict-line"><span className="verdict" style={{ '--verdict': verdict.color } as CSSProperties}>Calibrated local: {verdict.label}</span><span className="confidence">{percent(prediction.confidence, 2)} <small>confidence</small></span></div>
        <h1>{species ? <button className="result-species" onClick={() => onSelect(species)}>{species.common_name} <ArrowUpRight size={18} /></button> : evidenceTitles[classification]}</h1>
        {species && <i className="scientific">{species.scientific_name}</i>}
        {result.coords && <p className="result-location">{result.locationNote} · <span className="coordinates">{formatCoordinates(result.coords)}</span></p>}
      </header>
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
      {result.coords && <EcologicalContextCard result={{ ...result, coords: result.coords }} classification={classification} snapshot={ecologicalContext} />}
      <AnalysisDetails report={report} atlas={atlas} adaption={result.adaption} />
      <button className="button secondary" onClick={() => exportJSON('biomatrix-observation.json', { ...report, map_location: result.coords ? { coordinates: result.coords, source: result.locationNote } : null, ecological_context: ecologicalContext.current })}><Download size={15} /> Export JSON</button>
    </>;
  }
  return <>
    <header className="sheet-heading"><span className="eyebrow"><ScanLine size={14} /> Observation</span><h1>Analyze</h1></header>
    <form onSubmit={run} className="analyze-form" aria-busy={busy}>
      {samplesError && <p className="error">{samplesError}</p>}
      <Slot modality="audio" samples={audio} choice={inputs.audio} atlas={atlas} onChange={choice => setInputs(prior => ({ ...prior, audio: choice }))} />
      <Slot modality="image" samples={images} choice={inputs.image} atlas={atlas} onChange={choice => setInputs(prior => ({ ...prior, image: choice }))} />
      <details className="disclosure" open={locationOpen} onToggle={event => setLocationOpen(event.currentTarget.open)}><summary><MapPin size={15} />Location and options<ChevronDown size={15} /></summary>
        <div className="disclosure-body">
          <LocationSearch places={places} selected={placeName} latitude={latitude} longitude={longitude}
            onSelect={place => changeLocation(place?.lat.toFixed(5) ?? '', place?.lon.toFixed(5) ?? '', place?.name)} />
          {pin && <button type="button" className="use-dropped-pin" disabled={pinApplied} onClick={applyDroppedPin}>
            {pinApplied ? <Check size={13} aria-hidden /> : <MapPin size={13} aria-hidden />}
            {pinApplied ? 'Dropped pin added' : 'Add current dropped pin'}
          </button>}
          <div className="coordinates-form">
            <label>Latitude<input inputMode="decimal" placeholder="11.410" value={latitude} onChange={event => changeLocation(event.target.value, longitude)} /></label>
            <label>Longitude<input inputMode="decimal" placeholder="76.695" value={longitude} onChange={event => changeLocation(latitude, event.target.value)} /></label>
          </div>
          <label className="date-input">Observation time<input type="datetime-local" value={timestamp} onChange={event => setTimestamp(event.target.value)} /></label>
          <label className="switch-row"><span>Pretrained global models</span><input type="checkbox" checked={globalModels} onChange={event => setGlobalModels(event.target.checked)} /></label>
          <label className="switch-row"><span>Adaption AI explanation</span><input type="checkbox" checked={adaption} onChange={event => setAdaption(event.target.checked)} /></label>
          <label className="switch-row"><span>Sensitivity mask</span><input type="checkbox" checked={sensitivity} onChange={event => setSensitivity(event.target.checked)} /></label>
        </div>
      </details>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="run-action"><button className="button primary" type="submit" disabled={busy || (!inputs.audio && !inputs.image)}><span aria-hidden>{busy ? <LoaderCircle className="analyze-spinner" size={17} /> : <ScanLine size={17} />}</span> {busy ? 'Analyzing observation…' : 'Run Analysis'}</button></div>
    </form>
  </>;
}
