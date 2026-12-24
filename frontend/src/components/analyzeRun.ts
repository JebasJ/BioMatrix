import {
  fetchJSON, matchesSpecies, type Coordinates, type Modality, type Sample, type Species, type Verdict,
} from '../data';
import type { weatherTelemetry } from '../fieldPulse';
import type { Analysis } from './AnalysisDetails';

export type Choice = { type: 'file'; value: File } | { type: 'sample'; value: Sample };
export type Inputs = Partial<Record<Modality, Choice>>;
type ContextWeather = Partial<Omit<ReturnType<typeof weatherTelemetry>, 'source'>> & {
  source: ReturnType<typeof weatherTelemetry>['source'] | 'Manual field input' | 'Manual field input + Open-Meteo';
};

export interface AnalysisOptions {
  coordinates: Coordinates | null;
  location_note: string | null;
  timestamp: string | null;
  context_weather?: ContextWeather;
  use_pretrained_global: boolean;
  use_adaption: boolean;
  sensitivity: boolean;
}

export interface Result {
  report: Analysis;
  inputs: Inputs;
  species?: Species;
  coords?: Coordinates;
  locationNote?: string;
  timestamp?: string;
  contextWeather?: ContextWeather;
  adaption: boolean;
  requestedMask: boolean;
  combined?: { summary: MultiEvidence; files: EvidenceFile[] };
}

export interface EvidenceFile {
  file: File;
  modality: Modality;
}

export interface ContributingFile {
  filename: string;
  modality: Modality;
  classification: Exclude<Verdict, 'conflict'>;
  confidence: number;
  novelty_score: number;
  noise_score: number;
  quality: number;
  weight_share: number;
  excluded_as_noise: boolean;
  top_candidate: Analysis['prediction']['candidates'][number] | null;
  global_top_match: NonNullable<Analysis['prediction']['modalities'][number]['global_matches']>[number] | null;
  region_box: number[] | null;
}

interface MultiEvidence {
  image_count: number;
  audio_count: number;
  noise_filtered_count: number;
  within_modality_conflict: boolean;
  cross_modality_conflict: boolean;
  agreement_status: 'agree' | 'partial' | 'conflict' | 'unfamiliar' | 'noise';
  agreement_note: string;
  per_file: ContributingFile[];
}

export const matchFile = (file: File): Modality | undefined => {
  if (file.type.startsWith('audio/') || /\.(wav|mp3|flac|m4a|ogg|opus|aac|aiff?)$/i.test(file.name)) return 'audio';
  if (file.type.startsWith('image/') || /\.(jpe?g|png|webp|gif|bmp|tiff?|heic)$/i.test(file.name)) return 'image';
};

export const verdictFor = (prediction: Analysis['prediction']): Verdict => prediction.conflict ? 'conflict' : prediction.classification;

const outcomes = { known: 'Known', ambiguous: 'Ambiguous', conflict: 'Conflict', noise: 'Noise' } as const;

export function classifyOutcome(prediction: Analysis['prediction']) {
  const verdict = verdictFor(prediction);
  if (verdict !== 'unknown') return outcomes[verdict];
  return prediction.modalities.some(sensor => sensor.global_matches?.some(hit => hit.strong_match && !hit.in_trained_vocab))
    ? 'Outside local' : 'Unfamiliar';
}

export async function analyze(inputs: Inputs, options: AnalysisOptions, atlas: Species[], signal: AbortSignal): Promise<Result> {
  const data = new FormData();
  for (const modality of ['audio', 'image'] as const) {
    const choice = inputs[modality];
    if (choice?.type === 'file') data.append(modality, choice.value);
    if (choice?.type === 'sample') data.append(`${modality}_sample`, choice.value.id);
  }
  appendOptions(data, options);
  data.append('sensitivity', String(options.sensitivity));
  const report = await fetchJSON<Analysis>('/api/analyze', { method: 'POST', body: data, signal });
  return makeResult(report, inputs, options, atlas);
}

export async function analyzeCombined(files: EvidenceFile[], options: AnalysisOptions, atlas: Species[], signal: AbortSignal): Promise<Result> {
  // The endpoint returns file reports in multipart order within audio, then image.
  const ordered = [...files.filter(item => item.modality === 'audio'), ...files.filter(item => item.modality === 'image')];
  const data = new FormData();
  for (const { file, modality } of ordered) data.append(`${modality}s`, file);
  appendOptions(data, options);
  const report = await fetchJSON<Analysis & { multi_evidence: MultiEvidence }>('/api/analyze/multi', { method: 'POST', body: data, signal });
  return {
    ...makeResult(report, {}, { ...options, sensitivity: false }, atlas),
    combined: { summary: report.multi_evidence, files: ordered },
  };
}

function appendOptions(data: FormData, options: AnalysisOptions) {
  if (options.coordinates) {
    data.append('latitude', String(options.coordinates[1]));
    data.append('longitude', String(options.coordinates[0]));
  }
  if (options.context_weather) data.append('context_weather', JSON.stringify(options.context_weather));
  if (options.timestamp) data.append('timestamp', options.timestamp);
  data.append('use_pretrained_global', String(options.use_pretrained_global));
  data.append('use_adaption', String(options.use_adaption));
}

function makeResult(report: Analysis, inputs: Inputs, options: AnalysisOptions, atlas: Species[]): Result {
  const leader = report.prediction.candidates[0]?.species;
  const species = leader && verdictFor(report.prediction) === 'known' ? atlas.find(item => matchesSpecies(item, leader)) : undefined;
  const sample = report.samples.length === 1 && !(inputs.audio && inputs.image) ? report.samples[0] : undefined;
  const sampleCoords: Coordinates | undefined = sample?.longitude != null && sample.latitude != null ? [sample.longitude, sample.latitude] : undefined;
  const median = species?.geo?.median;
  const coords: Coordinates | undefined = options.coordinates ?? sampleCoords ?? (median && [median[1], median[0]]);
  const locationNote = options.coordinates ? options.location_note ?? 'Entered location' : sampleCoords
    ? (sample?.location_precision === 'regional' ? 'Regional sample location' : 'Recorded sample location')
    : median ? 'Atlas median occurrence' : undefined;
  return { report, inputs, species, coords, locationNote, timestamp: options.timestamp ?? undefined, contextWeather: options.context_weather,
    adaption: options.use_adaption, requestedMask: options.sensitivity };
}
