import {
  AudioLines, Bird, Bug, PawPrint, Camera, CircleHelp, CircleCheck, CircleAlert, Cpu, ListChecks, MapPin,
  ScanSearch, Split, Unplug, type LucideIcon,
} from 'lucide-react';
import { verdicts, matchesSpecies, percent, type Modality, type Sample, type Species, type Verdict } from '../data';
import type { Signal } from './media';

interface Candidate { species: string; confidence: number; modalities: Modality[] }
interface Scores {
  classification: Verdict;
  confidence: number;
  novelty_score?: number;
  noise_score?: number;
  candidates: Candidate[];
}
interface Hint {
  scientific_name: string;
  common_name: string;
  atlas_slug?: string;
  source_label: string;
  taxon_group: string;
  score: number;
  score_kind: 'cosine_similarity' | 'raw_probability';
  strong_match: boolean;
  corroborating_sources: string[];
  in_trained_vocab: boolean;
}
interface Sensor extends Scores {
  vision_class_count?: number;
  vision_version?: string;
  global_matches?: Hint[];
  corroboration_warning?: { competitor: Hint; predicted_species: string; cosine_margin: number };
  modality: Modality;
  regions?: { box: number[]; confidence: number }[];
}
export interface ContextCheck {
  id: string;
  label: string;
  status: 'supported' | 'caution' | 'unknown';
  summary: string;
  detail: string | null;
  source: string;
}

export interface Analysis {
  prediction: Scores & {
    conflict?: boolean;
    confidence_cap?: number;
    investigation_priority?: number;
    modalities: Sensor[];
    ecological_context: { species: string; interpretation: string; source: string }[];
    explanation: string;
    explanation_source?: string;
  };
  investigation: {
    reason: string;
    next_check: string;
    limitations: string[];
    context_checks?: ContextCheck[];
    geography?: {
      leader_without_location?: string;
      leader_changed?: boolean;
      adjustments?: { species: string; before: number; after: number }[];
    };
    sensors: {
      modality: Modality;
      candidate?: string;
      score: number;
      decision_evidence?: string;
      sensitivity?: { grid: number; drops: number[]; crop: number[] };
    }[];
  };
  visualization: Signal | null;
  samples: Sample[];
  simulated_pair: boolean;
}

const icons = { audio: AudioLines, image: Camera };
const titles = { audio: 'Audio', image: 'Image' };

function comparison(prediction: Analysis['prediction']): [string, LucideIcon] {
  if (prediction.classification === 'unknown') return ['Unfamiliar', CircleHelp];
  if (prediction.modalities.length === 1) return ['Single modality', Unplug];
  const [first, second] = prediction.modalities.map(sensor => sensor.candidates[0]?.species);
  if (!first || !second) return ['No comparison', CircleHelp];
  return first === second ? ['Sensors agree', CircleCheck] : ['Sensors disagree', Split];
}

function Bar({ score }: { score: number }) {
  return <span className="score-track" aria-hidden><span style={{ width: `${score * 100}%` }} /></span>;
}

function Meter({ label, score }: { label: string; score?: number }) {
  if (score == null) return null;
  return <div className="score-meter" title={String(score)}>
    <span>{label}</span><b>{percent(score, 2)}</b><Bar score={score} />
  </div>;
}

function SensorCard({ modality, sensor, atlas }: { modality: Modality; sensor?: Sensor; atlas: Species[] }) {
  const Icon = icons[modality];
  const top = sensor?.candidates[0];
  const species = top && atlas.find(item => matchesSpecies(item, top.species));
  return <section className="sensor-card">
    <h3><Icon size={15} />{titles[modality]}<small>{sensor ? verdicts[sensor.classification].label : 'Not provided'}</small></h3>
    {sensor && <>
      <div className="sensor-name">
        {top ? <>{species && <strong>{species.common_name}</strong>}<i>{top.species}</i></> : 'No ranked candidate'}
      </div>
      <Meter label={titles[modality] + " model score"} score={top?.confidence ?? sensor.confidence} />
      {sensor.novelty_score != null && <p>Novelty <span>{percent(sensor.novelty_score, 2)}</span></p>}
      {sensor.noise_score != null && <p>Noise <span>{percent(sensor.noise_score, 2)}</span></p>}
    </>}
  </section>;
}

const taxonIcons: Record<string, LucideIcon> = { Aves: Bird, Mammalia: PawPrint, Insecta: Bug };
const modelNames: Record<string, string> = { perch_v2_global: 'Perch v2', birdnet_v3_global: 'BirdNET 3.0', animalclap_open_vocab: 'AnimalCLAP' };

export function GlobalReview({ sensor, atlas, onSelect }: {
  sensor: Sensor; atlas: Species[]; onSelect: (species: Species) => void;
}) {
  if (sensor.classification === 'noise') return <p className="scope-note">
    {sensor.modality === 'audio' ? 'Environmental noise' : 'Image noise'} rejected — global matches suppressed
  </p>;
  const review = sensor.corroboration_warning;
  const hints = review ? [review.competitor] : sensor.classification === 'known' ? [] : sensor.global_matches ?? [];
  if (!hints.length) return null;
  const strong = !review && hints[0].strong_match;
  const count = sensor.vision_class_count ?? 23;
  function row(hint: Hint) {
    const match = atlas.find(item => item.id === hint.atlas_slug);
    const Icon = taxonIcons[hint.taxon_group] ?? AudioLines;
    const cosine = hint.score_kind === 'cosine_similarity';
    return <button key={hint.scientific_name} disabled={!match} onClick={() => match && onSelect(match)}>
      <Icon size={17} aria-label={hint.taxon_group} />
      <span><strong>{hint.common_name || hint.taxon_group} {match && '↗'}</strong><i>{hint.scientific_name}</i></span>
      <span>{hint.source_label.split(' (')[0]}<b>{cosine ? 'cosine' : 'raw score'} {hint.score.toFixed(cosine ? 3 : 5)}</b></span>
    </button>;
  }
  const others = hints.slice(1);
  return <section className={review ? 'atlas-review warning' : 'atlas-review'}>
    <h2>{review ? 'Lookalike review suggested' : strong ? 'Pretrained global' : 'Exploratory similarity hints'}</h2>
    {review && <p>The atlas match scored {review.cosine_margin.toFixed(3)} higher in cosine similarity than <i>{review.predicted_species}</i>. The model identification is unchanged.</p>}
    {strong && <small>{hints[0].in_trained_vocab ? 'Also in the' : 'Outside the'} calibrated {count}-class local set · Pretrained global model</small>}
    {row(hints[0])}
    {hints[0].corroborating_sources.length > 0 && <small>Also suggested by {hints[0].corroborating_sources.map(key => modelNames[key]).join(', ')}</small>}
    {!strong && others.slice(0, 2).map(row)}
    {sensor.modality === 'image'
      ? <small>Atlas similarity · Separate from the {count}-class model · <span>Not a probability</span></small>
      : <small>Pretrained audio · Uncalibrated scores · Species unconfirmed</small>}
    {strong && others.length > 0 && <details><summary>Other global suggestions</summary>{others.map(row)}</details>}
  </section>;
}

export function AnalysisDetails({ report, atlas, adaption }: { report: Analysis; atlas: Species[]; adaption: boolean }) {
  const { prediction, investigation } = report;
  const { geography } = investigation;
  const [status, Icon] = comparison(prediction);
  const dual = prediction.modalities.filter(s => s.classification !== 'noise').length > 1;
  const unresolved = prediction.conflict || (dual && prediction.classification === 'ambiguous');
  const rows = unresolved ? prediction.modalities
    .flatMap(sensor => sensor.candidates.map(candidate => ({ ...candidate, modalities: [sensor.modality] })))
    .sort((a, b) => b.confidence - a.confidence) : prediction.candidates;
  return <div className="analysis-details">
    <section className="agreement">
      <h2>Agreement <span className={Icon === Split ? 'disagree' : undefined}><Icon size={14} />{status}</span></h2>
      {prediction.classification === 'unknown' && <p>No species confirmed. Candidates are shown for review.</p>}
      {report.simulated_pair && <p>Simulated pair of reference samples</p>}
      <div className="sensor-grid">
        {(['audio', 'image'] as const).map(modality => <SensorCard key={modality} modality={modality}
          sensor={prediction.modalities.find(item => item.modality === modality)} atlas={atlas} />)}
      </div>
    </section>

    <section>
      <h2>Details</h2>
      {unresolved && prediction.modalities.map(sensor => sensor.vision_class_count ?
        <small key={sensor.modality}>{sensor.vision_class_count}-class image model</small> : null)}
      {unresolved && <p className="joint-note">Joint identification unresolved{prediction.confidence_cap != null && <> — decision confidence capped at {percent(prediction.confidence_cap, 0)}</>}</p>}
      <div className="score-grid" data-classification={prediction.conflict ? 'conflict' : prediction.classification}>
        <Meter label="Confidence" score={prediction.confidence} />
        <Meter label={dual ? 'Max sensor novelty' : 'Novelty'} score={prediction.novelty_score} />
        <Meter label={unresolved ? "Mean sensor noise" : "Noise"} score={prediction.noise_score} />
        <Meter label="Priority" score={prediction.investigation_priority} />
      </div>
      {rows.length > 0 && <>
        <h3 className="eyebrow">Candidates <span>{unresolved ? 'Model score (by sensor)' : dual ? 'Fused score' : 'Model score'}</span></h3>
        <ol className="candidate-ranking">
          {rows.map((candidate, index) => <li key={candidate.modalities.join() + candidate.species}>
            <span>{unresolved ? '' : index + 1}</span><div className="candidate-name">
              {atlas.find(item => matchesSpecies(item, candidate.species))?.common_name}
              <i>{candidate.species}</i>
            </div>
            <span>{candidate.modalities.map(modality => {
              const Tag = icons[modality];
              return <Tag key={modality} size={14} aria-label={titles[modality]} />;
            })}</span>
            <b title={String(candidate.confidence)}>{percent(candidate.confidence, 2)}</b>
            <Bar score={candidate.confidence} />
          </li>)}
        </ol>
      </>}
    </section>

    <section className="investigation">
      <h2>Investigation &amp; evidence</h2>
      {investigation.reason && <div><h3><ScanSearch />Why this result</h3><p>{investigation.reason}</p></div>}
      {investigation.next_check && <div><h3><ListChecks />Recommended next check</h3><p>{investigation.next_check}</p></div>}
      {investigation.limitations.length > 0 && <div><h3><CircleAlert />Limitations</h3>
        <ul>{investigation.limitations.map(note => <li key={note}>{note}</li>)}</ul>
      </div>}
      {(geography || prediction.ecological_context.length > 0) && <div>
        <h3><MapPin />Geographic context</h3>
        {geography?.leader_without_location && <p>Leader without location · <i>{geography.leader_without_location}</i></p>}
        {geography?.leader_changed != null && <p>Leading candidate {geography.leader_changed ? 'changed' : 'unchanged'} after location adjustment.</p>}
        {geography?.adjustments?.map(item => <p key={item.species}><i>{item.species}</i> · {percent(item.before, 2)} → {percent(item.after, 2)}</p>)}
        {prediction.ecological_context.map((item, index) => <p key={index}>{item.interpretation} <small>{item.source}</small></p>)}
      </div>}
      {investigation.sensors.map(sensor => {
        const SensorIcon = icons[sensor.modality];
        return <div key={sensor.modality}><h3><SensorIcon />{titles[sensor.modality]} evidence</h3>
          {sensor.candidate && <p><i>{sensor.candidate}</i> · {percent(sensor.score, 2)}</p>}
          {sensor.decision_evidence && <p>{sensor.decision_evidence}</p>}
        </div>;
      })}
      <div><h3><Cpu />Model note</h3>
        <p>Adaption {adaption ? 'enabled' : 'disabled'} for this request.</p>
        {prediction.explanation_source && <p>Explanation source · {prediction.explanation_source}</p>}
      </div>
    </section>
  </div>;
}
