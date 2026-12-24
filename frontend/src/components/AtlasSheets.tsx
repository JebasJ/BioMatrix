import { SpeciesSound } from './SpeciesSound';
import { useMemo, useState } from 'react';
import { type LucideIcon, ArrowDownRight, ArrowUpRight, Binoculars, ChevronLeft, ChevronRight, LocateFixed, MapPin, ScanLine } from 'lucide-react';
import { type Coordinates, type Sample, type Species, compact, formatCoordinates, haversine, speciesPhotos, outsideGhats, sourceKind, sourceLabel } from '../data';

export function Segmented<T extends string | number>({ options, value, onChange, label, icons, suffix = '' }: {
  options: readonly T[]; value: T; onChange: (value: T) => void; label: string; suffix?: string; icons?: Partial<Record<T, LucideIcon>>;
}) {
  return <div className="segmented" role="group" aria-label={label}>
    {options.map(option => {
      const Icon: LucideIcon | undefined = icons?.[option];
      return <button type="button" key={option} aria-pressed={option === value} onClick={() => onChange(option)}>{Icon && <Icon size={14} aria-hidden />}{option}{suffix}</button>;
    })}
  </div>;
}

export function NearbySheet({ coords, title, species, radius, onRadius, onSelect }: {
  coords: Coordinates; title?: string; species: Species[]; radius: number; onRadius: (radius: number) => void; onSelect: (species: Species) => void;
}) {
  const nearby = useMemo(() => species.flatMap(item => {
    const within = item.geo?.points.flatMap(([lat, lon, count]) => {
      const distance = haversine(coords, [lon, lat]);
      return distance <= radius ? [{ distance, count }] : [];
    }) ?? [];
    return within.length ? [{ item, distance: Math.min(...within.map(record => record.distance)), count: within.reduce((sum, record) => sum + record.count, 0) }] : [];
  }).sort((a, b) => a.distance - b.distance), [coords, radius, species]);
  return <>
    <header className="sheet-heading">
      <span className="eyebrow"><MapPin size={13} /> Nearby species</span>
      <h1>{title ?? 'Dropped pin'}</h1>
      <p className="coordinates">{formatCoordinates(coords)}</p>
    </header>
    <Segmented label="Search radius" options={[25, 50, 100]} value={radius} onChange={onRadius} suffix=" km" />
    <div className="section-line"><strong>{nearby.length} species</strong><span>Nearest first</span></div>
    {nearby.length ? <ul className="nearby-list">{nearby.map(({ item, distance, count }) => {
      const photo = speciesPhotos(item)[0];
      return <li key={item.id}><button className="nearby-row" onClick={() => onSelect(item)}>
        {photo ? <img src={photo.src} alt="" loading="lazy" /> : <span className="thumb-empty"><Binoculars size={17} /></span>}
        <span className="nearby-name"><strong>{item.common_name}</strong><i>{item.scientific_name}</i></span>
        <span className="nearby-count"><b>{distance.toFixed(1)} km</b><small>{compact(count)} obs.</small></span>
      </button></li>;
    })}</ul> : <p className="muted">No atlas records within {radius} km.</p>}
  </>;
}

const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export function SpeciesSheet({ species, sample, onAnalyze, onFullRange }: {
  species: Species; sample?: Sample; onAnalyze: (sample: Sample) => void; onFullRange: () => void;
}) {
  const [tab, setTab] = useState<'Field Signs' | 'Range & Season'>('Field Signs');
  const [photoIndex, setPhotoIndex] = useState(0);
  const photos = speciesPhotos(species);
  const [failedPhoto, setFailedPhoto] = useState('');
  const current = photos[photoIndex];
  const signs = species.field_signs;
  const isBird = species.taxon_class === 'Aves';
  const modality = species.in_audio && species.in_vision ? 'Audio + Vision' : species.in_audio ? 'Audio' : species.in_vision ? 'Vision' : 'Reference';
  const sections = signs && (signs.kind === 'reference_guide' ? [['Field identification', signs.other_signs]] : isBird ? [
    ['Identification & calls', signs.other_signs],
    ['Activity', signs.activity],
    ['Peak recorded states', species.top_states.slice(0, 4).map(state => state.state).join(' · ')],
    ['Habitat', signs.habitat],
  ] : [
    ['Tracks / Pugmarks', signs.tracks],
    ['Scat / Droppings', signs.scat],
    ['Other Signs', signs.other_signs],
    ['Activity & Diet', [signs.activity, signs.diet].filter(Boolean).join(' · ')],
    ['Look-alikes', signs.look_alikes],
  ]);
  const max = Math.max(1, ...species.months);
  const origin = current?.country ?? current?.origin ?? current?.attribution.match(/\(([A-Z]{3})\)/)?.[1];
  const photoCredit = current && !current.local ? current.attribution.split(/, some rights reserved|, all rights reserved/i)[0] : '';
  const summary = species.summary?.match(/[^.!?]+[.!?]+(?:\s|$)/g)?.slice(0, 3).join('').trim() || species.summary;
  return <>
    {current ? <figure className="dossier-hero">
      <div className="hero-photo">
        {failedPhoto === current.src ? <div className="empty-hero"><Binoculars size={19} /> Photo unavailable</div> : <img key={current.src} src={current.src} alt={species.common_name} onError={() => setFailedPhoto(current.src)} />}
        {photos.length > 1 && <>
          <button className="icon-button carousel-prev" aria-label="Previous photo" onClick={() => setPhotoIndex((photoIndex + photos.length - 1) % photos.length)}><ChevronLeft size={17} /></button>
          <button className="icon-button carousel-next" aria-label="Next photo" onClick={() => setPhotoIndex((photoIndex + 1) % photos.length)}><ChevronRight size={17} /></button>
          <div className="photo-dots">{photos.map((photo, index) => <button key={photo.src} aria-label={`Photo ${index + 1}`} aria-pressed={index === photoIndex} onClick={() => setPhotoIndex(index)} />)}</div>
        </>}
      </div>
      <figcaption><a href={current.url} target="_blank" rel="noreferrer">{[current.source, photoCredit, origin, current.license].filter(Boolean).join(' · ')}</a></figcaption>
    </figure> : <div className="empty-hero"><Binoculars size={21} /><span>No verified local photo</span></div>}
    <header className="sheet-heading dossier-heading">
      {species.model_status === 'live_reference' && <p className="eyebrow">Live lookup · not in local model</p>}
      {species.model_status === 'catalog_reference' && <p className="eyebrow">Atlas reference · not in local model</p>}
      <h1>{species.common_name}</h1>
      <div className="species-meta"><i>{species.scientific_name}</i>{species.iucn_code && <span className="iucn" aria-label={`IUCN ${species.iucn_code}`}>{species.iucn_code}</span>}</div>
      <p className="modality"><span />{modality}</p>
    </header>
    <SpeciesSound key={species.scientific_name} name={species.scientific_name} sample={species.in_audio ? sample : undefined} />
    {summary && <p className="dossier-summary">{summary}</p>}
    <div className="source-links">
      {species.wikipedia_url && <a href={species.wikipedia_url} target="_blank" rel="noreferrer">Wikipedia <ArrowUpRight size={12} /></a>}
      {species.gbif_url && <a href={species.gbif_url} target="_blank" rel="noreferrer">GBIF <ArrowUpRight size={12} /></a>}
    </div>
    {sample && <button className="button secondary open-analyze" onClick={() => onAnalyze(sample)}><ScanLine size={15} /> Open in Analyze <ArrowDownRight size={14} /></button>}
    <Segmented label="Dossier section" options={['Field Signs', 'Range & Season'] as const} value={tab} onChange={setTab} />
    {tab === 'Field Signs' ? <>
      {sections ? <div className="sign-list">{sections.filter(([, content]) => content).map(([label, content]) =>
        <section key={label}><h2>{label}</h2><p>{content.replaceAll('**', '')}</p></section>)}</div> : <p className="muted">Field signs are unavailable in the atlas.</p>}
      {signs?.sources.length ? <section className="field-sources"><h2>Sources</h2>
        {signs.sources.map(source => <a key={source.url} href={source.url} target="_blank" rel="noreferrer">{source.label} <ArrowUpRight size={12} /></a>)}
      </section> : null}
    </> : <div className="range-panel">
      {species.geo ? <>
        <div className="section-line"><strong>{compact(species.geo.count)} occurrence records</strong><span>{sourceLabel(species)}</span></div>
        <p className="muted range-key"><span className={sourceKind(species)} />{sourceKind(species) === 'local_wg' ? 'Green map points mark local Western Ghats records.' : 'Blue map points mark sampled GBIF records from India.'}</p>
        {species.top_states.length > 0 && <section><h2>Top recorded states</h2><ul className="flat-list">{species.top_states.map(({ state, count }) =>
          <li key={state}><span>{state}</span><b>{compact(count)}</b></li>)}</ul></section>}
        <section><h2>Records by month</h2>
          <div className="month-chart" aria-label="Occurrence records by month">{months.map((month, index) => {
            const count = species.months[index] ?? 0;
            return <div key={month} title={`${month}: ${count} records`} aria-label={`${month}: ${count} records`}><span><i style={{ height: `${count / max * 100}%` }} /></span><small>{month}</small></div>;
          })}</div>
        </section>
        {(outsideGhats(species) || species.model_status === 'live_reference') && <button className="button secondary" onClick={onFullRange}><LocateFixed size={15} /> Fit India range</button>}
      </> : <p className="muted">{species.model_status === 'live_reference' ? species.occurrences_checked ? 'GBIF returned no georeferenced India records.' : 'India occurrence records are unavailable.' : 'This species has no mapped occurrence records in the atlas.'}</p>}
    </div>}
  </>;
}
