import { ThemeProvider, ThemeSwitcher } from './theme';
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import { createRoot } from 'react-dom/client';
import { Aperture, AudioLines, Bird, Bug, Compass, Fish, PawPrint, Layers2, LocateFixed, MapPin, Mountain, Orbit, Plus, Search, X } from 'lucide-react';
import { type Atlas, type Coordinates, type MapMode, type Place, type Sample, type Species, fetchJSON, formatCoordinates, haversine, includeSample, matchesSpecies, matchingPlaces, parseCoordinates } from './data';
import { FieldPulse } from './components/FieldPulse';
import { SatelliteMap, type MapHandle } from './components/SatelliteMap';
import { NearbySheet, SpeciesSheet } from './components/AtlasSheets';
import { AnalyzeSheet, type AnalyzeRequest, matchFile } from './components/AnalyzeSheet';
import { GhostSheet, UnknownSheet } from './components/ResearchSheets';
import { buildLiveSpecies, enrichLiveAnimal, nearbyObservations, searchAnimals, type LiveAnimal } from './liveAnimals';
import './styles.css';

type Sheet =
  | { kind: 'unknown' | 'ghost' }
  | { kind: 'analyze'; species?: Species }
  | { kind: 'species'; species: Species }
  | { kind: 'nearby'; coords: Coordinates; title?: string };
type SearchResult =
  | { kind: 'species'; species: Species; title: string; subtitle: string }
  | { kind: 'live'; animal: LiveAnimal; title: string; subtitle: string }
  | { kind: 'place'; place: Place; title: string; subtitle: string }
  | { kind: 'coordinate'; coords: Coordinates; title: string; subtitle: string };

const modes = [
  { label: 'Species', icon: Orbit },
  { label: 'Unknown', icon: Aperture },
  { label: 'Ghost Pop', icon: AudioLines },
] as const;
const allPoints = (species: Species): Coordinates[] => species.geo?.points.map(([lat, lon]) => [lon, lat]) ?? [];

function AnimalIcon({ taxon }: { taxon: string }) {
  const Icon = taxon === 'Aves' ? Bird : /insect|arachnid/i.test(taxon) ? Bug : /fish|actinopterygii|chondrichthyes/i.test(taxon) ? Fish : PawPrint;
  return <Icon size={15} />;
}

function SearchBox({ atlas, onPick }: { atlas: Atlas | null; onPick: (result: SearchResult) => void }) {
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const input = useRef<HTMLInputElement>(null);
  const [remote, setRemote] = useState<{ term: string; animals: LiveAnimal[] }>();
  const term = query.trim().toLowerCase();
  const canLookup = open && term.length >= 3 && !parseCoordinates(term) && !/^[+\-\d.]+\s*,/.test(term);
  useEffect(() => {
    if (!canLookup) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      searchAnimals(term, controller.signal).then(animals => {
        if (!controller.signal.aborted) setRemote({ term, animals });
      });
    }, 300);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [term, canLookup]);
  const results = useMemo<SearchResult[]>(() => {
    const term = query.trim().toLowerCase();
    const coords = parseCoordinates(term);
    if (coords) return [{ kind: 'coordinate', coords, title: formatCoordinates(coords), subtitle: 'Drop pin' }];
    const places = matchingPlaces(atlas?.preset_pins ?? [], term)
      .map((place): SearchResult => ({ kind: 'place', place, title: place.name, subtitle: place.state }));
    if (!term) return places;
    const species = (atlas?.species ?? []).filter(item => [item.common_name, item.scientific_name, ...(item.synonym_aliases ?? [])].some(name => name.toLowerCase().includes(term)))
      .sort((a, b) => Number(b.common_name.toLowerCase().startsWith(term)) - Number(a.common_name.toLowerCase().startsWith(term)) || a.common_name.localeCompare(b.common_name))
      .map((item): SearchResult => ({ kind: 'species', species: item, title: item.common_name, subtitle: item.scientific_name }));
    const live = remote?.term === term ? remote.animals.filter(entry =>
      !atlas?.species.some(item => matchesSpecies(item, entry.scientific)))
      .map((animal): SearchResult => ({ kind: 'live', animal, title: animal.common, subtitle: animal.scientific })) : [];
    return [...places.slice(0, 5), ...species.slice(0, 7), ...live.slice(0, 8)];
  }, [query, atlas, remote]);

  function choose(result: SearchResult) {
    setQuery('');
    setOpen(false);
    setActive(-1);
    input.current?.blur();
    onPick(result);
  }
  function keydown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === 'Escape' && open) {
      event.stopPropagation();
      setOpen(false);
      setActive(-1);
    } else if ((event.key === 'ArrowDown' || event.key === 'ArrowUp') && results.length) {
      event.preventDefault();
      setOpen(true);
      const next = event.key === 'ArrowDown' ? (active + 1) % results.length : active <= 0 ? results.length - 1 : active - 1;
      setActive(next);
      requestAnimationFrame(() => document.getElementById(`search-option-${next}`)?.scrollIntoView({ block: 'nearest' }));
    } else if (event.key === 'Enter' && results.length && open) {
      event.preventDefault();
      choose(results[Math.max(0, active)]);
    }
  }
  return <div className="search-wrap" onBlur={event => {
    if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }}>
    <div className="search-input"><Search size={16} /><input ref={input} role="combobox" aria-label="Search species or coordinates"
      aria-autocomplete="list" aria-expanded={open} aria-controls="search-results"
      aria-activedescendant={open && active >= 0 ? `search-option-${active}` : undefined}
      value={query} onChange={event => { setQuery(event.target.value); setActive(-1); setOpen(true); }}
      onFocus={() => setOpen(true)} onKeyDown={keydown} placeholder="Search species or lat, lon…" />
      {query && <button className="clear-search" aria-label="Clear search" onClick={() => { setQuery(''); setActive(-1); input.current?.focus(); }}><X size={14} /></button>}
    </div>
    {open && <div className="search-results glass" id="search-results" role="listbox" aria-label="Search results">
      {results.length ? results.map((result, index) => <button type="button" id={`search-option-${index}`} key={`${result.kind}-${index}`}
        role="option" aria-selected={active === index} onMouseDown={event => event.preventDefault()} onClick={() => choose(result)}>
        <span className={`search-category-icon ${result.kind === 'place' || result.kind === 'coordinate' ? 'place-icon' : 'animal-icon'}`}>
          {result.kind === 'species' ? <AnimalIcon taxon={result.species.taxon_class} /> : result.kind === 'live' ? <AnimalIcon taxon={result.animal.taxonClass} /> : result.kind === 'place' ? <MapPin size={15} /> : <Compass size={15} />}
        </span>
        <span className="search-result-name"><strong>{result.title}</strong><small>{result.subtitle}</small></span>
        <span className="search-result-tag">{result.kind === 'live' ? 'Live' : result.kind === 'species' ? 'Species' : 'Location'}</span>
        </button>)
        : <p className="muted">{canLookup && remote?.term !== term ? 'Searching live taxa…' : 'No matching animals or locations.'}</p>}
    </div>}
  </div>;
}

function App() {
  const map = useRef<MapHandle>(null);
  const sheetBody = useRef<HTMLDivElement>(null);
  const [atlas, setAtlas] = useState<Atlas | null>(null);
  const [atlasError, setAtlasError] = useState(false);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [samplesError, setSamplesError] = useState<string>();
  const [healthy, setHealthy] = useState<boolean>();
  const [satellite, setSatellite] = useState(true);
  const [tileStatus, setTileStatus] = useState(true);
  const [tilted, setTilted] = useState(true);
  const [sheet, setSheet] = useState<Sheet | null>(null);
  const liveSheet = useRef(sheet);
  liveSheet.current = sheet;
  const [request, setRequest] = useState<AnalyzeRequest>({ serial: 0 });
  const mode: MapMode = sheet?.kind === 'unknown' ? 'Unknown' : sheet?.kind === 'ghost' ? 'Ghost Pop' : 'Species';
  const workspace = mode !== 'Species';
  const selected = sheet?.kind === 'species' || sheet?.kind === 'analyze' ? sheet.species ?? null : null;
  const [pin, setPin] = useState<Coordinates | null>(null);
  const [radius, setRadius] = useState(50);
  const [verdict, setVerdict] = useState<{ coords: Coordinates; color: string } | null>(null);
  const [dragging, setDragging] = useState(false);
  const dragDepth = useRef(0);
  const species = atlas?.species ?? [];

  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    fetchJSON<Atlas>('/data/species_atlas.json', options).then(setAtlas).catch(() => {
      if (!controller.signal.aborted) setAtlasError(true);
    });
    fetchJSON<Sample[]>('/api/samples', options).then(items => setSamples(items.filter(item => includeSample(item.id)))).catch(() => {
      if (!controller.signal.aborted) setSamplesError('Reference samples are unavailable. You can upload a file.');
    });
    function healthCheck() {
      fetchJSON<{ status: string }>('/api/health', options).then(result => setHealthy(result.status === 'ok')).catch(() => {
        if (!controller.signal.aborted) setHealthy(false);
      });
    }
    healthCheck();
    const interval = window.setInterval(healthCheck, 30000);
    return () => {
      controller.abort();
      window.clearInterval(interval);
    };
  }, []);

  const activeLookup = useRef<AbortController | null>(null);
  const close = useCallback(() => { activeLookup.current?.abort(); setSheet(null); }, []);
  useEffect(() => {
    const dismiss = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape') {
        close();
        map.current?.dismissPopup();
      }
    };
    window.addEventListener('keydown', dismiss);
    return () => window.removeEventListener('keydown', dismiss);
  }, [close]);
  useEffect(() => {
    if (sheetBody.current) sheetBody.current.scrollTop = 0;
  }, [sheet]);

  function openDossier(item: Species) {
    map.current?.rememberView();
    activeLookup.current?.abort();
    setSheet({ kind: 'species', species: item });
    map.current?.dismissPopup();
  }

  function focusNearest(item: Species, origin: Coordinates, observations: Coordinates[] = [], limit = Infinity) {
    let nearest: Coordinates | undefined;
    let distance = Infinity;
    for (const point of [...observations, ...allPoints(item)]) {
      const km = haversine(point, origin);
      if (km < distance) {
        distance = km;
        nearest = point;
      }
    }
    if (nearest && distance <= limit) map.current?.focus(nearest);
  }

  function showSpecies(item: Species, clicked?: Coordinates) {
    openDossier(item);
    const median = item.geo?.median;
    if (clicked) map.current?.focus(clicked);
    else if (pin) focusNearest(item, pin);
    else if (median) focusNearest(item, [median[1], median[0]]);
  }

  function showActivity(item: Species) {
    if (!pin) return showSpecies(item);
    openDossier(item);
    focusNearest(item, pin, [], 100);
  }

  function showLive(entry: LiveAnimal, local?: Species, month?: number) {
    openDossier(local ?? buildLiveSpecies(entry));
    const controller = new AbortController();
    activeLookup.current = controller;
    const { signal } = controller;
    // Monthly counts contain taxa, not observation locations. Resolve the same
    // radius and month before moving, so later GBIF enrichment cannot recenter.
    const monthly = pin && entry.taxon && month
      ? nearbyObservations(entry.taxon.id, pin, month, signal) : undefined;
    const details = local ?? enrichLiveAnimal(entry, signal);
    Promise.all([details, monthly]).then(([item, observations]) => {
      if (signal.aborted) return;
      if (!pin) return showSpecies(item);
      if (!local) {
        setSheet({ kind: 'species', species: item });
      }
      focusNearest(item, pin, observations, monthly ? 50 : Infinity);
    }).catch(() => undefined);
  }

  function showNearby(coords: Coordinates, title?: string, clicked = false) {
    activeLookup.current?.abort();
    setPin(coords);
    setSheet({ kind: 'nearby', coords, title });
    if (clicked) map.current?.focus(coords);
    else map.current?.fly(coords, 8.05);
  }

  function showAnalyze(sample?: Sample, files?: File[]) {
    activeLookup.current?.abort();
    if (sample || files) setRequest(previous => ({ serial: previous.serial + 1, sample, files }));
    map.current?.dismissPopup();
    setSheet({ kind: 'analyze' });
  }

  function pickSearch(result: SearchResult) {
    if (result.kind === 'species') showSpecies(result.species);
    else if (result.kind === 'live') showLive(result.animal);
    else if (result.kind === 'place') showNearby([result.place.lon, result.place.lat], result.place.name);
    else showNearby(result.coords);
  }

  function switchMode(next: MapMode) {
    activeLookup.current?.abort();
    map.current?.dismissPopup();
    if (next === 'Species') {
      close();
    } else {
      setSheet({ kind: next === 'Unknown' ? 'unknown' : 'ghost' });
    }
  }

  function reset() {
    setTilted(true);
    setPin(null);
    setVerdict(null);
    setRadius(50);
    close();
    map.current?.reset();
  }

  function dropFiles(event: DragEvent) {
    event.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    const files = [...event.dataTransfer.files].filter(matchFile);
    if (!workspace && files.length) showAnalyze(undefined, files);
  }

  return <main className={workspace ? "app researching" : "app"} onDragEnter={event => {
    if (!workspace && event.dataTransfer.types.includes('Files')) {
      event.preventDefault();
      dragDepth.current++;
      setDragging(true);
    }
  }} onDragLeave={() => {
    dragDepth.current = Math.max(dragDepth.current - 1, 0);
    if (!dragDepth.current) setDragging(false);
  }} onDragOver={event => {
    if (event.dataTransfer.types.includes('Files')) event.preventDefault();
  }} onDropCapture={() => {
    dragDepth.current = 0;
    setDragging(false);
  }} onDrop={dropFiles}>
    <SatelliteMap ref={map} atlas={atlas} mode={mode} selected={selected} target={sheet?.kind === 'nearby' ? pin : null} radius={radius} verdict={mode === 'Species' && sheet?.kind !== 'nearby' ? verdict : null}
      satellite={satellite} tilted={tilted} sheetOpen={Boolean(sheet) && !workspace} onPick={coords => showNearby(coords, undefined, true)} onSelect={showSpecies} onTileStatus={setTileStatus} />
    <div className="map-vignette" aria-hidden="true" />
    <FieldPulse pin={pin} species={species} onSelect={showActivity} onLive={showLive} />
    <header className="topbar glass">
      <div className="brand"><Orbit size={23} strokeWidth={1.7} /><span>BioMatrix</span><span className={`api-status ${healthy === true ? 'online' : healthy === false ? 'offline' : ''}`} role="status" aria-label={healthy === true ? 'API online' : healthy === false ? 'API offline' : 'Checking API'} title={healthy === true ? 'Live API' : healthy === false ? 'API offline' : 'Checking API'} /></div>
      <SearchBox atlas={atlas} onPick={pickSearch} />
      <button className="button primary analyze-trigger" onClick={() => showAnalyze()}><Plus size={17} strokeWidth={2.2} /><span>Analyze</span></button>
    </header>
    {atlasError && <p role="alert" className="map-message glass">The species atlas could not be loaded.</p>}
    <div className="map-controls glass" role="group" aria-label="Map controls">
      <button className="icon-button" title={satellite && tileStatus ? 'Switch to Dark Relief' : 'Switch to Satellite'} aria-label="Satellite / Dark Relief"
        aria-pressed={satellite && tileStatus} onClick={() => setSatellite(value => !value)}><Layers2 size={17} /></button>
      <button className="icon-button" title={tilted ? 'Switch to 2D' : 'Switch to 3D'} aria-label="3D / 2D" aria-pressed={tilted} onClick={() => { map.current?.setTilt(!tilted); setTilted(!tilted); }}><Mountain size={18} /></button>
      <button className="icon-button" title="Reset view" aria-label="Reset View" onClick={reset}><Compass size={18} /></button>
    </div>
    {!workspace && <ThemeSwitcher />}
    <nav className="mode-dock glass" aria-label="Map layers">{modes.map(({ label, icon: Icon }) =>
      <button key={label} aria-pressed={mode === label} onClick={() => switchMode(label)}><Icon size={16} /><span>{label}</span></button>)}</nav>
    <div className="map-credit">
      <span>{satellite && tileStatus ? <><a href="https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9" target="_blank" rel="noreferrer">Esri World Imagery</a> · <a href="https://registry.opendata.aws/terrain-tiles/" target="_blank" rel="noreferrer">AWS Terrain Tiles</a></> : <>Dark Relief · <a href="https://www.naturalearthdata.com/" target="_blank" rel="noreferrer">Natural Earth</a></>}</span>
    </div>
    <aside className={`sheet glass ${sheet && !workspace ? 'open' : ''} ${sheet?.kind === 'species' ? 'with-hero' : ''}`}
      aria-label={sheet ? { nearby: 'Nearby species', species: 'Species dossier', analyze: 'Analyze observation', unknown: 'Unknown clusters', ghost: 'Ghost Population' }[sheet.kind] : 'Observation sheet'} aria-hidden={!sheet || workspace}>
      <button className="icon-button close-sheet" aria-label="Close sheet" onClick={close}><X size={18} /></button>
      <div className="sheet-scroll" ref={sheetBody}>
        {sheet?.kind === 'species' && <SpeciesSheet key={sheet.species.id} species={sheet.species}
          sample={samples.find(item => item.labels.some(label => matchesSpecies(sheet.species, label)))}
          onAnalyze={showAnalyze} onFullRange={() => map.current?.fit(allPoints(sheet.species))} />}
        {sheet?.kind === 'nearby' && <NearbySheet coords={sheet.coords} title={sheet.title} species={species} radius={radius} onRadius={setRadius} onSelect={showSpecies} />}
        <div hidden={sheet?.kind !== 'analyze'}><AnalyzeSheet places={atlas?.preset_pins ?? []} request={request} atlas={species} samples={samples} samplesError={samplesError} pin={pin}
          onSelect={showSpecies} onResult={result => {
            setSheet(current => current?.kind === 'analyze' ? { ...current, species: result.species } : current);
            setVerdict(result.coords ? { coords: result.coords, color: result.color } : null);
            if (result.coords && liveSheet.current?.kind === 'analyze') map.current?.fly(result.coords, 8.6);
            if (liveSheet.current?.kind === 'analyze' && sheetBody.current) sheetBody.current.scrollTop = 0;
          }} /></div>
      </div>
    </aside>
    {workspace && <section key={mode} className="workspace" aria-label={mode}>
      <div className="workspace-content">
        <ThemeSwitcher />
        <button className="icon-button workspace-close" aria-label="Close workspace" onClick={close}><X size={20} /></button>
        {mode === 'Unknown' ? <UnknownSheet /> : <GhostSheet />}
      </div>
    </section>}
    {dragging && <div className="drop-scrim"><span className="glass"><LocateFixed size={19} /> Drop audio or an image to analyze</span></div>}
  </main>;
}

createRoot(document.getElementById('root')!).render(<ThemeProvider><App /></ThemeProvider>);
