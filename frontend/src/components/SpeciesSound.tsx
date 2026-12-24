import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ChevronRight, Loader2, Pause, Play, Volume2 } from 'lucide-react';
import { mediaURL, type Sample } from '../data';
import { speciesSounds, type Recording } from '../speciesSound';

function clock(seconds: number) {
  return [Math.floor(seconds / 60), Math.floor(seconds % 60)].map(n => String(n).padStart(2, '0')).join(':');
}

export function SpeciesSound({ name, sample }: { name: string; sample?: Sample }) {
  const [results, setResults] = useState<Recording[]>();
  const [index, setIndex] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 10000);
    let active = true;
    speciesSounds(name, controller.signal).then(items => {
      clearTimeout(timeout);
      if (active) setResults(items);
    });
    return () => {
      active = false;
      clearTimeout(timeout);
      controller.abort();
    };
  }, [name]);

  if (!results) return <p className="sound-note" role="status"><Loader2 size={14} /> Finding field recordings…</p>;
  const track = results[index] ?? (sample?.modality === 'audio' && {
    src: mediaURL(sample.id), duration: sample.duration ?? undefined, credit: [sample.source, sample.license].filter(Boolean).join(' · '),
  });
  if (!track) return <p className="sound-note"><Volume2 size={14} /> No recording available</p>;

  return <RecordingPlayer key={track.src} track={track} index={index} count={results.length}
    next={() => setIndex((index + 1) % results.length)} />;
}

function RecordingPlayer({ track, index, count, next }: {
  track: Recording; index: number; count: number; next: () => void;
}) {
  const ref = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [failed, setFailed] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [duration, setDuration] = useState(track.duration ?? 0);

  useLayoutEffect(() => {
    const audio = ref.current!;
    return () => {
      audio.pause();
      audio.removeAttribute('src');
      audio.load();
    };
  }, []);

  function toggle() {
    const audio = ref.current!;
    if (!audio.paused) return audio.pause();
    setFailed(false);
    if (audio.error) audio.load();
    audio.play().catch(error => {
      if (error.name !== 'AbortError') setFailed(true);
    });
  }

  return <section className="species-sound" aria-label="Field recording">
    <audio ref={ref} preload="metadata" src={track.src}
      onDurationChange={e => setDuration(Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : track.duration ?? 0)}
      onTimeUpdate={e => setElapsed(e.currentTarget.currentTime)}
      onPlay={() => setPlaying(true)} onPlaying={() => setWaiting(false)}
      onWaiting={() => setWaiting(true)} onPause={() => { setPlaying(false); setWaiting(false); }}
      onError={() => setFailed(true)} />
    <button className="sound-play" aria-label={failed ? 'Retry recording' : playing ? 'Pause recording' : 'Play recording'} onClick={toggle}>
      {waiting && !failed ? <Loader2 size={18} /> : playing && !failed ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
    </button>
    <div className="sound-details">
      <div className="sound-title">
        <Volume2 size={14} /><strong role="status">{failed ? 'Audio unavailable' : 'Field recording'}</strong>
        {count > 1 && <button onClick={next} aria-label={`Next recording, ${index + 1} of ${count}`}>
          {index + 1}/{count}<ChevronRight size={14} />
        </button>}
      </div>
      <a href={track.href} title={track.attribution ?? track.credit} target="_blank" rel="noreferrer">{track.credit}</a>
      <div className="sound-progress">
        <input type="range" aria-label="Seek recording" aria-valuetext={clock(elapsed)}
          min={0} max={duration} step="any" value={elapsed} disabled={!duration || failed}
          style={{ backgroundSize: `${duration ? elapsed / duration * 100 : 0}% 3px, 100% 3px` }}
          onChange={e => { ref.current!.currentTime = e.target.valueAsNumber; }} />
        <span>{clock(elapsed)} / {clock(duration)}</span>
      </div>
    </div>
  </section>;
}
