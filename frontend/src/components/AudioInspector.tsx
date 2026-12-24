import { useTheme } from '../theme';
import { useEffect, useRef, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import { percent } from '../data';
import { drawAudio, inspectAudio } from './spectrum';
import './audio.css';

async function decode(src: string, signal: AbortSignal) {
  const response = await fetch(src, { signal });
  if (!response.ok) throw new Error('Recording unavailable');
  const bytes = await response.arrayBuffer();
  // Preserve the original rate for the API's PCM WAV clips. Other formats
  // use the browser's decoded rate, which also determines the FFT bin width.
  const header = new DataView(bytes);
  const wav = bytes.byteLength >= 28 && header.getUint32(8) === 0x57415645 && header.getUint32(12) === 0x666d7420;
  const context = new AudioContext(wav ? { sampleRate: header.getUint32(24, true) } : {});
  try {
    const buffer = await context.decodeAudioData(bytes);
    signal.throwIfAborted();
    return inspectAudio(buffer);
  } finally {
    await context.close();
  }
}

export function AudioInspector({ src, noise }: { src: string; noise?: number }) {
  const { resolved } = useTheme();
  const audio = useRef<HTMLAudioElement>(null);
  const wave = useRef<HTMLCanvasElement>(null);
  const plot = useRef<HTMLCanvasElement>(null);
  const seek = useRef<HTMLInputElement>(null);
  const cursor = useRef<HTMLDivElement>(null);
  const [signal, setSignal] = useState<ReturnType<typeof inspectAudio>>();
  const [failed, setFailed] = useState(false);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    setFailed(false);
    setSignal(undefined);
    const controller = new AbortController();
    const player = audio.current!;
    decode(src, controller.signal).then(value => { if (!controller.signal.aborted) setSignal(value); }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => { controller.abort(); player.pause(); };
  }, [src]);

  useEffect(() => {
    if (!signal || failed) return;
    const observer = new ResizeObserver(() => {
      if (!plot.current?.clientWidth) audio.current?.pause();
      else drawAudio(signal, wave.current!, plot.current);
    });
    observer.observe(plot.current!);
    return () => observer.disconnect();
  }, [signal, failed, resolved]);

  function sync() {
    if (seek.current) seek.current.value = String(audio.current!.currentTime);
    if (cursor.current && signal) cursor.current.style.left = Math.min(100, audio.current!.currentTime / signal.duration * 100) + '%';
  }
  useEffect(() => {
    if (!playing) return;
    let frame: number;
    function tick() { sync(); frame = requestAnimationFrame(tick); }
    tick();
    return () => cancelAnimationFrame(frame);
  }, [playing, signal]);

  function toggle() {
    const player = audio.current!;
    if (player.paused) player.play().catch(() => setFailed(true));
    else player.pause();
  }

  return <section className="inspector" aria-label="Acoustic signal">
    <audio ref={audio} src={src} preload="metadata" controls={failed} aria-label="Audio recording"
      onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onSeeked={sync} />
    {failed ? <small>Signal preview unavailable</small> : !signal ? <small role="status">Decoding recording…</small> : <>
      <header>
        <button type="button" onClick={toggle}>{playing ? <Pause size={13} /> : <Play size={13} />}{playing ? 'Pause' : 'Play'}</button>
        <span>{signal.duration.toFixed(2)} s · {signal.sampleRate / 1000} kHz</span>
        {noise != null && <span>Noise {noise > 0 && noise < .0001 ? '<0.01%' : percent(noise, 2)}</span>}
      </header>
      <div className="audio-plots">
        <canvas ref={wave} aria-label="Amplitude waveform" />
        <canvas ref={plot} aria-label="STFT spectrogram" />
        {[1, .5, 0].map(t => <span key={t} style={{ top: `calc(var(--wave-height, 32px) + ${1 - t} * var(--plot-height, 84px))`, transform: `translateY(${(t - 1) * 100}%)` }}>
          {signal.limit * t / 1000} kHz
        </span>)}
        <div className="audio-cursor" ref={cursor} />
        <input ref={seek} type="range" min="0" max={signal.duration} step="0.01" defaultValue="0" aria-label="Seek recording"
          onChange={event => { audio.current!.currentTime = Number(event.target.value); sync(); }} />
      </div>
      <div className="time-ticks">{[0, .25, .5, .75, 1].map(t => <span key={t}>{Number((t * signal.duration).toFixed(2))}s</span>)}</div>
      {signal.limit < signal.sampleRate / 2 && <div>Display limited to {signal.limit / 1000} kHz · Nyquist {signal.sampleRate / 2000} kHz</div>}
      <footer><span>Peak {signal.peak ? Math.round(signal.peak) + ' Hz' : '—'}</span><span>RMS {signal.rms.toFixed(4)}</span></footer>
    </>}
  </section>;
}
