import { useEffect, useState, type CSSProperties } from 'react';
import { AudioLines, Image as Picture } from 'lucide-react';
import type { Modality } from '../data';

export function useEvidenceURL(source: File | string | undefined) {
  const [asset, setAsset] = useState<{ source: File | string; url: string }>();
  useEffect(() => {
    if (!source) return;
    if (source instanceof File) {
      const url = URL.createObjectURL(source);
      setAsset({ source, url });
      return () => URL.revokeObjectURL(url);
    }
    setAsset({ source, url: source });
  }, [source]);
  return asset?.source === source ? asset?.url : undefined;
}

export function EvidenceMedia({ src, modality, box, sensitivity }: {
  src: string; modality: Modality; box?: number[];
  sensitivity?: { grid: number; drops: number[]; crop: number[] };
}) {
  const [failed, setFailed] = useState(false);
  const [mask, setMask] = useState(false);
  if (failed) return <p className="media-empty">{modality === 'audio' ? <AudioLines size={17} /> : <Picture size={17} />} Preview unavailable</p>;
  if (modality === 'audio') return <audio controls preload="metadata" src={src} onError={() => setFailed(true)} aria-label="Audio recording" />;
  const overlayStyle = ([left, top, right, bottom]: number[]): CSSProperties => ({
    left: `${left * 100}%`, top: `${top * 100}%`, width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%`,
  });
  return <>
    <div className="evidence-image">
      <img src={src} alt="Camera observation" onError={() => setFailed(true)} />
      {box?.length === 4 && <div className="bbox" style={overlayStyle(box)} aria-label="Detected animal"><i /><i /><i /><i /></div>}
      {mask && sensitivity?.crop.length === 4 && <div className="image-mask" style={{ ...overlayStyle(sensitivity.crop), gridTemplateColumns: `repeat(${sensitivity.grid}, 1fr)` }}>
        {sensitivity.drops.map((drop, index) => <i key={index} title={`Score change ${drop.toFixed(3)}`} style={{ background: `rgba(217,119,87,${Math.min(0.78, Math.max(0, drop))})` }} />)}
      </div>}
    </div>
    {sensitivity && <label className="switch-row mask-toggle"><span>Show mask</span><input type="checkbox" checked={mask} onChange={event => setMask(event.target.checked)} /></label>}
  </>;
}

export interface Signal {
  sample_rate: number;
  waveform: [number, number][];
  spectrogram: number[][];
  duration_seconds: number;
  spectrogram_start_seconds: number;
  spectrogram_duration_seconds: number;
}
