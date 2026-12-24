export interface Recording {
  src: string;
  duration?: number;
  credit: string;
  attribution?: string;
  href?: string;
}

type SoundResult = Recording[];
const cache = new Map<string, SoundResult>();
const formats = new Map([
  ['mp3', 'audio/mpeg'],
  ['m4a', 'audio/mp4; codecs="mp4a.40.2"'],
  ['wav', 'audio/wav'],
]);

interface Observation {
  taxon?: { name?: string };
  user?: { login?: string };
  uri?: string;
  sounds?: { file_url?: string; license_code?: string | null; attribution?: string }[];
}

export async function speciesSounds(name: string, signal: AbortSignal): Promise<SoundResult> {
  const key = name.trim().toLowerCase();
  if (!key || !navigator.onLine) return [];
  const cached = cache.get(key);
  if (cached) return cached;
  const params = new URLSearchParams({
    taxon_name: name.trim(), sounds: 'true', quality_grade: 'research', per_page: '5',
  });
  try {
    const response = await fetch(`https://api.inaturalist.org/v1/observations?${params}`, { signal });
    if (!response.ok) return [];
    const { results }: { results: Observation[] } = await response.json();
    const audio = new Audio();
    const recordings: SoundResult = [];
    for (const obs of results) {
      if (obs.taxon?.name?.toLowerCase() !== key) continue;
      for (const sound of obs.sounds ?? []) {
        const src = sound.file_url;
        const ext = src?.match(/^https:\/\/static\.inaturalist\.org\/sounds\/\d+\.(\w+)(?:\?.*)?$/i)?.[1].toLowerCase();
        const mime = ext && formats.get(ext);
        if (!src || !mime || !audio.canPlayType(mime)) continue;
        const observer = obs.user?.login && `@${obs.user.login}`;
        recordings.push({
          src,
          credit: ['iNaturalist', observer, sound.license_code || 'All rights reserved'].filter(Boolean).join(' · '),
          attribution: sound.attribution,
          href: obs.uri?.startsWith('https://') ? obs.uri : undefined,
        });
      }
    }
    // Prefer smaller, broadly supported MP3s for the first listen.
    recordings.sort((a, b) => Number(/\.mp3\b/i.test(b.src)) - Number(/\.mp3\b/i.test(a.src)));
    if (!signal.aborted) cache.set(key, recordings);
    return recordings;
  } catch {
    // A transient failure should be retried on the next visit.
    return [];
  }
}
