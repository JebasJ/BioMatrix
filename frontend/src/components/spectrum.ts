const size = 1024;
const hann = Float32Array.from({ length: size }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (size - 1)));
const cos = hann.map((_, i) => Math.cos(-2 * Math.PI * i / size));
const sin = hann.map((_, i) => Math.sin(-2 * Math.PI * i / size));

// In-place radix-2 FFT, with the input permuted into bit-reversed order.
function fft(real: Float32Array, imag: Float32Array) {
  for (let i = 1, j = 0; i < size; i++) {
    let bit = size >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j ^= bit;
    if (i < j) [real[i], real[j]] = [real[j], real[i]];
  }
  for (let width = 2; width <= size; width *= 2) {
    for (let start = 0; start < size; start += width) {
      for (let i = start; i < start + width / 2; i++) {
        const j = i + width / 2;
        const k = (i - start) * size / width;
        const r = real[j] * cos[k] - imag[j] * sin[k];
        const m = real[j] * sin[k] + imag[j] * cos[k];
        real[j] = real[i] - r;
        imag[j] = imag[i] - m;
        real[i] += r;
        imag[i] += m;
      }
    }
  }
}

export function inspectAudio(buffer: AudioBuffer) {
  const { sampleRate, duration, length, numberOfChannels } = buffer;
  const samples = new Float32Array(length);
  for (let c = 0; c < numberOfChannels; c++) {
    const channel = buffer.getChannelData(c);
    for (let i = 0; i < length; i++) samples[i] += channel[i] / numberOfChannels;
  }
  // Remove recording bias before windowing so DC cannot leak into the first bin.
  const bias = samples.reduce((sum, sample) => sum + sample, 0) / length;
  let energy = 0, amplitude = 0;
  for (const sample of samples) {
    energy += sample * sample;
  }
  for (let i = 0; i < length; i++) {
    samples[i] -= bias;
    amplitude = Math.max(amplitude, Math.abs(samples[i]));
  }
  const limit = Math.min(12000, sampleRate / 2);
  const bins = Math.floor(limit * size / sampleRate);
  // Bound the number of windows on long uploads. Keep the full time axis.
  const frames = Math.min(1600, Math.ceil(length / 128));
  const power = new Float32Array(frames * bins);
  const real = new Float32Array(size), imag = new Float32Array(size);
  let maxPower = 0, peak = 0;
  for (let frame = 0; frame < frames; frame++) {
    const start = Math.floor((frame + .5) * length / frames) - size / 2;
    for (let i = 0; i < size; i++) real[i] = (samples[start + i] ?? 0) * hann[i];
    imag.fill(0);
    fft(real, imag);
    for (let k = 1; k <= bins; k++) {
      const value = real[k] ** 2 + imag[k] ** 2;
      power[frame * bins + k - 1] = value;
      if (value > maxPower) {
        maxPower = value;
        peak = k * sampleRate / size;
      }
    }
  }
  return { samples, duration, sampleRate, limit, bins, frames, power, amplitude, peak, maxPower, rms: Math.sqrt(energy / length) };
}

const colors = [[12, 18, 22], [16, 48, 54], [19, 113, 106], [101, 210, 155], [255, 190, 98]];
const palette = Array.from({ length: 256 }, (_, i) => {
  const t = i * 4 / 255, j = Math.min(3, Math.floor(t));
  return [...colors[j].map((v, c) => v + (colors[j + 1][c] - v) * (t - j)), 255];
});

export function drawAudio(signal: ReturnType<typeof inspectAudio>, wave: HTMLCanvasElement, plot: HTMLCanvasElement) {
  const { samples, amplitude, power, bins, frames, maxPower } = signal;
  for (const canvas of [wave, plot]) {
    canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
    canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
  }
  if (!plot.width || !plot.height) return;
  const ctx = wave.getContext('2d')!;
  ctx.fillStyle = getComputedStyle(wave).color;
  const middle = wave.height / 2;
  for (let x = 0; x < wave.width; x++) {
    let high = 0, low = 0;
    for (let i = Math.floor(x * samples.length / wave.width); i < (x + 1) * samples.length / wave.width; i++) {
      high = Math.max(high, samples[i]);
      low = Math.min(low, samples[i]);
    }
    const scale = middle * .88 / (amplitude || 1);
    ctx.fillRect(x, middle - high * scale, 1, Math.max(1, (high - low) * scale));
  }
  const spectrogram = plot.getContext('2d')!;
  const { width, height } = plot;
  const pixels = spectrogram.createImageData(width, height);
  // Pool narrow peaks into display pixels, mapping the strongest 60 dB to colour.
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      let value = 0;
      for (let f = Math.floor(x * frames / width); f < (x + 1) * frames / width; f++) {
        for (let k = Math.floor(y * bins / height); k < (y + 1) * bins / height; k++) {
          value = Math.max(value, power[f * bins + k]);
        }
      }
      const db = 10 * Math.log10(value / (maxPower || 1));
      pixels.data.set(palette[Math.round(Math.max(0, Math.min(1, 1 + db / 60)) * 255)], ((height - y - 1) * width + x) * 4);
    }
  }
  spectrogram.putImageData(pixels, 0, 0);
}
