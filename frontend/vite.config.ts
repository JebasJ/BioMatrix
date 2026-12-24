import { defineConfig } from 'vite';

const local = {
  host: '127.0.0.1',
  port: 4173,
  strictPort: true,
  proxy: { '/api': 'http://127.0.0.1:8000' },
};

export default defineConfig({
  server: local,
  preview: local,
  build: {
    rollupOptions: {
      output: { manualChunks: { maplibre: ['maplibre-gl'], charts: ['recharts'] } },
    },
    chunkSizeWarningLimit: 1200,
  },
});
