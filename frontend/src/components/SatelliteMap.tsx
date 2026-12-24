import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import * as maplibre from 'maplibre-gl';
import { type GeoJSONSource, type LayerSpecification, type Map, type PaddingOptions } from 'maplibre-gl';
import type { Feature, FeatureCollection, Geometry, Point } from 'geojson';
import { type Atlas, type Coordinates, type MapMode, type Species, reducedMotion, radiusRing, sourceKind } from '../data';
import workerURL from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
import 'maplibre-gl/dist/maplibre-gl.css';
import { addPhotoBubbles } from './photoBubbles';

maplibre.setWorkerUrl(workerURL);

const home: Coordinates = [76.45, 11.45];
const empty: FeatureCollection = { type: 'FeatureCollection', features: [] };
const overviewZoom = () => window.innerWidth < 650 ? 6.2 : 6.8;
const raster = 'satellite';
const elevation = 'elevation';
const shade = 'relief-dem';
const dem: maplibre.RasterDEMSourceSpecification = {
  type: 'raster-dem', encoding: 'terrarium', tileSize: 256, maxzoom: 14,
  tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'],
};
const speciesLayers = ['atlas-glow', 'clusters', 'records', 'range-glow', 'range-records'];

interface Coast {
  features: { name: string; rings: Coordinates[][] }[];
  wg_spine: [number, number][];
}
export interface MapHandle {
  fly(coords: Coordinates, zoom: number): void;
  fit(coords: Coordinates[]): void;
  focus(coords: Coordinates): void;
  rememberView(): void;
  reset(): void;
  setTilt(enabled: boolean): void;
  dismissPopup(): void;
}
interface Props {
  atlas: Atlas | null;
  mode: MapMode;
  selected: Species | null;
  target: Coordinates | null;
  radius: number;
  verdict: { coords: Coordinates; color: string } | null;
  satellite: boolean;
  tilted: boolean;
  sheetOpen: boolean;
  onPick: (coords: Coordinates) => void;
  onSelect: (species: Species, coords?: Coordinates) => void;
  onTileStatus: (available: boolean) => void;
}

function point(coords: Coordinates, properties: Record<string, unknown> = {}): Feature<Point> {
  return { type: 'Feature', geometry: { type: 'Point', coordinates: coords }, properties };
}
const collections = (features: Feature<Geometry>[]): FeatureCollection => ({ type: 'FeatureCollection', features });
const points = (species: Species) => (species.geo?.points ?? []).map(([lat, lon, count]) =>
  point([lon, lat], { species: species.id, count, source_kind: sourceKind(species) }));

function stateOf(map: Map, props: Props, imageryAvailable: boolean, elevationAvailable: boolean) {
  const show = (id: string, visibility: boolean) => map.setLayoutProperty(id, 'visibility', visibility ? 'visible' : 'none');
  const species = props.mode === 'Species';
  speciesLayers.forEach(id => show(id, species && (id.startsWith('range') ? Boolean(props.selected) : !props.selected)));
  const imagery = props.satellite && imageryAvailable;
  show(raster, imagery);
  show('relief', !imagery && elevationAvailable);
  const dim = props.mode !== 'Species';
  map.setPaintProperty(raster, 'raster-brightness-max', dim ? 0.53 : 0.87);
  map.setPaintProperty('coast-land', 'fill-color', dim ? '#28221b' : '#393127');
  if (props.tilted && elevationAvailable && !map.getTerrain()) map.setTerrain({ source: elevation, exaggeration: 1.8 });
  if ((!props.tilted || !elevationAvailable) && map.getTerrain()) map.setTerrain(null);
}

const layer = (id: string, source: string, paint: maplibre.CircleLayerSpecification['paint'], filter?: maplibre.CircleLayerSpecification['filter']): LayerSpecification =>
  ({ id, source, type: 'circle', paint: { 'circle-pitch-alignment': 'viewport', ...paint }, filter });

function labelImage(text: string, tracking: number, size: number, color: string) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  const font = `600 ${size * 2}px Inter, sans-serif`;
  ctx.font = font;
  const width = [...text].reduce((total, char) => total + ctx.measureText(char).width + tracking * 2, 0);
  canvas.width = Math.ceil(width + 28);
  canvas.height = Math.ceil(size * 2 + 24);
  ctx.font = font;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = color;
  ctx.shadowColor = '#100d0a';
  ctx.shadowBlur = 8;
  let left = 14;
  for (const char of text) {
    ctx.fillText(char, left, canvas.height / 2 + 1);
    left += ctx.measureText(char).width + tracking * 2;
  }
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

function dotImage(color: string) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 28;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.22;
  ctx.beginPath();
  ctx.arc(14, 14, 13, 0, 2 * Math.PI);
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.beginPath();
  ctx.arc(14, 14, 6.5, 0, 2 * Math.PI);
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = '#f5f0e8';
  ctx.stroke();
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

function addLabels(map: Map) {
  const labels: { id: string; title: string; coords: Coordinates; region?: boolean }[] = [
    { id: 'ghats', title: 'WESTERN GHATS', coords: [74.5, 16.8], region: true },
    { id: 'sea', title: 'ARABIAN SEA', coords: [73.2, 11.5], region: true },
    { id: 'nilgiris', title: 'Nilgiri Hills', coords: [76.56, 11.23] },
    { id: 'silent', title: 'Silent Valley', coords: [76.49, 10.94] },
    { id: 'anamalai', title: 'Anamalai Hills', coords: [77.13, 10.49] },
    { id: 'wayanad', title: 'Wayanad', coords: [75.97, 11.8] },
    { id: 'goa', title: 'Goa', coords: [73.94, 15.76] },
  ];
  map.addSource('reference', { type: 'geojson', data: collections(labels.map(label => point(label.coords, { image: label.id, region: Boolean(label.region) }))) });
  labels.forEach(label => map.addImage(label.id, labelImage(label.title, label.region ? 2.6 : 0.5, 11, label.region ? '#eee6d0bf' : '#f5f0e8df'), { pixelRatio: 2 }));
  map.addLayer({ id: 'reference-labels', source: 'reference', type: 'symbol', layout: {
    'icon-image': ['get', 'image'], 'icon-padding': 13, 'icon-allow-overlap': false,
  }, paint: { 'icon-opacity': ['interpolate', ['linear'], ['zoom'], 5.5, 0.62, 6.5, 0.88, 12, 0.95] } });
}

export const SatelliteMap = forwardRef<MapHandle, Props>(function SatelliteMap(props, ref) {
  const container = useRef<HTMLDivElement>(null);
  const map = useRef<Map | null>(null);
  const priorView = useRef<maplibre.CameraOptions | null>(null);
  const popup = useRef<maplibre.Popup | null>(null);
  const live = useRef(props);
  live.current = props;
  const [ready, setReady] = useState(false);
  const [hardwareError, setHardwareError] = useState(false);
  const [imageryAvailable, setImageryAvailable] = useState(navigator.onLine);
  const [elevationAvailable, setElevationAvailable] = useState(navigator.onLine);

  function padding(open: boolean): PaddingOptions {
    if (window.innerWidth > 650) return { left: 38, right: open ? 420 : 38, top: 80, bottom: 86 };
    // On phones the two open cards share the screen above and below the map.
    if (open && document.querySelector('.pulse.expanded')) {
      return { left: 18, right: 18, top: 0, bottom: 0 };
    }
    return { left: 18, right: 18, top: 75, bottom: open ? Math.round(window.innerHeight * 0.55) : 70 };
  }

  function dismissPopup() {
    popup.current?.remove();
    popup.current = null;
  }

  useImperativeHandle(ref, () => ({
    fly(coords, zoom) {
      dismissPopup();
      map.current?.flyTo({ center: coords, zoom, padding: padding(true), duration: reducedMotion() ? 0 : 1400 });
    },
    focus(coords) {
      dismissPopup();
      const current = map.current;
      if (!current) return;
      const zoom = current.getZoom();
      current.easeTo({ center: coords, zoom, padding: padding(true), duration: reducedMotion() ? 0 : 650 });
    },
    fit(coords) {
      dismissPopup();
      if (!coords.length) return;
      const bounds = new maplibre.LngLatBounds(coords[0], coords[0]);
      coords.forEach(position => bounds.extend(position));
      const current = map.current;
      if (!current) return;
      const camera = current.cameraForBounds(bounds, { padding: padding(true), bearing: current.getBearing(), maxZoom: 9.2 });
      if (camera) current.flyTo({ ...camera, padding: padding(false), duration: reducedMotion() ? 0 : 1500 });
    },
    rememberView() {
      const current = map.current;
      if (current && !priorView.current) {
        priorView.current = { center: current.getCenter(), zoom: current.getZoom(), bearing: current.getBearing() };
      }
    },
    reset() {
      priorView.current = null;
      dismissPopup();
      map.current?.flyTo({ center: home, zoom: overviewZoom(), pitch: 52, bearing: -12,
        padding: { top: 0, left: 0, right: 0, bottom: 0 }, duration: reducedMotion() ? 0 : 1450 });
    },
    setTilt(enabled) {
      map.current?.easeTo({ pitch: enabled ? 52 : 0, duration: reducedMotion() ? 0 : 450 });
    },
    dismissPopup,
  }), []);

  useEffect(() => {
    let current: Map;
    try {
      current = new maplibre.Map({
        container: container.current!, center: home, zoom: overviewZoom(), pitch: live.current.tilted ? 52 : 0, bearing: -12,
        minZoom: 4, maxZoom: 16, maxPitch: 70, renderWorldCopies: false, attributionControl: false,
        canvasContextAttributes: { antialias: true },
        style: {
          version: 8,
          sources: {
            coast: { type: 'geojson', data: empty },
            [raster]: { type: 'raster', tileSize: 256, maxzoom: 18, tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'] },
            [elevation]: dem,
            [shade]: dem,
          },
          layers: [
            { id: 'water', type: 'background', paint: { 'background-color': '#142526' } },
            { id: 'coast-land', type: 'fill', source: 'coast', filter: ['==', '$type', 'Polygon'], paint: { 'fill-color': '#393127', 'fill-antialias': true } },
            { id: 'coast-edge', type: 'line', source: 'coast', filter: ['==', '$type', 'Polygon'], paint: { 'line-color': '#82765d', 'line-width': 1, 'line-opacity': 0.55 } },
            { id: 'ridge-halo', type: 'line', source: 'coast', filter: ['==', '$type', 'LineString'], paint: { 'line-color': '#be9962', 'line-width': 10, 'line-opacity': 0.24, 'line-blur': 7 } },
            { id: 'ridge', type: 'line', source: 'coast', filter: ['==', '$type', 'LineString'], paint: { 'line-color': '#b89c70', 'line-width': 1.45, 'line-opacity': 0.65, 'line-dasharray': [2, 2] } },
            { id: 'relief', type: 'hillshade', source: shade, layout: { visibility: 'none' },
              paint: { 'hillshade-accent-color': '#312519', 'hillshade-highlight-color': '#d6b995', 'hillshade-shadow-color': '#110c08', 'hillshade-exaggeration': 0.43 } },
            { id: raster, type: 'raster', source: raster, layout: { visibility: live.current.satellite && navigator.onLine ? 'visible' : 'none' },
              paint: { 'raster-brightness-max': 0.87, 'raster-saturation': -0.23, 'raster-contrast': 0.1, 'raster-fade-duration': 160 } },
          ],
        },
      });
    } catch {
      setHardwareError(true);
      return;
    }
    map.current = current;
    current.getCanvas().setAttribute('aria-label', 'Interactive satellite map of the Western Ghats');
    let rasterErrors = 0;
    let demErrors = 0;
    let receivedSatellite = false;
    let receivedElevation = false;
    current.on('sourcedata', event => {
      if (event.sourceDataType !== 'content' || !event.tile || event.tile.state !== 'loaded') return;
      if (event.sourceId === raster) receivedSatellite = true;
      if (event.sourceId === elevation) receivedElevation = true;
    });
    current.on('error', event => {
      const sourceId = (event as typeof event & { sourceId?: string }).sourceId;
      if (sourceId === raster && ++rasterErrors >= 4 && !receivedSatellite) setImageryAvailable(false);
      if ((sourceId === elevation || sourceId === shade) && ++demErrors >= 4 && !receivedElevation) setElevationAvailable(false);
    });
    const updateNetwork = () => {
      receivedSatellite = receivedElevation = false;
      rasterErrors = demErrors = 0;
      setImageryAvailable(navigator.onLine);
      setElevationAvailable(navigator.onLine);
    };
    window.addEventListener('online', updateNetwork);
    window.addEventListener('offline', updateNetwork);

    const controller = new AbortController();
    current.once('load', () => {
      fetch('/data/india_coast.json', { signal: controller.signal }).then(response => response.json()).then((coast: Coast) => {
        (current.getSource('coast') as GeoJSONSource).setData(collections([
          ...coast.features.map(feature => ({ type: 'Feature' as const, properties: { name: feature.name },
            geometry: { type: 'MultiPolygon' as const, coordinates: feature.rings.map(ring => [ring]) } })),
          { type: 'Feature', properties: {}, geometry: { type: 'LineString', coordinates: coast.wg_spine.map(([lat, lon]) => [lon, lat]) } },
        ]));
      }).catch(() => undefined);
      current.addSource('atlas', { type: 'geojson', data: empty, cluster: true, clusterMaxZoom: 9, clusterRadius: 52 });
      for (const source of ['range', 'radius']) current.addSource(source, { type: 'geojson', data: empty });
      const heat: LayerSpecification = { id: 'atlas-glow', type: 'heatmap', source: 'atlas', maxzoom: 10, paint: {
        'heatmap-weight': ['case', ['has', 'point_count'], 0.62, 0.25],
        'heatmap-radius': ['interpolate', ['linear'], ['zoom'], 5, 19, 9, 35], 'heatmap-opacity': 0.18,
        'heatmap-color': ['interpolate', ['linear'], ['heatmap-density'], 0, 'rgba(124,181,135,0)', 1, '#96d0a1'],
      } };
      current.addLayer(heat);
      current.addLayer({ ...heat, id: 'range-glow', source: 'range', maxzoom: 14, paint: { ...heat.paint, 'heatmap-opacity': 0.38, 'heatmap-radius': 35 } });
      current.addLayer({ id: 'target-fill', type: 'fill', source: 'radius', paint: { 'fill-color': '#d97757', 'fill-opacity': 0.09 } });
      current.addLayer({ id: 'target-ring', type: 'line', source: 'radius', paint: { 'line-color': '#e69578', 'line-width': 1.7, 'line-opacity': 0.95, 'line-dasharray': [2, 2] } });
      current.addLayer(layer('clusters', 'atlas', {
        'circle-color': '#a3d8a8', 'circle-opacity': 0.89,
        'circle-radius': ['step', ['get', 'point_count'], 3, 15, 4.5, 70, 6, 180, 7],
        'circle-stroke-color': '#8aca99', 'circle-stroke-width': 4.5, 'circle-stroke-opacity': 0.22,
      }, ['all', ['has', 'point_count'], ['>=', ['get', 'point_count'], ['step', ['zoom'], 44, 7, 14, 8, 2]]]));
      current.addLayer({ ...layer('records', 'atlas', {
        'circle-color': '#a3d8a8', 'circle-opacity': ['interpolate', ['linear'], ['zoom'], 6, 0.26, 10, 0.69, 13, 0.9],
        'circle-radius': ['interpolate', ['linear'], ['zoom'], 6, 1.3, 10, 3, 13, 4.5],
      }, ['!', ['has', 'point_count']]), minzoom: 7.7 });
      current.addImage('range-local', dotImage('#97d29f'), { pixelRatio: 2 });
      current.addImage('range-india', dotImage('#a9c9e5'), { pixelRatio: 2 });
      current.addLayer({ id: 'range-records', source: 'range', type: 'symbol', layout: {
        'icon-image': ['match', ['get', 'source_kind'], 'local_wg', 'range-local', 'range-india'],
        'icon-overlap': 'always', 'icon-ignore-placement': true,
        'icon-size': ['interpolate', ['linear'], ['zoom'], 5, 0.72, 11, 1.15],
      } });
      addLabels(current);
      setReady(true);
    });

    function showCluster(coords: Coordinates, leaves: Feature[]) {
      const ids = [...new Set(leaves.map(feature => feature.properties?.species))];
      const matches = live.current.atlas?.species.filter(species => ids.includes(species.id)) ?? [];
      if (matches.length === 1) {
        live.current.onSelect(matches[0], coords);
        return;
      }
      if (!matches.length) return;
      const content = document.createElement('div');
      const heading = document.createElement('strong');
      heading.textContent = 'Species in this cluster';
      content.append(heading);
      const list = document.createElement('div');
      list.className = 'cluster-list';
      matches.sort((a, b) => a.common_name.localeCompare(b.common_name)).forEach(species => {
        const button = document.createElement('button');
        button.textContent = species.common_name;
        button.addEventListener('click', () => {
          dismissPopup();
          live.current.onSelect(species, coords);
        });
        list.append(button);
      });
      content.append(list);
      popup.current = new maplibre.Popup({ className: 'cluster-popup', closeOnClick: false, offset: 13, maxWidth: '260px' })
        .setLngLat(coords).setDOMContent(content).addTo(current);
    }

    let clickSequence = 0;
    current.on('click', async event => {
      if (live.current.mode !== 'Species' || !current.getLayer('clusters')) return;
      dismissPopup();
      const click = ++clickSequence;
      const [feature] = current.queryRenderedFeatures(event.point, { layers: ['clusters', 'records', 'range-records'] });
      if (feature?.layer.id === 'clusters' && feature.geometry.type === 'Point') {
        const source = current.getSource('atlas') as GeoJSONSource;
        const leaves = await source.getClusterLeaves(feature.properties.cluster_id, feature.properties.point_count, 0).catch(() => []);
        if (click === clickSequence && !controller.signal.aborted && live.current.mode === 'Species') {
          showCluster(feature.geometry.coordinates as Coordinates, leaves);
        }
        return;
      }
      const selected = live.current.selected;
      const species = selected?.id === feature?.properties.species ? selected : live.current.atlas?.species.find(item => item.id === feature?.properties.species);
      if (species && feature?.geometry.type === 'Point') live.current.onSelect(species, feature.geometry.coordinates as Coordinates);
      else live.current.onPick(event.lngLat.wrap().toArray());
    });
    for (const id of ['clusters', 'records', 'range-records']) {
      current.on('mouseenter', id, () => { current.getCanvas().style.cursor = 'pointer'; });
      current.on('mouseleave', id, () => { current.getCanvas().style.cursor = ''; });
    }
    return () => {
      controller.abort();
      window.removeEventListener('online', updateNetwork);
      window.removeEventListener('offline', updateNetwork);
      dismissPopup();
      current.remove();
      map.current = null;
    };
  }, []);

  useEffect(() => {
    if (!ready || !map.current) return;
    const atlas = props.atlas;
    (map.current.getSource('atlas') as GeoJSONSource).setData(collections(atlas?.species.flatMap(points) ?? []));
  }, [ready, props.atlas]);

  useEffect(() => {
    if (!ready || !map.current) return;
    const { selected, target, radius } = props;
    const setData = (id: string, data: FeatureCollection) => (map.current?.getSource(id) as GeoJSONSource).setData(data);
    setData('range', selected ? collections(points(selected)) : empty);
    setData('radius', target ? collections([{ type: 'Feature', properties: {},
      geometry: { type: 'Polygon', coordinates: [radiusRing(target, radius)] } }]) : empty);
  }, [ready, props.selected, props.target, props.radius]);

  useEffect(() => {
    const current = map.current;
    if (!ready || !current || props.mode !== 'Species') return;
    const markers = props.atlas?.eco_stations.map(station => {
      const element = document.createElement('button');
      element.className = 'station-marker';
      element.type = 'button';
      element.setAttribute('aria-label', `Goa acoustic station, ${station.date}`);
      element.addEventListener('click', event => {
        event.stopPropagation();
        dismissPopup();
        const details = document.createElement('div');
        const heading = document.createElement('strong');
        heading.textContent = 'Goa acoustic station';
        const caption = document.createElement('p');
        caption.textContent = [station.date, station.author].filter(Boolean).join(' · ');
        details.append(heading, caption);
        popup.current = new maplibre.Popup({ className: 'cluster-popup', closeOnClick: false, offset: 10 })
          .setLngLat([station.lon, station.lat]).setDOMContent(details).addTo(current);
      });
      return new maplibre.Marker({ element, opacityWhenCovered: 0.58 }).setLngLat([station.lon, station.lat]).addTo(current);
    }) ?? [];
    return () => markers.forEach(marker => marker.remove());
  }, [ready, props.atlas, props.mode]);

  useEffect(() => {
    const current = map.current;
    if (!ready || !current || (!props.target && !props.verdict)) return;
    const coords = props.target ?? props.verdict!.coords;
    const element = document.createElement('span');
    element.className = props.target ? 'target-marker' : 'target-marker verdict-marker';
    element.style.setProperty('--marker-color', props.target ? 'var(--accent)' : props.verdict!.color);
    element.setAttribute('role', 'img');
    element.setAttribute('aria-label', props.target ? 'Dropped target pin' : 'Analysis verdict pin');
    const marker = new maplibre.Marker({ element, opacityWhenCovered: 0.8, subpixelPositioning: true }).setLngLat(coords).addTo(current);
    return () => { marker.remove(); };
  }, [ready, props.target, props.verdict]);

  useEffect(() => {
    if (ready && map.current) stateOf(map.current, live.current, imageryAvailable, elevationAvailable);
  }, [ready, props.satellite, props.tilted, props.mode, props.selected, imageryAvailable, elevationAvailable]);

  useEffect(() => {
    if (props.target) priorView.current = null;
    if (ready && map.current && !props.sheetOpen) {
      // A dossier can center far outside the atlas overview. Restore the user's
      // previous extent before photo bubbles query the visible records again.
      if (priorView.current) {
        map.current.jumpTo(priorView.current);
        priorView.current = null;
      }
      map.current.setPadding({ left: 0, right: 0, top: 0, bottom: 0 });
    }
  }, [ready, props.sheetOpen, props.target]);

  useEffect(() => {
    props.onTileStatus(imageryAvailable && !hardwareError);
  }, [imageryAvailable, hardwareError, props.onTileStatus]);

  useEffect(() => {
    if (!ready || !map.current || props.mode !== 'Species' || !props.atlas) return;
    return addPhotoBubbles(map.current, {
      species: props.atlas.species,
      selected: props.selected,
      verdict: props.verdict?.coords,
      sheetOpen: props.sheetOpen,
      onSelect: (species, coords) => live.current.onSelect(species, coords),
    });
  }, [ready, props.mode, props.selected, props.sheetOpen, props.atlas, props.verdict]);

  return <div className="map" ref={container} aria-label="Wildlife observation map">
    {hardwareError && <p className="map-message glass">WebGL is unavailable. Search the atlas or enter coordinates to explore observations.</p>}
  </div>;
});
