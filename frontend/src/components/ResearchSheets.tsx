import { AudioInspector } from './AudioInspector';
import { useEffect, useRef, useState } from 'react';
import { Activity, Aperture, AudioLines, ListOrdered, ClipboardList, ChartLine, Download, Image as Picture } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { exportJSON, fetchJSON, includeSample, mediaURL, percent } from '../data';
import { Segmented } from './AtlasSheets';
import { EvidenceMedia } from './media';

export function useReport<T>(url: string) {
  const [result, setResult] = useState<{ url: string; data?: T; error?: string }>();
  useEffect(() => {
    const controller = new AbortController();
    fetchJSON<T>(url, { signal: controller.signal }).then(data => setResult({ url, data })).catch(error => {
      if (!controller.signal.aborted) setResult({ url, error: error.message });
    });
    return () => controller.abort();
  }, [url]);
  return result?.url === url ? result : undefined;
}

interface Cluster {
  id: string; size: number; modality: 'image' | 'audio'; novelty: number; priority: number;
  representative_id: string; members: string[];
}
interface Discovery {
  clusters: Cluster[]; queue: { id: string; modality: string }[];
  metrics: { modality: string; reference_label_purity: number | null; coverage?: number; pair_f1?: number }[];
}
function Metric({ label, value, detail }: { label: string; value: string | number; detail?: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</div>;
}

const clusterName = (item: Cluster) => `${item.modality === 'audio' ? 'Audio' : 'Image'} cluster ${item.id.split('-').at(-1)}`;
const memberCount = (item: Cluster) => item.members.filter(includeSample).length;

function ClusterInspector({ cluster }: { cluster: Cluster }) {
  const mediaId = includeSample(cluster.representative_id) ? cluster.representative_id : cluster.members.find(includeSample)!;
  const audio = cluster.modality === 'audio';
  const Icon = audio ? AudioLines : Picture;
  return <section className="research-card cluster-stage" aria-label="Selected cluster inspector">
    <div className="research-title"><h2>{clusterName(cluster)}</h2>
      <span className="media-tag"><Icon size={15} />{audio ? 'Audio' : 'Image'}</span>
    </div>
    <div className="stat-pills">
      <span>Members <b>{memberCount(cluster)}</b></span>
      <span>Novelty <b>{percent(cluster.novelty)}</b></span>
      <span>Priority <b>{percent(cluster.priority)}</b></span>
    </div>
    {audio ? <AudioInspector src={mediaURL(mediaId)} /> : <EvidenceMedia src={mediaURL(mediaId)} modality="image" />}
    <p className="sample-note">{mediaId === cluster.representative_id ? 'Representative sample' : 'Cluster sample'} · <code>{mediaId}</code></p>
  </section>;
}

export function UnknownSheet() {
  const [method, setMethod] = useState<'HDBSCAN' | 'Shared SVD4'>('Shared SVD4');
  const [filter, setFilter] = useState<'All' | 'Audio' | 'Image'>('All');
  const [selected, setSelected] = useState<string>();
  const report = useReport<Discovery>(method === 'HDBSCAN' ? '/api/discovery' : '/api/discovery?shared_neighbors=true');
  const data = report?.data;
  const acoustic = data?.metrics.find(metric => metric.modality === 'audio');
  const clusters = data?.clusters.filter(cluster => cluster.members.some(includeSample)) ?? [];
  const visible = clusters.filter(item => filter === 'All' || item.modality === filter.toLowerCase()).sort((a, b) => b.priority - a.priority);
  const current = visible.find(item => item.id === selected) ?? visible[0];
  return <>
    <header className="research-header">
      <div><span className="eyebrow"><Aperture size={15} /> Discovery</span><h1>Unknown Clusters</h1></div>
      <Segmented label="Clustering method" options={['Shared SVD4', 'HDBSCAN'] as const} value={method} onChange={next => { setMethod(next); setSelected(undefined); }} />
      <Segmented label="Modality" options={['All', 'Audio', 'Image'] as const} value={filter} onChange={next => { setFilter(next); setSelected(undefined); }} />
    </header>
    {!report && <p role="status">Loading discovery results…</p>}
    {report?.error && <p className="error" role="alert">{report.error}</p>}
    {data && <>
      <div className="metrics discovery-metrics">
        <Metric label="Clusters" value={filter === 'All' ? clusters.length : `${visible.length} / ${clusters.length}`} />
        <Metric label="Alerts" value={data.queue.filter(item => includeSample(item.id)).length} />
        <Metric label={filter === 'Image' ? 'Acoustic Purity · Run-wide' : 'Acoustic Purity'} value={acoustic?.reference_label_purity == null ? '—' : percent(acoustic.reference_label_purity)} />
        <Metric label="Pair F1" value={acoustic?.pair_f1?.toFixed(3) ?? '—'} />
        <Metric label="Coverage" value={acoustic?.coverage == null ? '—' : percent(acoustic.coverage)} />
      </div>
      <p className="research-note">Grouped without reference labels or retraining · No map pins plotted</p>
      <div className="research-grid discovery-grid">
        <section className="research-card review">
          <div className="research-title"><h2><ListOrdered />Priority Review Queue</h2><small>{visible.length} clusters · scroll ↓</small></div>
          <ul className="cluster-queue" tabIndex={0} key={method + filter}>{visible.map(item => <li key={item.id}>
            <button className="queue-row" aria-pressed={current.id === item.id} onClick={() => setSelected(item.id)}>
              <span className={`queue-icon ${item.modality}`}>{item.modality === 'audio' ? <AudioLines size={18} /> : <Picture size={18} />}</span>
              <span><strong>{clusterName(item)}</strong><small>{memberCount(item)} members · {percent(item.novelty, 0)} novelty</small></span>
              <span className="queue-priority">{percent(item.priority, 0)}<small>Priority</small></span>
            </button>
          </li>)}</ul>
          {!current && <p>No clusters match this filter.</p>}
        </section>
        {current && <ClusterInspector key={current.id} cluster={current} />}
      </div>
    </>}
  </>;
}

type Model = 'Raw' | 'Effort' | 'Dynamic';
type Split = 'cal' | 'blind';
interface Trends { raw: number[]; fixed_detection: number[]; occupancy: number[] }
interface AuditSite { site_id: string; region: string; priority_species: string; audit_cost: number }
interface GhostReport extends Record<Split, { mean_std: number; uncertain_rows: number; rows: number; sites: number }> {
  metrics: Record<Model, { loss_auc: number; brier: number; ece: number }>;
  trends: Record<Split, { overall: Trends }>;
  folds: { sites: string[] }[];
  monitoring?: Record<Split, { firmware_f2_share: number[]; mean_usable_effort: number[] }>;
  quality?: { detector_outputs: { duplicates: number } };
  field_plan: Record<Split, { budget: number; mip_gap: number; optimal: { cost: number; sites: AuditSite[]; region_counts: Record<string, number> } }>;
}
const modelColors = { Raw: 'var(--coral)', Effort: 'var(--blue)', Dynamic: 'var(--green)' };
const models = Object.keys(modelColors) as Model[];
const modelHeadlines = {
  Raw: 'Raw detections track what the recorders reported',
  Effort: 'Effort adjustment estimates detections under fixed monitoring conditions',
  Dynamic: 'Dynamic occupancy adjusts for changing detection conditions',
};

function OccupancyResults({ data, split, model, onModel }: {
  data: GhostReport; split: 'CAL' | 'BLIND'; model: Model; onModel: (model: Model) => void;
}) {
  const key = split.toLowerCase() as Split;
  const metrics = data.metrics[model];
  const plan = data.field_plan[key];
  const list = useRef<HTMLUListElement>(null);
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const node = list.current!;
    node.scrollTop = 0;
    const measure = () => {
      const bottom = node.getBoundingClientRect().bottom;
      setShown(Array.from(node.children).filter(row => row.getBoundingClientRect().bottom <= bottom + 1).length);
    };
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    node.addEventListener('scroll', measure);
    return () => {
      observer.disconnect();
      node.removeEventListener('scroll', measure);
    };
  }, [plan]);
  const trends = data.trends[key].overall;
  const spread = data[key];
  const monitoring = data.monitoring?.[key];
  const foldSites = data.folds.flatMap(fold => fold.sites);
  const disjoint = foldSites.length === data.cal.sites && new Set(foldSites).size === foldSites.length;
  const series = trends.raw.map((Raw, index) => ({
    wave: `W${index}`, Raw, Effort: trends.fixed_detection[index], Dynamic: trends.occupancy[index],
  }));
  return <>
    <div className="metrics">
      <Metric label="Loss AUC · CAL" value={metrics.loss_auc.toFixed(3)} />
      <Metric label="Brier Score · CAL" value={metrics.brier.toFixed(3)} />
      <Metric label="ECE · CAL" value={metrics.ece.toFixed(3)} />
      <Metric label={`Model Spread · ${split}`} value={spread.mean_std.toFixed(4)} detail={`SD · ${spread.uncertain_rows.toLocaleString('en-US')} / ${spread.rows.toLocaleString('en-US')} uncertain`} />
    </div>
    <p className="research-note">{model} scores · CAL cross-fitted{disjoint && ' · zero leakage across site folds'}</p>
    <div className="research-grid">
      <section className="research-card ghost-chart">
        <h2><ChartLine />Occupancy trends</h2>
        <p>{modelHeadlines[model]}</p>
        <div className="ghost-legend">{models.map(name =>
          <button key={name} style={{ color: modelColors[name] }} aria-pressed={model === name} onClick={() => onModel(name)}>{name}</button>)}</div>
        <div className="chart-frame">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={series} margin={{ top: 9, left: 0, bottom: 0, right: 24 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis dataKey="wave" padding={{ left: 12, right: 8 }} tickMargin={9} tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 11 }} />
              <YAxis width={38} domain={[0.4, 0.8]} ticks={[0.4, 0.5, 0.6, 0.7, 0.8]} tickFormatter={value => percent(value, 0)} tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 11 }} />
              <ReferenceArea x1="W2" x2="W3" fill="var(--accent)" fillOpacity={0.13} label={{ value: 'F2 firmware', position: 'insideTop', fill: 'var(--coral)', fontSize: 11 }} />
              <Tooltip formatter={value => percent(Number(value))} contentStyle={{ color: 'var(--ink)', background: 'var(--panel)', border: '1px solid var(--border)', borderRadius: 8 }} />
              {[...models.filter(name => name !== model), model].map(name =>
                <Line key={name} type="monotone" dataKey={name} stroke={modelColors[name]} strokeWidth={name === model ? 2.6 : 1.6}
                  strokeDasharray={name === model ? undefined : '6 4'} strokeOpacity={name === model ? 1 : .93}
                  dot={name === model && { r: 3.5, fill: modelColors[name], stroke: 'var(--panel)' }} isAnimationActive={false} />)}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div className="monitoring">
          {data.quality && <span>{data.quality.detector_outputs.duplicates.toLocaleString('en-US')} detector duplicates removed</span>}
          {monitoring && <>
            <span>F2 share {percent(monitoring.firmware_f2_share[1], 0)} → {percent(monitoring.firmware_f2_share[2])} in W2–W3</span>
            <span>Survey effort (W1 → W3): {percent(monitoring.mean_usable_effort[1], 0)} → {percent(monitoring.mean_usable_effort[3], 0)}</span>
          </>}
        </div>
      </section>
      <section className="research-card audit">
        <h2><ClipboardList />{plan.budget}-unit Exact Binary MILP Audit Plan</h2>
        <p>Synthetic monitoring sites — not GPS coordinates</p>
        <div className="audit-summary">
          <strong>{plan.optimal.sites.length} {split} sites</strong> · {plan.optimal.cost}/{plan.budget} units · gap {plan.mip_gap}
          <div className="stat-pills">{['NORTH', 'CENTRAL', 'SOUTH'].map(region =>
            <span key={region} title={region}>{region[0]} <b>{plan.optimal.region_counts[region]}</b></span>)}</div>
        </div>
        <div className="audit-head"><span>Site</span><span>Region</span><span>Species</span><span>Units</span></div>
        <ul ref={list} className="audit-list" aria-label="Selected audit sites" tabIndex={0}>{plan.optimal.sites.map(site => <li key={site.site_id}>
          <strong>{site.site_id}</strong><span>{site.region.toLowerCase()}</span><code>{site.priority_species}</code><b>{site.audit_cost}</b>
        </li>)}</ul>
        <small className="audit-count">Showing {shown} of {plan.optimal.sites.length} · scroll</small>
        <button className="button secondary" onClick={() => exportJSON(`biomatrix-dispatch-${key}.json`, { split, synthetic_sites: true, budget: plan.budget, ...plan.optimal })}><Download size={15} /> Export Dispatch JSON · Synthetic sites</button>
      </section>
    </div>
  </>;
}

export function GhostSheet() {
  const [split, setSplit] = useState<'CAL' | 'BLIND'>('CAL');
  const [model, setModel] = useState<Model>('Dynamic');
  const report = useReport<GhostReport>('/api/ghost-population');
  return <>
    <header className="research-header">
      <div><span className="eyebrow"><Activity size={15} /> Occupancy</span><h1>Ghost Population</h1></div>
      <Segmented label="Evaluation split" options={['CAL', 'BLIND'] as const} value={split} onChange={setSplit} />
      <Segmented label="Occupancy method" options={models} value={model} onChange={setModel} />
    </header>
    {!report && <p role="status">Loading occupancy results…</p>}
    {report?.error && <p className="error" role="alert">{report.error}</p>}
    {report?.data && <OccupancyResults data={report.data} split={split} model={model} onModel={setModel} />}
  </>;
}
