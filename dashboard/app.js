'use strict';
const app=document.getElementById('app');
const state={view:'overview',summary:null,samples:[],discovery:null,ecology:null,selected:{audio:'',image:''},files:{audio:null,image:null},mode:{audio:'sample',image:'sample'},analysis:null,busy:false,sensitivity:false,adaption:location.pathname!=='/explore',clusterModality:'audio',useShared:true,sharedDiscovery:null,coordinates:{latitude:'',longitude:'',timestamp:''},reviewed:new Set(JSON.parse(localStorage.getItem('canopy-reviewed')||'[]'))};
const enc=encodeURIComponent;
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const percent=v=>v===null||v===undefined?'—':`${Math.round(v*100)}%`;
const num=v=>Number(v||0).toLocaleString();
const outcome=v=>({known:'Known species',unknown:'Unfamiliar observation',noise:'Environmental noise / empty frame',ambiguous:'Ambiguous observation'}[v]||v);
const groupLabel=v=>({known:'Known reference',unknown:'Held-out species',noise:'Noise / empty',unlabelled:'Unlabelled'}[v]||v);
const imageUrl=id=>`/api/media/${enc(id)}`;
const titles={ghost:"Ghost Population",overview:'Overview',analyze:'Analyze observation',discovery:'Biological discovery',ecology:'Ecological intelligence',evaluation:'Model evaluation'};
async function get(path,options){const r=await fetch(path,options);if(!r.ok){let detail='Request failed';try{detail=(await r.json()).detail||detail}catch{}throw Error(typeof detail==='string'?detail:JSON.stringify(detail));}return r.json()}
function toast(message){const t=document.getElementById('toast');t.textContent=message;t.hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>t.hidden=true,4000)}
function updateStatus(){const a=state.summary?.adaption||{};document.getElementById('adaption-status').textContent=a.adaptation_status==='succeeded'?'Adaption · data adapted':a.adaptation_status==='running'?'Adaption · adaptation running':a.source_dataset_id?'Adaption · dataset imported':'Adaption · connected';document.getElementById('connection-label').textContent=state.summary?.audio?.test?'Recognition models ready':'Data service connected'}
function navigate(view){state.view=view;document.getElementById('page-title').textContent=titles[view];document.querySelectorAll('.nav-button').forEach(button=>button.classList.toggle('active',button.dataset.view===view));render();window.scrollTo({top:0,behavior:'smooth'})}
function stat(label,value,detail){return `<div class="stat-card"><span class="stat-label">${esc(label)}</span><strong>${esc(value)}</strong><small>${esc(detail)}</small></div>`}
function metric(label,value,colour=''){return `<div class="metric-row"><span>${esc(label)}</span><strong>${percent(value)}</strong><div class="track ${colour}"><i style="width:${Math.max(0,Math.min(100,(value||0)*100))}%"></i></div></div>`}
function panel(title,subtitle,body,extra=''){return `<section class="panel"><div class="panel-header"><div><h2>${esc(title)}</h2>${subtitle?`<p>${esc(subtitle)}</p>`:''}</div>${extra}</div>${body}</section>`}
function sampleCard(item){return `<button class="sample-card" data-sample-id="${esc(item.id)}" data-modality="${item.modality}">${item.modality==='image'?`<img loading="lazy" src="${imageUrl(item.id)}" alt="${esc(item.labels.join(', ')||'Wildlife camera observation')}">`:'<div class="sample-placeholder">∿</div>'}<div class="sample-card-body"><strong>${esc(item.labels.join(', ')||groupLabel(item.kind))}</strong><small>${esc(item.source)}</small><div><span class="tag ${item.kind}">${esc(groupLabel(item.kind))}</span></div></div></button>`}
function renderOverview(){const s=state.summary;const heroes=state.samples.filter(i=>i.modality==='image'&&i.source==='WCS Camera Traps'&&i.kind==='known');const hero=heroes[0]||state.samples.find(i=>i.modality==='image');const cards=[...state.samples.filter(i=>i.modality==='image'&&i.kind==='known').slice(0,2),...state.samples.filter(i=>i.modality==='audio'&&i.kind==='known').slice(0,1)];const a=s.audio?.test||{},v=s.vision?.test||{};app.innerHTML=`<section class="hero"><div class="hero-content"><h2>Analyze wildlife<br><em>observations.</em></h2><p>Recognize wildlife across sound and imagery, explore unfamiliar biological patterns, and prioritize observations for investigation.</p><button class="primary" data-view="analyze">Analyze an observation <span aria-hidden="true">→</span></button></div><div class="hero-image">${hero?`<img src="${imageUrl(hero.id)}" alt="${esc(hero.labels.join(', ')||'Wildlife observation')}"><div class="hero-caption">${esc(hero.labels[0]||'Camera trap')} · ${esc(hero.source)}</div>`:''}</div></section><div class="stat-grid">${stat('Wildlife recognition classes',num(new Set([...(s.audio?.classes||[]),...(s.vision?.classes||[])]).size),'Trained local species vocabulary')}${stat('Wildlife images',num(s.data_inventory.wildlife_images),'Camera traps and reference photos')}${stat('Audio windows',num(s.audio_legacy_birdnet?.training_windows),'Local reference training windows')}${stat('Unfamiliar clusters',num(s.cluster_count),'Learned representations')}</div><div class="two-col">${panel('Recognition performance','Independent held-out observations',metric('Clean Hybrid macro F1 @ 0.15',a.macro_f1_at_0_15)+metric('Image macro F1',v.known_macro_f1)+metric('Clean Hybrid noise recall',a.noise_rejected/a.noise,'blue')+metric('Image unknown AUROC',v.unknown_auroc,'amber'),'<button class="text-button" data-view="evaluation">Full evaluation →</button>')}${panel('Scientific investigation','Unfamiliar observations grouped using learned features',`<div class="source-list"><div class="source-item"><div class="source-icon">✳</div><div><h3>${num(s.cluster_count)} unfamiliar clusters</h3><p>Review representatives and compare biological patterns.</p></div></div><div class="source-item"><div class="source-icon">⌖</div><div><h3>${num(s.data_inventory.occurrence_records)} regional occurrence records</h3><p>Explore geographic and environmental context.</p></div></div><div class="source-item"><div class="source-icon">⇆</div><div><h3>Adaption AI</h3><p>${s.adaption?.adaptation_status==='running'?'Evidence-review dataset adaptation is processing.':s.adaption?.adaptation_status==='succeeded'?'Ecological reasoning data adapted.':'Evidence-review dataset prepared for adaptation.'}</p></div></div></div>`, '<button class="text-button" data-view="discovery">Explore →</button>')}</div><div class="section-heading"><h2>Field observations</h2><button class="text-button" data-view="analyze">Analyze samples →</button></div><div class="three-col">${cards.map(sampleCard).join('')}</div>`;}
function getOptions(modality){let options='<option value="">Choose a held-out observation</option>';for(const kind of ['known','unknown','noise']){const items=state.samples.filter(i=>i.modality===modality&&i.kind===kind);if(items.length)options+=`<optgroup label="${esc(groupLabel(kind))}">${items.map(i=>`<option value="${esc(i.id)}" ${i.id===state.selected[modality]?'selected':''}>${esc(i.labels.join(', ')||groupLabel(kind))} · ${esc(i.source)}</option>`).join('')}</optgroup>`}return options}
function inputPanel(modality){const isAudio=modality==='audio',title=isAudio?'Acoustic observation':'Visual observation',item=state.samples.find(i=>i.id===state.selected[modality]);const input=state.mode[modality]==='sample'?`<select class="select-field" id="${modality}-sample" aria-label="${title} sample">${getOptions(modality)}</select>`:`<div class="upload-box"><strong>${isAudio?'Upload audio':'Upload image'}</strong><input id="${modality}-file" type="file" accept="${isAudio?'audio/*,.flac,.wav,.mp3,.ogg,.m4a':'image/*'}"><small>${isAudio?'WAV, FLAC, MP3 · analysis up to 60s':'JPEG, PNG, WEBP'} · 35 MB limit</small></div>`;const local=state.files[modality];let preview='';if(state.mode[modality]==='sample'&&item)preview=isAudio?`<audio controls preload="none" src="${imageUrl(item.id)}"></audio><small>${esc(item.source)} · ${esc(item.labels.join(', ')||groupLabel(item.kind))}</small>`:`<div class="image-overlay"><img id="observation-image" src="${imageUrl(item.id)}" alt="Selected wildlife observation"><canvas id="region-overlay"></canvas></div><small>${esc(item.source)} · ${esc(item.labels.join(', ')||groupLabel(item.kind))}</small>`;if(state.mode[modality]==='upload'&&local){const url=URL.createObjectURL(local);preview=isAudio?`<audio controls src="${url}"></audio><small>${esc(local.name)}</small>`:`<div class="image-overlay"><img id="observation-image" src="${url}" alt="Uploaded observation"><canvas id="region-overlay"></canvas></div><small>${esc(local.name)}</small>`}return panel(title,isAudio?'Recordings and animal vocalizations':'Camera traps and reference photographs',`<div class="input-mode"><button type="button" data-mode="sample" data-modality="${modality}" class="${state.mode[modality]==='sample'?'active':''}">Reference sample</button><button type="button" data-mode="upload" data-modality="${modality}" class="${state.mode[modality]==='upload'?'active':''}">Upload file</button></div>${input}<div class="preview">${preview||'<small>Optional input. Select an observation to analyze.</small>'}</div>`)}
function sensitivityView(check) {
  if (!check) return '';
  if (check.skipped) return `<p>${esc(check.skipped)}</p>`;
  const top = Math.max(...check.drops);
  const peak = check.drops.indexOf(top);
  const image = Boolean(check.grid);
  const locator = image
    ? `row ${Math.floor(peak/check.grid)+1}, column ${peak%check.grid+1}`
    : check.intervals[peak].map(t=>t.toFixed(2)).join('–')+' s';
  const detail = top > 0.0005
    ? `Largest drop at ${locator} · ${(top*100).toFixed(1)} points`
    : 'No appreciable score decrease under these masks.';
  const chart = image
    ? '<canvas id="crop-sensitivity" aria-label="Image score sensitivity on the center crop"></canvas>'
    : `<div class="sound-drops">${check.drops.map((value,i)=>{
        const [start,end]=check.intervals[i];
        const direction=value>0.0005?'decrease':value< -0.0005?'increase':'';
        return `<button type="button" class="${direction}" data-listen="${start}" data-until="${end}"
          aria-label="Play ${start} to ${end} seconds"><small>▶ ${start.toFixed(1)} s</small>${direction ? (value>0?'+':'')+(value*100).toFixed(1) : '0.0'}</button>`;
      }).join('')}</div>`;
  return `<div class="sensitivity"><strong>Score sensitivity · ${esc(check.target)}</strong>
    <p>${detail}</p>${chart}
    <p class="subtle">${image?'Each square covers one patch of the center crop.':'Select a time to play the original interval.'}
    Positive values show points lost after ${image?'masking':'muting'}. Negative values show points gained. Background changes can affect the score.</p></div>`;
}

function drawSensitivity(result) {
  const canvas=document.querySelector('#crop-sensitivity');
  const image=document.querySelector('#observation-image');
  const check=result.investigation?.sensors.find(s=>s.modality==='image')?.sensitivity;
  if(!canvas || !image || !check?.grid) return;
  const draw=()=>{
    if(!image.naturalWidth || !canvas.isConnected)return;
    const size=canvas.width=canvas.height=512;
    const ctx=canvas.getContext('2d');
    const [x,y,x2,y2]=check.crop;
    const w=image.naturalWidth,h=image.naturalHeight;
    ctx.drawImage(image,w*x,h*y,(x2-x)*w,(y2-y)*h,0,0,size,size);
    const cell=size/check.grid;
    const max=Math.max(0.05,...check.drops.map(Math.abs));
    check.drops.forEach((value,i)=>{
      const left=i%check.grid*cell,top=Math.floor(i/check.grid)*cell;
      ctx.fillStyle=value>=0?'#17845b':'#cd8320';
      ctx.globalAlpha=0.78*Math.abs(value)/max;
      ctx.fillRect(left,top,cell,cell);
      ctx.globalAlpha=1;
      ctx.strokeStyle='rgba(255,255,255,.45)';
      ctx.strokeRect(left,top,cell,cell);
      if(Math.abs(value)<0.0005)return;
      ctx.fillStyle='rgba(12,32,24,.8)';
      ctx.fillRect(left+2,top+2,85,34);
      ctx.font='bold 23px Arial';
      ctx.fillStyle='#fff';
      ctx.fillText((value>0?'+':'')+(value*100).toFixed(1),left+9,top+28);
    });
  };
  if(image.complete)draw();
  else image.addEventListener('load',draw,{once:true});
}

async function playInterval(button) {
  const player=document.querySelector('#analysis-form audio');
  if(!player)return;
  player.pause();
  player.currentTime=Number(button.dataset.listen);
  const until=Number(button.dataset.until);
  player.ontimeupdate=()=>{
    if(player.currentTime>=until){player.pause();player.ontimeupdate=null;}
  };
  try {await player.play();} catch {toast('Use the original recording to inspect this interval.');}
}

function investigationPanel(report) {
  if (!report) return '';
  const labels = {base:'Base', novelty:'Novelty', quality:'Signal quality', conflict:'Conflict',
    unfamiliar_sensor:'Unfamiliar signal', noise_floor:'Background'};
  const points = Object.entries(report.priority_terms).filter(([,value]) => value > 0)
    .map(([key,value]) => `${esc(labels[key])} ${(100*value).toFixed(1)}`).join(' + ');
  const sensors = report.sensors.map(s => {
    const clip = s.inspect_window;
    const replay = report.single_sensor_replays.find(v => v.using === s.modality);
    const calibrated = s.calibration;
    const name = s.modality === 'audio' ? 'Audio' : 'Image';
    const detail = [
      s.candidate ? `First choice <em>${esc(s.candidate)}</em> · score ${s.score.toFixed(3)}` : '',
      s.gap != null ? `Displayed candidate gap ${s.gap.toFixed(3)}` : '',
      s.decision_margin != null && (s.gap == null || Math.abs(s.decision_margin - s.gap) > 1e-4)
        ? `Pre-boost decision margin ${s.decision_margin.toFixed(3)}`
        : '',
      s.decision_evidence ? esc(s.decision_evidence) : '',
      replay ? `Initial fusion weight ${s.initial_weight.toFixed(3)} · ${s.passes_gate ? 'Meets' : 'Below'} the strong evidence threshold` : '',
      clip ? `Listen at ${clip.start.toFixed(1)}–${clip.end.toFixed(1)} s · ${esc(outcome(clip.classification))}` : '',
      s.region_count ? `Detected regions · ${num(s.region_count)}` : '',
      replay ? `With ${name.toLowerCase()} alone · ${esc(outcome(replay.classification))}${replay.candidate ? ' · '+esc(replay.candidate) : ''}` : ''
    ].filter(Boolean);
    return `<article><h3>${name} evidence</h3>${detail.map(text=>`<p>${text}</p>`).join('')}
      ${calibrated ? `<div class="calibration-note"><strong>Estimated audio accuracy at this score · ${percent(calibrated.estimated_correct)}</strong>
      <p>Based on ${num(calibrated.validation_examples)} accepted windows from ${num(calibrated.validation_groups)} validation groups. ${esc(calibrated.site_shift_warning || 'The estimate can overstate accuracy at new sites.')}</p></div>` : ''}${sensitivityView(s.sensitivity)}</article>`;
  }).join('');
  const location = report.geography;
  const changes = location.adjustments.map(r =>
    `${esc(r.species)} ${r.before.toFixed(3)} → ${r.after.toFixed(3)}`).join(', ');
  return panel('Field investigation',report.reason,`
    <div class="investigation">
      <div class="evidence-grid">${sensors}</div>
      ${report.image_ranking_preferred?'<p>The image set the initial candidate order.</p>':''}
      ${changes ? `<p><strong>Nearby records</strong> · ${changes}. ${location.leader_changed ? 'Without location, the lead was '+esc(location.leader_without_location)+'.' : 'The top candidate stayed the same.'}</p>` : ''}
      ${report.limitations.length ? `<ul>${report.limitations.map(text=>`<li>${esc(text)}</li>`).join('')}</ul>` : ''}
      <p><strong>Priority points</strong> · ${points}</p>
      <div class="next-check"><strong>Next field check</strong><p>${esc(report.next_check)}</p></div>
    </div>`);
}

function resultPanel(){if(!state.analysis)return '';const p=state.analysis.prediction;const candidates=p.candidates||[];const vis=state.analysis.visualization;const modalityRows=p.modalities.map(m=>`<tr><td><strong>${m.modality==='audio'?'Acoustic':'Visual'}</strong><small>${esc(m.notes[0]||'')}</small></td><td><span class="tag ${m.classification}">${esc(outcome(m.classification))}</span></td><td>${percent(m.confidence)}</td><td>${percent(m.novelty_score)}</td><td>${percent(m.noise_score)}</td></tr>`).join('');const contextRows=p.ecological_context.map(c=>c.type==='occurrence'?`<li><strong>${esc(c.species)}</strong> — ${num(c.reference_records)} regional occurrence records${c.within_100km!==null?`, ${num(c.within_100km)} within 100 km`:''}.</li>`:`<li>Regional weather (${esc(c.time)}): ${esc(c.temperature_2m_mean)}°C mean temperature, ${esc(c.precipitation_sum)} mm precipitation.</li>`).join('');const segmentRows=p.modalities.flatMap(m=>m.segments||[]).map(s=>`<tr><td>${s.start.toFixed(1)}–${s.end.toFixed(1)} s</td><td>${s.candidates.map(c=>esc(c.species)).join(', ')||'—'}</td><td><span class="tag ${s.classification}">${esc(outcome(s.classification))}</span></td><td>${percent(s.novelty_score)}</td></tr>`).join('');return `<section class="panel"><div class="result-header"><div><span class="subtle">Analysis outcome</span><div class="outcome-label ${p.classification}">${esc(outcome(p.classification))}</div></div><button class="secondary" id="export-result">Export JSON</button></div>${state.analysis.simulated_pair?'<div class="alert">Reference samples are independently collected; this comparison is a simulated combined observation.</div>':''}<div class="result-score-grid"><div class="result-score"><span>Decision score</span><strong>${percent(p.confidence)}</strong></div><div class="result-score"><span>Novelty</span><strong>${percent(p.novelty_score)}</strong></div><div class="result-score"><span>Noise / empty</span><strong>${percent(p.noise_score)}</strong></div><div class="result-score"><span>Investigation priority</span><strong>${percent(p.investigation_priority)}</strong></div></div><div class="explanation">${esc(p.explanation)}<small>${esc(p.explanation_source)}</small></div><p class="subtle">Scores reflect model evidence. Only explicitly calibrated estimates describe the chance of a correct identification.</p></section>${investigationPanel(state.analysis.investigation)}<div class="two-col">${panel('Species candidates','Ranking scores by scientific name',candidates.length?candidates.map(c=>metric(c.species,c.confidence)).join(''):'<div class="empty-state">No supported species candidates for this outcome.</div>')}${panel('Ecological context','Available independent reference evidence',contextRows?`<ul class="subtle" style="padding-left:17px;line-height:1.8">${contextRows}</ul>`:'<div class="empty-state">No matched reference records or weather context.</div>')}</div>${panel('Modality evidence','Scores from each available recognition engine',`<div class="table-scroll"><table><thead><tr><th>Modality</th><th>Outcome</th><th>Model score</th><th>Novelty</th><th>Noise</th></tr></thead><tbody>${modalityRows}</tbody></table></div>`)}${vis?panel('Acoustic signals','Waveform and measured log-mel spectrogram',`<div class="canvas-wrap wave"><canvas id="waveform" aria-label="Audio waveform"></canvas></div><div class="canvas-wrap spectrogram" style="margin-top:10px"><canvas id="spectrogram" aria-label="Log-mel spectrogram"></canvas></div><div class="legend"><span>Duration ${vis.duration_seconds.toFixed(1)} s</span><span>Spectrogram ${vis.spectrogram_start_seconds.toFixed(1)}–${(vis.spectrogram_start_seconds+vis.spectrogram_duration_seconds).toFixed(1)} s</span><span>32 kHz analysis input</span></div>${segmentRows?`<div class="table-scroll" style="margin-top:14px"><table><thead><tr><th>Interval</th><th>Species candidates</th><th>Outcome</th><th>Novelty</th></tr></thead><tbody>${segmentRows}</tbody></table></div>`:''}`):''}`}
function renderAnalyze(){app.innerHTML=`<div class="section-heading"><h2>Observation inputs</h2><span class="subtle">Analyze either modality or both</span></div><form id="analysis-form" class="analysis-form"><div class="two-col">${inputPanel('audio')}${inputPanel('image')}</div><section class="panel"><div class="panel-header"><div><h2>Location and time</h2><p>Optional ecological evidence</p></div></div><div class="form-row"><div class="control"><label for="latitude">Latitude</label><input id="latitude" type="number" step="any" min="-90" max="90" placeholder="10.3" value="${esc(state.coordinates.latitude)}"></div><div class="control"><label for="longitude">Longitude</label><input id="longitude" type="number" step="any" min="-180" max="180" placeholder="77.2" value="${esc(state.coordinates.longitude)}"></div><div class="control"><label for="timestamp">Observation date</label><input id="timestamp" type="date" value="${esc(state.coordinates.timestamp)}"></div></div></section><div class="action-row"><label class="toggle"><input type="checkbox" id="sensitivity-toggle" ${state.sensitivity?'checked':''}>Check score sensitivity</label><label class="toggle"><input type="checkbox" id="adaption-toggle" ${location.pathname==='/explore'?'disabled':''} ${state.adaption?'checked':''}>Generate Adaption AI explanation</label><button type="submit" class="primary" ${state.busy?'disabled':''}>${state.busy?'Analyzing observation…':'Run wildlife analysis →'}</button></div></form>${state.busy?'<section class="panel loading-state">Extracting features, evaluating uncertainty and combining available evidence…</section>':resultPanel()}`;if(!state.busy&&state.analysis)requestAnimationFrame(drawAnalysis)}
function chartCanvas(id){const canvas=document.getElementById(id);if(!canvas)return null;const ratio=window.devicePixelRatio||1,rect=canvas.getBoundingClientRect();canvas.width=Math.max(1,Math.floor(rect.width*ratio));canvas.height=Math.max(1,Math.floor(rect.height*ratio));const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);return{canvas,ctx,w:rect.width,h:rect.height}}
function drawAnalysis(){const result=state.analysis;if(!result)return;drawSensitivity(result);const vis=result.visualization;if(vis){let a=chartCanvas('waveform');if(a){const{ctx,w,h}=a;ctx.fillStyle='#f8faf5';ctx.fillRect(0,0,w,h);ctx.strokeStyle='#9db491';ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();ctx.strokeStyle='#386a50';ctx.lineWidth=1;const peak=Math.max(.02,...vis.waveform.flat().map(Math.abs));vis.waveform.forEach((pair,i)=>{const x=i*w/vis.waveform.length;ctx.beginPath();ctx.moveTo(x,h/2-pair[1]/peak*h*.45);ctx.lineTo(x,h/2-pair[0]/peak*h*.45);ctx.stroke()})}a=chartCanvas('spectrogram');if(a){const{ctx,w,h}=a,rows=vis.spectrogram,columns=rows[0].length;for(let r=0;r<rows.length;r++)for(let c=0;c<columns;c++){let t=rows[r][c];ctx.fillStyle=`rgb(${Math.round(15+218*t*t)},${Math.round(40+179*t)},${Math.round(32+87*t)})`;ctx.fillRect(c*w/columns,(rows.length-1-r)*h/rows.length,w/columns+1,h/rows.length+1)}}}const image=document.getElementById('observation-image'),overlay=document.getElementById('region-overlay');const regions=result.prediction.modalities.find(m=>m.modality==='image')?.regions||[];if(image&&overlay&&regions.length){const draw=()=>{const a=chartCanvas('region-overlay');if(!a)return;const{ctx,w,h}=a;const scale=Math.min(w/image.naturalWidth,h/image.naturalHeight),iw=image.naturalWidth*scale,ih=image.naturalHeight*scale,dx=(w-iw)/2,dy=(h-ih)/2;regions.forEach(region=>{const[x1,y1,x2,y2]=region.box;const x=dx+x1*iw,y=dy+y1*ih,bw=(x2-x1)*iw,bh=(y2-y1)*ih;ctx.strokeStyle='#cfec83';ctx.lineWidth=2;ctx.strokeRect(x,y,bw,bh);ctx.fillStyle='#173b30';ctx.fillRect(x,Math.max(0,y-18),Math.min(bw+30,180),18);ctx.fillStyle='#eff9d5';ctx.font='11px DM Sans';ctx.fillText(`${region.category} ${percent(region.confidence)}`,x+4,Math.max(12,y-5))})};if(image.complete)draw();else image.onload=draw}}
const clusterColors=['#4e875a','#cb9953','#67a9a2','#9e79b0','#a25a53','#6c92be','#a3ab59','#336368','#bb6d30','#876a4a','#488b93','#584f8c','#ac5880','#557635'];
function currentDiscovery() {
  return state.clusterModality === 'audio' && state.useShared && state.sharedDiscovery ? state.sharedDiscovery : state.discovery;
}

async function setGrouping(shared) {
  if (shared && !state.sharedDiscovery) {
    const next = await get('/api/discovery?shared_neighbors=true');
    const ids = new Set(state.discovery.points.map(p => p.id));
    if (next.points.length !== ids.size || next.points.some(p => !ids.has(p.id))) {
      throw Error('The review covers different observations. Regenerate both discovery reports.');
    }
    state.sharedDiscovery = next;
  }
  state.useShared = shared;
  if (state.view === 'discovery') renderDiscovery();
}

function methodLabel(code) {
  if (code === 'known_svd4_shared') return 'Known-SVD4 shared';
  if (code === 'shared_neighbors') return 'Shared neighbors';
  if (code === 'hdbscan_density') return 'HDBSCAN';
  if (code === 'empty_svd4_union_knn_k5_c055') return 'Empty-SVD4 union-kNN';
  return code || 'HDBSCAN';
}

function groupingControls(report) {
  if (state.clusterModality !== 'audio' || !state.summary.shared_neighbors_ready) return '';
  const metrics = report.metrics.find(m => m.modality === 'audio');
  const shared = Boolean(state.useShared);
  const sharedCode = state.sharedDiscovery?.audio_clustering || (state.summary.audio_policy === 'clean_hybrid' ? 'known_svd4_shared' : 'shared_neighbors');
  const desc = metrics.clustering_method === 'known_svd4_shared'
    ? 'Promoted cross-session grouping after projecting out session-disjoint known-species SVD4.'
    : shared
      ? 'Cross-session shared-neighbor review. Fewer false matches, but fewer mixed calls grouped.'
      : 'Baseline grouping by acoustic density (HDBSCAN).';
  return `<div class="toolbar" aria-label="Audio grouping">
    <button class="pill ${shared ? '' : 'active'}" aria-pressed="${!shared}" data-grouping="density">HDBSCAN</button>
    <button class="pill ${shared ? 'active' : ''}" aria-pressed="${shared}" data-grouping="shared">${esc(methodLabel(sharedCode))}</button>
    <span class="subtle">${metrics.clusters} audio groups · ${metrics.unclustered} of ${metrics.observations} ungrouped · ${percent(metrics.reference_label_purity)} reference purity</span>
  </div>
  <p class="subtle">${desc} Species decisions stay the same.</p>`;
}

function renderDiscovery(){const d=currentDiscovery(),clusters=d.clusters.filter(c=>c.modality===state.clusterModality),queue=d.queue.filter(q=>q.modality===state.clusterModality),methods=(d.metrics||[]).map(m=>`${m.modality}: ${methodLabel(m.clustering_method)}`).join(' · ');app.innerHTML=`<div class="stat-grid">${stat('Unfamiliar observations',num(d.points.length),'Predicted unknowns, source-group capped')}${stat('Biological clusters',num(d.clusters.length),methods||'Unsupervised clustering')}${stat('Review queue',num(d.queue.length),'Ranked by novelty and recurrence')}${stat('Reviewed',num(state.reviewed.size),'Local review progress')}</div><div class="section-heading"><h2>Unfamiliar pattern space</h2><div class="toolbar"><button class="pill ${state.clusterModality==='audio'?'active':''}" data-cluster-modality="audio">Acoustic</button><button class="pill ${state.clusterModality==='image'?'active':''}" data-cluster-modality="image">Visual</button></div></div>${groupingControls(d)}<div class="two-col">${panel('Embedding projection','Each point represents an unfamiliar observation. Click a point to inspect it.',`<div class="canvas-wrap"><canvas id="cluster-canvas" aria-label="Clickable unknown observation clusters"></canvas></div><div class="legend">${clusters.map((c,i)=>`<span><i style="background:${clusterColors[i%clusterColors.length]}"></i>${esc(c.id)}</span>`).join('')}<span><i style="background:#b7bdb2"></i>Unclustered</span></div>`)}${panel('Discovered clusters','Recurring patterns across source groups',clusters.length?`<div class="queue-list">${clusters.map(c=>`<div class="queue-item"><div><h3>${esc(c.id)} · ${c.size} observations</h3><p>${c.source_groups} source groups · novelty ${percent(c.novelty)}</p></div><button class="secondary" data-sample-id="${esc(c.representative_id)}" data-modality="${c.modality}">Review</button><span class="tag unknown">Priority ${percent(c.priority)}</span></div>`).join('')}</div>`:'<div class="empty-state">No clusters for this modality yet.</div>')}</div>${panel('Scientific investigation queue','Inspect high-priority observations; review decisions are saved in this browser.',`<div class="queue-list">${queue.map(q=>`<div class="queue-item"><div><h3>${esc(q.cluster||'Isolated unfamiliar pattern')} <span class="tag unknown">${percent(q.priority)}</span></h3><p>${esc(q.reason)}</p></div><button class="secondary" data-sample-id="${esc(q.id)}" data-modality="${q.modality}">Inspect</button><button class="review-toggle" data-review="${esc(q.id)}">${state.reviewed.has(q.id)?'✓ Reviewed · undo':'Mark reviewed'}</button></div>`).join('')||'<div class="empty-state">No queued observations.</div>'}</div>`)} `;requestAnimationFrame(drawClusters)}
function drawClusters(){const a=chartCanvas('cluster-canvas');if(!a)return;const{ctx,w,h,canvas}=a;const points=currentDiscovery().points.filter(p=>p.modality===state.clusterModality);if(!points.length)return;const clusters=currentDiscovery().clusters.filter(c=>c.modality===state.clusterModality);const xs=points.map(p=>p.x),ys=points.map(p=>p.y);const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);ctx.fillStyle='#f8faf5';ctx.fillRect(0,0,w,h);ctx.strokeStyle='#dfe7dc';for(let i=1;i<5;i++){ctx.beginPath();ctx.moveTo(w*i/5,15);ctx.lineTo(w*i/5,h-15);ctx.moveTo(15,h*i/5);ctx.lineTo(w-15,h*i/5);ctx.stroke()}const positioned=[];points.forEach(p=>{const x=22+(p.x-minX)/Math.max(.001,maxX-minX)*(w-44),y=22+(maxY-p.y)/Math.max(.001,maxY-minY)*(h-44);const index=clusters.findIndex(c=>c.id===p.cluster);ctx.fillStyle=index>=0?clusterColors[index%clusterColors.length]:'#b7bdb2';ctx.globalAlpha=.85;ctx.beginPath();ctx.arc(x,y,3+3*p.novelty,0,Math.PI*2);ctx.fill();positioned.push({x,y,p})});ctx.globalAlpha=1;canvas.onclick=e=>{const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;const hit=positioned.map(p=>({...p,d:Math.hypot(p.x-x,p.y-y)})).sort((a,b)=>a.d-b.d)[0];if(hit&&hit.d<18)chooseSample(hit.p.id,hit.p.modality)}}
function bar(label,count,max){return `<div class="bar-row"><span>${esc(label)}</span><strong>${num(count)}</strong><div class="track"><i style="width:${100*count/Math.max(1,max)}%"></i></div></div>`}
function renderEcology(){const e=state.ecology;const top=e.species_counts.slice(0,10),max=Math.max(...top.map(s=>s.count));app.innerHTML=`<div class="stat-grid">${stat('Occurrence records',num(e.occurrences),'GBIF reference sample')}${stat('Reference species',num(e.species),'Western and southern India')}${stat('Geographic cells',num(e.points.length),'Aggregated 0.1° cells')}${stat('Weather coverage',num(e.weather_days),'ERA5 regional daily observations')}</div><div class="two-col">${panel('Geographic distribution','Latitude / longitude grid, sized by recorded occurrences',`<div class="canvas-wrap"><canvas id="map-canvas" aria-label="Geographic occurrence distribution"></canvas></div><p class="subtle" style="margin-top:12px">${esc(e.scope)}</p>`)}${panel('Species records','Most represented taxa in the collected GBIF sample',top.map(s=>bar(s.species,s.count,max)).join(''))}</div><div class="two-col">${panel('Occurrence trends','Record dates in the collected sample',`<div class="canvas-wrap"><canvas id="year-canvas" aria-label="Available occurrence years"></canvas></div>`)}${panel('Regional weather','Weekly display samples of daily temperature and rainfall',`<div class="canvas-wrap"><canvas id="weather-canvas" aria-label="Temperature and rainfall time series"></canvas></div><div class="legend"><span><i style="background:#aa744c"></i>Temperature °C</span><span><i style="background:#527e9b"></i>Precipitation mm</span></div>`)}</div>${panel('Acoustic richness and regional weather','Descriptive correlations for annotated recording days, subject to survey effort and regional precision',`<div class="table-scroll"><table><thead><tr><th>Weather variable</th><th>Pearson r</th><th>Matched days</th></tr></thead><tbody>${(e.acoustic_weather_correlations||[]).map(r=>`<tr><td>${esc(r.weather_variable.replaceAll('_',' '))}</td><td>${r.pearson_r.toFixed(3)}</td><td>${r.recording_days}</td></tr>`).join('')}</tbody></table></div>`)}`;requestAnimationFrame(drawEcology)}
function drawEcology(){const e=state.ecology;let a=chartCanvas('map-canvas');if(a&&e.points.length){const{ctx,w,h,canvas}=a;const lats=e.points.map(p=>p.latitude),lons=e.points.map(p=>p.longitude),lat0=Math.floor(Math.min(...lats)),lat1=Math.ceil(Math.max(...lats)),lon0=Math.floor(Math.min(...lons)),lon1=Math.ceil(Math.max(...lons));const m={l:44,r:12,t:18,b:30};ctx.fillStyle='#edf3e8';ctx.fillRect(m.l,m.t,w-m.l-m.r,h-m.t-m.b);ctx.strokeStyle='#d0ddcc';ctx.fillStyle='#77897a';ctx.font='10px DM Sans';for(let lat=lat0;lat<=lat1;lat+=2){const y=m.t+(lat1-lat)/(lat1-lat0)*(h-m.t-m.b);ctx.beginPath();ctx.moveTo(m.l,y);ctx.lineTo(w-m.r,y);ctx.stroke();ctx.fillText(`${lat}°N`,4,y+3)}for(let lon=lon0;lon<=lon1;lon++){const x=m.l+(lon-lon0)/(lon1-lon0)*(w-m.l-m.r);ctx.beginPath();ctx.moveTo(x,m.t);ctx.lineTo(x,h-m.b);ctx.stroke();ctx.fillText(`${lon}°E`,x-9,h-10)}const pts=[];e.points.forEach(p=>{const x=m.l+(p.longitude-lon0)/(lon1-lon0)*(w-m.l-m.r),y=m.t+(lat1-p.latitude)/(lat1-lat0)*(h-m.t-m.b);ctx.fillStyle='#3b7757aa';ctx.beginPath();ctx.arc(x,y,2+Math.sqrt(p.count)*1.8,0,Math.PI*2);ctx.fill();pts.push({x,y,p})});canvas.onclick=event=>{const r=canvas.getBoundingClientRect(),x=event.clientX-r.left,y=event.clientY-r.top;const hit=pts.map(p=>({...p,d:Math.hypot(p.x-x,p.y-y)})).sort((a,b)=>a.d-b.d)[0];if(hit?.d<18)toast(`${hit.p.latitude}°N, ${hit.p.longitude}°E · ${hit.p.count} records · ${hit.p.richness} taxa`)}}a=chartCanvas('year-canvas');if(a){const{ctx,w,h}=a,vals=e.years.slice(-20),max=Math.max(1,...vals.map(y=>y.count));const bw=(w-48)/Math.max(1,vals.length);ctx.font='10px DM Sans';vals.forEach((y,i)=>{const height=y.count/max*(h-52),x=30+i*bw;ctx.fillStyle='#72976d';ctx.fillRect(x,h-30-height,Math.max(2,bw-4),height);if(i%3===0||i===vals.length-1){ctx.fillStyle='#758477';ctx.fillText(y.year,x,h-11)}})}a=chartCanvas('weather-canvas');if(a){const{ctx,w,h}=a,weather=e.weather;const maxRain=Math.max(1,...weather.map(r=>+r.precipitation_sum||0));ctx.strokeStyle='#527e9b';ctx.lineWidth=1;weather.forEach((r,i)=>{let x=20+i*(w-40)/Math.max(1,weather.length-1),height=(+r.precipitation_sum||0)/maxRain*(h-45);ctx.fillStyle='#91b4c7';ctx.fillRect(x,h-25-height,Math.max(1,(w-40)/weather.length-1),height)});ctx.strokeStyle='#aa744c';ctx.lineWidth=1.8;ctx.beginPath();weather.forEach((r,i)=>{const x=20+i*(w-40)/Math.max(1,weather.length-1),y=h-25-(+r.temperature_2m_mean||0)/40*(h-45);if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y)});ctx.stroke();ctx.fillStyle='#718174';ctx.font='10px DM Sans';ctx.fillText(weather[0]?.time||'',20,h-7);ctx.fillText(weather.at(-1)?.time||'',w-90,h-7)}}
function productionAudioPanel(summary){
  const result=summary.audio_production?.original;
  if(!result)return '';
  const key=summary.audio_policy==='clean_hybrid'&&result.clean_hybrid?'clean_hybrid':'guarded';
  const label=key==='clean_hybrid'?'Clean Hybrid BirdNET':'Guarded BirdNET';
  const before=result.baseline,after=result[key];
  const rows=[
    ['Known top-1 hits',before.known_top1,after.known_top1,before.known],
    ['Correct named accepts',before.correct_named,after.correct_named,before.known],
    ['Unfamiliar alerts',before.unknown_flagged,after.unknown_flagged,before.unknown],
    ['Unfamiliar accepted as known',before.unknown_as_known,after.unknown_as_known,before.unknown],
    ['Background alerts',before.background_alert,after.background_alert,before.noise]
  ];
  const body=rows.map(([m,a,b,n])=>`<tr><th scope="row">${esc(m)}</th><td>${num(a)}/${num(n)}</td><td>${num(b)}/${num(n)}</td></tr>`).join('');
  return panel('Production audio','Paired replay on the unchanged original test',`<div class="table-scroll"><table><thead><tr><th>Metric</th><th>Default BirdNET</th><th>${esc(label)}</th></tr></thead><tbody>${body}</tbody></table></div>`);
}

function renderEvaluation(){const s=state.summary,a=s.audio_legacy_birdnet?.test||{},b=s.audio_baseline?.test||{},v=s.vision?.test||{},vb=s.vision_baseline?.test||{},d=state.discovery.metrics,ev=s.audio_production_application?.[s.audio_policy==='clean_hybrid'?'clean_hybrid':'guarded']||s.audio_production_application?.guarded||s.application_evaluation||{};const metrics=[['Known macro F1','known_macro_f1'],['Known top-1 accuracy','known_top1_accuracy'],['Unknown AUROC','unknown_auroc'],['Unknown recall','unknown_recall'],['Known falsely unknown','known_false_unknown_rate'],['Environmental noise F1','noise_f1']];app.innerHTML=`<div class="alert">These are measured results on held-out source groups in the initial dataset. Stronger recognition and uncertainty calibration remain active development goals. Unknown means outside the locally trained reference vocabulary.</div>${productionAudioPanel(s)}${panel('Historical model evaluation','Acoustic baseline, original BirdNET transfer learning, and visual recognition',`<div class="table-scroll"><table><thead><tr><th>Metric</th><th>Audio baseline</th><th>Original BirdNET</th><th>Vision baseline</th><th>Vision current</th></tr></thead><tbody>${metrics.map(([label,key])=>`<tr><td><strong>${label}</strong></td><td>${percent(b[key])}</td><td>${percent(a[key])}</td><td>${percent(vb[key])}</td><td>${percent(v[key])}</td></tr>`).join('')}</tbody></table></div>`)}<div class="two-col">${panel('Open-set calibration','Separate known, unknown and environmental outcomes',metric('Legacy audio unknown AUROC',a.unknown_auroc,'amber')+metric('Visual unknown AUROC',v.unknown_auroc,'amber')+metric('Legacy audio noise recall',a.noise_recall,'blue')+metric('Visual noise recall',v.noise_recall,'blue'))}${panel('Cluster evaluation','Reference annotations used only after unsupervised clustering',d.map(m=>`<div class="source-item"><div><h3>${esc(m.modality)} · ${m.clusters} clusters</h3><p>${m.observations} unfamiliar observations, ${m.unclustered} isolated</p>${metric('Reference label purity',m.reference_label_purity,'amber')}</div></div>`).join(''))}</div>${ev.fusion?panel('Multimodal and robustness evaluation','Independent reference-pair simulations and test-only degraded inputs',`<div class="two-col"><div><h3>Shared-species alignment · ${ev.fusion.same_species_simulations} simulated pairs</h3>${metric('Audio only',ev.fusion.same_species_top1.audio)}${metric('Visual only',ev.fusion.same_species_top1.image)}${metric('Combined evidence',ev.fusion.same_species_top1.fusion)}${metric('Conflict abstention',ev.fusion.conflict_abstention_rate,'amber')}</div><div><h3>Robustness</h3>${metric('Clean acoustic samples',ev.robustness.audio_clean_top1)}${metric('5 dB environmental noise',ev.robustness.audio_5db_noise_top1)}${metric('Overlapping call candidate recall',ev.robustness.overlap_candidate_recall,'amber')}${metric('Clean image recognition',ev.robustness.image_clean_top1)}${metric('Degraded imagery',ev.robustness.image_degraded_top1)}</div></div>`):''}${panel('Adaption AI integration','Evidence-review training dataset and recorded platform usage',`<div class="stat-grid">${stat('Training instructions',num(s.adaption?.adapted_rows||s.adaption?.source_rows||1650),'Grounded evidence and scenarios')}${stat('Estimated credits',num(s.adaption?.estimated_credits),'Dataset adaptation quote')}${stat('Run status',s.adaption?.adaptation_status||'prepared','Recorded platform state')}${stat('Fine-tuned model',s.adaption?.training_status||'pending','AutoScientist')}</div><p class="subtle" style="margin-top:16px">Adaptation run ${esc(s.adaption?.run_id||'awaiting launch')}. ${s.adaption_evaluation?.score?esc(s.adaption_evaluation.score):'Independent explanation evaluation will appear when available.'}</p><p class="subtle" style="margin-top:8px">Adaptation progress: ${s.adaption?.adaptation_progress?.processed_rows??0} / ${s.adaption?.adaptation_progress?.total_rows??1650} rows. AutoScientist run: ${esc(s.adaption?.training_run_id||'awaiting launch')}.</p>`)} `}
function render(){if(!state.summary){app.innerHTML='<div class="panel loading-state">Loading biodiversity data…</div>';return}({ghost:renderGhost,overview:renderOverview,analyze:renderAnalyze,discovery:renderDiscovery,ecology:renderEcology,evaluation:renderEvaluation}[state.view]||renderOverview)()}
async function chooseSample(id,modality){let item=state.samples.find(i=>i.id===id);if(!item){item=await get(`/api/sample/${enc(id)}`);state.samples.unshift(item)}state.selected[modality]=id;state.mode[modality]='sample';state.files[modality]=null;state.analysis=null;navigate('analyze')}
document.addEventListener('click',e=>{const button=e.target.closest('button');if(!button)return;if(button.dataset.listen!==undefined)playInterval(button);else if(button.dataset.view)navigate(button.dataset.view);else if(button.dataset.sampleId)chooseSample(button.dataset.sampleId,button.dataset.modality).catch(err=>toast(err.message));else if(button.dataset.mode){state.mode[button.dataset.modality]=button.dataset.mode;state.analysis=null;render()}else if(button.dataset.grouping){setGrouping(button.dataset.grouping==='shared').catch(err=>toast(err.message))}else if(button.dataset.clusterModality){state.clusterModality=button.dataset.clusterModality;render()}else if(button.dataset.review){const id=button.dataset.review;if(state.reviewed.has(id))state.reviewed.delete(id);else state.reviewed.add(id);localStorage.setItem('canopy-reviewed',JSON.stringify([...state.reviewed]));render()}else if(button.id==='export-result'&&state.analysis){const file=new Blob([JSON.stringify(state.analysis,null,2)],{type:'application/json'});const link=document.createElement('a');link.href=URL.createObjectURL(file);link.download='canopy-observation.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000)}});
document.addEventListener('change',e=>{const el=e.target;if(el.id==='audio-sample'||el.id==='image-sample'){const modality=el.id.split('-')[0];state.selected[modality]=el.value;state.analysis=null;render()}else if(el.id==='audio-file'||el.id==='image-file'){const modality=el.id.split('-')[0];state.files[modality]=el.files[0]||null;state.analysis=null;render()}else if(el.id==='sensitivity-toggle')state.sensitivity=el.checked;else if(el.id==='adaption-toggle')state.adaption=el.checked;else if(el.id in state.coordinates)state.coordinates[el.id]=el.value});
document.addEventListener('submit',async e=>{if(e.target.id!=='analysis-form')return;e.preventDefault();if(state.busy)return;const form=new FormData();let inputs=0;for(const mod of ['audio','image']){if(state.mode[mod]==='sample'&&state.selected[mod]){form.append(`${mod}_sample`,state.selected[mod]);inputs++}else if(state.mode[mod]==='upload'&&state.files[mod]){form.append(mod,state.files[mod]);inputs++}}if(!inputs){toast('Choose an audio or image observation first.');return}for(const[key,value]of Object.entries(state.coordinates))if(value)form.append(key,value);form.append('sensitivity',String(state.sensitivity));form.append('use_adaption',String(state.adaption));state.busy=true;state.analysis=null;render();try{state.analysis=await get('/api/analyze',{method:'POST',body:form});state.busy=false;render();toast('Analysis completed')}catch(err){state.busy=false;render();toast(err.message)}});
window.addEventListener('resize',()=>{if(state.view==='discovery')drawClusters();else if(state.view==='ecology')drawEcology();else if(state.view==='analyze')drawAnalysis()});
async function init(){try{const [summary,discovery,ecology,...samples]=await Promise.all([get('/api/summary'),get('/api/discovery'),get('/api/ecology'),...['audio','image'].flatMap(m=>['known','unknown','noise'].map(k=>get(`/api/samples?modality=${m}&kind=${k}&limit=40`)))]);state.summary=summary;state.discovery=discovery;state.ecology=ecology;state.samples=samples.flat();
if (summary.shared_neighbors_ready) {
  try { await setGrouping(true); }
  catch (error) { state.useShared=false; toast(error.message); }
} else state.useShared=false;
updateStatus();render();setInterval(async()=>{try{state.summary=await get('/api/summary');updateStatus();if(state.view==='evaluation'||state.view==='overview')render()}catch{}},30000)}catch(err){app.innerHTML=`<div class="panel error">Unable to load the application: ${esc(err.message)}. Check that the local API and trained artifacts are available.</div>`;document.getElementById('connection-label').textContent='Connection unavailable'}}init();

async function renderGhost(){
  app.innerHTML='<section class="panel">Reading local survey results…</section>';
  try {
    const report=await get('/api/ghost-population');
    if(state.view!=='ghost') return;
    const b=report.blind, p=report.field_plan.blind, plan=p.optimal;
    const table=(headers,rows)=>`<div class="table-scroll"><table><thead><tr>${headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    const pct=x=>(100*x).toFixed(1)+'%';
    const change=x=>((x[3]-x[0])*100).toFixed(1)+' pp';
    const path=x=>pct(x[0])+' → '+pct(x[3]);
    const comparison=['Raw','Effort','Dynamic'].map(name=>{
      const m=report.metrics[name];
      return [name,...[m.brier,m.log_loss,m.ece,m.loss_auc,m.loss_ap].map(x=>x.toFixed(4))];
    });
    const counts=Object.entries(plan.region_counts).map(([k,n])=>k+' '+n).join(' · ');
    const sites=plan.sites.slice().sort((a,b)=>b.value-a.value);
    app.innerHTML=`<section class="stat-grid">
      ${stat('BLIND occupancy',pct(b.mean_presence),b.rows+' estimates across four waves')}
      ${stat('Mean model spread',pct(b.mean_std),'SD across five fits')}
      ${stat('Uncertain estimates',b.uncertain_rows,'Presence between 35% and 65%')}
      ${stat('Expected local losses',b.expected_local_losses.toFixed(1),'Of 600 site and species pairs')}
      </section>
      <section class="panel ghost"><h2>Does the decline persist?</h2>
      <p>BLIND sites · W0 to W3 · pp means percentage points. Fixed detection holds each site’s W0 effort, sensor conditions and firmware constant.</p>
      <div id="ghost-overall"></div>
      <label>Compare <select id="ghost-group"><option value="region">Regions</option><option value="species">Species</option><option value="region_species">Species by region</option></select></label>
      <div id="ghost-trends"></div>
      <p>Loss and gain flags use a five-point occupancy change. A monitoring gap means raw and fixed detection changes differ by at least five points. These are model estimates, not confirmed causes.</p></section>
      <section class="panel ghost"><h2>CAL performance</h2><p>Five site folds · 2,400 out-of-fold estimates. Lower is better for the first three scores. Higher is better for both local loss rankings.</p>
      ${table(['Model','Brier','Log loss','ECE','Loss AUC','Loss AP'],comparison)}</section>
      <section class="panel ghost"><h2>BLIND field verification</h2>
      <p><strong>${plan.verified?'Verified':'Check constraints'} · ${plan.cost} / 30 units · ${sites.length} sites</strong> · At least two per region</p>
      <p>${esc(counts)}</p>
      <p>Optimal value ${plan.value.toFixed(3)} · Greedy ${p.greedy.value.toFixed(3)}. Priority reflects conservation weight, local loss probability and uncertainty.</p>
      ${table(['Site','Region','Priority species','Expected losses','Cost','Value'],sites.map(r=>[r.site_id,r.region,r.priority_species,r.expected_losses.toFixed(2),r.audit_cost,r.value.toFixed(2)]))}</section>`;
    const t=report.trends.blind, a=t.overall, monitor=report.monitoring.blind;
    document.getElementById('ghost-overall').innerHTML=table(['BLIND average','W0','W1','W2','W3','Change'],
      [['Raw detection',a.raw],['Estimated occupancy',a.occupancy],['Fixed detection',a.fixed_detection],['Usable effort',monitor.mean_usable_effort],['F2 share',monitor.firmware_f2_share]].map(([name,v])=>[name,...v.map(pct),change(v)]));
    const group=document.getElementById('ghost-group');
    function draw(){
      document.getElementById('ghost-trends').innerHTML=table(['Group','Raw change','Occupancy','Fixed change','Interpretation'],
        t[group.value].map(r=>[r.name,change(r.raw),path(r.occupancy),change(r.fixed_detection),r.flag+(r.monitoring_gap?' · Monitoring gap':'')]));
    }
    group.onchange=draw;
    draw();
  } catch(err){
    if(state.view==='ghost') app.innerHTML=`<section class="panel">${esc(err.message)}</section>`;
  }
}
