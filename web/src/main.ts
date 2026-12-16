/** 検証用 UI（メインスレッド）。音声のデコード・描画・再生のみを行い、解析は Worker に任せる。 */
import type { BoundaryParams, Segment, Boundary } from './segment/boundary';
import { DEFAULT_PARAMS, HOP_SEC } from './segment/boundary';
import type { AggMethod, Decision, DecisionParams } from './segment/decision';
import { DEFAULT_DECISION } from './segment/decision';

interface ModelEntry {
  name: string;
  label: string;
  recommended?: Partial<Record<string, Partial<BoundaryParams>>>;
}

interface ResultMsg {
  type: 'result';
  id: number;
  result: { segments: Segment[]; boundaries: Boundary[]; windows: { start: number; probs: number[] | null; speech: number }[]; nInferences: number; nFrames: number };
  speech: Uint8Array;
  timings: { featureMs: number; inferMs: number; segmentMs: number; totalMs: number; audioSec: number; rtf: number };
  decisions: { audio: Decision; segments: Decision[] };
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const LANG_NAMES: Record<string, string> = { ja_jp: '日本語', en_us: '英語', cmn_hans_cn: '中国語', ko_kr: '韓国語', unknown: 'その他' };
const COLORS: Record<string, string> = { ja_jp: '#d1495b', en_us: '#2e86de', cmn_hans_cn: '#edae49', ko_kr: '#3a9d5d', unknown: '#8e7cc3' };
const SILENCE = '#e8ebef';
const UNCERTAIN = '#c5ccd4';
const PARAM_KEYS = ['win_sec', 'hop_sec', 'switch_penalty', 'min_segment_sec', 'conf_threshold', 'min_speech_ratio', 'snap_radius_sec', 'refine_sec'] as const;

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
let labels: string[] = [];
let models: ModelEntry[] = [];
let ready: Record<string, number> = {};
let readyInfo: { modelBytes: number; runtimeBytes: number; exportReport: { params: number; macs: number; crop_sec: number } } | null = null;
let audio16k: Float32Array | null = null;
let audioBuf: AudioBuffer | null = null;
let actx: AudioContext | null = null;
let playing: AudioBufferSourceNode | null = null;
let last: ResultMsg | null = null;
let reqId = 0;

const fmtBytes = (b: number) => (b >= 1048576 ? `${(b / 1048576).toFixed(2)} MB` : `${(b / 1024).toFixed(1)} KB`);
const fmtTime = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, '0')}`;
const langName = (i: number) => (i === -1 ? '無音' : i === -2 ? '判定保留' : LANG_NAMES[labels[i]] ?? labels[i]);
const langColor = (i: number) => (i === -1 ? SILENCE : i === -2 ? UNCERTAIN : COLORS[labels[i]] ?? '#999');

function status(s: string) {
  $('status').textContent = s;
}

function currentParams(): BoundaryParams {
  const p: BoundaryParams = { ...DEFAULT_PARAMS, method: ($('method') as HTMLSelectElement).value as BoundaryParams['method'] };
  for (const k of PARAM_KEYS) {
    const v = parseFloat(($(k) as HTMLInputElement).value);
    if (!Number.isNaN(v)) (p as unknown as Record<string, number>)[k] = v;
  }
  return p;
}

function currentDecision(): DecisionParams {
  const d: DecisionParams = { ...DEFAULT_DECISION, method: ($('dec_method') as HTMLSelectElement).value as AggMethod };
  // 空欄 = 推奨（有効窓数に応じたしきい値）。数値を入れるとその値だけを使う
  const v = parseFloat(($('dec_threshold') as HTMLInputElement).value);
  if (!Number.isNaN(v)) {
    d.threshold = v;
    d.tiers = [];
  }
  return d;
}

const REASONS: Record<Decision['reason'], string> = {
  ok: '',
  context: '前後の区間から補完',
  no_speech: '発話なし',
  too_few_windows: '発話が短い',
  unknown_class: '対象外の言語',
  low_confidence: '信頼度不足',
  disagreement: '窓間で不一致',
};
const decisionText = (d: Decision) =>
  d.reason === 'context' ? `${langName(d.label)}（${REASONS.context}）` :
  d.decided ? `${langName(d.label)}（${d.conf.toFixed(2)}）` : `判定保留（${REASONS[d.reason]}${d.top >= 0 ? `・最有力 ${langName(d.top)} ${d.conf.toFixed(2)}` : ''}）`;

function renderDecision() {
  const el = $('decision');
  if (!last) {
    el.textContent = '';
    return;
  }
  const d = last.decisions.audio;
  el.innerHTML = `<strong>音声全体の言語:</strong> <span class="swatch" style="background:${d.decided ? langColor(d.label) : UNCERTAIN}"></span>${decisionText(d)}` +
    `<span class="note">（発話のある窓 ${d.nWindows} 個を集約。一致率 ${d.agree.toFixed(2)}）</span>`;
}

function applyRecommended() {
  const m = models.find((x) => x.name === ($('model') as HTMLSelectElement).value);
  const method = ($('method') as HTMLSelectElement).value;
  const rec = { ...DEFAULT_PARAMS, ...(m?.recommended?.[method] ?? {}) } as unknown as Record<string, number>;
  for (const k of PARAM_KEYS) ($(k) as HTMLInputElement).value = String(rec[k]);
}

function initModel() {
  const name = ($('model') as HTMLSelectElement).value;
  const backend = ($('backend') as HTMLSelectElement).value;
  ($('run') as HTMLButtonElement).disabled = true;
  status('モデルを初期化中…');
  // Worker 内の相対 URL は Worker スクリプトの位置基準になるため、絶対 URL で渡す
  worker.postMessage({ type: 'init', modelBase: new URL(`models/${name}/`, location.href).href, assetBase: new URL('./', location.href).href, backend });
}

function renderMetrics() {
  const items: [string, string][] = [];
  if (readyInfo) {
    items.push(['モデル容量', fmtBytes(readyInfo.modelBytes)]);
    items.push(['パラメータ数 / MACs', `${readyInfo.exportReport.params.toLocaleString()} / ${(readyInfo.exportReport.macs / 1e6).toFixed(1)}M`]);
    items.push(['ランタイム転送量（Worker 内で計測）', readyInfo.runtimeBytes ? fmtBytes(readyInfo.runtimeBytes) : '0 KB（TS 直接推論）']);
    items.push(['初期化時間', `${ready.initMs.toFixed(1)} ms（取得 ${ready.fetchMs.toFixed(1)} ms）`]);
    items.push(['初回推論（ウォームアップ）', `${ready.warmupMs.toFixed(1)} ms`]);
  }
  if (last) {
    const t = last.timings;
    items.push(['音声長', `${t.audioSec.toFixed(1)} 秒`]);
    items.push(['特徴量抽出時間', `${t.featureMs.toFixed(1)} ms`]);
    items.push(['推論時間', `${t.inferMs.toFixed(1)} ms（${last.result.nInferences} 窓）`]);
    items.push(['境界探索時間', `${t.segmentMs.toFixed(1)} ms`]);
    items.push(['Real-time Factor', t.rtf.toFixed(4)]);
  }
  $('metrics').innerHTML = items.map(([k, v]) => `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
}

function setupCanvas(c: HTMLCanvasElement) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth;
  const h = c.height / (Number(c.dataset.dpr) || 1);
  c.dataset.dpr = String(dpr);
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  const ctx = c.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawAll() {
  const wave = audio16k;
  const dur = wave ? wave.length / 16000 : 0;
  // 波形
  {
    const { ctx, w, h } = setupCanvas($('wave'));
    ctx.clearRect(0, 0, w, h);
    if (wave) {
      if (last) {
        for (const s of last.result.segments) {
          ctx.fillStyle = langColor(s.label) + (s.label >= 0 ? '22' : '');
          if (s.label < 0) ctx.fillStyle = 'rgba(200,205,212,0.25)';
          ctx.fillRect((s.start * HOP_SEC / dur) * w, 0, ((s.end - s.start) * HOP_SEC / dur) * w, h);
        }
      }
      ctx.fillStyle = '#44505c';
      const spp = wave.length / w;
      for (let x = 0; x < w; x++) {
        let mn = 1;
        let mx = -1;
        const a = Math.floor(x * spp);
        const b = Math.min(wave.length, Math.floor((x + 1) * spp));
        for (let i = a; i < b; i++) {
          if (wave[i] < mn) mn = wave[i];
          if (wave[i] > mx) mx = wave[i];
        }
        ctx.fillRect(x, h / 2 - mx * h * 0.48, 1, Math.max(1, (mx - mn) * h * 0.48));
      }
    }
    drawBoundaries(ctx, w, h, dur);
  }
  // 言語タイムライン
  {
    const { ctx, w, h } = setupCanvas($('timeline'));
    ctx.clearRect(0, 0, w, h);
    if (last && dur) {
      for (const s of last.result.segments) {
        ctx.fillStyle = langColor(s.label);
        ctx.fillRect((s.start * HOP_SEC / dur) * w, 4, ((s.end - s.start) * HOP_SEC / dur) * w, h - 8);
      }
    }
    drawBoundaries(ctx, w, h, dur);
  }
  // 窓ごとの信頼度（最大事後確率、色は判定言語）
  {
    const { ctx, w, h } = setupCanvas($('conf'));
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = '#e1e5ea';
    for (const y of [0.25, 0.5, 0.75]) {
      ctx.beginPath();
      ctx.moveTo(0, h - y * h);
      ctx.lineTo(w, h - y * h);
      ctx.stroke();
    }
    if (last && dur && last.result.windows.length) {
      const win = (last.result.nFrames && readyInfo) ? readyInfo.exportReport.crop_sec : 2;
      for (const wd of last.result.windows) {
        const c = (wd.start * HOP_SEC + win / 2) / dur;
        if (!wd.probs) {
          ctx.fillStyle = SILENCE;
          ctx.fillRect(c * w - 2, h - 4, 4, 4);
          continue;
        }
        let k = 0;
        for (let i = 1; i < wd.probs.length; i++) if (wd.probs[i] > wd.probs[k]) k = i;
        ctx.fillStyle = langColor(k);
        const y = h - wd.probs[k] * h;
        ctx.fillRect(c * w - 2, y, 4, h - y);
      }
    }
    drawBoundaries(ctx, w, h, dur);
  }
  // 時間軸
  const axis = $('axis');
  axis.innerHTML = '';
  if (dur) {
    const step = dur > 600 ? 60 : dur > 120 ? 10 : dur > 30 ? 5 : 1;
    for (let t = 0; t <= dur; t += step) {
      const s = document.createElement('span');
      s.style.left = `${(t / dur) * 100}%`;
      s.textContent = fmtTime(t).replace(/\.\d+$/, '');
      axis.appendChild(s);
    }
  }
}

function drawBoundaries(ctx: CanvasRenderingContext2D, w: number, h: number, dur: number) {
  if (!last || !dur) return;
  ctx.strokeStyle = '#111';
  ctx.lineWidth = 2;
  for (const b of last.result.boundaries) {
    const x = ((b.frame * HOP_SEC) / dur) * w;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  ctx.lineWidth = 1;
}

function renderTables() {
  const bt = $('bounds').querySelector('tbody')!;
  const st = $('segs').querySelector('tbody')!;
  bt.innerHTML = '';
  st.innerHTML = '';
  if (!last) return;
  for (const b of last.result.boundaries) {
    const t = b.frame * HOP_SEC;
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${fmtTime(t)}</td><td><span class="swatch" style="background:${langColor(b.from)}"></span>${langName(b.from)} → <span class="swatch" style="background:${langColor(b.to)}"></span>${langName(b.to)}${b.snapped ? '（無音位置）' : ''}</td>`;
    const td = document.createElement('td');
    const btn = document.createElement('button');
    btn.textContent = '▶ 1秒前から再生';
    btn.onclick = () => play(Math.max(0, t - 1));
    const btn2 = document.createElement('button');
    btn2.textContent = '▶ 境界から再生';
    btn2.onclick = () => play(t);
    td.append(btn, ' ', btn2);
    tr.appendChild(td);
    bt.appendChild(tr);
  }
  last.result.segments.forEach((s, i) => {
    const tr = document.createElement('tr');
    const a = s.start * HOP_SEC;
    const d = last!.decisions.segments[i];
    tr.innerHTML = `<td>${fmtTime(a)}</td><td>${fmtTime(s.end * HOP_SEC)}</td><td><span class="swatch" style="background:${langColor(s.label)}"></span>${langName(s.label)}</td><td>${s.label >= 0 ? s.conf.toFixed(2) : '-'}</td><td>${s.label === -1 ? '-' : decisionText(d)}</td>`;
    const td = document.createElement('td');
    const btn = document.createElement('button');
    btn.textContent = '▶ 再生';
    btn.onclick = () => play(a);
    td.appendChild(btn);
    tr.appendChild(td);
    st.appendChild(tr);
  });
}

function renderLegend() {
  $('legend').innerHTML =
    labels.map((l) => `<span style="--c:${COLORS[l] ?? '#999'}">${LANG_NAMES[l] ?? l}</span>`).join('') +
    `<span style="--c:${UNCERTAIN}">判定保留（低信頼度）</span><span style="--c:${SILENCE}">無音</span><span style="--c:#111">境界候補</span>`;
}

function play(t: number) {
  if (!audioBuf) return;
  actx ??= new AudioContext();
  playing?.stop();
  const src = actx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(actx.destination);
  src.start(0, t);
  playing = src;
}

function runAnalysis() {
  if (!audio16k || !Object.keys(ready).length) return;
  status('解析中…');
  ($('run') as HTMLButtonElement).disabled = true;
  worker.postMessage({ type: 'analyze', id: ++reqId, wave: audio16k.slice(), params: currentParams(), decision: currentDecision() });
}

async function loadFile(f: File) {
  status('デコード中…');
  const ab = await f.arrayBuffer();
  actx ??= new AudioContext();
  audioBuf = await actx.decodeAudioData(ab.slice(0));
  // 16 kHz モノラルへ変換（OfflineAudioContext による再標本化・ダウンミックス）
  const off = new OfflineAudioContext(1, Math.ceil(audioBuf.duration * 16000), 16000);
  const src = off.createBufferSource();
  src.buffer = audioBuf;
  src.connect(off.destination);
  src.start();
  audio16k = (await off.startRendering()).getChannelData(0).slice();
  last = null;
  drawAll();
  renderTables();
  runAnalysis();
}

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'ready') {
    labels = m.labels;
    ready = { fetchMs: m.fetchMs, initMs: m.initMs, warmupMs: m.warmupMs };
    readyInfo = { modelBytes: m.modelBytes, runtimeBytes: m.runtimeBytes, exportReport: m.exportReport };
    renderLegend();
    status(`準備完了（推論方式: ${m.spec}）`);
    ($('run') as HTMLButtonElement).disabled = !audio16k;
    renderMetrics();
    if (audio16k) runAnalysis();
  } else if (m.type === 'result') {
    if (m.id !== reqId) return;
    last = m as ResultMsg;
    status(`完了（境界 ${last.result.boundaries.length} 件）`);
    ($('run') as HTMLButtonElement).disabled = false;
    renderMetrics();
    drawAll();
    renderTables();
    renderDecision();
  } else if (m.type === 'error') {
    status('エラー: ' + m.error.split('\n')[0]);
    console.error(m.error);
    ($('run') as HTMLButtonElement).disabled = false;
  }
};

async function main() {
  models = await fetch('models/index.json').then((r) => r.json());
  const sel = $('model') as HTMLSelectElement;
  sel.innerHTML = models.map((m) => `<option value="${m.name}">${m.label}</option>`).join('');
  applyRecommended();
  sel.onchange = () => {
    applyRecommended();
    initModel();
  };
  ($('backend') as HTMLSelectElement).onchange = initModel;
  ($('method') as HTMLSelectElement).onchange = () => {
    applyRecommended();
    runAnalysis();
  };
  for (const k of PARAM_KEYS) ($(k) as HTMLInputElement).onchange = runAnalysis;
  ($('dec_method') as HTMLSelectElement).onchange = runAnalysis;
  ($('dec_threshold') as HTMLInputElement).onchange = runAnalysis;
  $('reset').onclick = () => {
    applyRecommended();
    runAnalysis();
  };
  $('run').onclick = runAnalysis;
  ($('file') as HTMLInputElement).onchange = (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (f) loadFile(f);
  };
  for (const id of ['wave', 'timeline', 'conf']) {
    $(id).addEventListener('click', (e) => {
      if (!audio16k) return;
      const r = (e.target as HTMLElement).getBoundingClientRect();
      play(((e.clientX - r.left) / r.width) * (audio16k.length / 16000));
    });
  }
  window.addEventListener('resize', drawAll);
  initModel();
  drawAll();
}

main();
