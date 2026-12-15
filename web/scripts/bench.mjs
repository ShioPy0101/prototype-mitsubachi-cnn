/**
 * ヘッドレス Chromium でブラウザベンチマーク（bench.html）を実行し、結果を JSON で保存する。
 *   node scripts/bench.mjs --out ../reports/browser/bench_cpu.json [--models a,b] [--backends ...] [--webgpu swiftshader]
 * 事前に `npx vite build` が必要。CHROME 環境変数で Chromium の実行ファイルを指定できる。
 */
import { preview } from 'vite';
import { chromium } from 'playwright';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';

const arg = (k, d) => {
  const i = process.argv.indexOf(`--${k}`);
  return i > 0 ? process.argv[i + 1] : d;
};
const out = arg('out', '../reports/browser/bench.json');
const webgpu = arg('webgpu', '');

const server = await preview({ preview: { port: 4179, strictPort: true }, logLevel: 'warn' });
const args = ['--enable-blink-features=ForceEagerMeasureMemory', '--enable-precise-memory-info'];
if (webgpu) args.push('--enable-unsafe-webgpu', ...(webgpu === 'swiftshader' ? ['--use-webgpu-adapter=swiftshader'] : []));
const browser = await chromium.launch({ headless: true, args, executablePath: process.env.CHROME || undefined });

// モデル × 方式ごとに新しいブラウザコンテキスト（キャッシュ・メモリを共有しない）で計測し、初回ロードの初期化時間・転送量・メモリを得る
async function runPage(query) {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  page.on('console', (m) => process.stderr.write(`[page] ${m.text().slice(0, 300)}\n`));
  await page.goto(`http://localhost:4179/bench.html?${query}`);
  await page.waitForFunction(() => window.__benchResult, null, { timeout: 30 * 60 * 1000, polling: 500 });
  const r = await page.evaluate(() => window.__benchResult);
  await ctx.close();
  return r;
}

let models = arg('models') ? arg('models').split(',') : null;
if (!models) {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  await page.goto('http://localhost:4179/models/index.json');
  models = JSON.parse(await page.evaluate(() => document.body.innerText)).map((m) => m.name);
  await ctx.close();
}
const backends = (arg('backends') ?? 'wasmsimd-int8,wasm-int8,lidw-int8,ort-wasm-int8,ort-wasm-fp32,ort-webgpu-fp32').split(',');
const res = { env: null, results: [] };
for (const m of models) {
  for (const b of backends) {
    const r = await runPage(new URLSearchParams({ auto: '1', models: m, backends: b }).toString());
    res.env ??= r.env;
    res.results.push(...r.results);
    const x = r.results[0];
    console.log(m, b, x.error ? `ERROR ${x.error}` : `init=${x.init_ms.toFixed(0)}ms single=${x.single_window_ms.toFixed(2)}ms`);
  }
}
res.env.chromium = browser.version();
res.env.flags = args;
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify(res, null, 1));
console.log(`saved ${out} (${res.results.length} results)`);
await browser.close();
server.httpServer.close();
