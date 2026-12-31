// アイコンとリンクの絵を、3Dの盤から撮る。npm start でサーバーを動かしてから node tools/icons.mjs [出力先]
// 使うもの: puppeteer-core（npm i -D puppeteer-core）と、入っている Chrome
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
const out = process.argv[2] || new URL('../images/', import.meta.url).pathname.replace(/^\/(\w:)/, '$1');
const URL0 = process.env.URL || 'http://localhost:8080/';
fs.mkdirSync(out + 'app', { recursive: true });
const b = await puppeteer.launch({ executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: 'new', args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist'] });
const p = await b.newPage();
await p.setRequestInterception(true);
p.on('request', async (q) => {
  if (q.url().endsWith('/app.js')) { const r = await fetch(q.url()); q.respond({ status: 200, contentType: 'text/javascript', body: (await r.text()) + '\nwindow.__v = () => view;' }); }
  else if (q.url().endsWith('/sw.js')) q.respond({ status: 404, body: '' });
  else q.continue();
});
p.on('pageerror', (e) => console.log('[pageerror]', e.message));
await p.setViewport({ width: 1024, height: 1024 });
const moves = '7g7f 8c8d 2g2f 8d8e 8h7g 3c3d 7i6h 4a3b 3i4h 7a6b 5i5h 8e8f 8g8f 8b8f P*8g 8f8b 2f2e 2b7g+ 6h7g B*4e'.split(' ');
await p.evaluateOnNewDocument((moves) => localStorage.setItem('shogi-az-1', JSON.stringify({ game: { moves, human: 0, level: 3, declared: null }, next: { human: 0, level: 3 }, show: { bar: false, line: false, solid: true }, flipped: false })), moves);
await p.goto(URL0, { waitUntil: 'networkidle0' });
await p.waitForSelector('body.g3d');
await p.addStyleTag({ content: '#frame{position:fixed!important;inset:0;width:100vw!important;height:100vh!important;aspect-ratio:auto!important;z-index:5;border-radius:0}body>*:not(main){visibility:hidden}main>*:not(.play){visibility:hidden}.play>*:not(#frame){visibility:hidden}html,body{background:#2b2420!important}' });
const LOOK = {
  icon: { pos: [0.75, 2.05, 5.35], at: [0.05, 0.12, 3.05], fov: 26 },
  round: { pos: [0.95, 2.6, 6.6], at: [0.05, 0.12, 2.95], fov: 26 },
  share: { pos: [0.4, 11.2, 13.4], at: [0.4, -0.4, -3.0], fov: 33 },
};
const shot = async (k, w, h) => {
  await p.setViewport({ width: w, height: h });
  await new Promise((r) => setTimeout(r, 700));
  await p.evaluate((l) => { const v = __v(), c = v.camera; c.position.set(...l.pos); c.fov = l.fov; c.aspect = innerWidth / innerHeight; c.lookAt(...l.at); c.updateProjectionMatrix(); c.updateMatrixWorld(); v.wake(); }, LOOK[k]);
  await new Promise((r) => setTimeout(r, 600));
};
const small = async (png, z) => {
  const q = await b.newPage();
  const d = await q.evaluate(async (s, z) => { const i = new Image(); i.src = 'data:image/png;base64,' + s; await i.decode(); const c = document.createElement('canvas'); c.width = c.height = z; const x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(i, 0, 0, z, z); return c.toDataURL('image/png').split(',')[1]; }, png.toString('base64'), z);
  await q.close(); return Buffer.from(d, 'base64');
};
await shot('icon', 1024, 1024);
let png = await p.screenshot();
for (const [f, z] of [['192', 192], ['512', 512], ['apple', 180]]) fs.writeFileSync(out + `app/${f}.png`, await small(png, z));
await shot('round', 1024, 1024);
fs.writeFileSync(out + 'app/round.png', await small(await p.screenshot(), 512));
await shot('share', 1200, 630);
await p.evaluate(() => {
  const d = document.createElement('div');
  d.style.cssText = 'position:fixed;left:0;right:0;top:22px;text-align:center;z-index:99;font:900 86px/1.15 "Yu Mincho","Hiragino Mincho ProN",serif;color:#fff3dc;-webkit-text-stroke:16px #2b1a0e;paint-order:stroke fill;visibility:visible';
  d.innerHTML = '<div>将棋 3D</div><div style="font:700 34px/1.3 system-ui,\'Yu Gothic UI\',sans-serif;-webkit-text-stroke-width:9px;color:#fff;margin-top:4px">自己対局で学習した AI と対戦</div>';
  document.body.append(d);
});
await new Promise((r) => setTimeout(r, 200));
await p.screenshot({ path: out + 'share.jpg', type: 'jpeg', quality: 88 });
await b.close();
