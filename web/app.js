// 画面と対局の進行。ルールは shogi.js、AI は brain.js（Worker）、3D の盤は view3d.js が受け持つ。
import { Position, BLACK, WHITE, OU, HAND, colorOf, typeOf, moveTo, moveFrom, isDrop, isPromotion } from './shogi.js';
import { LEVELS, MAX_PLIES } from './ai.js';
import { pieceSvg, NAMES } from './pieces.js';
import { moveName, kif, lineNames, squareName } from './kifu.js';

const THINK_MS = 3000; // 「最強」の 1 手の時間
const ANALYZE_MS = 500; // 評価値を表示するための読み
const MIN_REPLY_MS = 450; // 弱い段階でも、指した手を目で追えるように待つ
const SAVE_KEY = 'shogi-az-1';
const HAND_ORDER = [6, 5, 4, 3, 2, 1, 0]; // 持ち駒の並べ方: 飛角金銀桂香歩
const SIDE = ['先手', '後手'], MARK = ['▲', '△'];

const $ = (id) => document.getElementById(id);
const boardEl = $('board');

let pos = new Position();
let legal = []; // 今の局面の合法手
let names = []; // 指した手の名前（「▲７六歩」）
let outcome = null; // 終局 {winner: 0/1/null, reason, kif}
let game = { moves: [], human: BLACK, level: 3, declared: null };
let next = { human: BLACK, level: 3 }; // 次の対局の設定
let show = { bar: true, line: false, solid: true, top: false };
let view = null; // 3Dの盤（使えないときは null のまま、平面の盤で遊ぶ）
let flipped = false;
let selected = null; // {sq} か {hand: 持ち駒の番号}
let promoting = null;
let evaluation = null; // 表示している読み {info, ply, analyzed}
let netReady = false;

/* ---------- AI（Worker） ---------- */
let worker = null;
let jobId = 0;
let pending = null; // {id, kind, ply, began}

function ask(kind, extra) {
  if (!worker) {
    worker = new Worker('brain.js', { type: 'module' });
    worker.onmessage = ({ data }) => onWorker(data);
    worker.onerror = (e) => { e.preventDefault?.(); fail('AIを読み込めませんでした'); };
  }
  pending = { id: ++jobId, kind, ply: game.moves.length, began: performance.now() };
  worker.postMessage({ id: pending.id, type: kind, moves: game.moves, ...extra });
}
function cancel() {
  if (!pending) return;
  worker?.postMessage({ type: 'stop' });
  pending = null;
}
function fail(message) {
  pending = null;
  worker?.terminate(); worker = null;
  $('status').textContent = `${message}。ページを読み込み直してください。`;
}
async function onWorker(data) {
  if (data.type === 'ready') {
    netReady = true;
    navigator.serviceWorker?.ready.then((r) => r.active?.postMessage({ type: 'keep', files: data.files })).catch(() => {});
    $('engine').textContent = `AIの計算: ${data.backend === 'webgpu' ? 'GPU（WebGPU）' : 'CPU'}`;
    renderStatus();
    return;
  }
  if (!pending || data.id !== pending.id) return;
  if (data.type === 'error') return fail(data.message);
  const job = pending;
  if (data.type === 'info') { // 「最強」が考えている途中の読み
    evaluation = { ...evaluation, info: data.info, ply: job.ply };
    renderEvaluation();
    return;
  }
  if (job.kind === 'analyze') {
    pending = null;
    evaluation = { ...evaluation, info: data.result, ply: job.ply };
    renderEvaluation();
    proceed();
    return;
  }
  if (data.result.info) { evaluation = { ...evaluation, info: data.result.info, ply: job.ply, analyzed: job.ply }; }
  const rest = MIN_REPLY_MS - (performance.now() - job.began);
  if (rest > 0) await new Promise((r) => setTimeout(r, rest));
  if (pending !== job) return; // 待っている間に「待った」や新しい対局が押された
  pending = null;
  if (data.result.move === 'declare') declare(pos.turn);
  else play(data.result.move);
}

/* ---------- 対局の進行 ---------- */
const humanTurn = () => !outcome && pos.turn === game.human;
const thinking = () => !outcome && !humanTurn();

function rebuild() {
  pos = new Position();
  names = [];
  for (const u of game.moves) {
    const m = pos.parseUsi(u);
    if (!m) throw new Error(`指せない手が記録されています: ${u}`);
    names.push(MARK[pos.turn] + moveName(pos, m, lastTo()));
    pos.push(m);
  }
  update();
}
function lastTo() { const s = pos.stack.at(-1); return s ? moveTo(s.m) : -1; }
function update() {
  legal = pos.legalMoves(true);
  outcome = judge();
}
function judge() {
  if (game.declared !== null) return { winner: game.declared, reason: 'declare', kif: '入玉勝ち' };
  if (!legal.length) return { winner: 1 - pos.turn, reason: 'mate', kif: '詰み' };
  const s = pos.sennichite();
  if (s?.draw) return { winner: null, reason: 'sennichite', kif: '千日手' };
  if (s) return { winner: 1 - s.loser, reason: 'perpetual', kif: '反則負け' };
  if (pos.moveCount >= MAX_PLIES) return { winner: null, reason: 'maxplies', kif: '持将棋' };
  return null;
}
function proceed() {
  if (pending) return;
  if (thinking()) ask('go', { level: game.level, timeMs: THINK_MS });
  else if (!outcome && (show.bar || show.line) && evaluation?.analyzed !== game.moves.length) {
    evaluation = { ...evaluation, analyzed: game.moves.length };
    ask('analyze', { timeMs: ANALYZE_MS });
  }
  renderStatus();
}
function play(usi, dragged = false) {
  const m = legal.find((x) => pos.usi(x) === usi);
  if (!m) return;
  if (pending?.kind === 'analyze') cancel(); // プレイヤーが指したら、表示用の読みはやめて AI の番に移る
  const from = isDrop(m) ? -1 : moveFrom(m), mover = pos.turn;
  names.push(MARK[pos.turn] + moveName(pos, m, lastTo()));
  game.moves.push(usi);
  pos.push(m);
  update();
  selected = null;
  save();
  render();
  if (!dragged && !solid()) slide(from, moveTo(m), mover, isDrop(m) ? moveFrom(m) - 81 : -1);
  proceed();
}
function declare(color) {
  if (pos.turn !== color || !pos.canDeclare()) return;
  cancel();
  game.declared = color;
  outcome = judge();
  save();
  render();
}
function undoTarget() {
  // 自分が最後に指した手の直前まで戻す
  for (let n = game.moves.length - 1; n >= 0; n--) if (n % 2 === game.human) return n;
  return -1;
}
function undo() {
  const n = undoTarget();
  if (n < 0) return;
  cancel();
  closePromotion();
  game.moves.length = n;
  game.declared = null;
  selected = null;
  evaluation = null;
  rebuild();
  save();
  render();
  proceed();
}
function start() {
  cancel();
  closePromotion();
  game = { moves: [], declared: null, ...next };
  flipped = game.human === WHITE;
  selected = null;
  evaluation = null;
  rebuild();
  save();
  render();
  proceed();
}

/* ---------- 保存 ---------- */
function save() {
  try { localStorage.setItem(SAVE_KEY, JSON.stringify({ game, next, show, flipped })); } catch { /* 保存できなくても遊べる */ }
}
function restore() {
  try {
    const s = JSON.parse(localStorage.getItem(SAVE_KEY));
    if (!s) return;
    const setting = (o) => ({ human: o.human === WHITE ? WHITE : BLACK, level: Math.min(5, Math.max(1, o.level | 0)) });
    game = { moves: s.game.moves.map(String), declared: s.game.declared === 0 || s.game.declared === 1 ? s.game.declared : null, ...setting(s.game) };
    rebuild(); // 壊れた記録ならここで例外になる
    next = setting(s.next);
    show = { bar: !!s.show.bar, line: !!s.show.line, solid: s.show.solid !== false, top: !!s.show.top };
    flipped = !!s.flipped;
  } catch {
    game = { moves: [], human: BLACK, level: 3, declared: null }; // 読めない記録は使わない
    rebuild();
  }
}

/* ---------- 盤 ---------- */
/** 画面の左上から右下への順に並べたマス番号 */
const order = () => Array.from({ length: 81 }, (_, i) => {
  const r = (i / 9) | 0, c = i % 9;
  return flipped ? c * 9 + (8 - r) : (8 - c) * 9 + r;
});
const STARS = new Set([20, 23, 47, 50]); // 星（右下の角に点を打つマス。画面上の位置）

function buildBoard() {
  for (let i = 0; i < 81; i++) {
    const b = document.createElement('button');
    b.type = 'button';
    boardEl.append(b);
  }
}
const isMine = (p) => !!p && colorOf(p) === game.human;
const solid = () => !!view && show.solid;
function targetsOf(sel) {
  if (!sel) return new Set();
  return new Set(legal.filter((m) => (sel.hand !== undefined ? isDrop(m) && moveFrom(m) - 81 === sel.hand : !isDrop(m) && moveFrom(m) === sel.sq)).map(moveTo));
}
function lastSquares() {
  const s = pos.stack.at(-1);
  return s ? [isDrop(s.m) ? -1 : moveFrom(s.m), moveTo(s.m)] : [-1, -1];
}
function render() {
  const last = lastSquares(), targets = targetsOf(selected);
  const king = pos.inCheck() && !outcome ? pos.king[pos.turn] : -1;
  order().forEach((sq, i) => {
    const el = boardEl.children[i], p = pos.board[sq];
    el.dataset.sq = sq;
    el.className = [
      'sq', STARS.has(i) && 'star', last.includes(sq) && 'last', selected?.sq === sq && 'selected', sq === king && 'check',
      targets.has(sq) && (p ? 'target take' : 'target'), humanTurn() && isMine(p) && 'mine',
    ].filter(Boolean).join(' ');
    el.innerHTML = (i < 9 ? `<i class="file">${(sq / 9 | 0) + 1}</i>` : '') + (i % 9 === 8 ? `<i class="rank">${'一二三四五六七八九'[sq % 9]}</i>` : '') + (p ? pieceSvg(p) : '');
    el.setAttribute('aria-label', squareName(sq) + (p ? ` ${SIDE[colorOf(p)]}の${NAMES[typeOf(p)]}` : '') + (targets.has(sq) ? ' ここに指せる' : ''));
  });
  view?.sync({ board: pos.board, hands: pos.hands, last, targets, selected, check: king, flipped, human: game.human });
  renderPlayers();
  renderMoves();
  renderStatus();
  renderEvaluation();
  $('undo').disabled = undoTarget() < 0;
  $('copy').disabled = !game.moves.length;
}

/** 平面の盤で、動いた駒を元の場所から滑らせる */
function slide(from, to, color, hand) {
  if (matchMedia('(prefers-reduced-motion:reduce)').matches) return;
  const el = boardEl.querySelector(`[data-sq="${to}"]`), svg = el?.querySelector('svg');
  const src = from >= 0 ? boardEl.querySelector(`[data-sq="${from}"]`) : document.querySelector(`.hand[data-color="${color}"][data-hand="${hand}"]`) ?? $(color === (flipped ? WHITE : BLACK) ? 'bottom' : 'top');
  if (!svg || !src) return;
  const a = src.getBoundingClientRect(), b = el.getBoundingClientRect();
  el.style.zIndex = 2; // 動いている間、ほかのマスの下に隠れないようにする
  svg.animate([{ transform: `translate(${a.x + a.width / 2 - b.x - b.width / 2}px,${a.y + a.height / 2 - b.y - b.height / 2}px)` }, { transform: 'none' }], { duration: 190, easing: 'ease-out' })
    .finished.catch(() => {}).then(() => { el.style.zIndex = ''; });
}

/* ---------- 操作（押して選ぶ・引っぱって動かす・キーボード） ---------- */
function tryMove(sel, to, dragged) {
  const options = legal.filter((m) => moveTo(m) === to && (sel.hand !== undefined ? isDrop(m) && moveFrom(m) - 81 === sel.hand : !isDrop(m) && moveFrom(m) === sel.sq));
  if (!options.length) return false;
  if (options.length > 1) askPromotion(options, dragged); else play(pos.usi(options[0]), dragged);
  return true;
}
function press(sq) {
  if (!humanTurn() || promoting) return;
  if (selected && selected.sq !== sq && tryMove(selected, sq)) return;
  selected = selected?.sq !== sq && isMine(pos.board[sq]) ? { sq } : null;
  render();
}
function pressHand(i) {
  if (!humanTurn() || promoting || !pos.hands[game.human][i]) return;
  selected = selected?.hand === i ? null : { hand: i };
  render();
}
let drag = null;
let swallowClick = false;
const handButton = (e) => e.target.closest?.('.hand.mine');
function startDrag(e) {
  swallowClick = false;
  if (e.button || !humanTurn() || promoting) return;
  const sqEl = e.target.closest('.sq'), handEl = handButton(e);
  if (sqEl && isMine(pos.board[+sqEl.dataset.sq])) drag = { sel: { sq: +sqEl.dataset.sq }, el: sqEl };
  else if (handEl) drag = { sel: { hand: +handEl.dataset.hand }, el: handEl };
  else return;
  Object.assign(drag, { x: e.clientX, y: e.clientY, id: e.pointerId, ghost: null });
}
boardEl.addEventListener('pointerdown', startDrag);
for (const id of ['top', 'bottom']) $(id).addEventListener('pointerdown', startDrag);
addEventListener('pointermove', (e) => {
  if (!drag || e.pointerId !== drag.id) return;
  if (!drag.ghost) {
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 7) return;
    selected = drag.sel;
    render();
    const size = boardEl.querySelector('.sq').getBoundingClientRect().width;
    const p = drag.sel.hand !== undefined ? HAND[drag.sel.hand] | (game.human << 4) : pos.board[drag.sel.sq];
    drag.ghost = document.createElement('div');
    drag.ghost.className = 'ghost';
    drag.ghost.style.width = drag.ghost.style.height = `${size}px`;
    drag.ghost.innerHTML = pieceSvg(p);
    document.body.append(drag.ghost);
    (drag.sel.hand !== undefined ? document.querySelector(`.hand.mine[data-hand="${drag.sel.hand}"]`) : boardEl.querySelector(`[data-sq="${drag.sel.sq}"]`))?.classList.add('lifted');
  }
  const over = squareAt(e);
  for (const el of boardEl.children) el.classList.toggle('over', +el.dataset.sq === over && el.classList.contains('target'));
  drag.ghost.style.transform = `translate(${e.clientX}px,${e.clientY}px) translate(-50%,-50%)`;
});
const squareAt = (e) => { const el = document.elementFromPoint(e.clientX, e.clientY)?.closest?.('.sq'); return el ? +el.dataset.sq : -1; };
function endDrag(e, cancelled) {
  if (!drag || e.pointerId !== drag.id) return;
  const { sel, ghost } = drag;
  drag = null;
  if (!ghost) return; // 動かしていなければ、続く click で処理する
  ghost.remove();
  swallowClick = true;
  const to = cancelled ? -1 : squareAt(e);
  if (to < 0 || to === sel.sq || !humanTurn() || !tryMove(sel, to, true)) { selected = null; render(); }
}
addEventListener('pointerup', (e) => endDrag(e, false));
addEventListener('pointercancel', (e) => endDrag(e, true));
boardEl.addEventListener('click', (e) => {
  if (swallowClick) { swallowClick = false; return; }
  const el = e.target.closest('.sq');
  if (el) press(+el.dataset.sq);
});
for (const id of ['top', 'bottom']) $(id).addEventListener('click', (e) => {
  if (swallowClick) { swallowClick = false; return; }
  const b = handButton(e);
  if (b) pressHand(+b.dataset.hand);
});
boardEl.addEventListener('keydown', (e) => {
  const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -9, ArrowDown: 9 }[e.key];
  if (!step) return;
  const list = [...boardEl.children], i = list.indexOf(document.activeElement);
  if (i < 0) return;
  e.preventDefault();
  const n = i + step;
  if (n >= 0 && n < 81 && (Math.abs(step) === 9 || ((n / 9) | 0) === ((i / 9) | 0))) list[n].focus();
});

function askPromotion(options, dragged) {
  promoting = { options, dragged };
  const box = $('promotion');
  const yes = options.find(isPromotion), no = options.find((m) => !isPromotion(m));
  const p = isDrop(yes) ? 0 : pos.board[moveFrom(yes)];
  box.querySelector('.choices').innerHTML =
    `<button type="button" data-usi="${pos.usi(yes)}">${pieceSvg(p + 8)}<span>成る</span></button>` +
    `<button type="button" data-usi="${pos.usi(no)}">${pieceSvg(p)}<span>成らない</span></button>`;
  box.hidden = false;
  box.querySelector('button').focus();
}
function closePromotion() { promoting = null; $('promotion').hidden = true; }
$('promotion').addEventListener('click', (e) => {
  const usi = e.target.closest('[data-usi]')?.dataset.usi;
  if (usi) { const { dragged } = promoting; closePromotion(); play(usi, dragged); }
  else if (e.target === e.currentTarget || e.target.closest('.cancel')) { closePromotion(); selected = null; render(); }
});
addEventListener('keydown', (e) => { if (e.key === 'Escape' && promoting) { closePromotion(); selected = null; render(); } });

/* ---------- 盤のまわりの表示 ---------- */
function renderPlayers() {
  const draw = (el, color) => {
    const ai = color !== game.human, mine = !ai && humanTurn();
    el.classList.toggle('active', !outcome && pos.turn === color);
    const hands = HAND_ORDER.filter((i) => pos.hands[color][i]).map((i) => {
      const n = pos.hands[color][i];
      return `<button type="button" class="hand${mine ? ' mine' : ''}${!ai && selected?.hand === i ? ' selected' : ''}" data-color="${color}" data-hand="${i}" aria-label="持ち駒の${NAMES[HAND[i]]}${n > 1 ? ` ${n}枚` : ''}"${mine ? '' : ' tabindex="-1"'}>` +
        `${pieceSvg(HAND[i])}${n > 1 ? `<em>${n}</em>` : ''}</button>`;
    }).join('');
    el.innerHTML = `<span class="mark">${MARK[color]}</span><b>${ai ? `AI ${game.level}・${LEVELS[game.level - 1].name}` : 'あなた'}</b><span class="hands">${hands}</span>`;
  };
  draw($('top'), flipped ? BLACK : WHITE);
  draw($('bottom'), flipped ? WHITE : BLACK);
}
function renderStatus() {
  const s = $('status'), you = (c) => (c === game.human ? 'あなた' : 'AI');
  s.classList.toggle('over', !!outcome);
  $('declare').hidden = !(humanTurn() && pos.canDeclare());
  if (outcome) {
    const w = outcome.winner;
    const win = w === null ? '' : w === game.human ? 'あなたの勝ちです！' : 'AIの勝ちです';
    s.textContent = {
      mate: `詰み。${win}`, declare: `${you(w)}が入玉宣言しました。${win}`,
      sennichite: '千日手で引き分けです', perpetual: `連続王手の千日手。${win}`, maxplies: `${MAX_PLIES}手に達したので引き分けです`,
    }[outcome.reason];
  } else if (thinking()) s.textContent = game.level >= 3 && !netReady ? 'AIを読み込んでいます…' : 'AIが考えています…';
  else s.textContent = pos.inCheck() ? '王手されています。あなたの番です' : 'あなたの番です';
}
function renderEvaluation() {
  $('eval').hidden = !show.bar;
  $('line').hidden = !show.line;
  const info = evaluation?.info;
  let black = 0.5, label = '–';
  if (outcome) {
    black = outcome.winner === BLACK ? 1 : outcome.winner === WHITE ? 0 : 0.5;
    label = outcome.winner === null ? '引き分け' : `${SIDE[outcome.winner]}の勝ち`;
  } else if (info) {
    black = evaluation.ply % 2 === 0 ? info.winrate : 1 - info.winrate;
    label = black >= 0.5 ? `先手 ${Math.round(black * 100)}%` : `後手 ${Math.round((1 - black) * 100)}%`;
  }
  $('eval').classList.toggle('flipped', flipped);
  $('fill').style.transform = `scaleX(${black.toFixed(4)})`;
  $('score').textContent = label;
  $('eval').setAttribute('aria-label', `評価値（勝つ見込み） ${label}`);
  let text = '読み筋を計算しています…';
  if (outcome) text = '対局は終わりました';
  else if (info?.pv?.length && evaluation.ply === game.moves.length) text = lineNames(pos, info.pv, lastTo()).join(' ');
  $('line').textContent = text;
}
function renderMoves() {
  const el = $('moves');
  el.innerHTML = names.map((n) => `<li><span>${n}</span></li>`).join('');
  $('empty').hidden = !!names.length;
  el.scrollTop = el.scrollHeight;
}

/* ---------- 棋譜 ---------- */
async function copyKif() {
  const ai = `将棋AI（強さ${game.level}・${LEVELS[game.level - 1].name}）`;
  const text = kif(Position, game.moves, { black: game.human === BLACK ? 'あなた' : ai, white: game.human === BLACK ? ai : 'あなた' },
    outcome ? { text: outcome.kif, winner: outcome.winner } : null);
  let ok = true;
  try { await navigator.clipboard.writeText(text); } catch {
    const t = document.createElement('textarea');
    t.value = text; t.style.cssText = 'position:fixed;opacity:0';
    document.body.append(t); t.select();
    ok = document.execCommand('copy'); t.remove();
  }
  const b = $('copy');
  b.textContent = ok ? 'コピーしました' : 'コピーできません';
  setTimeout(() => { b.textContent = '棋譜をコピー'; }, 1600);
}

/* ---------- 設定 ---------- */
function renderSettings() {
  for (const b of document.querySelectorAll('[data-side]')) b.setAttribute('aria-pressed', String(+b.dataset.side === next.human));
  for (const b of document.querySelectorAll('[data-level]')) b.setAttribute('aria-pressed', String(+b.dataset.level === next.level));
  $('note').textContent = `${LEVELS[next.level - 1].name}：${LEVELS[next.level - 1].note}`;
  $('show-bar').checked = show.bar;
  $('show-line').checked = show.line;
  $('show-solid').checked = show.solid;
  $('show-top').checked = show.top;
  $('top-toggle').hidden = !solid(); // 真上から見るのは3Dの盤のときだけ
  document.body.classList.toggle('g3d', solid());
}
$('levels').innerHTML = LEVELS.map((l, i) => `<button type="button" data-level="${i + 1}" aria-label="強さ${i + 1} ${l.name}">${i + 1}</button>`).join('');
document.querySelector('.setup').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (b?.dataset.side) next.human = +b.dataset.side;
  else if (b?.dataset.level) next.level = +b.dataset.level;
  else return;
  renderSettings();
  save();
});
$('start').addEventListener('click', start);
$('undo').addEventListener('click', undo);
$('declare').addEventListener('click', () => declare(game.human));
$('flip').addEventListener('click', () => { flipped = !flipped; save(); render(); });
$('angle').addEventListener('click', () => view?.reset());
$('copy').addEventListener('click', copyKif);
for (const [id, key] of [['show-bar', 'bar'], ['show-line', 'line']])
  $(id).addEventListener('change', (e) => { show[key] = e.target.checked; save(); renderEvaluation(); proceed(); });
$('show-solid').addEventListener('change', (e) => { show.solid = e.target.checked; save(); renderSettings(); render(); });
$('show-top').addEventListener('change', (e) => { show.top = e.target.checked; save(); view?.setTop(show.top); });

/* ---------- 3Dの盤 ---------- */
// 3D の盤とのやり取りでは、持ち駒を 100 + 持ち駒の番号で表す
const toSel = (src) => (src >= 100 ? { hand: src - 100 } : { sq: src });
async function build3d() {
  try {
    const { create } = await import('./view3d.js');
    view = create($('frame'), {
      pick: (src) => (src >= 100 ? pressHand(src - 100) : press(src)),
      canGrab: (src) => humanTurn() && !promoting && (src >= 100 ? pos.hands[game.human][src - 100] > 0 : isMine(pos.board[src])),
      lift: (src) => { selected = toSel(src); render(); },
      drop: (src, to) => { if (to < 0 || to === src || !humanTurn() || !tryMove(toSel(src), to, true)) { selected = null; render(); } },
      turned: (moved) => { $('angle').disabled = !moved; },
      lost: () => { view = null; $('solid-toggle').hidden = true; renderSettings(); },
    });
    view.setTop(show.top);
    $('solid-toggle').hidden = false;
    renderSettings();
    render();
  } catch (e) { console.warn('3Dの盤は使えません', e); }
}

/* ---------- 開始 ---------- */
buildBoard();
try {
  restore();
  renderSettings();
  render();
  document.body.classList.add('ready');
  build3d();
  proceed();
} catch (e) {
  console.error(e);
  $('status').textContent = '読み込めませんでした。ページを開き直してください。';
}
export { OU };
