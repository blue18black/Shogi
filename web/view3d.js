// 3D の盤。表示と、どこを押したか・どこへ引っぱったかを伝えることだけを受け持つ（ルールと AI は知らない）。
// 押した場所は「マス番号 0〜80」か「100 + 持ち駒の番号」で伝える。
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { HAND, OU, BLACK, colorOf, typeOf } from './shogi.js';
import { KANJI, SCALE } from './pieces.js';

const PI = Math.PI;
const V3 = (x, y, z) => new THREE.Vector3(x, y, z);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const damp = (dt, k) => 1 - Math.exp(-dt * k);
const LITE = matchMedia('(pointer:coarse)').matches;
const CALM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const VIEW = { yaw: 0, el: 1.02 }; // 最初の向き
const LIMIT = { yaw: 0.8, lo: 0.5, hi: PI / 2 - 0.002 };

const D = 1.1; // マスの縦の長さ（将棋盤のマスは少し縦長）
const X = (s) => 4 - ((s / 9) | 0); // 1筋が右（先手から見て）
const Z = (s) => ((s % 9) - 4) * D; // 一段が奥
const STAND = { x: 6.3, z: 2.9, w: 2.3, d: 3.5 }; // 駒台（先手は右手前、後手は左奥）
// 持ち駒の置き場所（駒台の中心から。番号は 歩香桂銀金角飛）: 奥から 飛 角 / 金 銀 / 桂 香 / 歩
const SPOT_OF = { 6: [-0.55, -1.2], 5: [0.55, -1.2], 4: [-0.55, -0.1], 3: [0.55, -0.1], 2: [-0.55, 1.0], 1: [0.55, 1.0], 0: [0, 1.0] };

/* ---------- 絵で作る模様 ---------- */
function canvasTexture(w, h, draw) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  draw(c.getContext('2d'));
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}
function grain(x, w, h, n, dark, light, strength) {
  for (let i = 0; i < n; i++) {
    const y = Math.random() * h, a = Math.random() * h * 0.02, p = Math.random() * 6;
    x.strokeStyle = Math.random() < 0.5 ? dark : light;
    x.globalAlpha = strength * (0.4 + Math.random());
    x.lineWidth = 0.5 + Math.random() * h * 0.006;
    x.beginPath();
    for (let k = 0; k <= 24; k++) x.lineTo((k / 24) * w, y + Math.sin((k / 24) * PI * 2 + p) * a);
    x.stroke();
  }
  x.globalAlpha = 1;
}
const MINCHO = '"Yu Mincho","Hiragino Mincho ProN","Noto Serif JP",serif';
const label = (text, color = '#3b2410') => canvasTexture(128, 128, (x) => {
  x.fillStyle = color; x.font = `700 84px ${MINCHO}`;
  x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(text, 64, 70);
});

/* ---------- 駒の形: 五角形に厚みを付け、先の方を薄くする（実物の駒と同じくさび形） ---------- */
function pieceGeometry(t) {
  const s = SCALE[t], w = 0.86 * s, h = 0.98 * s, T = 0.26 * s;
  const shape = new THREE.Shape();
  shape.moveTo(0, h / 2); shape.lineTo(w * 0.4, h * 0.3); shape.lineTo(w / 2, -h / 2); shape.lineTo(-w / 2, -h / 2); shape.lineTo(-w * 0.4, h * 0.3); shape.closePath();
  const g = new THREE.ExtrudeGeometry(shape, { depth: T, bevelEnabled: true, bevelThickness: 0.018, bevelSize: 0.018, bevelSegments: 2, curveSegments: 1 });
  g.rotateX(-PI / 2); // 形の上（とがった方）が奥（-z）、厚みが上（+y）
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i), z = p.getZ(i);
    if (y > 0.001) p.setY(i, y * (0.62 + 0.38 * clamp((z + h / 2) / h, 0, 1))); // 手前（底辺）が厚く、先が薄い
  }
  g.computeVertexNormals();
  g.translate(0, 0.018, -0.067 * h); // 五角形の重心（形の中心より底辺寄り）をマスの中心に合わせる
  return { g, w, h };
}
/** 駒の表の文字（駒の形の大きさに合わせて、上の面に貼る） */
function faceTexture(t, w, h, king) {
  const W = 512, H = Math.round((512 * h) / w);
  const tex = canvasTexture(W, H, (x) => {
    x.fillStyle = '#ecca8c'; x.fillRect(0, 0, W, H);
    grain(x, W, H, 10, '#b88a4a', '#f6dfaa', 0.2);
    // 光が当たっても薄く見えないよう、濃い色で太く書く（縁取りで線を太らせる）
    x.fillStyle = x.strokeStyle = t > OU ? '#a8140a' : '#000';
    x.lineWidth = W * 0.022; x.lineJoin = 'round';
    x.font = `900 ${Math.round(W * 0.62)}px ${MINCHO}`;
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.strokeText(king ?? KANJI[t], W / 2, H * 0.57);
    x.fillText(king ?? KANJI[t], W / 2, H * 0.57);
  });
  // ExtrudeGeometry の表の面の UV は形の座標そのまま（-w/2..w/2, -h/2..h/2）なので、0..1 に合わせる
  tex.repeat.set(1 / w, 1 / h); tex.offset.set(0.5, 0.5); tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

/** frame の中に3Dの盤を作る。cb: pick(場所) drop(元,先) canGrab(場所) lift(場所) turned(向きが変わっているか) lost() */
export function create(frame, cb) {
  const R = new THREE.WebGLRenderer({ antialias: true, alpha: true }), cv = R.domElement;
  cv.id = 'view3d'; cv.ariaHidden = 'true';
  cv.style.display = ''; // three.js が付ける display:block を外し、平面の盤への切り替えを CSS に任せる
  frame.append(cv);
  R.setPixelRatio(Math.min(devicePixelRatio, 2));
  R.toneMapping = THREE.NeutralToneMapping;
  R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(28, 1, 0.1, 100);
  const pm = new THREE.PMREMGenerator(R);
  scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.45; pm.dispose();
  const sun = new THREE.DirectionalLight(0xfff0dc, 1.8);
  sun.castShadow = true; sun.shadow.mapSize.setScalar(LITE ? 1024 : 2048);
  sun.shadow.radius = 4; sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02;
  Object.assign(sun.shadow.camera, { left: -10, right: 10, top: 10, bottom: -10, near: 1, far: 40 });
  scene.add(sun, sun.target, new THREE.HemisphereLight(0xffffff, 0x8a7a68, 0.3));

  /* カメラ: 盤と駒台が全部入る、一番近い所に置く */
  const points = [];
  for (const x of [-4.95, 4.95]) for (const z of [-5.4, 5.4]) points.push(V3(x, -1.25, z), V3(x, 0.05, z));
  for (const sx of [1, -1]) for (const dx of [-1, 1]) for (const dz of [-1, 1]) points.push(V3(sx * (STAND.x + (dx * STAND.w) / 2), 0.1, sx * (STAND.z + (dz * STAND.d) / 2)));
  const center = V3(0, 0, 0), cur = { ...VIEW }, goal = { ...VIEW };
  let base = 0, dirty = 2, last = performance.now(), overhead = false; // 真上から見るか
  const wake = () => { dirty = 2; };
  function aim() {
    const dir = V3(Math.sin(cur.yaw) * Math.cos(cur.el), Math.sin(cur.el), Math.cos(cur.yaw) * Math.cos(cur.el)), t = Math.tan((14 * PI) / 180);
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(-cur.el, cur.yaw, 0, 'YXZ')), inv = q.clone().invert();
    // 上下左右の余白が同じになるよう、見る中心もずらす
    const local = points.map((p) => p.clone().sub(center).applyQuaternion(inv));
    let d = 0, sx = 0, sy = 0;
    for (let n = 0; n < 6; n++) {
      d = 0;
      for (const v of local) d = Math.max(d, v.z + Math.abs(v.y - sy) / t, v.z + Math.abs(v.x - sx) / (t * camera.aspect));
      const ys = local.map((v) => (v.y - sy) / (d - v.z)), xs = local.map((v) => (v.x - sx) / (d - v.z));
      sy += ((Math.max(...ys) + Math.min(...ys)) / 2) * d; sx += ((Math.max(...xs) + Math.min(...xs)) / 2) * d;
    }
    camera.quaternion.copy(q);
    camera.position.copy(center).addScaledVector(dir, d * 1.015).add(V3(sx, sy, 0).applyQuaternion(q));
    camera.updateMatrixWorld();
    sun.position.set(-7, 14, -5).applyAxisAngle(V3(0, 1, 0), cur.yaw); // 光は、いつも見ている側の左奥から
  }
  const size = () => {
    const w = frame.clientWidth, h = frame.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h; camera.updateProjectionMatrix();
    R.setSize(w, h, false); aim(); wake();
  };
  new ResizeObserver(size).observe(frame);

  /* 盤（榧の盤のような明るい木目に、黒い線） */
  const mesh = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); o.castShadow = o.receiveShadow = true; scene.add(o); return o; };
  const BW = 9.7, BD = 9 * D + 0.8;
  const N = LITE ? 1024 : 2048, NH = Math.round((N * BD) / BW);
  const top = canvasTexture(N, NH, (x) => {
    x.fillStyle = '#e0b670'; x.fillRect(0, 0, N, NH);
    grain(x, N, NH, 90, '#b5853f', '#f2d398', 0.22);
    const u = N / BW, ox = (BW / 2 - 4.5) * u, oz = (BD / 2 - 4.5 * D) * u;
    x.strokeStyle = '#2a1a0c'; x.lineWidth = Math.max(2, N / 700);
    for (let i = 0; i <= 9; i++) {
      x.beginPath(); x.moveTo(ox + i * u, oz); x.lineTo(ox + i * u, oz + 9 * D * u); x.stroke();
      x.beginPath(); x.moveTo(ox, oz + i * D * u); x.lineTo(ox + 9 * u, oz + i * D * u); x.stroke();
    }
    x.fillStyle = '#2a1a0c';
    for (const [i, j] of [[3, 3], [6, 3], [3, 6], [6, 6]]) { x.beginPath(); x.arc(ox + i * u, oz + j * D * u, N / 260, 0, PI * 2); x.fill(); }
  });
  const side = new THREE.MeshStandardMaterial({ roughness: 0.55, map: canvasTexture(512, 128, (x) => { x.fillStyle = '#cf9f58'; x.fillRect(0, 0, 512, 128); grain(x, 512, 128, 50, '#9a6a2c', '#e8bf7c', 0.25); }) });
  const boardMats = [side, side, new THREE.MeshStandardMaterial({ map: top, roughness: 0.6 }), side, side, side];
  mesh(new THREE.BoxGeometry(BW, 1.2, BD), boardMats, 0, -0.6);
  for (const [x, z] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) mesh(new THREE.CylinderGeometry(0.55, 0.42, 0.5, 20), side, x * 3.6, -1.45, z * 4); // 脚
  mesh(new THREE.PlaneGeometry(60, 60).rotateX(-PI / 2), new THREE.ShadowMaterial({ opacity: 0.3 }), 0, -1.7).castShadow = false;
  // 駒台
  const standMat = new THREE.MeshStandardMaterial({ roughness: 0.5, color: 0xb98a4c, map: side.map });
  for (const sx of [1, -1]) {
    mesh(new RoundedBoxGeometry(STAND.w, 0.16, STAND.d, 3, 0.05), standMat, sx * STAND.x, -0.08, sx * STAND.z);
    mesh(new THREE.CylinderGeometry(0.22, 0.3, 1.45, 16), standMat, sx * STAND.x, -0.88, sx * STAND.z);
  }

  // マスの名前（筋の数字と段の漢数字）。手前から読めるように、先手側用と後手側用を作って切り替える
  const names = [0, 1].map((gote) => {
    const g = new THREE.Group();
    const add = (text, x, z) => {
      const o = new THREE.Mesh(new THREE.PlaneGeometry(0.34, 0.34).rotateX(-PI / 2), new THREE.MeshBasicMaterial({ map: label(text), transparent: true, toneMapped: false }));
      o.position.set(x, 0.004, z); g.add(o);
    };
    for (let i = 0; i < 9; i++) {
      add('９８７６５４３２１'[i], i - 4, -BD / 2 + 0.2);
      add('一二三四五六七八九'[i], BW / 2 - 0.2, (i - 4) * D);
    }
    g.rotation.y = gote * PI; g.visible = !gote; scene.add(g);
    return g;
  });

  /* マスの印 */
  const mark = (g, color, opacity, y) => {
    const m = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, toneMapped: false });
    const o = new THREE.Mesh(g, m); o.position.y = y; o.visible = false; scene.add(o); return o;
  };
  const put = (o, s) => { o.visible = s >= 0; if (s >= 0) { o.position.x = X(s); o.position.z = Z(s); } };
  const square = new THREE.PlaneGeometry(0.97, D - 0.03).rotateX(-PI / 2);
  const lastMarks = [0, 1].map(() => mark(square, 0xf0c22e, 0.45, 0.003));
  const chosen = mark(square, 0xf0982a, 0.7, 0.005), danger = mark(square, 0xe0341f, 0.65, 0.005);
  const over = mark(new THREE.RingGeometry(0.58, 0.66, 4, 1, PI / 4).rotateX(-PI / 2).scale(1, 1, D), 0xffffff, 0.95, 0.01);
  const dotG = new THREE.CircleGeometry(0.13, 28).rotateX(-PI / 2), ringG = new THREE.RingGeometry(0.4, 0.48, 40).rotateX(-PI / 2);
  const dots = Array.from({ length: 81 }, (_, s) => { const o = mark(dotG, 0x3b2208, 0.5, 0.007); put(o, s); o.visible = false; return o; });

  /* 駒 */
  const SHAPE = {}, FACE = {};
  const woodSide = new THREE.MeshStandardMaterial({ color: 0xe2bd7f, roughness: 0.45 });
  const shapeOf = (t) => (SHAPE[t] ??= pieceGeometry(t));
  const faceOf = (t, king) => (FACE[king ?? t] ??= new THREE.MeshStandardMaterial({ map: faceTexture(t, shapeOf(t).w, shapeOf(t).h, king), roughness: 0.7, envMapIntensity: 0.6 })); // てかりで文字が白っぽくならないよう、つやを抑える
  function man(p, x, z) {
    const t = typeOf(p), king = t === OU && colorOf(p) !== BLACK ? '王' : null;
    const o = mesh(shapeOf(t).g, [faceOf(t, king), woodSide], x, 0, z); // 表と裏の面 / 側面
    o.rotation.y = colorOf(p) === BLACK ? 0 : PI;
    return o;
  }
  let men = new Map(); // マス → {o, p, s, move}
  const going = [];
  let info = null, hover = -1, held = null;
  const settle = (m, s, drop = false) => { // いまの位置から s へ動かす
    const from = drop ? V3(X(s), 1.1, Z(s)) : m.o.position.clone(), far = Math.hypot(X(s) - from.x, Z(s) - from.z);
    if (drop) m.o.position.copy(from);
    m.s = s;
    m.move = CALM ? null : { from, t: 0, time: 0.18 + far * 0.03, lift: from.y > 0.05 ? 0 : typeOf(m.p) === 3 ? 0.9 : 0.15 };
    if (CALM) m.o.position.set(X(s), 0, Z(s));
    return m.move?.time ?? 0;
  };

  /* 持ち駒（駒台の上。2 枚以上は数を添える） */
  let stands = []; // {o, src, color, i, count}
  const counts = new Map();
  const countTex = (n) => (counts.get(n) ?? counts.set(n, canvasTexture(128, 128, (x) => {
    x.fillStyle = '#4a2a10'; x.beginPath(); x.arc(64, 64, 62, 0, PI * 2); x.fill();
    x.fillStyle = '#fbf1dc'; x.font = '700 80px system-ui,sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(String(n), 64, 70);
  })).get(n));
  function syncHands(hands, human, sel) {
    for (const h of stands) { h.o.removeFromParent(); h.tag?.removeFromParent(); }
    stands = [];
    for (const c of [0, 1]) for (let i = 0; i < 7; i++) {
      const n = hands[c][i];
      if (!n) continue;
      const sx = c === BLACK ? 1 : -1, [dx, dz] = SPOT_OF[i];
      const x = sx * (STAND.x + dx), z = sx * (STAND.z + dz);
      const o = man(HAND[i] | (c << 4), x, z);
      o.position.y = 0.002 + (c === human && sel?.hand === i ? 0.18 : 0);
      let tag = null;
      if (n > 1) {
        tag = new THREE.Mesh(new THREE.CircleGeometry(0.2, 24).rotateX(-PI / 2), new THREE.MeshBasicMaterial({ map: countTex(n), toneMapped: false }));
        tag.position.set(x + sx * 0.42, 0.06, z + sx * 0.34); tag.rotation.y = c === BLACK ? 0 : PI;
        scene.add(tag);
      }
      stands.push({ o, tag, src: c === human ? 100 + i : -1, color: c, i });
    }
  }

  function step(dt) {
    let busy = false;
    for (const m of men.values()) {
      if (m === held?.man || !m.move) continue;
      busy = true;
      const v = m.move; v.t = Math.min(1, v.t + dt / v.time);
      const e = v.t * v.t * (3 - 2 * v.t);
      m.o.position.set(v.from.x + (X(m.s) - v.from.x) * e, v.from.y * (1 - e) + Math.sin(v.t * PI) * v.lift, v.from.z + (Z(m.s) - v.from.z) * e);
      if (v.t >= 1) m.move = null;
    }
    for (let i = going.length - 1; i >= 0; i--) {
      const g = going[i]; busy = true;
      if ((g.wait -= dt) > 0) continue;
      g.k -= dt * 7;
      if (g.k <= 0) { g.o.removeFromParent(); going.splice(i, 1); } else { g.o.scale.setScalar(g.k); g.o.position.y = (1 - g.k) * 0.5; }
    }
    if (held) {
      const p = held.o.position, k = CALM ? 1 : damp(dt, 26), dx = held.x - p.x, dz = held.z - p.z, dy = 0.4 - p.y;
      p.x += dx * k; p.z += dz * k; p.y += dy * k;
      if (Math.abs(dx) + Math.abs(dz) + Math.abs(dy) > 0.002) busy = true;
    }
    const target = held ? held.over : hover;
    put(over, info && info.targets.has(target) ? target : -1);
    cv.style.cursor = held ? 'grabbing' : info && (info.targets.has(hover) || (hover >= 0 && cb.canGrab(hover))) ? 'pointer' : 'default';
    return busy;
  }

  /* 押した場所 → マスか持ち駒 */
  const ray = new THREE.Raycaster(), floor = new THREE.Plane(V3(0, 1, 0), 0);
  const cast = (e) => { const b = cv.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, 1 - ((e.clientY - b.top) / b.height) * 2), camera); };
  const onFloor = () => ray.ray.intersectPlane(floor, V3(0, 0, 0));
  const ground = () => {
    const h = onFloor(); if (!h) return -1;
    const f = Math.round(4 - h.x), r = Math.round(h.z / D + 4);
    return Math.abs(4 - f - h.x) <= 0.5 && f >= 0 && f < 9 && r >= 0 && r < 9 ? f * 9 + r : -1;
  };
  function find(e) {
    cast(e);
    const hand = ray.intersectObjects(stands.filter((h) => h.src >= 0).map((h) => h.o), false)[0];
    if (hand) return stands.find((h) => h.o === hand.object).src;
    const list = [...men.values()], hit = ray.intersectObjects(list.map((m) => m.o), false)[0];
    const s = hit ? list.find((m) => m.o === hit.object).s : -1, g = ground();
    if (!info) return -1;
    if (info.targets.has(s)) return s;
    if (info.targets.has(g)) return g;
    return s >= 0 && (cb.canGrab(s) || !cb.canGrab(g)) ? s : g;
  }
  let drag = null;
  cv.addEventListener('pointerdown', (e) => {
    if (e.button || drag) return;
    const s = find(e), target = info?.targets.has(s);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, yaw: goal.yaw, el: goal.el, s, grab: !target && s >= 0 && cb.canGrab(s), on: false };
    if (e.pointerType !== 'touch' || drag.grab) cv.setPointerCapture(e.pointerId);
  });
  cv.addEventListener('pointermove', (e) => {
    if (drag?.id === e.pointerId) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.on && Math.hypot(dx, dy) > 8) {
        drag.on = true; hover = -1;
        if (drag.grab && cb.canGrab(drag.s)) {
          const o = drag.s >= 100 ? stands.find((h) => h.src === drag.s)?.o : men.get(drag.s)?.o;
          if (o) { held = { o, man: men.get(drag.s), src: drag.s, x: o.position.x, z: o.position.z, over: -1 }; if (held.man) held.man.move = null; cb.lift(drag.s); }
        }
      }
      if (!drag.on) return;
      if (held) { cast(e); const h = onFloor(); if (h) { held.x = clamp(h.x, -8, 8); held.z = clamp(h.z, -6, 6); } held.over = ground(); }
      else if (!drag.grab && !overhead) { // 真上から見ているときは向きを変えない
        goal.yaw = base + clamp(drag.yaw - base - dx * 0.006, -LIMIT.yaw, LIMIT.yaw);
        if (e.pointerType !== 'touch') goal.el = clamp(drag.el + dy * 0.006, LIMIT.lo, LIMIT.hi);
        cb.turned(true);
      }
      wake();
    } else if (e.pointerType === 'mouse') { hover = find(e); wake(); }
  });
  function letGo(drop) {
    const h = held; held = null; wake();
    if (!h) return;
    if (h.man && men.get(h.man.s) === h.man) settle(h.man, h.man.s); // 指せなければ元のマスへ戻る。指せたら sync が行き先を変える
    cb.drop(h.src, drop ? h.over : -1);
    if (!h.man && info) syncHands(info.hands, info.human, info.selected); // 持ち駒は駒台に戻す（指せたら sync で消える）
  }
  cv.addEventListener('pointerup', (e) => {
    if (drag?.id !== e.pointerId) return;
    const d = drag; drag = null;
    if (held) letGo(true); else if (!d.on && d.s >= 0) cb.pick(d.s);
  });
  cv.addEventListener('pointercancel', (e) => { if (drag?.id === e.pointerId) { drag = null; letGo(false); } });
  cv.addEventListener('pointerleave', () => { hover = -1; wake(); });
  cv.addEventListener('touchmove', (e) => { if (drag?.grab && e.cancelable) e.preventDefault(); }, { passive: false }); // 駒を引っぱっている間だけ、ページが動かないようにする
  cv.addEventListener('webglcontextlost', () => { R.setAnimationLoop(null); cv.remove(); cb.lost(); });

  size(); aim();
  R.setAnimationLoop((now) => {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    if (dt <= 0 || !cv.clientWidth) return;
    if (Math.abs(goal.yaw - cur.yaw) + Math.abs(goal.el - cur.el) > 1e-4) {
      const k = CALM ? 1 : damp(dt, 8);
      cur.yaw += (goal.yaw - cur.yaw) * k; cur.el += (goal.el - cur.el) * k;
      aim(); wake();
    }
    if (dirty > 0) { if (step(dt)) wake(); R.render(scene, camera); dirty--; }
  });

  /** 最初の視点に戻す（真上から見る設定なら真上）。 */
  function reset() { goal.yaw = base; goal.el = overhead ? LIMIT.hi : VIEW.el; cb.turned(false); wake(); }

  return {
    camera, goal, wake, reset,
    /** 真上から見るかどうか */
    setTop(on) { overhead = !!on; reset(); },
    /** 局面に合わせる。next: {board, hands, last:[元,先], targets:Set, selected, check, flipped, human} */
    sync(next) {
      const turned = !info || info.flipped !== next.flipped;
      info = { ...next, board: Array.from(next.board), hands: [Array.from(next.hands[0]), Array.from(next.hands[1])] };
      if (turned) {
        base = next.flipped ? PI : 0;
        reset();
        names.forEach((g, i) => { g.visible = i === +next.flipped; });
        if (men.size === 0) { Object.assign(cur, goal); aim(); }
      }
      // 前の局面との違いから、動いた駒・取られた駒・新しく現れた駒を見つける
      const old = men, now = new Map(), free = [];
      for (const [s, m] of old) if (info.board[s] === m.p) now.set(s, m); else free.push(m);
      let wait = 0;
      const need = info.board.map((p, s) => ({ p, s })).filter(({ p, s }) => p && !now.has(s));
      const take = (test) => { const i = free.findIndex(test); return i < 0 ? null : free.splice(i, 1)[0]; };
      for (const { p, s } of need) {
        let m = (s === next.last[1] && take((f) => f.p === p && f.s === next.last[0])) || (next.last[0] >= 0 && take((f) => f.p === p));
        if (m) wait = Math.max(wait, settle(m, s));
        else if (s === next.last[1] && next.last[0] >= 0 && (m = take((f) => f.s === next.last[0]))) { // 成った駒
          const { x, z } = m.o.position; m.o.removeFromParent();
          m = { o: man(p, x, z), p, s, move: null }; wait = Math.max(wait, settle(m, s));
        } else {
          m = { o: man(p, X(s), Z(s)), p, s, move: null };
          if (s === next.last[1] && next.last[0] < 0) settle(m, s, true); // 打った駒は上から置く
        }
        now.set(s, m);
      }
      if (held?.man && !now.has(held.man.s)) held = null;
      for (const m of free) going.push({ o: m.o, k: CALM ? 0 : 1, wait: wait * 0.7 });
      men = now;
      if (!held || held.man) syncHands(info.hands, next.human, next.selected);
      put(lastMarks[0], next.last[0]); put(lastMarks[1], next.last[1]);
      put(chosen, next.selected?.sq ?? -1); put(danger, next.check);
      dots.forEach((o, s) => { o.visible = next.targets.has(s); o.geometry = info.board[s] ? ringG : dotG; });
      wake();
    },
  };
}

