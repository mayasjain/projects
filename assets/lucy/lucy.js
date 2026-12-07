// Lucy, the owl robot from KA:IGNITE 2026, as a live 3D model.
// The model is the team's Fusion CAD (Iteration 2). The head and wings run a JavaScript port of
// the robot's own motion engine (servos/Servos.py): quintic strokes, mood choreography and the
// person-following controller with its alpha-beta filter and live camera-delay estimate. The eyes
// are drawn with the same geometry as the robot's TFT renderer (eyes/render.py).
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// ------------------------------------------------------------ constants from servos/Servos.py --
const WING_MIN = -10, WING_MAX = 24, NECK_LIMIT = 45;
const FOLLOW_MAX_SPEED = 120, FOLLOW_RETURN_SPEED = 30, FOLLOW_DEADBAND = 0.04;
const FOLLOW_LATENCY = 0.18, FOLLOW_LEAD = 0.15, FOLLOW_HOLD_S = 0.4, FOLLOW_LOST_S = 2.0;
const FOLLOW_ACC = 1200, FOLLOW_MIN_T = 0.45, FOLLOW_REPLAN_DEG = 1.5, FOLLOW_RATE_HEAD_SPEED = 40;
const LATENCY_CANDIDATES = Array.from({ length: 10 }, (_, i) => Math.round((0.06 + 0.03 * i) * 100) / 100);
const LATENCY_MEMORY = 0.99, FILTER_ALPHA = 0.35, FILTER_BETA = 0.06, JUMP_DEG = 6;
const GESTURE_NECK_MIN_S = 0.6, GESTURE_NECK_SCALE = 0.6, GESTURE_RECENTRE_S = 0.5;
const GESTURE_REPEAT_S = [2, 4], GESTURE_IN_VIEW_DEG = 8, HALF_FOV = 34.5;
const MOOD_NECK = { happy: [0.9, 0.42], angry: [0.45, 0.5] };
const WATCH_UP_S = 0.3, WATCH_DOWN_S = 0.26, WING_BOUNCE = 2.5, NECK_BOUNCE = 0;
const MOOD_BOUNCE = { angry: 1.6, happy: 1.3, sad: 0.4 };
const SETTLE_S = 0.2, TICK = 0.01, WING_SPEED = 1.5, WING_VMAX = 450, NECK_VMAX = 300;
const TEMPO = 0.5, SAD_TEMPO = 1.0, PEAK_SMOOTH = 1.875;
// the simulated camera: what the OAK-D Lite delivered on the robot
const CAMERA_HZ = 12.7, CAMERA_DELAY = 0.21, CAMERA_NOISE = 0.012;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const rand = (a, b) => a + Math.random() * (b - a);
const pick = (xs) => xs[Math.floor(Math.random() * xs.length)];
const wingAt = (f) => WING_MIN + f * (WING_MAX - WING_MIN);

// ------------------------------------------------------------------------------- motion --
class Quintic {
  // A fifth-degree polynomial from (p0, v0, a0) to (p1, v1, a1) in T seconds: continuous up to
  // acceleration, so a path that replaces another mid-way joins it without a kink or a jolt.
  constructor(start, p0, v0, a0, p1, v1, T, a1 = 0) {
    T = Math.max(T, 1e-3);
    const h = p1 - p0, T2 = T * T;
    Object.assign(this, { start, T, p1, v1, a1 });
    this.c = [p0, v0, a0 / 2,
      (20 * h - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T2) / (2 * T2 * T),
      (-30 * h + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T2) / (2 * T2 * T2),
      (12 * h - 6 * (v1 + v0) * T + (a1 - a0) * T2) / (2 * T2 * T2 * T)];
  }
  static still(start, p) { return new Quintic(start, p, 0, 0, p, 0, 1e-3); }
  done(now) { return now - this.start >= this.T; }
  at(now) {
    let t = now - this.start;
    if (t >= this.T) return [this.p1 + this.v1 * (t - this.T), this.v1, t - this.T < 1e-9 ? this.a1 : 0];
    t = Math.max(t, 0);
    const [c0, c1, c2, c3, c4, c5] = this.c;
    return [c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5)))),
      c1 + t * (2 * c2 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5))),
      2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))];
  }
  end(now) { return this.p1 + this.v1 * Math.max(0, now - this.start - this.T); }
  settled() {
    if (!this.a1) return this;
    const end = this.start + this.T;
    return new Quintic(end, this.p1, this.v1, this.a1, this.p1 + this.v1 * SETTLE_S, this.v1, SETTLE_S);
  }
}

function turnTime(distance) {
  const d = Math.abs(distance);
  return Math.max(FOLLOW_MIN_T, Math.sqrt(5.77 * d / FOLLOW_ACC), PEAK_SMOOTH * d / NECK_VMAX);
}

class MoodPlayer {
  constructor(now) {
    this.mood = 'idle';
    this.now = now;
    this.followPath = Quintic.still(now, 0);
    this.gesturePath = Quintic.still(now, 0);
    this.wingPath = Quintic.still(now, WING_MIN);
    this.followMode = 'still';
    this.neckDeg = 0; this.wingDeg = WING_MIN; this.lead = 0;
    this.targetX = null; this.targetSeq = 0; this.seenSeq = -1;
    this.history = [];
    this.lastBearing = null; this.angularRate = 0;
    this.lastSeen = -Infinity; this.lastPresent = -Infinity; this.reappeared = false;
    this.latency = FOLLOW_LATENCY;
    this.latencyScore = LATENCY_CANDIDATES.map(() => 0);
    this.latencyLast = null;
    this.setMood('idle', true);
  }

  setMood(mood, force = false) {
    if (mood === this.mood && !force) return;
    this.mood = mood;
    this.tempo = mood === 'sad' ? SAD_TEMPO : TEMPO;
    this.wingSpeed = mood === 'sad' ? 1.0 : WING_SPEED;
    this.program = this[mood]();
    this.wakeAt = this.now;
  }

  setTarget(x) { this.targetX = x === null ? null : clamp(x, -1, 1); this.targetSeq += 1; }

  // -- strokes (Servos.py: stroke, turn_gesture, flap_to, stretch, move, shudder) --
  stroke(part, target, seconds, bounce) {
    const now = this.now;
    const cur = this[part];
    const path = cur.done(now) ? cur.settled() : cur;
    const [p, v, a] = path.at(now);
    const vmax = part === 'wingPath' ? WING_VMAX : NECK_VMAX;
    bounce *= MOOD_BOUNCE[this.mood] ?? 1;
    let T = Math.max(seconds, TICK), plan;
    for (let i = 0; i < 4; i++) {           // inherited speed can push a short stroke too fast: stretch it
      plan = new Quintic(now, p, v, a, target, 0, T, -bounce * (target - p) / (T * T));
      let peak = 0;
      for (let k = 1; k < 8; k++) peak = Math.max(peak, Math.abs(plan.at(now + T * k / 8)[1]));
      if (peak <= vmax) break;
      T *= peak / vmax * 1.05;
    }
    this[part] = plan;
    return T;
  }
  turnGesture(angle, seconds) {
    const [scale, shortest] = MOOD_NECK[this.mood] ?? [GESTURE_NECK_SCALE, GESTURE_NECK_MIN_S];
    const reach = this.now - this.lastPresent < FOLLOW_LOST_S ? GESTURE_IN_VIEW_DEG : NECK_LIMIT;
    return this.stroke('gesturePath', clamp(angle * scale, -reach, reach), Math.max(seconds, shortest), NECK_BOUNCE);
  }
  flapTo(angle, seconds) { return this.stroke('wingPath', clamp(angle, WING_MIN, WING_MAX), seconds, WING_BOUNCE); }
  stretch(seconds, dWing = 0, dNeck = 0) {
    if (dWing) seconds /= this.wingSpeed;
    return Math.max(seconds * this.tempo, PEAK_SMOOTH * Math.abs(dWing) / WING_VMAX, PEAK_SMOOTH * Math.abs(dNeck) / NECK_VMAX, TICK);
  }
  move(seconds, wing = null, neck = null) {        // returns how long to wait
    const now = this.now;
    const dWing = wing === null ? 0 : wing - this.wingPath.end(now);
    const dNeck = neck === null ? 0 : neck - this.gesturePath.end(now);
    let dur = this.stretch(seconds, dWing, dNeck);
    if (wing !== null) dur = Math.max(dur, this.flapTo(wing, dur));
    if (neck !== null) this.turnGesture(neck, dur);
    return dur;
  }
  *shudder(seconds, amp, hz) {
    const start = this.now, centre = this.wingPath.end(start), half = 1 / (2 * hz), dur = seconds * this.tempo;
    let side = 1, t;
    while ((t = this.now - start) < dur) {
      this.flapTo(centre + side * amp * Math.exp(-3 * t / dur), half);
      yield half;
      side = -side;
    }
    this.flapTo(centre, half);
    yield half;
  }

  // -- moods (Servos.py: angry_outburst, seethe, happy_display, content, idle, sad) --
  *angry() {
    while (true) {
      yield* this.angryOutburst();
      const again = this.now + rand(...GESTURE_REPEAT_S);
      while (this.now < again) yield* this.seethe();
    }
  }
  *angryOutburst() {
    for (const side of [-16, 16, -12]) {           // bristle: three sharp half-raises
      yield this.move(0.07, wingAt(0.6), side);
      yield this.move(0.09, wingAt(0.1));
    }
    yield this.move(0.10, WING_MIN, 0);
    yield this.move(0.18, wingAt(0.9));               // puff up and heave
    yield* this.shudder(0.7, 4, 4);
    for (const side of [1, -1]) {                     // two big beats that slam and rebound
      yield this.move(0.10, wingAt(0.6), 8 * side);
      yield this.move(0.17, WING_MAX, -12 * side);
      yield this.move(0.17, WING_MIN);
    }
    yield this.move(0.09, wingAt(0.35), 0);
    yield this.move(0.13, WING_MIN);
  }
  *seethe() {
    yield rand(1.0, 2.0) * this.tempo;
    const side = pick([-1, 1]);
    if (Math.random() < 0.4) {
      yield this.move(0.10, wingAt(0.6), 8 * side);
      yield this.move(0.17, WING_MAX, -12 * side);
      yield this.move(0.17, WING_MIN, 0);
    } else {
      yield this.move(0.06, wingAt(0.55), 12 * side);
      yield this.move(0.12, WING_MIN, 0);
    }
  }
  *happy() {
    while (true) {
      yield* this.happyDisplay();
      const again = this.now + rand(...GESTURE_REPEAT_S);
      while (this.now < again) yield* this.content();
    }
  }
  *happyDisplay() {
    let side = pick([-1, 1]);
    const beats = [[0.15, 0.14], [0.13, 0.12], [0.12, 0.11], [0.11, 0.10], [0.10, 0.10], [0.10, 0.10]];
    for (let i = 0; i < beats.length; i++) {          // six flaps, the head swaying once per two
      yield this.move(beats[i][0], WING_MAX, i % 2 === 0 ? 20 * side : null);
      yield this.move(beats[i][1], WING_MIN);
      if (i % 2) side = -side;
    }
    yield this.move(0.12, wingAt(0.8), 0);           // flutter near the top
    for (let i = 0; i < 4; i++) { yield this.move(0.06, WING_MAX); yield this.move(0.06, wingAt(0.65)); }
    for (const [s, w] of [[0.14, WING_MIN], [0.10, wingAt(0.57)], [0.12, WING_MIN], [0.08, wingAt(0.29)], [0.10, WING_MIN]])
      yield this.move(s, w);                          // bouncy landing
  }
  *content() {
    yield rand(0.9, 1.6) * this.tempo;
    const side = pick([-1, 1]);
    if (Math.random() < 0.6) {
      for (let i = 0; i < 2; i++) { yield this.move(0.12, WING_MAX, 12 * side); yield this.move(0.12, WING_MIN, -12 * side); }
      yield this.move(0.2, null, 0);
    } else {
      yield this.move(0.45, null, 14 * side);
      yield this.move(0.45, null, 0);
    }
  }
  *idle() {
    const flap = [WING_MAX, WING_MIN];
    const pending = [...flap];
    let strokeEnd = -Infinity, nextFlap = this.now + rand(1.0, 2.5) * this.tempo;
    this.reappeared = false;
    if (this.gesturePath.end(this.now) !== 0) this.turnGesture(0, GESTURE_RECENTRE_S);
    while (true) {
      const now = this.now;
      if (this.reappeared) {
        this.reappeared = false;
        if (!pending.length && now >= strokeEnd) pending.push(...flap);   // greet someone new
      }
      if (now >= nextFlap) {
        if (!pending.length && now >= strokeEnd) pending.push(...flap);
        nextFlap = now + rand(4.0, 8.0) * this.tempo;
      }
      if (pending.length && now >= strokeEnd) {
        const target = pending.shift();
        const travel = target - this.wingPath.end(now);
        strokeEnd = now + this.flapTo(target, this.stretch(travel > 0 ? WATCH_UP_S : WATCH_DOWN_S, travel));
      }
      yield 0;
    }
  }
  *sad() {
    yield this.move(1.8, WING_MAX);
    yield this.move(2.4, WING_MIN, pick([-15, 15]));
    while (true) {
      yield rand(1.5, 3.0) * this.tempo;
      if (Math.random() < 0.6) {
        const there = rand(20, 40) * (this.gesturePath.end(this.now) > 0 ? -1 : 1);
        yield this.move(rand(2.4, 3.2), null, there);
      } else {
        yield this.move(1.8, WING_MAX);
        yield this.move(2.4, WING_MIN);
      }
    }
  }

  // -- following (Servos.py: plan_follow, track) --
  planFollow(now, target, speed, mode, seconds = null) {
    const [p, v, a] = this.followPath.at(now);
    const T = seconds ?? turnTime(target - p);
    let land = target + speed * T;
    if (Math.abs(land) > NECK_LIMIT) { land = Math.sign(land) * NECK_LIMIT; speed = 0; }
    this.followPath = new Quintic(now, p, v, a, land, speed, T);
    this.followMode = mode;
  }
  neckAt(when) {
    const h = this.history;
    for (let i = h.length - 1; i >= 0; i--) if (h[i][0] <= when) return h[i][1];
    return h.length ? h[0][1] : 0;
  }
  track(now) {
    const h = this.history;
    h.push([now, this.neckDeg]);
    while (h.length > 2 && h[1][0] <= now - 0.6) h.shift();
    const x = this.targetX;
    if (x !== null) this.lastPresent = now;
    if (this.targetSeq !== this.seenSeq) {
      this.seenSeq = this.targetSeq;
      if (x !== null) {
        if (now - this.lastSeen > 1.5) this.reappeared = true;
        const guesses = LATENCY_CANDIDATES.map((lag) => this.neckAt(now - lag) + x * HALF_FOV);
        if (this.latencyLast && now - this.lastSeen <= FOLLOW_HOLD_S) {
          this.latencyScore = this.latencyScore.map((sc, i) => LATENCY_MEMORY * sc + (guesses[i] - this.latencyLast[i]) ** 2);
          const lo = Math.min(...this.latencyScore), hi = Math.max(...this.latencyScore);
          if (hi - lo > 10) {
            const k = this.latencyScore.indexOf(lo), mine = this.latencyScore[LATENCY_CANDIDATES.indexOf(this.latency)];
            if (LATENCY_CANDIDATES[k] !== this.latency && lo < 0.6 * mine) this.latency = LATENCY_CANDIDATES[k];
          }
        }
        this.latencyLast = guesses;
        const shot = now - this.latency, neckThen = this.neckAt(shot);
        const bearing = neckThen + x * HALF_FOV, elapsed = now - this.lastSeen;
        if (this.lastBearing === null || elapsed > FOLLOW_HOLD_S) { this.lastBearing = bearing; this.angularRate = 0; }
        else {
          const predicted = this.lastBearing + this.angularRate * elapsed, miss = bearing - predicted;
          if (Math.abs(miss) > JUMP_DEG) { this.lastBearing = bearing; this.angularRate = 0; }
          else {
            const before = this.neckAt(shot - 0.05);
            const trust = Math.exp(-Math.abs(neckThen - before) / 0.05 / FOLLOW_RATE_HEAD_SPEED);
            this.lastBearing = predicted + FILTER_ALPHA * miss;
            this.angularRate = clamp(this.angularRate + trust * FILTER_BETA * miss / Math.max(elapsed, TICK), -FOLLOW_MAX_SPEED, FOLLOW_MAX_SPEED);
          }
        }
        this.lastSeen = now;
        const target = this.lastBearing + this.angularRate * (this.latency + FOLLOW_LEAD);
        const followNow = this.followPath.end(now);
        const offCentre = Math.abs(x) > FOLLOW_DEADBAND || Math.abs(this.angularRate) > 3;
        if (!offCentre) { if (this.followMode !== 'track') this.planFollow(now, followNow, 0, 'track'); }
        else if (this.followMode !== 'track' || Math.abs(target - followNow) > FOLLOW_REPLAN_DEG)
          this.planFollow(now, target, this.angularRate, 'track');
      }
    }
    if (now - this.lastPresent >= FOLLOW_LOST_S) {
      if (this.followMode !== 'home') {
        const p = this.followPath.at(now)[0];
        this.planFollow(now, 0, 0, 'home', Math.max(turnTime(p), PEAK_SMOOTH * Math.abs(p) / FOLLOW_RETURN_SPEED));
      }
      this.lastBearing = null; this.angularRate = 0;
    } else if (now - this.lastSeen > FOLLOW_HOLD_S && this.followMode === 'track') {
      const [p, v] = this.followPath.at(now);
      this.planFollow(now, p + v * 0.1, 0, 'stop', 0.25);
      this.lastBearing = null; this.angularRate = 0;
    }
  }

  step(now) {
    this.now = now;
    while (now >= this.wakeAt) {                      // run the mood's choreography up to now
      const r = this.program.next();
      const wait = r.done ? Infinity : r.value;
      if (wait === 0) { this.wakeAt = now + 1e-6; break; }
      this.wakeAt += wait;
      if (this.wakeAt < now - 0.25) this.wakeAt = now; // after a stall, never replay a backlog
    }
    this.track(now);
    for (const part of ['gesturePath', 'wingPath'])
      if (this[part].a1 && this[part].done(now)) this[part] = this[part].settled();
    const follow = clamp(this.followPath.at(now)[0], -NECK_LIMIT, NECK_LIMIT);
    this.neckDeg = clamp(follow + this.gesturePath.at(now)[0], -NECK_LIMIT, NECK_LIMIT);
    this.wingDeg = clamp(this.wingPath.at(now)[0], WING_MIN, WING_MAX);
    const heading = clamp(this.followPath.end(now) + this.gesturePath.end(now), -NECK_LIMIT, NECK_LIMIT);
    this.lead = heading - this.neckDeg;               // the eyes look there first
  }
}

// --------------------------------------------------------------------------------- eyes --
// Geometry and colours from eyes/render.py (128 x 160 px TFT, opening r = 62 around (64, 80)).
const PAL = {
  watch: { sclera: '#E9D4C0', irisOut: '#FFF1DC', irisIn: '#FFFEF9', lid: '#DCBAA1', lash: '#DCBAA1' },
  dark: { sclera: '#393129', irisOut: '#B9A185', irisIn: '#FFEACB', lid: '#5B4C41', lash: '#766658' },
  redOut: '#CB130F', redIn: '#FF4737', ring: '#554436', pupil: '#080402', hi: '#FFFAEB', edge: '#140C06', lashes: '#1F110A',
};
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, t) => { const A = hex(a), B = hex(b); return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(',')})`; };
const mixRgb = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const POSES = {
  idle: { upper: 0.18 },
  tracking: { upper: 0.25, pupil: 0.96, squint: 0.38 },
  happy: { upper: 0.06, lower: 0.5 },
  pat: { upper: 0.05, lower: 0.85 },
  angry: { upper: 0.34, tilt: 0.62, pupil: 0.85, squint: 0.65, red: 1 },
  sad: { upper: 0.32, tilt: -0.45, gy: 0.35 },
  excited: { upper: -0.1, lower: 0.55, pupil: 1.2, sparkle: 1 },
};
const POSE_KEYS = ['upper', 'lower', 'tilt', 'pupil', 'squint', 'sparkle', 'red'];
const BASE = { upper: 0.18, lower: 0, tilt: 0, pupil: 1, squint: 0, sparkle: 0, red: 0 };
const LASHES = [[0.09, 0.07, 0.34], [0.25, 0.12, 0.35], [0.43, 0.15, 0.32], [0.60, 0.16, 0.27], [0.75, 0.14, 0.21]];

function drawEye(ctx, S, p, inner) {
  const cx = 64 * S, cy = 80 * S, r = 62 * S, W = 128 * S, H = 160 * S;
  const dark = p.dark, red = p.red;
  const col = (k) => mix(PAL.watch[k], PAL.dark[k], dark);
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H);
  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.clip();
  ctx.fillStyle = col('sclera'); ctx.fillRect(0, 0, W, H);
  const ir = 0.86 * r;
  const ix = cx + clamp(p.gx, -2, 2) * 0.16 * r, iy = cy + clamp(p.gy, -1, 1) * 0.16 * r;
  let out = mixRgb(hex(PAL.watch.irisOut), hex(PAL.dark.irisOut), dark), inn = mixRgb(hex(PAL.watch.irisIn), hex(PAL.dark.irisIn), dark);
  out = mixRgb(out, hex(PAL.redOut), red); inn = mixRgb(inn, hex(PAL.redIn), red);
  for (let i = 0; i < 24; i++) {
    const t = i / 23, c = mixRgb(out, inn, t ** 0.7);
    ctx.fillStyle = `rgb(${c.map(Math.round).join(',')})`;
    ctx.beginPath(); ctx.arc(ix, iy, ir * (1 - 0.85 * t), 0, Math.PI * 2); ctx.fill();
  }
  ctx.lineWidth = 3.5 * S; ctx.strokeStyle = PAL.ring;
  ctx.beginPath(); ctx.arc(ix, iy, ir - 1.75 * S, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = PAL.pupil;
  ctx.beginPath(); ctx.arc(ix, iy, ir * 0.44 * Math.max(0.3, p.pupil), 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = PAL.hi;
  ctx.beginPath(); ctx.arc(ix - 0.32 * ir, iy - 0.34 * ir, 0.13 * ir * (1 + 0.8 * p.sparkle), 0, Math.PI * 2); ctx.fill();
  if (p.sparkle > 0.02) { ctx.beginPath(); ctx.arc(ix + 0.36 * ir, iy - 0.06 * ir, 0.08 * ir * p.sparkle, 0, Math.PI * 2); ctx.fill(); }
  // lids
  const upper = p.upper + (1 - p.upper) * p.closed;
  const up = (x) => { const u = (x - cx) / r; return cy - 1.12 * r + upper * 2.24 * r + 0.18 * r * clamp(upper, 0, 1) * (1 - u * u) + p.tilt * 0.62 * r * u * inner - p.tilt * 0.12 * r; };
  const lo = (x) => { const u = (x - cx) / r; return cy + 1.12 * r - p.lower * 1.25 * r - p.lower * 0.55 * r * (1 - u * u) - p.squint * r - p.squint * 0.12 * r * u * inner; };
  const xs = Array.from({ length: 25 }, (_, i) => cx - 1.1 * r + 2.2 * r * i / 24);
  const lidCol = col('lid');
  ctx.fillStyle = lidCol;
  ctx.beginPath(); ctx.moveTo(xs[0], 0); xs.forEach((x) => ctx.lineTo(x, Math.min(up(x), lo(x)))); ctx.lineTo(xs[24], 0); ctx.fill();
  ctx.beginPath(); ctx.moveTo(xs[0], H); xs.forEach((x) => ctx.lineTo(x, lo(x))); ctx.lineTo(xs[24], H); ctx.fill();
  ctx.strokeStyle = PAL.edge; ctx.lineWidth = 2 * S;
  ctx.beginPath(); xs.forEach((x, i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x, Math.min(up(x), lo(x)))); ctx.stroke();
  if (p.lower > 0.02 || p.squint > 0.02) { ctx.beginPath(); xs.forEach((x, i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x, lo(x))); ctx.stroke(); }
  // lash lid and lashes, curling to the outer side
  const outward = -inner;
  const lashY = (u) => { const x = cx + outward * r * u; return [x, Math.min(Math.max(cy + r * (-0.62 + 0.6 * u * u - 0.6 * Math.abs(p.tilt)), up(x)), lo(x), cy + r * Math.sqrt(Math.max(0, 1 - u * u)))]; };
  const line = Array.from({ length: 81 }, (_, i) => lashY(-1 + 2 * i / 80));
  ctx.fillStyle = col('lash');
  ctx.beginPath(); ctx.moveTo(line[0][0], 0); line.forEach(([x, y]) => ctx.lineTo(x, y)); ctx.lineTo(line[80][0], 0); ctx.fill();
  ctx.lineWidth = 1.7 * S; ctx.strokeStyle = PAL.edge;
  ctx.beginPath(); line.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x, y)); ctx.stroke();
  ctx.fillStyle = PAL.lashes;
  for (const [u, bend, rise] of LASHES) {
    const [x, y] = lashY(u), left = [], right = [];
    for (let i = 0; i <= 10; i++) {
      const t = i / 10, px = x + outward * r * bend * (2.9 * t - 2 * t * t), py = y - r * rise * t, hw = 0.02 * r * (1 - t) ** 0.65;
      left.push([px - hw, py]); right.unshift([px + hw, py]);
    }
    ctx.beginPath(); [...left, ...right].forEach(([a, b], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, a, b)); ctx.fill();
  }
  ctx.restore();
}

class Eyes {
  constructor() {
    this.S = 2;
    this.canvases = [0, 1].map(() => Object.assign(document.createElement('canvas'), { width: 128 * this.S, height: 160 * this.S }));
    this.textures = this.canvases.map((c) => { const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; return t; });
    this.p = { ...BASE, gx: 0, gy: 0, dark: 0, closed: 0 };
    this.vel = [0, 0];
    this.nextBlink = 1.5; this.blinkAt = -1;
    this.last = 0;
  }
  update(now, dt, want) {
    const p = this.p, k = 1 - Math.exp(-dt * (want.fast ? 14 : 9));
    const pose = { ...BASE, ...POSES[want.expr] };
    if (want.expr === 'excited') pose.pupil *= 1 + 0.15 * Math.sin(now * 2 * Math.PI * 1.6);
    for (const key of POSE_KEYS) p[key] += (pose[key] - p[key]) * k;
    p.dark += ((want.expr === 'idle' || want.expr === 'tracking' ? 0 : 1) - p.dark) * k;
    // gaze: a critically damped spring, sub-stepped (behavior.py, GAZE_W 11)
    const tgt = [clamp(want.gx + (pose.gx ?? 0), -2, 2), clamp(want.gy + (pose.gy ?? 0), -1, 1)];
    const W = 11, n = Math.max(1, Math.ceil(dt / 0.01)), h = dt / n;
    for (let s = 0; s < n; s++) for (const i of [0, 1]) {
      const g = i ? 'gy' : 'gx';
      this.vel[i] += (W * W * (tgt[i] - p[g]) - 2 * W * this.vel[i]) * h;
      p[g] += this.vel[i] * h;
    }
    // blinks, 0.18 s each; an angry stare never blinks
    if (want.expr !== 'angry' && now >= this.nextBlink && this.blinkAt < 0) { this.blinkAt = now; this.nextBlink = now + rand(2.5, 6); }
    p.closed = 0;
    if (this.blinkAt >= 0) {
      const t = (now - this.blinkAt) / 0.18;
      if (t >= 1) this.blinkAt = -1; else p.closed = 1 - Math.abs(2 * t - 1);
    }
    if (now - this.last < 1 / 31) return;            // the robot draws at 20 FPS; 30 is plenty here
    this.last = now;
    // canvas 0 = the robot's right eye (viewer's left, inner side = +1), canvas 1 = its left eye
    this.canvases.forEach((c, i) => { drawEye(c.getContext('2d'), this.S, p, i === 0 ? 1 : -1); this.textures[i].needsUpdate = true; });
  }
}

// -------------------------------------------------------------------------------- scene --
const HEAD = /^(P04|P05|P05B|P06|P06B|P07|F1|F3|REF_OAK-D-Lite|REF_TFT18)/;
const COLORS = { 'Owl Blue': 0xa2d5bb,  // printed in mint green; the CAD calls it blue
  'Owl Black': 0x232328, 'Owl Orange': 0xe68c1e };
// exploded view: offsets in mm (three.js axes: x right, y up, z towards the viewer)
const EXPLODE = [
  [/^P01/, [0, 0, 0]], [/^F4/, [0, 0, 55]], [/^P03/, [0, -24, 0]], [/^P11|^P12/, [0, -46, 0]],
  [/^P10|^REF_Pi5/, [0, -8, 0]], [/^P02|^REF_STS3215~[23]/, [0, 14, 0]], [/^REF_STS3215~1/, [0, 26, 0]],
  [/^P09/, [-82, 14, 0]], [/^P08/, [82, 14, 0]],
  [/^P05B/, [0, 24, 0]], [/^P05/, [0, 44, 0]], [/^P04/, [0, 72, 0]], [/^P07/, [0, 72, 14]],
  [/^REF_TFT18/, [0, 72, 24]], [/^F1/, [0, 72, 46]], [/^F3/, [0, 72, 58]],
  [/^P06B/, [0, 158, 0]], [/^P06/, [0, 120, 0]], [/^REF_OAK/, [0, 120, 30]],
];
const GHOST = /^(P01|P04)/;   // the shells turn to glass in the exploded view, so the inside shows
const LABELS = [
  ['oak', /^REF_OAK/], ['tft', /^REF_TFT18~1/], ['neck', /^REF_STS3215~[23]/], ['pi', /^REF_Pi5/],
  ['wing', /^P08/],
];

export async function mountLucy(stage, opts = {}) {
  const canvas = stage.querySelector('canvas');
  const clock = opts.clock ?? (() => performance.now() / 1000);
  const ui = (sel) => stage.querySelector(sel);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: !!opts.record });
  renderer.setPixelRatio(Math.min(devicePixelRatio, opts.pixelRatio ?? 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.38;
  const camera = new THREE.PerspectiveCamera(28, 1, 10, 6000);
  const HOME = new THREE.Vector3(250, 255, 690), FOCUS = new THREE.Vector3(0, 128, 0);
  camera.position.copy(HOME);

  // light: a warm key with soft shadows, a cool rim from behind, a faint fill
  const key = new THREE.DirectionalLight(0xfff1e0, 3.1);
  key.position.set(-260, 520, 420); key.castShadow = true;
  Object.assign(key.shadow.camera, { left: -260, right: 260, top: 320, bottom: -120, near: 100, far: 1500 });
  key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0004; key.shadow.normalBias = 0.6; key.shadow.radius = 4;
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xbcd4ff, 2.2); rim.position.set(380, 300, -520); scene.add(rim);
  const fill = new THREE.HemisphereLight(0xdfe8ff, 0x1a1410, 0.35); scene.add(fill);
  // floor: catches the shadow and a soft pool of light, fading into the page
  const glowTex = (() => {
    const c = Object.assign(document.createElement('canvas'), { width: 256, height: 256 }), g = c.getContext('2d');
    const gr = g.createRadialGradient(128, 128, 0, 128, 128, 128);
    gr.addColorStop(0, 'rgba(255,255,255,0.16)'); gr.addColorStop(0.5, 'rgba(255,255,255,0.05)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr; g.fillRect(0, 0, 256, 256);
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
  })();
  const glow = new THREE.Mesh(new THREE.PlaneGeometry(900, 900), new THREE.MeshBasicMaterial({ map: glowTex, transparent: true, depthWrite: false }));
  glow.rotation.x = -Math.PI / 2; glow.position.y = -0.4; scene.add(glow);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(2000, 2000), new THREE.ShadowMaterial({ opacity: 0.62 }));
  floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);

  // model
  const status = ui('[data-status]');
  const gltf = await new GLTFLoader().loadAsync(opts.model, (e) => {
    if (status && e.total) status.textContent = `${(e.loaded / 1e6).toFixed(1)} / ${(e.total / 1e6).toFixed(1)} MB`;
  });
  if (status) status.textContent = '';
  const owl = gltf.scene;
  scene.add(owl);
  const parts = [];
  owl.traverse((o) => {
    if (!o.isMesh) return;
    const name = o.name || o.parent.name;
    o.castShadow = o.receiveShadow = true;
    if (name.startsWith('REF_')) {
      const oak = name.startsWith('REF_OAK');
      o.material = new THREE.MeshStandardMaterial({
        vertexColors: !oak, color: oak ? 0x2b2d31 : 0xffffff, metalness: oak ? 0.55 : 0.15, roughness: oak ? 0.38 : 0.55,
      });
      if (name.startsWith('REF_STS3215')) o.material.color.setScalar(0.55);
    } else {
      const app = o.material?.name;
      const color = COLORS[app] ?? 0x888888;
      const black = app === 'Owl Black';
      o.material = new THREE.MeshPhysicalMaterial({ color, roughness: black ? 0.48 : 0.46, metalness: 0, clearcoat: black ? 0.25 : 0.18, clearcoatRoughness: 0.4, sheen: black ? 0 : 0.2, sheenRoughness: 0.8, sheenColor: 0xffffff });
    }
    parts.push(o);
  });
  const named = (re) => parts.filter((o) => re.test(o.name || o.parent.name));

  // rig: the neck turns about the vertical axis through the horn; the wings hinge on their servo shafts
  const neck = new THREE.Group(); neck.position.set(0, 125, 0); owl.add(neck);
  const wingR = new THREE.Group(); wingR.position.set(40, 87.3, 0); owl.add(wingR);
  const wingL = new THREE.Group(); wingL.position.set(-40, 87.3, 0); owl.add(wingL);
  owl.updateMatrixWorld(true);
  named(HEAD).forEach((o) => neck.attach(o));
  named(/^P08/).forEach((o) => wingR.attach(o));
  named(/^P09/).forEach((o) => wingL.attach(o));

  // eye screens: the TFTs' active area (28 x 35 mm) just in front of each display
  const eyes = new Eyes();
  const tft = named(/^REF_TFT18/);
  tft.forEach((o) => { o.material = new THREE.MeshStandardMaterial({ color: 0x050506, roughness: 0.3 }); });
  const box = new THREE.Box3(); tft.forEach((o) => box.expandByObject(o));
  const screenZ = box.max.z + 0.25;
  [-19, 19].forEach((x, i) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(28, 35), new THREE.MeshBasicMaterial({ map: eyes.textures[i], toneMapped: false }));
    m.position.set(x, 174, screenZ); neck.attach(m);
    m.name = 'REF_TFT18~screen';
  });

  // exploded view bookkeeping
  const all = []; owl.traverse((o) => { if (o.isMesh) all.push(o); });
  all.forEach((o) => {
    o.userData.base = o.position.clone();
    const n = o.name || o.parent.name;
    const hit = EXPLODE.find(([re]) => re.test(n));
    o.userData.off = new THREE.Vector3(...(hit ? hit[1] : [0, 0, 0]));
    if (n === 'REF_TFT18~screen') o.userData.off.set(0, 72, 24);
    o.userData.ghost = GHOST.test(n);
  });
  const labelEls = LABELS.map(([k, re]) => ({ el: ui(`[data-label="${k}"]`), objs: named(re) })).filter((l) => l.el && l.objs.length);

  // controls: drag to orbit (two fingers on touch screens, so one finger still scrolls the page)
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(FOCUS);
  Object.assign(controls, { enableDamping: true, dampingFactor: 0.08, enablePan: false, minDistance: 380, maxDistance: 1500, minPolarAngle: 0.25, maxPolarAngle: 1.62, rotateSpeed: 0.7 });
  controls.touches = { ONE: null, TWO: THREE.TOUCH.DOLLY_ROTATE };
  controls.update();

  // the visitor: your pointer (a point between you and Lucy), or a simulated passer-by
  const player = new MoodPlayer(clock());
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const visitor = { you: false, last: -Infinity, point: new THREE.Vector3(), present: true };
  const neckWorld = new THREE.Vector3(0, 174, 0);
  const setPointer = (cx, cy) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const d = camera.position.distanceTo(neckWorld) * 0.45;
    visitor.point.copy(ray.ray.origin).addScaledVector(ray.ray.direction, d);
    visitor.you = true; visitor.last = clock(); visitor.present = true;
  };
  canvas.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse' && !e.buttons) setPointer(e.clientX, e.clientY); });
  canvas.addEventListener('pointerdown', (e) => { if (e.pointerType !== 'mouse') setPointer(e.clientX, e.clientY); });
  canvas.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') visitor.last = clock() - 1.2; });
  // a simulated passer-by: stands a while, then walks somewhere else, as people do
  const walk = { from: 0, to: 12, t0: -10, dur: 1, until: 0 };
  const ghost = (t) => {
    if (t >= walk.until) {
      const here = walk.to, side = Math.random() < 0.5 ? -1 : 1;
      Object.assign(walk, { from: here, to: clamp(here + side * rand(12, 34), -34, 34), t0: t, dur: rand(0.7, 1.6) });
      walk.until = t + walk.dur + rand(1.4, 3.2);
    }
    const x = clamp((t - walk.t0) / walk.dur, 0, 1), e = x * x * (3 - 2 * x);
    const b = (walk.from + (walk.to - walk.from) * e) * Math.PI / 180, dist = 520;
    return new THREE.Vector3(dist * Math.sin(b), 174 + 20 * Math.sin(t * 0.4), dist * Math.cos(b));
  };
  if (opts.visitor) visitor.script = opts.visitor;

  // mood, expression, buttons
  let mood = 'idle', expr = null, exprUntil = 0, explode = 0, explodeTarget = 0, patUntil = 0;
  const buttons = [...stage.querySelectorAll('[data-mood]')];
  const setMood = (m) => {
    mood = m; patUntil = 0; player.setMood(m);
    buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mood === m)));
  };
  buttons.forEach((b) => b.addEventListener('click', () => setMood(b.dataset.mood)));
  const flash = (e, s) => { expr = e; exprUntil = clock() + s; };
  ui('[data-act="wave"]')?.addEventListener('click', () => flash('excited', 4));
  const explodeBtn = ui('[data-act="explode"]');
  explodeBtn?.addEventListener('click', () => { explodeTarget = explodeTarget ? 0 : 1; explodeBtn.setAttribute('aria-pressed', String(!!explodeTarget)); });
  ui('[data-act="reset"]')?.addEventListener('click', () => { camera.position.copy(HOME); controls.target.copy(FOCUS); controls.update(); });
  // a pat (click on the owl) makes her happy for a while, as on the robot
  let downAt = null;
  canvas.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', (e) => {
    if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    if (ray.intersectObject(owl, true).length) {
      flash('pat', 1.5); patUntil = clock() + 6;
      if (mood !== 'happy') player.setMood('happy');
    }
  });

  const read = {
    mood: ui('[data-read="mood"]'), neck: ui('[data-read="neck"]'), wing: ui('[data-read="wing"]'),
    delay: ui('[data-read="delay"]'), who: ui('[data-read="who"]'),
  };
  const fmt = (v) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(1).padStart(4, '0') + '°';

  // the simulated camera: readings at 12.7 Hz, each one 0.21 s old, a little noisy
  const personLog = [];
  let nextShot = 0, readout = 0;
  const bearingOf = (p) => [Math.atan2(p.x, p.z) * 180 / Math.PI, Math.atan2(p.y - 174, Math.hypot(p.x, p.z)) * 180 / Math.PI];
  let eyeX = 0, eyeY = 0;

  let fit = 1;                     // portrait stages (phones) pull back so the buttons clear her body
  const resize = () => {
    const w = stage.clientWidth, h = stage.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h; fit = w / h < 1 ? 0.8 : 1; camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(stage); resize();

  let running = true, last = clock();
  const frame = () => {
    const now = clock(), dt = Math.min(0.05, Math.max(0, now - last)); last = now;
    opts.onFrame?.(now, api);
    // where the visitor is, as Lucy's camera would see them
    let present, where;
    if (visitor.script) [present, where] = visitor.script(now);
    else if (visitor.you && now - visitor.last < 4) { present = now - visitor.last < 2.8 || stage.matches(':hover'); where = visitor.point; }
    else { visitor.you = false; present = true; where = ghost(now); }
    if (where) personLog.push([now, present, ...bearingOf(where)]);
    while (personLog.length > 2 && personLog[1][0] < now - 1) personLog.shift();
    if (now >= nextShot) {
      nextShot = Math.max(nextShot + 1 / CAMERA_HZ, now);
      const shot = personLog.findLast((s) => s[0] <= now - CAMERA_DELAY) ?? personLog[0];
      if (shot && shot[1]) {
        const x = (shot[2] - player.neckAt(now - CAMERA_DELAY)) / HALF_FOV + CAMERA_NOISE * (Math.random() + Math.random() - 1);
        if (Math.abs(x) <= 1) { player.setTarget(x); eyeX = x; eyeY = clamp(-shot[3] / 27, -1, 1); }
        else player.setTarget(null);
      } else player.setTarget(null);
    }
    if (patUntil && now > patUntil) { patUntil = 0; player.setMood(mood); }
    player.step(now);
    // pose the rig (servo angles to CAD: wing servo -10 deg = 5 deg below the CAD rest pose)
    neck.rotation.y = player.neckDeg * Math.PI / 180;
    const w = (player.wingDeg + 5) * Math.PI / 180;
    wingR.rotation.z = w; wingL.rotation.z = -w;
    // eyes: the expression for the mood, looking at the visitor, leading the head's turns
    const tracking = now - player.lastPresent < FOLLOW_LOST_S;
    let e = now < exprUntil ? expr : (patUntil ? 'happy' : (mood === 'idle' ? (tracking ? 'tracking' : 'idle') : mood));
    let gx = tracking ? 0.75 * eyeX : 0, gy = tracking ? 1.4 * eyeY * 0.5 : 0;
    if (Math.abs(player.lead) > 1.5) gx = clamp(0.75 * player.lead / HALF_FOV, -2, 2);
    if (e === 'sad') gx *= 0.4;
    eyes.update(now, dt, { expr: e, gx, gy, fast: e === 'excited' });
    // exploded view
    explode += (explodeTarget - explode) * (1 - Math.exp(-dt * 4));
    const ease = explode * explode * (3 - 2 * explode);
    for (const o of all) o.position.copy(o.userData.base).addScaledVector(o.userData.off, ease);
    camera.zoom = fit * (1 - 0.3 * ease); camera.updateProjectionMatrix();
    for (const o of all) if (o.userData.ghost) {
      const m = o.material, op = 1 - 0.86 * ease;
      if (m.transparent !== op < 0.999) { m.transparent = op < 0.999; m.needsUpdate = true; }
      m.opacity = op; m.depthWrite = op > 0.5; o.castShadow = op > 0.5;
    }
    controls.target.y += (FOCUS.y + 40 * ease - controls.target.y) * (explodeTarget || explode > 0.01 ? 0.15 : 0);
    if (!opts.onFrame) controls.update();
    renderer.render(scene, camera);
    // labels for the exploded view
    stage.style.setProperty('--explode', ease.toFixed(3));
    if (ease > 0.02) for (const l of labelEls) {
      const b = new THREE.Box3(); l.objs.forEach((o) => b.expandByObject(o));
      const v = b.getCenter(new THREE.Vector3()).project(camera);
      l.el.style.transform = `translate(${((v.x + 1) / 2 * stage.clientWidth).toFixed(1)}px, ${((1 - v.y) / 2 * stage.clientHeight).toFixed(1)}px)`;
    }
    if (now >= readout) {
      readout = now + 0.1;
      if (read.mood) read.mood.textContent = stage.querySelector(`[data-mood="${patUntil ? 'happy' : mood}"]`)?.textContent ?? mood;
      if (read.neck) read.neck.textContent = fmt(player.neckDeg);
      if (read.wing) read.wing.textContent = fmt(player.wingDeg);
      if (read.delay) read.delay.textContent = player.latency.toFixed(2) + ' s';
      if (read.who) read.who.dataset.who = visitor.script ? 'demo' : (visitor.you ? 'you' : 'sim');
    }
  };
  const loop = () => { if (!running) return; frame(); requestAnimationFrame(loop); };
  if (!opts.manual) requestAnimationFrame(loop);
  stage.classList.add('ready');

  // pause while off screen or hidden
  if (!opts.manual) new IntersectionObserver(([en]) => {
    const vis = en.isIntersecting && !document.hidden;
    if (vis && !running) { running = true; last = clock(); requestAnimationFrame(loop); }
    if (!vis) running = !!opts.record;
  }).observe(stage);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !running) { running = true; last = clock(); requestAnimationFrame(loop); } });

  const api = {
    renderer, camera, controls, player, setMood, flash, frame, scene, FOCUS,
    setExplode: (v) => { explode = explodeTarget = v; },
    explode: (on) => { explodeTarget = on ? 1 : 0; },
    pat: () => { flash('pat', 1.5); patUntil = clock() + 6; player.setMood('happy'); },
  };
  return api;
}

// auto-mount: the page's stage loads the model when it comes near the viewport
const stage = document.querySelector('.lucy-stage');
if (stage && !stage.dataset.manual) {
  const go = () => mountLucy(stage, { model: stage.dataset.model }).catch((err) => {
    console.error(err); stage.classList.add('failed');
  });
  const near = new IntersectionObserver(([en]) => { if (en.isIntersecting) { near.disconnect(); go(); } }, { rootMargin: '400px' });
  near.observe(stage);
}
