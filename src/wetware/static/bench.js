// The bench instrument. `mountBench(root, engine)` draws it and drives an engine:
//   engine.call(method, params) -> Promise    methods: stimulate, listen, age, reset, control, script, recording
//   engine.onframe(frame), engine.onstatus({ state: "wait" | "live" | "bad", text })
// `ServerEngine` talks to `wetware dashboard`. The public site supplies one that runs in the browser.

const SWEEP_MS = 4000;
const LIMIT_UA = 50; // SafetyLimits.max_amplitude_ua
const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const RATES = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80];
const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);

export class ServerEngine {
  constructor() { this.onframe = () => {}; this.onstatus = () => {}; this.connect(); }
  connect() {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.onopen = () => this.onstatus({ state: "live", text: "live from this computer" });
    ws.onmessage = (m) => this.onframe(JSON.parse(m.data));
    ws.onclose = () => { this.onstatus({ state: "bad", text: "disconnected, retrying" }); setTimeout(() => this.connect(), 1500); };
  }
  async call(method, params = {}) {
    const get = { script: "/api/script", recording: "/api/recording.h5" }[method];
    const r = await fetch(get || `/api/${method}`, get ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) });
    if (!r.ok) { const d = (await r.json().catch(() => ({}))).detail; throw new Error(typeof d === "string" ? d : `HTTP ${r.status}`); }
    return method === "script" ? r.text() : method === "recording" ? r.arrayBuffer() : r.json();
  }
}

export function download(data, name, type) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([data], { type })); a.download = name;
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

class Knob {
  constructor(label, values, index, fmt, onchange, redFrom = Infinity) {
    Object.assign(this, { values, index, fmt, onchange });
    const ticks = Array.from({ length: 11 }, (_, k) => {
      const red = values[Math.round((k / 10) * (values.length - 1))] > redFrom;
      return `<line x1="50" y1="${red ? 1 : 3}" x2="50" y2="9" stroke="${red ? "#b3201a" : "#5d5542"}" stroke-width="${red ? 4 : 1.6}" transform="rotate(${-135 + k * 27} 50 50)"/>`;
    }).join("");
    const ribs = range(0, 23).map((k) => `<line x1="50" y1="14.5" x2="50" y2="19" stroke="#15140f" stroke-width="2.4" transform="rotate(${k * 15} 50 50)"/>`).join("");
    this.root = el(`<div class="wb-knob"><span class="wb-lab">${label}</span>
      <div class="wb-dial" role="slider" tabindex="0" aria-label="${label}" aria-valuemin="${values[0]}" aria-valuemax="${values.at(-1)}">
      <svg viewBox="0 0 100 100" aria-hidden="true">${ticks}<g class="wb-ptr" style="transform-origin:50px 50px"><circle cx="50" cy="50" r="36" fill="#2f2d26"/>${ribs}
      <circle cx="50" cy="50" r="26" fill="#4a463a"/><path d="M27 41a25 25 0 0 1 46 0" fill="none" stroke="#8d866f" stroke-width="1.5"/><rect x="48" y="16" width="4" height="22" rx="1" fill="#f3ead4"/></g></svg></div><output></output></div>`);
    this.dial = this.root.querySelector(".wb-dial");
    let start = null;
    const angle = (e) => { const r = this.dial.getBoundingClientRect(); return Math.atan2(e.clientX - r.left - r.width / 2, -(e.clientY - r.top - r.height / 2)) * 180 / Math.PI; };
    this.dial.addEventListener("pointerdown", (e) => { this.dial.setPointerCapture(e.pointerId); start = { a: angle(e), p: this.index / (values.length - 1) * 270 }; });
    this.dial.addEventListener("pointermove", (e) => {
      if (!start) return;
      const a = angle(e); let d = a - start.a; if (d > 180) d -= 360; if (d < -180) d += 360;
      start.p = clamp(start.p + d, 0, 270); start.a = a; this.set(Math.round((start.p / 270) * (values.length - 1)));
    });
    for (const t of ["pointerup", "pointercancel"]) this.dial.addEventListener(t, () => { start = null; });
    this.dial.addEventListener("keydown", (e) => {
      const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 5, PageDown: -5, Home: -999, End: 999 }[e.key];
      if (d) { e.preventDefault(); this.set(this.index + d); }
    });
    this.set(index);
  }
  get value() { return this.values[this.index]; }
  set(i) {
    this.index = clamp(i, 0, this.values.length - 1);
    this.root.querySelector(".wb-ptr").style.transform = `rotate(${-135 + (this.index / (this.values.length - 1)) * 270}deg)`;
    this.root.querySelector("output").textContent = this.fmt(this.value);
    this.dial.setAttribute("aria-valuenow", this.value); this.dial.setAttribute("aria-valuetext", this.fmt(this.value));
    this.onchange?.(this.value);
  }
  to(v) { this.set(this.values.reduce((b, x, i) => (Math.abs(x - v) < Math.abs(this.values[b] - v) ? i : b), 0)); }
}

class Tube {
  constructor(canvas) { this.c = canvas; this.t = 0; this.clear(); }
  clear() { this.latest = null; this.spikes = []; this.stim = []; this.chunks = []; this.cols = null; this.done = -1; this.n = 64; this.listen = 0; this.last = 0; }
  push(f) {
    if (this.latest === null) { this.t = f.t_ms - f.frame_ms; this.done = this.t; }
    if (f.listen !== this.listen) { this.listen = f.listen; this.cols = null; }
    this.latest = f.t_ms; this.n = f.counts.length;
    this.spikes.push(...f.spikes); this.stim.push(...f.stim);
    this.chunks.push({ t0: f.t_ms - f.frame_ms, dt: f.frame_ms / f.trace_uv.length, v: f.trace_uv });
    const cut = this.latest - SWEEP_MS - 600;
    if (this.spikes.length > 400) this.spikes = this.spikes.filter((s) => s[0] > cut);
    this.stim = this.stim.filter((s) => s[0] > cut);
  }
  draw(now, speed) {
    const r = this.c.getBoundingClientRect(), d = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.round(r.width), H = Math.round(r.height);
    if (!W) return;
    if (this.c.width !== W * d || this.c.height !== H * d) { this.c.width = W * d; this.c.height = H * d; this.cols = null; }
    const g = this.c.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0);
    const wall = Math.min(100, now - this.last); this.last = now;
    if (this.latest !== null) {
      // Follow the newest frame about 150 ms behind, so frames arriving unevenly still scroll evenly.
      const lag = this.latest - this.t;
      this.t = Math.min(this.latest, this.t + wall * speed * clamp(1 + (lag - 150) / 400, 0, 8));
      if (this.latest - this.t > 3000) { this.t = this.latest - 500; }
    }
    const L = 44, R = W - 20, pw = R - L, top = 34, split = Math.round(H * 0.66), bot = H - 34, mid = (split + 26 + bot) / 2, half = (bot - split - 26) / 2;
    g.fillStyle = "#0b1511"; g.fillRect(0, 0, W, H);
    g.strokeStyle = "#7dffb21f"; g.lineWidth = 1; g.lineJoin = "round"; g.beginPath();
    for (let k = 0; k <= 8; k++) { const x = Math.round(L + (k / 8) * pw) + .5; g.moveTo(x, top); g.lineTo(x, bot); }
    for (const y of [top, split, mid, bot]) { g.moveTo(L, Math.round(y) + .5); g.lineTo(R, Math.round(y) + .5); }
    g.stroke();
    g.fillStyle = "#9fdcb8"; g.font = '12px "Overpass Mono", monospace'; g.textAlign = "left";
    g.fillText("spikes on every electrode", L, 22); g.fillText(`voltage on electrode ${this.listen}`, L, split + 18);
    g.textAlign = "right"; g.fillText("0", L - 8, top + 10); g.fillText(this.n - 1, L - 8, split - 2);
    g.fillText("0", L - 8, mid + 4); g.fillText("-200", L - 8, bot); g.fillText("µV", L - 8, split + 36);
    g.fillText(`${SWEEP_MS / 1000} s per sweep`, R, H - 12);
    if (this.latest === null) return;
    const X = (t) => L + ((t % SWEEP_MS) / SWEEP_MS) * pw, T = this.t;
    const age = (t) => (T - t) / SWEEP_MS;

    // Voltage: keep the min and max of each pixel column, stamped with its time.
    const n = Math.floor(pw);
    if (!this.cols || this.cols.n !== n) { this.cols = { n, lo: new Float32Array(n), hi: new Float32Array(n), t: new Float64Array(n).fill(-1e9) }; this.done = Math.max(this.done, 0); }
    const c = this.cols, colMs = SWEEP_MS / n;
    for (const k of this.chunks) {
      const a = Math.max(0, Math.ceil((this.done - k.t0) / k.dt)), b = Math.min(k.v.length, Math.floor((T - k.t0) / k.dt));
      for (let i = a; i < b; i++) {
        const t = k.t0 + i * k.dt, j = Math.floor((t % SWEEP_MS) / colMs), v = k.v[i];
        if (T - c.t[j] > SWEEP_MS / 2) { c.lo[j] = c.hi[j] = v; } else { if (v < c.lo[j]) c.lo[j] = v; if (v > c.hi[j]) c.hi[j] = v; }
        c.t[j] = t;
      }
    }
    this.done = Math.max(this.done, T);
    this.chunks = this.chunks.filter((k) => k.t0 + k.v.length * k.dt > T);

    // Stimulus marks.
    g.textAlign = "center";
    for (const [t] of this.stim) { const a = age(t); if (a < 0 || a > .96) continue; g.fillStyle = `rgba(255,190,110,${.95 - a * .6})`; const x = X(t); g.fillRect(x - 1, top - 6, 2, bot - top + 6); }
    // Raster and trace, in bands of age: newest brightest, like a slow phosphor.
    const rowH = (split - top) / this.n, bands = 16;
    for (let b = bands - 1; b >= 0; b--) {
      const a0 = b / bands, a1 = (b + 1) / bands, fade = Math.exp(-a0 * 1.5);
      g.fillStyle = b ? `rgba(125,255,178,${.95 * fade})` : "#d4ffe4"; g.beginPath();
      for (const [t, e] of this.spikes) { const a = age(t); if (a >= a0 && a < a1 && a < .97) g.rect(X(t), top + e * rowH, 1.6, Math.max(1.5, rowH - 1)); }
      g.fill();
    }
    const Y = (v) => mid - clamp(v / 200, -1, 1) * half;
    for (const [w, al] of [[5, .12], [1.4, .95]]) for (let b = 0; b < bands; b++) {
      g.strokeStyle = `rgba(125,255,178,${al * Math.exp(-(b / bands) * 1.5)})`; g.lineWidth = w; g.beginPath(); let pen = false;
      for (let j = 0; j < n; j++) {
        const a = age(c.t[j]); if (a < b / bands || a >= (b + 1) / bands || a > .97) { pen = false; continue; }
        const x = L + j + .5; pen ? g.lineTo(x, Y(c.hi[j])) : g.moveTo(x, Y(c.hi[j])); g.lineTo(x, Y(c.lo[j]) + .5); pen = true;
      }
      g.stroke();
    }
    const bx = X(T), grd = g.createRadialGradient(bx, mid, 0, bx, mid, 16); grd.addColorStop(0, "#d4ffe4cc"); grd.addColorStop(1, "#7dffb200");
    g.fillStyle = grd; g.fillRect(bx - 16, mid - 16, 32, 32);
  }
}

class Speaker { // plays the electrode's voltage as sound, the way physiologists listen to a rig
  on = false; at = 0;
  toggle() { this.on = !this.on; if (this.on) { this.ctx ??= new AudioContext(); this.ctx.resume(); this.at = 0; } return this.on; }
  push(f, speed) {
    if (!this.on || speed !== 1 || f.trace_uv.length < 200) return;
    const rate = f.trace_uv.length / (f.frame_ms / 1000), buf = this.ctx.createBuffer(1, f.trace_uv.length, rate), ch = buf.getChannelData(0);
    for (let i = 0; i < ch.length; i++) ch[i] = clamp(f.trace_uv[i] / 220, -1, 1);
    const s = this.ctx.createBufferSource(); s.buffer = buf; s.connect(this.ctx.destination);
    const now = this.ctx.currentTime; if (this.at < now + .02 || this.at > now + .6) this.at = now + .15;
    s.start(this.at); this.at += buf.duration;
  }
}

export function mountBench(root, engine) {
  root.innerHTML = `
  <div class="wb-case" role="group" aria-label="Simulated culture bench">
    <div class="wb-plate"><span class="wb-name">Wetware Emulator</span><span class="wb-tape">not real neurons</span>
      <span class="wb-status"><i class="wb-lamp wait"></i><span>starting</span></span></div>
    <p class="wb-say" aria-live="polite">Warming up the culture.</p>
    <div class="wb-main">
      <div class="wb-left"><div class="wb-screen"><div class="wb-tube"><canvas role="img" aria-label="Live spike raster for all electrodes and the voltage on one electrode"></canvas></div></div>
        <div class="wb-reads"></div></div>
      <div class="wb-ctl">
        <div class="wb-row"><span class="wb-lab">Electrodes</span><span class="wb-seg" role="group" aria-label="What clicking an electrode does">
          <button data-mode="stim" aria-pressed="true">Stimulate here</button><button data-mode="listen" aria-pressed="false">Listen here</button></span></div>
        <div class="wb-grid"></div>
        <div class="wb-key"><span><i class="k1"></i>stimulated</span><span><i class="k2"></i>on the screen</span><span>brighter = firing more</span></div>
        <div class="wb-knobs"></div>
        <div class="wb-fire"><button class="wb-go">Stimulate</button><button class="wb-btn" data-do="pause" aria-pressed="false">Pause</button></div>
      </div>
    </div>
    <div class="wb-tools" style="margin-top:14px">
      <button class="wb-btn" data-do="sound" aria-pressed="false">Sound</button>
      <button class="wb-btn" data-do="age">Age 30 days</button>
      <button class="wb-btn" data-do="reset">New dish</button>
      <button class="wb-btn" data-do="recording">Save recording as .h5</button>
      <button class="wb-btn" data-do="script">Save as Python</button>
    </div>
  </div>
  <div class="wb-paper"><div><h3>Response at each rate</h3><p class="wb-c1">Extra spikes per pulse, averaged over the second half of each train.</p><svg class="wb-rate" viewBox="0 0 520 230" role="img" aria-label="Chart of response against stimulation rate"></svg></div>
    <div><h3>Last train, pulse by pulse</h3><p class="wb-c2">Nothing sent yet.</p><svg class="wb-last" viewBox="0 0 440 230" role="img" aria-label="Chart of response to each pulse of the last train"></svg></div></div>`;
  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const tube = new Tube($(".wb-tube canvas")), speaker = new Speaker();
  const st = { stim: new Set([27, 28]), listen: 19, mode: "stim", paused: false, speed: 1, grid: null, smooth: [], dead: new Set(), points: [], waiting: new Map(), done: new Map(), frame: null, seed: 42, busy: false, epoch: 0 };
  const say = (msg, bad = false) => { const p = $(".wb-say"); p.textContent = msg; p.classList.toggle("bad", bad); };

  const amp = new Knob("Current", range(1, 60), 11, (v) => `${v} µA`, null, LIMIT_UA);
  const rate = new Knob("Rate", RATES, 0, (v) => `${v} per s`);
  const pulses = new Knob("Pulses", range(1, 20), 9, (v) => `${v}`);
  $(".wb-knobs").append(amp.root, rate.root, pulses.root);

  const reads = { time: "Time", age: "Culture age", alive: "Cells alive", els: "Electrodes", rate: "Array rate" };
  for (const [k, v] of Object.entries(reads)) $(".wb-reads").append(el(`<div class="wb-read">${v}<b data-r="${k}">-</b></div>`));
  const read = (k, v) => { $(`[data-r=${k}]`).textContent = v; };

  function buildGrid([rows, cols]) {
    st.grid = [rows, cols]; const g = $(".wb-grid"); g.style.gridTemplateColumns = `repeat(${cols}, 1fr)`; g.innerHTML = "";
    const n = rows * cols; st.stim = new Set([...st.stim].filter((e) => e < n)); if (!st.stim.size) st.stim.add(0); if (st.listen >= n) st.listen = 0;
    for (let e = 0; e < n; e++) g.append(el(`<button class="wb-el" data-e="${e}">${e}</button>`));
    marks(); if (st.live || !engine.ready) engine.call("listen", { electrode: st.listen }).catch(() => {});
  }
  function marks() {
    for (const b of $$(".wb-el")) {
      const e = +b.dataset.e, s = st.stim.has(e), l = st.listen === e, d = st.dead.has(e);
      b.classList.toggle("stim", s); b.classList.toggle("listen", l); b.classList.toggle("dead", d);
      b.setAttribute("aria-pressed", st.mode === "stim" ? s : l);
      b.setAttribute("aria-label", `Electrode ${e}${d ? ", dead" : ""}${s ? ", stimulated" : ""}${l ? ", on the screen" : ""}`);
    }
  }
  $(".wb-grid").addEventListener("click", (ev) => {
    const b = ev.target.closest(".wb-el"); if (!b) return; const e = +b.dataset.e;
    if (st.mode === "listen") { st.listen = e; engine.call("listen", { electrode: e }).catch((x) => say(x.message, true)); }
    else if (st.stim.has(e)) st.stim.delete(e); else st.stim.add(e);
    marks();
  });
  for (const b of $$("[data-mode]")) b.onclick = () => { st.mode = b.dataset.mode; $$("[data-mode]").forEach((x) => x.setAttribute("aria-pressed", x === b)); marks(); };

  // ---- charts
  const rx = (f) => 46 + (Math.log(f) / Math.log(80)) * 450;
  function drawRate() {
    const max = Math.max(10, ...st.points.map((p) => p.settled)) * 1.15, y = (v) => 190 - (clamp(v, 0, max) / max) * 165;
    let s = "";
    for (const f of [1, 2, 5, 10, 20, 40, 80]) s += `<line x1="${rx(f)}" x2="${rx(f)}" y1="25" y2="190" stroke="#e3e5df"/><text x="${rx(f)}" y="207" text-anchor="middle">${f}</text>`;
    s += `<line x1="46" x2="496" y1="190" y2="190" stroke="#9da298"/><text x="271" y="226" text-anchor="middle">pulses per second</text><text x="38" y="194" text-anchor="end">0</text><text x="38" y="${y(max / 1.15) + 4}" text-anchor="end">${Math.round(max / 1.15)}</text>`;
    const swept = st.points.filter((p) => p.sweep).sort((a, b) => a.frequency_hz - b.frequency_hz);
    if (swept.length > 1) s += `<polyline fill="none" stroke="#b13c10" stroke-width="2" points="${swept.map((p) => `${rx(p.frequency_hz)},${y(p.settled)}`).join(" ")}"/>`;
    st.points.forEach((p, i) => { const last = i === st.points.length - 1; s += `<circle cx="${rx(p.frequency_hz)}" cy="${y(p.settled)}" r="${last ? 6 : 4.5}" fill="${last || p.sweep ? "#b13c10" : "#fbfbf8"}" stroke="#b13c10" stroke-width="2"/>`; if (last || p.sweep) s += `<text class="num" x="${rx(p.frequency_hz) + (p.frequency_hz > 60 ? -4 : 10)}" y="${y(p.settled) - 11}" text-anchor="${p.frequency_hz > 60 ? "end" : "start"}">${Math.max(0, p.settled).toFixed(1)}</text>`; });
    if (!st.points.length) s += `<text x="271" y="110" text-anchor="middle">Send a train and its result lands here.</text>`;
    $(".wb-rate").innerHTML = s;
  }
  function drawLast(p) {
    $(".wb-last").style.display = p ? "" : "none";
    if (!p) { $(".wb-last").innerHTML = ""; $(".wb-c2").textContent = "Nothing sent yet."; return; }
    const v = p.per_pulse.map((x) => Math.max(0, x)), max = Math.max(5, ...v), w = 400 / v.length, bw = Math.min(26, w * .68); let s = `<line x1="24" x2="428" y1="190" y2="190" stroke="#9da298"/>`;
    v.forEach((x, i) => { const h = (x / max) * 155, cx = 26 + (i + .5) * w; s += `<rect x="${cx - bw / 2}" y="${190 - h}" width="${bw}" height="${h}" fill="#3b362a"/><text x="${cx}" y="207" text-anchor="middle">${i + 1}</text>`; if (v.length < 13) s += `<text class="num" x="${cx}" y="${184 - h}" text-anchor="middle">${Math.round(x)}</text>`; });
    $(".wb-last").innerHTML = s + `<text x="226" y="226" text-anchor="middle">pulse number</text>`;
    $(".wb-c2").textContent = `${p.n_pulses} ${p.n_pulses === 1 ? "pulse" : "pulses"} at ${p.frequency_hz} per second, ${p.amplitude_ua} µA. Extra spikes after each one.`;
  }
  drawRate(); drawLast(null);

  // ---- frames
  engine.onframe = (f) => {
    if (!st.grid || st.grid[0] !== f.grid[0] || st.grid[1] !== f.grid[1]) buildGrid(f.grid);
    if (st.frame && f.t_ms < st.frame.t_ms) tube.clear();
    st.frame = f; tube.push(f); speaker.push(f, st.speed);
    const hz = f.counts.map((c) => c / (f.frame_ms / 1000)); st.smooth = hz.map((r, i) => .75 * (st.smooth[i] || 0) + .25 * r);
    const btns = $$(".wb-el"); st.smooth.forEach((r, i) => btns[i].style.setProperty("--v", clamp(Math.sqrt(r / 45), 0, 1).toFixed(2)));
    if (f.dead.length !== st.dead.size) { st.dead = new Set(f.dead); marks(); }
    read("time", `${(f.t_ms / 1000).toFixed(1)} s`); read("age", `${Math.round(f.health.div)} days`); read("alive", `${(100 * f.health.alive_fraction).toFixed(0)} %`);
    read("els", `${f.health.working_electrodes} of ${f.counts.length}`); st.avg = .9 * (st.avg ?? f.rate_hz) + .1 * f.rate_hz; read("rate", `${Math.round(st.avg)} /s`);
    for (const r of f.runs || []) { const w = st.waiting.get(r.id); if (w) { st.waiting.delete(r.id); w(r); } else st.done.set(r.id, r); }
  };
  engine.onstatus = ({ state, text }) => { $(".wb-lamp").className = `wb-lamp ${state}`; $(".wb-status span").textContent = text; if (state === "live" && !st.live) { st.frame = null; tube.clear(); engine.call("listen", { electrode: st.listen }).catch(() => {}); } st.live = state === "live"; if (state === "live" && !st.greeted) { st.greeted = true; if (!st.busy) say("The culture is alive and firing on its own. Send it a pulse train, or pick one of the experiments."); } };
  const loop = (now) => { tube.draw(now, st.speed); requestAnimationFrame(loop); }; requestAnimationFrame(loop);

  // ---- actions
  const firstFrame = async () => { while (!st.live || !st.frame) await new Promise((r) => setTimeout(r, 50)); };
  const control = async (c) => { await engine.call("control", c); Object.assign(st, c); };
  const until = (ms) => new Promise((res, rej) => { const ep = st.epoch, t = st.frame.t_ms + ms; const k = setInterval(() => { if (ep !== st.epoch) { clearInterval(k); rej(new Error("stopped")); } else if (st.frame.t_ms >= t) { clearInterval(k); res(); } }, 40); });
  async function train({ a = amp.value, hz = rate.value, n = pulses.value, sweep = false } = {}) {
    const ep = st.epoch, r = await engine.call("stimulate", { electrodes: [...st.stim], amplitude_ua: a, n_pulses: n, frequency_hz: hz });
    const run = st.done.get(r.run) || await new Promise((res, rej) => { st.waiting.set(r.run, res); const k = setInterval(() => { if (ep !== st.epoch) { clearInterval(k); rej(new Error("stopped")); } }, 200); });
    run.sweep = sweep; st.points.push(run); if (st.points.length > 40) st.points.shift(); drawRate(); drawLast(run); return run;
  }
  async function guard(fn) {
    if (st.busy) return; if (engine.ready && !engine.live) say("Starting as soon as the engine has loaded."); st.busy = true; $(".wb-go").disabled = true; root.dispatchEvent(new CustomEvent("bench-busy", { detail: true }));
    try { await engine.ready; await firstFrame(); if (st.paused) await pause(false); await fn(); } catch (e) { if (e.message !== "stopped") say(e.message, true); }
    finally { st.busy = false; $(".wb-go").disabled = false; if (st.speed !== 1) await control({ speed: 1 }).catch(() => {}); root.dispatchEvent(new CustomEvent("bench-busy", { detail: false })); }
  }
  const pause = async (p) => { await control({ paused: p }); const b = $("[data-do=pause]"); b.setAttribute("aria-pressed", p); b.textContent = p ? "Resume" : "Pause"; };
  const refused = (m) => say(`Refused, nothing was sent. StimulationSafetyError: ${m}`, true);
  $(".wb-go").onclick = () => guard(async () => {
    if (!st.stim.size) return say("Pick at least one electrode to stimulate first.", true);
    say(`Sending ${pulses.value} ${pulses.value === 1 ? "pulse" : "pulses"} at ${rate.value} per second.`);
    let r; try { r = await train(); } catch (e) { if (e.message === "stopped") throw e; return refused(e.message); }
    say(r.n_pulses === 1 ? `The pulse set off ${Math.round(Math.max(0, r.first))} extra spikes across the array.` : `First pulse: ${Math.round(Math.max(0, r.first))} extra spikes. Second half of the train: ${Math.max(0, r.settled).toFixed(1)} per pulse.`);
  });
  const act = {
    pause: () => pause(!st.paused).catch((e) => say(e.message, true)),
    sound: () => { const on = speaker.toggle(); $("[data-do=sound]").setAttribute("aria-pressed", on); if (on) say(`You are hearing electrode ${st.listen}. Each click is a nearby cell firing.`); },
    age: () => guard(() => ageBy(30)),
    reset: () => reset(st.seed + 1).catch((e) => say(e.message, true)),
    script: async () => { try { download(await engine.call("script"), "wetware_session.py", "text/x-python"); } catch (e) { say(e.message, true); } },
    recording: async () => { say("Writing the file."); try { download(await engine.call("recording"), "wetware-recording.h5", "application/x-hdf5"); say("Saved up to the last two minutes as HDF5. wetware.load_hdf5 opens it."); } catch (e) { say(e.message, true); } },
  };
  for (const b of $$("[data-do]")) b.onclick = () => act[b.dataset.do]();
  async function ageBy(days) {
    const before = st.avg, h = await engine.call("age", { days }); await until(2500); // let the smoothed rate settle
    say(`${days} days later the culture is ${Math.round(h.div)} days old: ${Math.round(100 * h.alive_fraction)}% of cells alive, ${h.dead_electrodes.length} dead ${h.dead_electrodes.length === 1 ? "electrode" : "electrodes"}, and ${Math.round(st.avg)} spikes a second where there were ${Math.round(before)}.`);
    return h;
  }
  async function reset(seed) {
    st.epoch++; st.seed = seed; st.waiting.clear(); st.done.clear(); st.points = []; st.avg = undefined; st.smooth = []; drawRate(); drawLast(null);
    await engine.call("reset", { seed }); await engine.call("listen", { electrode: st.listen }); say(`A fresh dish, grown from seed ${seed}. The same seed always grows the same dish.`);
  }

  // ---- guided experiments
  const guided = {
    async tire() {
      st.points = []; drawRate(); amp.to(12); pulses.to(10); const out = [];
      if (st.frame.t_ms < 5000) { say("Recording the quiet culture first, for a baseline."); await until(5000 - st.frame.t_ms); }
      await control({ speed: 4 });
      for (const f of [1, 10, 80]) {
        rate.to(f); say(`Ten pulses, ${f} per second${f > 1 ? "" : ", faster than real time"}.`);
        out.push(await train({ a: 12, hz: f, n: 10, sweep: true })); if (f < 80) { say("Letting the synapses recover for four seconds."); await until(4000); }
      }
      const [a, b, c] = out.map((r) => Math.max(0, r.settled).toFixed(1));
      say(`Same pulse, different rate: ${a} extra spikes per pulse at 1 per second, ${b} at 10, ${c} at 80.${Math.max(b, c) < a * .6 ? " Driven fast, the synapses run out and the culture stops answering." : ""}`);
      return out;
    },
    async unsafe() { amp.to(55); try { await engine.call("stimulate", { electrodes: [...st.stim], amplitude_ua: 55, n_pulses: 1, frequency_hz: rate.value }); } catch (e) { refused(e.message); return e.message; } },
    async old() { say("Thirty days pass."); return ageBy(30); },
  };
  return { state: st, reset, script: () => engine.call("script"), run: (name) => guard(guided[name]) };
}
