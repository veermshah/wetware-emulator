import { mountBench, download } from "./bench.js";

class Engine {
  constructor(mode) {
    this.onframe = this.onstatus = this.onout = () => {}; this.n = 0; this.pending = new Map();
    this.w = new Worker(`./engine-worker.js?mode=${mode}`, { type: "module" });
    this.ready = new Promise((ok, no) => { this.ok = ok; this.no = no; }); this.ready.catch(() => {});
    this.w.onerror = (e) => this.fail(e.message || "this browser could not start the engine");
    this.w.onmessage = ({ data: d }) => {
      if (d.event === "frame") this.onframe(JSON.parse(d.json));
      else if (d.event === "progress") this.onstatus({ state: "wait", text: d.text });
      else if (d.event === "ready") { this.live = true; this.onstatus({ state: "live", text: "live in your browser" }); this.ok(); }
      else if (d.event === "crash") this.fail(d.text);
      else if (d.event === "out") this.onout(d.text);
      else { const p = this.pending.get(d.id); this.pending.delete(d.id); d.ok ? p.ok(d.result) : p.no(new Error(d.error)); }
    };
  }
  fail(text) { this.dead = true; this.no(new Error(text)); this.onstatus({ state: "bad", text: "engine stopped" }); for (const p of this.pending.values()) p.no(new Error(text)); this.pending.clear(); }
  async call(method, params = {}) { await this.ready; if (this.dead) throw new Error("The engine stopped. Reload the page to start it again."); return new Promise((ok, no) => { const id = ++this.n; this.pending.set(id, { ok, no }); this.w.postMessage({ id, method, params }); }); }
}

// ---- bench
const root = document.getElementById("bench"), engine = new Engine("bench"), bench = mountBench(root, engine);
document.addEventListener("visibilitychange", () => { if (engine.live) engine.call("visible", { visible: !document.hidden }); });

// While Python loads, play a recording the same engine made at build time.
fetch("./intro.json").then((r) => r.json()).then((frames) => {
  let i = 0; const k = setInterval(() => { if (engine.live || engine.dead) return clearInterval(k); if (i === frames.length) i = 0; engine.onframe(frames[i++]); }, 100);
}).catch(() => {});

const xs = document.querySelectorAll("[data-x]");
for (const b of xs) b.onclick = () => { if (innerWidth < 1080) root.scrollIntoView({ block: "start" }); bench.run(b.dataset.x); };
root.addEventListener("bench-busy", (e) => xs.forEach((b) => { b.disabled = e.detail; }));

// ---- editor
const $ = (id) => document.getElementById(id), code = $("code"), out = $("out"), tabs = [...document.querySelectorAll("[data-script]")];
let runner, running = false;
const show = async (tab) => { tabs.forEach((t) => t.setAttribute("aria-pressed", t === tab)); code.value = await (await fetch(`./scripts/${tab.dataset.script}.py`)).text(); code.scrollTop = 0; out.textContent = ""; };
tabs.forEach((t) => { t.onclick = () => show(t); }); show(tabs[0]);
code.addEventListener("input", () => tabs.forEach((t) => t.setAttribute("aria-pressed", false)));
code.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); run(); } });
const print = (s) => { out.textContent += s + "\n"; out.scrollTop = out.scrollHeight; };
async function run() {
  if (running) { runner.w.terminate(); runner.fail("Stopped."); runner = null; return; }
  running = true; $("run").textContent = "Stop"; out.textContent = ""; out.classList.remove("bad");
  if (!runner) { runner = new Engine("script"); runner.onstatus = ({ state, text }) => { if (state === "wait") $("took").textContent = text; }; }
  runner.onout = print;
  try { await runner.ready; $("took").textContent = "running"; const t = performance.now(); await runner.call("run", { code: code.value }); $("took").textContent = `finished in ${((performance.now() - t) / 1000).toFixed(1)} s`; }
  catch (e) { print(e.message); $("took").textContent = ""; if (e.message !== "Stopped.") out.classList.add("bad"); if (runner?.dead) runner = null; }
  running = false; $("run").textContent = "Run";
}
$("run").onclick = run;
$("save").onclick = () => download(code.value, "experiment.py", "text/x-python");
$("mine").onclick = async () => { const s = await bench.script(); tabs.forEach((t) => t.setAttribute("aria-pressed", false)); code.value = s; out.textContent = ""; };
for (const b of document.querySelectorAll("[data-copy]")) b.onclick = async () => { await navigator.clipboard.writeText(b.closest(".cmd").querySelector("code").textContent); b.textContent = "Copied"; setTimeout(() => { b.textContent = "Copy"; }, 1500); };
