// Runs the wetware package in the browser with Pyodide. One worker streams the live bench;
// a second one (mode "script") runs the visitor's own code.
import { loadPyodide } from "./pyodide/pyodide.mjs";

const base = new URL(".", self.location.href).href;
const mode = new URL(self.location.href).searchParams.get("mode") || "bench";
const post = (m) => self.postMessage(m);
const lastLine = (e) => String(e.message || e).trim().split("\n").at(-1).replace(/^[\w.]+(Error|Exception): /, "");
let py, call, speed = 1, paused = false, hidden = false, due = 0;

const GLUE = `
import json
from wetware import Culture
from wetware.bench import Bench
bench = None
def reset(seed):
    global bench
    bench = Bench(Culture(n_neurons=1000, seed=seed))
def call(method, params):
    p = json.loads(params)
    if method == "reset":
        reset(p["seed"])
        return "{}"
    if method == "step":
        return json.dumps(bench.step())
    if method == "script":
        return bench.script()
    if method == "recording":
        bench.recording().to_hdf5("/tmp/recording.h5")
        return ""
    if method not in ("stimulate", "listen", "age"):
        raise ValueError(f"unknown method {method}")
    return json.dumps(getattr(bench, method)(**p))
`;

async function boot() {
  post({ event: "progress", text: "loading Python" });
  py = await loadPyodide({ indexURL: base + "pyodide/", stdout: (s) => post({ event: "out", text: s }), stderr: (s) => post({ event: "out", text: s }) });
  post({ event: "progress", text: "loading NumPy" });
  await py.loadPackage("numpy", { messageCallback: () => {} });
  const { wheel } = await (await fetch(base + "manifest.json")).json();
  py.unpackArchive(await (await fetch(base + wheel)).arrayBuffer(), "wheel");
  if (mode === "script") { await py.runPythonAsync("import wetware"); return post({ event: "ready" }); }
  post({ event: "progress", text: "growing 1,000 neurons" });
  await py.runPythonAsync(GLUE);
  call = py.globals.get("call");
  call("reset", JSON.stringify({ seed: 42 }));
  post({ event: "ready" });
  due = performance.now(); tick();
}

function tick() {
  if (paused || hidden) { due = performance.now(); return setTimeout(tick, 80); }
  try { post({ event: "frame", json: call("step", "{}") }); } catch (e) { return post({ event: "crash", text: lastLine(e) }); }
  due += 100 / speed;
  const now = performance.now();
  if (due < now - 400) due = now; // slower than real time: carry on from here
  setTimeout(tick, Math.max(0, due - now));
}

self.onmessage = async ({ data: { id, method, params } }) => {
  try {
    let result = null;
    if (method === "control") { if ("speed" in params) { speed = params.speed; due = performance.now(); } if ("paused" in params) paused = params.paused; }
    else if (method === "visible") hidden = !params.visible;
    else if (method === "run") {
      const ns = py.toPy({ __name__: "__main__" });
      try { await py.runPythonAsync(params.code, { globals: ns, filename: "experiment.py" }); } finally { ns.destroy(); }
    } else if (method === "recording") {
      await py.loadPackage("h5py", { messageCallback: () => {} });
      call(method, "{}"); result = py.FS.readFile("/tmp/recording.h5");
    } else { const r = call(method, JSON.stringify(params || {})); result = method === "script" ? r : JSON.parse(r); }
    post({ id, ok: true, result });
  } catch (e) { post({ id, ok: false, error: method === "run" ? trace(e) : lastLine(e) }); }
};
// Keep the visitor's own frames and the error; drop Pyodide's internals.
function trace(e) { const s = String(e.message || e).trim(), i = s.indexOf('  File "experiment.py"'); return i < 0 ? s.split("\n").slice(-6).join("\n") : "Traceback (most recent call last):\n" + s.slice(i); }

boot().catch((e) => post({ event: "crash", text: String(e.message || e) }));
