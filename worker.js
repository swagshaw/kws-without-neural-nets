// Runs the unmodified kws.py under Pyodide, off the main thread. Audio never leaves the page.
const VERSION = "0.29.3", CDN = `https://cdn.jsdelivr.net/pyodide/v${VERSION}/full/`;
importScripts(CDN + "pyodide.js");

async function boot() {
  const py = await loadPyodide({ indexURL: CDN });
  postMessage({ stage: "Loading NumPy" });
  await py.loadPackage("numpy");
  postMessage({ stage: "Loading the model (6 MB)" });
  await Promise.all(["kws.py", "model.npz"].map(async (name) => {
    const r = await fetch(name);
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    py.FS.writeFile(name, new Uint8Array(await r.arrayBuffer()));
  }));
  return py.runPython(`
import sys, time
sys.path.insert(0, ".")
import numpy as np
from kws import KeywordSpotter, fit_length
spotter = KeywordSpotter()
def answer(samples):
    x = fit_length(np.clip(np.rint(np.asarray(samples.to_py())*32768.), -32768, 32767))
    start = time.perf_counter()
    scores, heard, aligned, flat = spotter.explain(x)
    ms = (time.perf_counter()-start)*1000
    return [np.ascontiguousarray(a, "f4").tobytes() for a in (scores, heard, aligned)]+[flat, ms]
answer`);
}

const ready = boot();
ready.then(() => postMessage({ ready: true }), (e) => postMessage({ error: String(e.message || e) }));

onmessage = async ({ data }) => {
  try {
    const answer = await ready, out = answer(data.samples), [scores, heard, aligned, flat, ms] = out.toJs();
    out.destroy();
    const floats = (b) => new Float32Array(b.slice().buffer);
    postMessage({ id: data.id, scores: floats(scores), heard: floats(heard), aligned: floats(aligned), flat, ms });
  } catch (e) {
    postMessage({ id: data.id, error: String(e.message || e) });
  }
};
