# Allosteric chaperone explorer — local app

A browser front end for Step 5 of the pipeline. Drop a PDB in, watch the scan
run, then explore the result in 3D instead of reading CSVs and reopening PyMOL.

```
python app.py
```

It prints a URL, opens your browser, and binds to `127.0.0.1` only — nothing is
exposed to the network.

## Install

```bash
pip install flask scikit-learn          # scikit-learn is already a Step 5 dependency
```

Then populate the two vendored JavaScript libraries so the app works offline:

```bash
mkdir -p static/vendor && cd static/vendor
npm pack 3dmol@2.1.0 && tar -xzf 3dmol-2.1.0.tgz package/build/3Dmol-min.js --strip-components=2
npm pack plotly.js-dist-min@2.35.2 && tar -xzf plotly.js-dist-min-2.35.2.tgz package/plotly.min.js --strip-components=1
rm -f *.tgz && cd ../..
```

**This step is optional.** If `static/vendor/` is empty the page falls back to a
CDN and works exactly the same, as long as you have internet. Vendoring just
removes that dependency — worth doing if you might be presenting on conference
wifi.

## Layout

```
app.py                      Flask server: upload, job runner, SSE, results API
templates/index.html        single page
static/app.js               front end: 3D viewer, plots, tables
static/style.css
static/vendor/              3Dmol.js + Plotly (optional; CDN fallback otherwise)
uploads/                    PDBs you drop in
results/app_runs/<job_id>/  one folder per run, same files the CLI writes
```

## What it does

**Run.** Drop a PDB (or press *fetch 1QM2 from RCSB*), set the chain and watch
set, press **Run the scan**. It calls `run_exhaustive_dual_site_ml` — the same
function the CLI calls, with the same defaults. About 6 minutes for a
104-residue chain on two cores.

**Watch.** Progress streams over Server-Sent Events: a stage checklist, a live
log, and facts as they are discovered — residue count, the disulfide it found,
whether the Fiedler partition separates the two cysteines, the top distal sites,
the best pair, the ML R². You can leave the tab and come back; the stream
replays from the start.

**Explore.** Eight tabs:

| Tab | What's there |
|---|---|
| **Structure** | 3Dmol viewer. Colour by rescue score, secondary structure, or side of the disulfide. Highlight any architecture — its two anchors render as spheres joined by a dashed line. Hover any residue for its rescue score. |
| **Architectures** | One card per ML-proposed architecture, with span, cooperativity and modality, plus the mean rescue profile of each cluster. The banner states the disulfide-hypothesis verdict for *this* run. |
| **Landscape** | The mutation × probe heatmap. Click a cell to send both residues to the 3D view. |
| **Sites** | All 104 sites, sortable, with a *distal only* filter. Click a row to zoom the structure to it. |
| **Pairs** | The refined dual-site pairs, filterable to crossing pairs only. |
| **Mutations** | The ΔΔG scan with HGMD and cysteine filters, and the published Eris value alongside where one exists. |
| **Validation** | The four honest checks, with their caveats written into the cards. |
| **Files** | Download anything the run wrote. |

**Reopen.** Finished runs are re-adopted from `results/app_runs/` on startup, so
restarting the server does not lose results. Pick one from *reopen a previous
run*.

## Things to know

- **One run at a time.** A second submission is refused while one is going. The
  pipeline is CPU-bound; running two would just make both slower.
- **The app is a reader, not a second implementation.** Every number it shows
  comes from the same `summary.json` and CSVs the CLI writes. If a table in the
  browser and a CSV ever disagree, the CSV is right and the UI has a bug.
- **The ΔΔG tab carries a warning, and it is not decoration.** Those values are
  a structural descriptor, not a calibrated free energy — see
  `RESULTS_step5.md` §6b. The Validation tab shows the Eris benchmark so the
  number is never out of sight while you browse.
- **The heatmap is binned.** It averages the 19 substitutions at each position,
  giving 104 × 104 rather than 1,976 × 104, because a browser cannot usefully
  draw two hundred thousand cells. The full matrix is in
  `run_*_rescue_matrix.npy`.
- **Keep *refine top* at 300 or more.** Below about 100 the refined pair set
  stops containing crossing pairs and the disulfide test goes undefined. The app
  will tell you when that happens rather than showing a misleading p-value.
- **Steps 1–4 still live on the command line.** `master.py` is unchanged. Their
  outputs are PyMOL scripts and matplotlib PNGs, which a browser adds nothing to.

## If something breaks

| Symptom | Cause |
|---|---|
| "3Dmol or Plotly did not load" | `static/vendor/` is empty *and* there's no internet for the CDN fallback. Run the vendoring commands above. |
| "That file has no ATOM records" | The upload isn't a PDB, or it's a header-only or mmCIF file. |
| Run fails immediately | Usually a chain ID that isn't in the file. The error and traceback appear in the log panel. |
| `0 mutations` or no disulfide found | Wrong chain, or the structure has no SG atoms. Check the setup line in the log. |
| Port 5000 in use | On macOS that's often AirPlay Receiver. Change the port at the bottom of `app.py`. |

---

## Hosted demo build

`demo_build/` produces a static copy of this app that runs with no Python at
all: open `index.html` and every tab works. It exists so the app can be shown
on a machine that cannot run the pipeline — a borrowed laptop, or a conference
room when the cluster is down.

What it is, precisely:

- `static/app.js` is **byte-identical** to the file this app serves. The demo
  does not use a different front end.
- `static/demo-shim.js` stands in for Flask. It patches `fetch` and
  `EventSource` to answer the five endpoints `app.js` calls, from static JSON.
- Every number it serves was written by `exhaustive_dual_site_ml.py` on a real
  1QM2 run. The shim computes no science.
- The one invention is the clock. `Run the scan` replays that run's **recorded
  progress events**, with their real elapsed seconds compressed by a factor of
  15, so a ten-minute scan replays in about forty seconds. Append
  `?speed=1` for real time, or `?speed=40` to go faster.
- Dense per-mutation ticks are thinned to keep the browser from holding
  thousands of timers. Stage boundaries and every event carrying data are kept.

What it cannot do: upload another structure, or run a scan. Those need the
local app.

### Rebuilding it

```bash
python demo_build/record_events.py     # ~10 min: one real run + its event log
python demo_build/build_payloads.py    # bakes app.py's API responses to JSON
```

`record_events.py` calls the pipeline with the same `progress` callback shape
`app.py` uses, so the recorded events are the ones the live app would stream.
`build_payloads.py` imports `app.py`'s own `_json_safe` and reuses its endpoint
logic, so the static payloads cannot drift from what Flask would return.

The result is `demo_build/site/`, which is self-contained and can be served by
any static host or opened from disk.
