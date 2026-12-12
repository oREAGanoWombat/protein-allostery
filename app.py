"""
app.py — local web UI for the allosteric chaperone pipeline.

Run it:

    python app.py

then open http://127.0.0.1:5000 in a browser. Drop a PDB on the page, press Run,
and watch the scan go.

Nothing leaves your machine. The server binds to 127.0.0.1 and 3Dmol.js and
Plotly are vendored under static/vendor/ rather than pulled from a CDN, so the
whole app works with the network off. The one exception is the "fetch 1QM2 from
RCSB" convenience button, which obviously needs the internet; dropping a local
PDB file does not.

What it runs is Step 5 — `exhaustive_dual_site_ml.run_exhaustive_dual_site_ml`.
Steps 1-4 of master.py are unchanged and still run from the command line; their
outputs are PyMOL scripts and matplotlib PNGs, which a browser adds nothing to.

Design notes
------------
* One job at a time, in a background thread. The pipeline is CPU-bound NumPy,
  which releases the GIL inside LAPACK calls, so the Flask thread stays
  responsive enough to stream progress.
* Progress reaches the browser over Server-Sent Events, which is a plain HTTP
  response that stays open - no websocket dependency.
* Every number the UI shows comes from the same `summary.json` and CSVs the CLI
  writes. The UI is a reader, never a second implementation. If the page and a
  CSV ever disagree, the CSV is right.
"""

import json
import queue
import secrets
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from flask import (Flask, Response, abort, jsonify, render_template,
                   request, send_file)

from exhaustive_dual_site_ml import (DEFAULT_WATCH, ERIS_TABLE2,
                                     HGMD_PATHOGENIC_MUTATIONS,
                                     run_exhaustive_dual_site_ml)

BASE = Path(__file__).resolve().parent
UPLOADS = BASE / "uploads"
RUNS = BASE / "results" / "app_runs"
for d in (UPLOADS, RUNS):
    d.mkdir(parents=True, exist_ok=True)

MAX_PDB_BYTES = 32 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_PDB_BYTES


# ==============================================================================
# Job state
# ==============================================================================

class Job:
    """One pipeline run. Holds its own event queue so SSE clients can catch up."""

    def __init__(self, job_id, pdb_path, chain, params):
        self.id = job_id
        self.pdb_path = Path(pdb_path)
        self.chain = chain
        self.params = params
        self.outdir = RUNS / job_id
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.events = []                      # replayed to late subscribers
        self.subscribers = []                 # list[queue.Queue]
        self.state = "queued"                 # queued | running | done | error
        self.summary = None
        self.error = None
        self.started = datetime.now()
        self._lock = threading.Lock()

    def publish(self, event):
        event.setdefault("t", round((datetime.now() - self.started).total_seconds(), 1))
        with self._lock:
            self.events.append(event)
            dead = []
            for q in self.subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self.subscribers.remove(q)

    def subscribe(self):
        q = queue.Queue(maxsize=1000)
        with self._lock:
            backlog = list(self.events)
            self.subscribers.append(q)
        return q, backlog

    def unsubscribe(self, q):
        with self._lock:
            if q in self.subscribers:
                self.subscribers.remove(q)


JOBS = {}
JOBS_LOCK = threading.Lock()
ACTIVE = {"id": None}


def rehydrate():
    """
    Re-adopt finished runs left on disk by an earlier session, so restarting the
    server does not strand results you already paid for.
    """
    found = 0
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or d.name in JOBS:
            continue
        summaries = sorted(d.glob("run_*_summary.json"))
        if not summaries:
            continue
        pdbs = sorted(UPLOADS.glob(f"{d.name}_*"))
        if not pdbs:
            continue
        try:
            summary = json.loads(summaries[-1].read_text())
        except (OSError, json.JSONDecodeError):
            continue
        job = Job(d.name, pdbs[0], summary.get("chain", "A"), {})
        job.state = "done"
        job.summary = _json_safe(summary)
        job.started = datetime.fromtimestamp(d.stat().st_mtime)
        with JOBS_LOCK:
            JOBS[d.name] = job
        found += 1
    return found


def _json_safe(obj):
    """NumPy and pandas types are not JSON-serialisable; make them so."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat(timespec="seconds")
    return obj


def run_job(job):
    """Execute one pipeline run and stream its progress. Runs in a worker thread."""
    job.state = "running"
    job.publish({"type": "state", "state": "running"})

    t0 = time.time()

    def progress(frac, stage, message, **extra):
        job.publish({"type": "progress", "fraction": round(float(frac), 4),
                     "stage": stage, "message": message,
                     "t": int(time.time() - t0),
                     "extra": _json_safe(extra) if extra else None})

    try:
        summary = run_exhaustive_dual_site_ml(
            pdb_path=str(job.pdb_path),
            output_dir=str(job.outdir),
            filename="run",
            chain_id=job.chain,
            watch_sites=tuple(job.params["watch_sites"]),
            n_architectures=job.params["architectures"],
            refine_top=job.params["refine_top"],
            full_dual=job.params["full_dual"],
            n_permutations=job.params["permutations"],
            make_figures=True,
            progress=progress,
        )
        job.summary = _json_safe(summary)
        job.state = "done"
        job.publish({"type": "done", "summary": job.summary})
    except Exception as exc:                                  # noqa: BLE001
        job.state = "error"
        job.error = f"{type(exc).__name__}: {exc}"
        job.publish({"type": "error", "error": job.error,
                     "traceback": traceback.format_exc()[-4000:]})
    finally:
        if ACTIVE["id"] == job.id:
            ACTIVE["id"] = None


# ==============================================================================
# Routes
# ==============================================================================

@app.route("/")
def index():
    return render_template("index.html", default_watch=",".join(map(str, DEFAULT_WATCH)))


@app.post("/api/run")
def api_run():
    if ACTIVE["id"] is not None:
        running = JOBS.get(ACTIVE["id"])
        if running and running.state == "running":
            return jsonify({"error": "A run is already going. Wait for it or reload."}), 409

    upload = request.files.get("pdb")
    if upload is None or not upload.filename:
        return jsonify({"error": "No PDB file was uploaded."}), 400
    if not upload.filename.lower().endswith((".pdb", ".ent", ".txt")):
        return jsonify({"error": "Expected a .pdb file."}), 400

    job_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(3)
    safe_name = "".join(c for c in Path(upload.filename).name
                        if c.isalnum() or c in "._-") or "structure.pdb"
    pdb_path = UPLOADS / f"{job_id}_{safe_name}"
    upload.save(pdb_path)

    head = pdb_path.read_text(errors="replace")[:400_000]
    if "ATOM  " not in head:
        pdb_path.unlink(missing_ok=True)
        return jsonify({"error": "That file has no ATOM records - is it really a PDB?"}), 400

    def _int_list(raw, fallback):
        try:
            vals = [int(x) for x in str(raw).replace(",", " ").split()]
            return vals or list(fallback)
        except ValueError:
            return list(fallback)

    params = {
        "watch_sites": _int_list(request.form.get("watch_sites", ""), DEFAULT_WATCH),
        "architectures": max(2, min(6, int(request.form.get("architectures", 3) or 3))),
        "refine_top": max(50, min(5356, int(request.form.get("refine_top", 300) or 300))),
        "permutations": max(0, min(500, int(request.form.get("permutations", 200) or 200))),
        "full_dual": request.form.get("full_dual") == "on",
    }

    job = Job(job_id, pdb_path, (request.form.get("chain") or "A").strip()[:2], params)
    with JOBS_LOCK:
        JOBS[job_id] = job
    ACTIVE["id"] = job_id
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return jsonify({"job_id": job_id, "params": params, "chain": job.chain})


@app.get("/api/stream/<job_id>")
def api_stream(job_id):
    job = JOBS.get(job_id)
    if job is None:
        abort(404)

    def gen():
        q, backlog = job.subscribe()
        try:
            for ev in backlog:
                yield f"data: {json.dumps(ev)}\n\n"
            if job.state in ("done", "error"):
                yield "data: {\"type\": \"close\"}\n\n"
                return
            while True:
                try:
                    ev = q.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"        # stop proxies idling us out
                    continue
                yield f"data: {json.dumps(ev)}\n\n"
                if ev.get("type") in ("done", "error"):
                    yield "data: {\"type\": \"close\"}\n\n"
                    return
        finally:
            job.unsubscribe(q)

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                             "Connection": "keep-alive"})


def _find(job, suffix):
    hits = sorted(job.outdir.glob(f"run_*{suffix}"))
    return hits[-1] if hits else None


@app.get("/api/results/<job_id>")
def api_results(job_id):
    """Everything the explorer needs, in one payload."""
    job = JOBS.get(job_id)
    if job is None:
        abort(404)
    if job.state != "done":
        return jsonify({"error": f"Run is {job.state}."}), 409

    def table(suffix, cols=None, limit=None):
        f = _find(job, suffix)
        if f is None:
            return []
        df = pd.read_csv(f)
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        if limit:
            df = df.head(limit)
        return _json_safe(df.replace({np.nan: None}).to_dict("records"))

    sites = table("_site_rankings.csv")
    distal = table("_distal_site_rankings.csv")
    pairs = table("_dual_site_pairs.csv", limit=500)
    arch = table("_architectures.csv")
    members = table("_architecture_members.csv")
    t4 = table("_table4_comparison.csv")
    imp = table("_feature_importance.csv")

    ddg_f = _find(job, "_ddg_cys_inclusive.csv")
    ddg_top = []
    if ddg_f is not None:
        d = pd.read_csv(ddg_f)
        d["is_hgmd"] = d["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS)
        d["eris_published"] = d["mutID"].map(lambda m: ERIS_TABLE2.get(m, (None, None))[1])
        keep = ["mutID", "res_seq", "wt_aa", "mut_aa", "sse", "ddG_total",
                "ddG_disulfide", "breaks_disulfide", "introduces_cys",
                "cys_scramble_risk", "is_hgmd", "eris_published"]
        d = d[[c for c in keep if c in d.columns]]
        ddg_top = _json_safe(pd.concat([
            d.nlargest(150, "ddG_total"), d.nsmallest(60, "ddG_total"),
            d[d.get("breaks_disulfide", False) == True],          # noqa: E712
            d[d.get("is_hgmd", False) == True],                    # noqa: E712
        ]).drop_duplicates("mutID").replace({np.nan: None}).to_dict("records"))

    return jsonify({
        "job_id": job_id, "summary": job.summary, "sites": sites, "distal": distal,
        "pairs": pairs, "architectures": arch, "members": members,
        "table4": t4, "importance": imp, "ddg": ddg_top,
        "files": sorted(p.name for p in job.outdir.iterdir() if p.is_file()),
    })


@app.get("/api/heatmap/<job_id>")
def api_heatmap(job_id):
    """
    The 1,976 x 104 rescue matrix, binned down to something a browser can draw.
    Rows are averaged within each residue, giving one row per mutated position:
    104 x 104, which is both legible and honest about what it shows.
    """
    job = JOBS.get(job_id)
    if job is None or job.state != "done":
        abort(404)
    mat_f, meta_f = _find(job, "_rescue_matrix.npy"), _find(job, "_mutant_baselines.csv")
    if mat_f is None or meta_f is None:
        abort(404)
    mat = np.load(mat_f)
    meta = pd.read_csv(meta_f)
    sites = sorted(meta["res_seq"].unique().tolist())
    rows, labels = [], []
    for rs in sites:
        idx = meta.index[meta["res_seq"] == rs].to_numpy()
        rows.append(mat[idx].mean(0))
        labels.append(int(rs))
    z = np.round(np.array(rows), 4)
    return jsonify({
        "z": _json_safe(z), "mutated_residues": labels, "probe_sites": sites,
        "worst": float(np.nanmin(z)), "note":
            "each row averages the 19 substitutions at that position",
    })


@app.get("/api/structure/<job_id>")
def api_structure(job_id):
    job = JOBS.get(job_id)
    if job is None:
        abort(404)
    return send_file(job.pdb_path, mimetype="chemical/x-pdb")


@app.get("/api/download/<job_id>/<path:name>")
def api_download(job_id, name):
    job = JOBS.get(job_id)
    if job is None:
        abort(404)
    target = (job.outdir / name).resolve()
    if job.outdir.resolve() not in target.parents or not target.is_file():
        abort(404)
    return send_file(target, as_attachment=True)


@app.get("/api/jobs")
def api_jobs():
    rehydrate()
    with JOBS_LOCK:
        return jsonify([
            {"job_id": j.id, "state": j.state, "chain": j.chain,
             "pdb": j.pdb_path.name,
             "started": j.started.isoformat(timespec="seconds"),
             "label": f"{j.pdb_path.name.split('_', 3)[-1]} · chain {j.chain} · "
                      f"{j.started.strftime('%d %b %H:%M')}"}
            for j in sorted(JOBS.values(), key=lambda x: x.started, reverse=True)
        ])


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    print("=" * 66)
    print("  Allosteric chaperone explorer")
    print(f"  {url}")
    print("  Local only. Ctrl-C to stop.")
    print("=" * 66)
    n = rehydrate()
    if n:
        print(f"  Re-adopted {n} finished run(s) from results/app_runs/")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
