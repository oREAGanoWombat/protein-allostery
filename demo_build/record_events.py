"""Record one real Step 5 run's progress events, in the exact shape app.py streams."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from app import _json_safe
from exhaustive_dual_site_ml import run_exhaustive_dual_site_ml

OUT = Path(__file__).resolve().parent
events, t0 = [], time.time()

def progress(frac, stage, message, **extra):
    events.append({"type": "progress", "fraction": round(float(frac), 4),
                   "stage": stage, "message": message,
                   "t": int(time.time() - t0),
                   "extra": _json_safe(extra) if extra else None})

summary = run_exhaustive_dual_site_ml(
    pdb_path="structures/1QM2.pdb", output_dir=str(OUT / "run"), filename="run",
    chain_id="A", watch_sites=(189, 195, 196, 197, 198, 199, 203),
    n_architectures=3, refine_top=300, full_dual=False,
    n_permutations=200, make_figures=True, progress=progress)

events.append({"type": "done", "summary": _json_safe(summary),
               "t": int(time.time() - t0)})   # the replay orders by t
(OUT / "events.json").write_text(json.dumps(events))
print(f"recorded {len(events)} events in {time.time()-t0:.0f}s")
