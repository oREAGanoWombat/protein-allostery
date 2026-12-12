"""Bake app.py's API responses into static JSON, using app.py's own logic."""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from app import _json_safe
from exhaustive_dual_site_ml import ERIS_TABLE2, HGMD_PATHOGENIC_MUTATIONS

HERE = Path(__file__).resolve().parent
# argv: [run_dir] [file_prefix] - defaults to the recorded run from record_events.py
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "run"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "run_"
SITE = HERE / "site" / "demo"
JOB = "demo-1qm2"
SITE.mkdir(parents=True, exist_ok=True)
(SITE / "files").mkdir(exist_ok=True)

def find(suffix):
    hits = sorted(RUN.glob(f"{PREFIX}*{suffix}"))
    return hits[-1] if hits else None

def table(suffix, limit=None):
    f = find(suffix)
    if f is None:
        return []
    df = pd.read_csv(f)
    if limit:
        df = df.head(limit)
    return _json_safe(df.replace({np.nan: None}).to_dict("records"))

summary = json.loads(find("_summary.json").read_text())

ddg_f = find("_ddg_cys_inclusive.csv")
d = pd.read_csv(ddg_f)
d["is_hgmd"] = d["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS)
d["eris_published"] = d["mutID"].map(lambda m: ERIS_TABLE2.get(m, (None, None))[1])
keep = ["mutID", "res_seq", "wt_aa", "mut_aa", "sse", "ddG_total", "ddG_disulfide",
        "breaks_disulfide", "introduces_cys", "cys_scramble_risk", "is_hgmd",
        "eris_published"]
d = d[[c for c in keep if c in d.columns]]
ddg_top = _json_safe(pd.concat([
    d.nlargest(150, "ddG_total"), d.nsmallest(60, "ddG_total"),
    d[d.get("breaks_disulfide", False) == True],      # noqa: E712
    d[d.get("is_hgmd", False) == True],                # noqa: E712
]).drop_duplicates("mutID").replace({np.nan: None}).to_dict("records"))

# the .npy rescue matrix is not bundled (the static host will not serve it),
# so it is left out of the list rather than shown as a link that 404s
BUNDLED = {".csv", ".json", ".png", ".pml"}
files = sorted(p.name for p in RUN.iterdir()
               if p.is_file() and p.suffix in BUNDLED)
results = {"job_id": JOB, "summary": _json_safe(summary),
           "sites": table("_site_rankings.csv"),
           "distal": table("_distal_site_rankings.csv"),
           "pairs": table("_dual_site_pairs.csv", limit=500),
           "architectures": table("_architectures.csv"),
           "members": table("_architecture_members.csv"),
           "table4": table("_table4_comparison.csv"),
           "importance": table("_feature_importance.csv"),
           "ddg": ddg_top, "files": files}
(SITE / "results.json").write_text(json.dumps(results))

mat = np.load(find("_rescue_matrix.npy"))
meta = pd.read_csv(find("_mutant_baselines.csv"))
sites = sorted(meta["res_seq"].unique().tolist())
rows = [mat[meta.index[meta["res_seq"] == rs].to_numpy()].mean(0) for rs in sites]
z = np.round(np.array(rows), 4)
(SITE / "heatmap.json").write_text(json.dumps({
    "z": _json_safe(z), "mutated_residues": [int(s) for s in sites],
    "probe_sites": [int(s) for s in sites], "worst": float(np.nanmin(z)),
    "note": "each row averages the 19 substitutions at that position"}))

(SITE / "jobs.json").write_text(json.dumps([{
    "job_id": JOB, "state": "done", "chain": "A", "pdb": "1QM2.pdb",
    "started": "2026-12-10T08:00:00",
    "label": "1QM2.pdb · chain A · pre-computed run",
    "params": {"watch_sites": [189, 195, 196, 197, 198, 199, 203],
               "architectures": 3, "refine_top": 300, "permutations": 200,
               "full_dual": False}}]))

# The static host refuses some extensions (.pml, .pdb) with HTTP 415, so those
# are bundled with ".txt" appended. The shim asks for the twin and still saves
# the file under its real name.
REFUSED = {".pml"}
for p in RUN.iterdir():
    if p.is_file() and p.suffix in {".csv", ".json", ".png", ".pml"}:
        name = p.name + ".txt" if p.suffix in REFUSED else p.name
        shutil.copy(p, SITE / "files" / name)

sizes = {f.name: f.stat().st_size for f in SITE.iterdir() if f.is_file()}
print(json.dumps(sizes, indent=2))
print("bundled files:", len(list((SITE / 'files').iterdir())))
