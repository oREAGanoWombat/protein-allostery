# Machine-learning-guided identification of allosteric chaperone sites

**CHE 204 — Final Project**
Reagan M. Womack

A five-step computational pipeline that searches a protein structure for sites
where binding a small molecule would rigidify a misfolding-prone region. It was
built for human prion protein (PrP<sup>C</sup>, PDB **1QM2**) and extends an
earlier study of the same system; it runs on any single-chain PDB.

There is also a local web app that runs the heaviest step and lets you explore
the result in 3D instead of reading CSVs.

---

## Quick start

```bash
pip install numpy pandas scipy matplotlib scikit-learn flask
python master.py -i structures/1QM2.pdb --pathogenic-residues 189 203
```

About **10 minutes** on two cores. Everything lands in `results/`.

For the browser interface:

```bash
python app.py                      # opens http://127.0.0.1:5000
```

---

## 1 · What the project does

Prion disease begins when PrP<sup>C</sup> misfolds into a β-sheet-rich,
aggregating isoform. A *pharmacological chaperone* — a small molecule that binds
the native fold and stabilises it — is one route to blocking that conversion.
The question this project asks is:

> Given a structure and a region we believe misfolds first, **where should a
> molecule bind to hold that region rigid?**

The pipeline answers it by brute force. It perturbs the structure in every way a
point mutation could, probes every possible binding site against every one of
those mutants, and ranks the sites by how much rigidity they restore. It then
searches every *pair* of sites for the best two-point grip, and clusters the
winners into distinct binding architectures.

Physically, the protein is modelled as a **Gaussian network model**: residues are
nodes, contacts are springs. A mutation rescales the springs at one residue in
proportion to the change in side-chain volume; a bound probe stiffens the springs
at three consecutive residues. The response is the change in thermal fluctuation,
reported as an allosteric free energy, `Δg = RT·ln(MSF_perturbed / MSF_free)`.
Negative means the perturbation has restricted motion.

### The piece worth looking at

The exhaustive scan is only affordable because of a linear-algebra shortcut.
Naively, every (mutation, probe) combination needs its own eigendecomposition of
the N×N Kirchhoff matrix — 205,504 of them for 1QM2, and ~10.6 million for the
pairwise search.

But a mutation and a probe each rescale only a handful of *edges*, so each is a
low-rank update:

```
Γ_perturbed = Γ + U diag(d) Uᵀ ,     U = [ … (eᵢ − eⱼ) … ]
```

Every column of `U` is orthogonal to the all-ones vector, so the Kirchhoff
nullspace survives and the deflated matrix `Γ + J/n` stays invertible. The
Sherman–Morrison–Woodbury identity then gives

```
(Γ̃ + U D Uᵀ)⁻¹ = A − A U (D⁻¹ + Uᵀ A U)⁻¹ Uᵀ A ,      A = Γ̃⁻¹
```

so each perturbation costs one *m*×*m* solve (*m* ≈ 30–70 touched edges) instead
of an N×N eigendecomposition. This is **exact, not approximate** — it reproduces
`scipy.linalg.eigh` to machine precision — and runs ~33× faster. It is what turns
a 9-minute inner loop into 17 seconds and makes the pairwise search possible at
all. `WoodburyGNM` in `exhaustive_dual_site_ml.py` implements it.

---

## 2 · Install

Python 3.9 or newer.

```bash
pip install numpy pandas scipy matplotlib scikit-learn flask
```

| Package | Needed for |
|---|---|
| numpy, pandas, scipy | everything |
| matplotlib | figures in steps 2–5 |
| scikit-learn | the ML in steps 3 and 5 |
| flask | the web app only |

**PyMOL is optional.** Steps 2–4 always write `.pml` scripts you can open in
PyMOL yourself. If `pymol2` happens to be importable they additionally render
PNGs and `.pse` sessions headlessly; if it is not, they print a note and carry
on. Nothing fails without it. To get the renders:

```bash
conda install -c conda-forge pymol-open-source
```

### Structures

Put PDB files in `structures/`. The ones used here are included. To add another:

```bash
curl -o structures/1AKE.pdb https://files.rcsb.org/download/1AKE.pdb
```

---

## 3 · Repository layout

```
master.py                      orchestrator — runs steps 1-5 in order
exhaustive_ddg_scan.py         step 1  exhaustive ΔΔG scan (cysteine excluded)
visualize_ddg_pathogenicity.py step 2a pathogenicity labels + ML features
visualize_ddg.py               step 2b raw ΔΔG extremes (when no labels given)
ml_allosteric_chaperone.py     step 3  PCA/SVD, supervised ML, Markov transients
small_probe_md.py              step 4  AlloSigMA-style probe map + Verlet MD
exhaustive_dual_site_ml.py     step 5  exhaustive mutation × probe scan,
                                       dual-site search, ML architectures

app.py                         local web UI for step 5
templates/index.html           its page
static/app.js, static/style.css
static/vendor/                 3Dmol.js + Plotly (optional; CDN fallback)

data/                          Eris reference data (see §11)
structures/                    input PDB files
results/                       all output (git-ignored)
demo_build/                    builds a static, hostable copy of the app
                               (see README_app.md)

README.md                      this file
README_app.md                  the web app in detail
METHODS_step5.md               method and assumptions for step 5
RESULTS_step5.md               the 1QM2 results, including negative ones
```

---

## 4 · Running it

### 4.1 The whole pipeline

```bash
python master.py -i structures/1QM2.pdb --pathogenic-residues 189 203
```

`master.py` branches on whether you give it pathogenicity information. **With**
labels (`--pathogenic-residues`, `--pathogenic-mutations` or
`--pathogenicity-file`) it runs the full path: steps 1 → 2a → 3 → 4 → 5.
**Without** them it runs 1 → 2b → 4 → 5 and skips the supervised ML, because
there is nothing to supervise. `--auto-label-top-k 5` fabricates pseudo-labels
from the most destabilised sites so step 3 runs anyway; it is a convenience for
uncharacterised proteins, not evidence.

Useful flags:

| Flag | Meaning |
|---|---|
| `-i, --pdb` | input structure (default `structures/1QM2.pdb`) |
| `-c, --chain` | chain to analyse (default `A`) |
| `-o, --results-dir` | output root (default `results`) |
| `--pathogenic-residues 189 203` | residues harbouring known disease variants |
| `-s, --source-sites 189 203` | source residues for Markov transient analysis |
| `-w, --watch-sites 189 195 196 197 198 199 203` | residues whose rigidity defines "rescue" in step 5 |
| `--skip-md` | skip step 4 |
| `--skip-exhaustive` | skip step 5 |
| `--refine-top 300` | step 5 pairs rescored against every mutant — **keep ≥ 300** |
| `--full-dual` | score all 10.6M pair × mutant combinations (slow) |

Runtimes on two cores, 1QM2 (104 residues), measured:

| | time |
|---|---|
| steps 1–4 | ~1 minute |
| step 5 | ~8 minutes (495 s with defaults) |
| step 5 with `--full-dual` | well over half an hour |

### 4.2 One step at a time

Every module is a standalone CLI. Each has `--help`.

```bash
# Step 1 — exhaustive ΔΔG scan, cysteine excluded (as Eris requires)
python exhaustive_ddg_scan.py -i structures/1QM2.pdb -o results/ddg_scans -n 1QM2_exhaustive

# Step 2a — merge pathogenicity labels and engineer ML features
python visualize_ddg_pathogenicity.py -i structures/1QM2.pdb \
    -d results/ddg_scans/1QM2_exhaustive_<timestamp>.csv \
    -o results/ml_features -n 1QM2_hgmd \
    --pathogenic-residues 189 203 --chaperone-sites 149 166 167 195 197

# Step 2b — raw ΔΔG extremes instead, when you have no labels
python visualize_ddg.py -i structures/1QM2.pdb \
    -d results/ddg_scans/1QM2_exhaustive_<timestamp>.csv \
    -o results/visualizations -n 1QM2_ddg_map -k 5

# Step 3 — PCA/SVD, supervised ML, Markov transient chaperone ranking
python ml_allosteric_chaperone.py -i structures/1QM2.pdb \
    -f results/ml_features/1QM2_hgmd_ml_features_<timestamp>.csv \
    -o results/allosteric_ml -n 1QM2_chaperone_analysis -s 189 203 -q 0.99

# Step 4 — 2D probing map and coarse-grained MD
python small_probe_md.py -i structures/1QM2.pdb \
    -o results/allosigma_md -n 1QM2_probe_md -s 189 203 -b 197 --steps 12000

# Step 5 — the exhaustive scan (this is the new work)
python exhaustive_dual_site_ml.py -i structures/1QM2.pdb -o results/exhaustive_ml
```

Steps 2–3 take the ΔΔG CSV from step 1, whose filename carries a timestamp —
substitute the real one. `master.py` wires this up for you, which is the reason
it exists.

### 4.3 The web app

```bash
python app.py
```

Drop a PDB on the page, press Run, watch the scan progress live, then explore the
result: a 3D viewer coloured by rescue score with the architecture anchors
marked, a clickable heatmap, sortable tables, and the validation panel. It runs
step 5 only — the same function with the same defaults — and reads the same CSVs
the CLI writes. Binds to `127.0.0.1` only. See `README_app.md`.

---

## 5 · What each step does

**Step 1 · `exhaustive_ddg_scan.py`** — every non-cysteine point substitution
scored by a physics-based ΔΔG surrogate (van der Waals + solvation +
electrostatics + backbone strain), with the mutant side chain relaxed by BFGS.
Cysteine is excluded because the Eris webserver this replaces cannot score
disulfide free energy. **See §8 before using these numbers.**

**Step 2a · `visualize_ddg_pathogenicity.py`** — joins the scan to HGMD
pathogenic variants, engineers the structural/energetic feature matrix the ML
consumes, and writes a PyMOL script colouring pathogenic and protective sites.

**Step 2b · `visualize_ddg.py`** — the fallback when no labels are supplied:
the top stabilising and destabilising sites, mapped onto the structure.

**Step 3 · `ml_allosteric_chaperone.py`** — SVD/PCA of the feature matrix,
supervised classifiers for pathogenicity, and a ProteinLens-style **Markov
transient** analysis: continuous-time diffusion from a source residue, with
characteristic arrival time *t*₁⸝₂ at every other residue and a quantile
regression boundary picking out the strongly coupled ones.

**Step 4 · `small_probe_md.py`** — the full 2D AlloSigMA-style probing matrix
(a 3-residue probe at every site, response at every site) plus three
Velocity-Verlet Langevin MD runs on the elastic network — wild type, mutant, and
chaperone-bound mutant — giving per-residue RMSF and a dynamic cross-correlation
matrix.

**Step 5 · `exhaustive_dual_site_ml.py`** — the new work:

- exhaustive N×19 ΔΔG scan **with cysteine included**, using an explicit
  disulfide entropy term (Pace 1988) so that breaking C179–C214 can be scored;
- the full mutation × probe tensor — every mutant crossed with a probe at every
  residue (205,504 combinations for 1QM2);
- an exhaustive **dual-site search**: all residue pairs scored with both probes
  bound *simultaneously*, so cooperativity is measured rather than assumed, with
  each pair labelled by whether its anchors sit on opposite sides of the
  disulfide macrocycle;
- **supervised ML** — gradient boosting predicting a site's rescue power from
  structure alone, with leave-one-secondary-structure-element-out CV and a
  permutation null;
- **unsupervised ML** — k-means over the high-scoring pairs' rescue profiles,
  spans and cooperativity, yielding distinct binding architectures;
- validation against the published AlloSigMA and Eris numbers.

---

## 6 · Outputs

```
results/
├── 1QM2_master_run_<timestamp>.json     manifest: every file this run produced
├── ddg_scans/        exhaustive ΔΔG CSV
├── ml_features/      feature matrix, pathogenic subset, PyMOL script
├── allosteric_ml/    Markov transient CSVs + plots, PCA loadings,
│                     chaperone site rankings, per-source PyMOL scripts
├── allosigma_md/     2D probing matrix, target-probe table, RMSF comparison,
│                     DCCM plot, MD trajectory PDB
└── exhaustive_ml/    step 5 — see below
```

Step 5 writes, all timestamped:

| File | Contents |
|---|---|
| `*_summary.json` | every headline number, including the validations |
| `*_site_rankings.csv` | all sites ranked by mean rescue, with features |
| `*_distal_site_rankings.csv` | the same, filtered to genuinely allosteric sites |
| `*_dual_site_pairs.csv` | refined pairs with span and disulfide labels |
| `*_architectures.csv` | the ML-proposed architectures |
| `*_architecture_members.csv` | which pairs fell in which cluster |
| `*_ddg_cys_inclusive.csv` | the cysteine-inclusive ΔΔG scan |
| `*_rescue_matrix.npy` | the full 1,976 × 104 tensor |
| `*_table4_comparison.csv` | this model vs the published AlloSigMA values |
| `*_feature_importance.csv` | what the ML model used |
| `*_landscape.png`, `*_validation.png` | figures |
| `*_architectures.pml` | PyMOL script for the three architectures |

Every `.pml` opens with `pymol results/.../file.pml`.

---

## 7 · Headline results for 1QM2

Full account with numbers in **`RESULTS_step5.md`**. Figures are written to
`results/` on every run and are not tracked here; `exhaustive_ml/` holds the
rescue landscape and the three validation panels. Panel titles in both are
written from the statistics at render time rather than typed, so a panel cannot
claim a result the data does not support.

In brief:

- The exhaustive scan ran **205,504 mutation × probe evaluations exactly**, in
  about 17 seconds of solver time, verified identical to full eigendecomposition.
- **Three binding architectures** were clustered out of the dual-site landscape.
  Only one (P158 + N197) spans the disulfide, and it is the only one that is
  **cooperative** rather than competitive.
- The α2–α3 loop sites **N197 and G195 rank 1st and 7th** of 104, confirming
  "Site B" of the earlier study.
- **"Site A" (M166, D167) is not supported** — those sites rank 97th and 102nd of
  104, among the weakest in the protein.
- A new distal candidate: the **H155–R156–Y157** patch, the strongest site that
  is remote from the watch set in both sequence and space.
- Mutations that break the C179–C214 disulfide are the worst class in the
  protein, which only became visible once cysteine was included.

---

## 8 · Validation and known limitations

Five independent checks run automatically and print on every step-5 run. Two
pass, three do not. All three failures are reported here deliberately.

### What was checked

| Check | Result |
|---|---|
| vs published AlloSigMA Δg (63 values) | ρ = 0.34 overall; **ρ = 0.44** on the constraining subset; both methods rank 197 and 195 first and second |
| ML cross-validated R² | **0.669**, permutation p = 0.005 — real skill |
| vs real Eris ΔΔG (**1,818** values, full exhaustive run) | **ρ = 0.134** (p = 9 × 10⁻⁹) — real, and far too weak to substitute |
| HGMD pathogenic enrichment, surrogate ΔΔG | **p = 0.83 — no enrichment** |
| HGMD pathogenic enrichment, real Eris ΔΔG | **p = 0.36 — no enrichment** |

### ⚠ The ΔΔG surrogate is not a calibrated free energy

This is the most important caveat in the project. `exhaustive_ddg_scan.py`
replaces the Eris webserver with a local physics-based estimator. Benchmarked
against the **full exhaustive Eris output for 1QM2** (`data/1QM2_eris_exhaustive.csv`,
1,818 usable values), **it does not reproduce it**: Spearman ρ = 0.134. That is
a real relationship — p = 9 × 10⁻⁹ at this sample size — and worth about 2 % of
the rank variance, which is nowhere near enough to stand in for the webserver.

> Earlier versions of this README benchmarked against the 43 values in the
> earlier study's Supplementary Table 2 and reported ρ ≈ 0.08, i.e. no
> detectable agreement. With 43 values that test had no power. The full
> dataset does not overturn the conclusion, but it does sharpen it from
> "no agreement" to "a weak, real, unusable agreement".

Two causes, both diagnosed:

1. **Asymmetric relaxation.** The mutant side chain is BFGS-relaxed but the wild
   type is scored where the crystal structure puts it, so every substitution is
   credited with relieving clashes the wild type was never allowed to relax out
   of. This made 74 % of all mutations look stabilising, with values reaching
   −807 kcal/mol. Step 5 fixes this (`relax_wt=True`, now the default), which
   restores a physical distribution — 48 % destabilising, range [−21, +27] — and,
   measured against the full Eris set, does move the correlation: ρ = 0.002
   (p = 0.93, no relationship at all) before the fix, ρ = 0.102 (p = 3 × 10⁻⁵)
   after. A real improvement to a predictor that remains unusable.
2. **Unbounded Lennard-Jones between residue centroids.** σ is the sum of two
   effective side-chain radii (~5.8 Å) while centroid separations are routinely
   4–5 Å, so the r⁻¹² wall fires spuriously.

**Conclusion:** a residue-centroid surrogate cannot stand in for an all-atom
ΔΔG predictor. Treat these values as a *structural descriptor* and a *ranking*,
never as kcal/mol. The HGMD null result follows from this and is a statement
about the surrogate, not about PrP.

**What this does *not* affect:** nothing else in step 5 uses ΔΔG. The mutation ×
probe tensor, the dual-site search and both ML models perturb the network through
side-chain **volume**. The results in §7 stand independently.

### Other limitations

1. **The probe is a stiffening operator, not a ligand.** No chemistry, no shape
   complementarity, no docking. A high-scoring site means "rigidifying here would
   help", not "a drug can bind here". Docking is the obvious next step.
2. **The model is sign-constrained, provably.** Adding springs makes Γ larger in
   the Loewner order, so Γ⁺ gets smaller, so every fluctuation can only decrease.
   The model can therefore *never* return a positive Δg, which is why it cannot
   reproduce AlloSigMA's positive values at residues 127, 129 and 172 — exactly
   the 38 % of Table 4 where the signs disagree.
3. **The supervised model mostly rediscovers distance.** R² = 0.669 is real, but
   >90 % of the feature importance is distance to the watch set. The one
   non-trivial contributor is the Fiedler coordinate at 0.079.
4. **Probing on the watch set is partly circular.** A probe at 196 stiffens
   195–197 by direct contact. Use `*_distal_site_rankings.csv` for allosteric
   claims.
5. **The spectral partition does not recover the disulfide.** The Fiedler vector
   places C179 and C214 on the *same* side, so the "two subdomains separated by
   the bridge" picture is not reproduced by the network's own topology. The
   partition used is the literal covalent macrocycle.
6. **PrP folds under kinetic control.** Everything here is equilibrium
   thermodynamics on the native basin. It can say which perturbations rigidify
   the native fold; it cannot say what they do to the folding *pathway*.
7. **One structure, one model.** Results are for model 1 of 1QM2. NMR ensemble
   spread is not propagated.

---

## 9 · Running on a different protein

The pipeline is not PrP-specific, but **several defaults are**. Read this before
interpreting results for another structure.

```bash
python exhaustive_dual_site_ml.py -i structures/1AKE.pdb -c A \
    -o results/1ake -n 1ake -w <your watch residues>
```

### You must change

- **`-w / --watch-sites`.** This defines what "rescue" *means*. The default
  (189, 195–199, 203) is the PrP α2–α3 misfolding loop and is meaningless
  elsewhere. Choose the residues whose rigidity you actually care about — an
  active site, a hinge, an aggregation-prone segment. Everything downstream
  depends on this choice.
- **`-s / --source-sites`** and **`--pathogenic-residues`** for steps 2–4.
- **`--chaperone-sites`**, which defaults to the five PrP sites from the earlier
  study and is only used for overlay in PyMOL.

### What silently will not transfer

- **The secondary-structure annotation is hardcoded for PrP(125–228)** in the
  `SSE` dictionary at the top of `exhaustive_dual_site_ml.py`. For another
  protein nearly every residue is labelled `loop` — lysozyme, for example, gets
  127 of 129 residues in one bucket. This affects only the cross-validation
  *grouping* in the supervised ML. When fewer than three elements are present the
  code falls back to plain 5-fold K-fold and says so in `cv_scheme`, rather than
  failing after the expensive stages; the grouped scheme is stricter, so edit
  `SSE` for your protein if you want to quote the R². The rescue scores,
  dual-site search and clustering do not use `sse` at all and are unaffected.
- **Only the first disulfide is used for the subdomain partition.** Lysozyme has
  four; `assign_subdomains` takes `disulfides[0]`. The `cross_disulfide` labels
  then describe one bridge, not the set.
- **All external validations are PrP-specific.** `data/1QM2_eris_exhaustive.csv`,
  `TABLE4`, `ERIS_TABLE2` and `HGMD_PATHOGENIC_MUTATIONS` all describe human PrP.
  On any other protein the Table 4 correlation, the Eris benchmark and the HGMD
  test are comparing against the wrong reference and should be ignored. They are
  not silently disabled.
- **Eris scored no cysteine.** The exhaustive dataset omits residues 179 and 214
  entirely and contains no substitution *to* cysteine, so 158 of the 1,976 scan
  mutations — including all 38 that break the C179–C214 bridge — have no external
  reference at all. The cysteine-inclusive result, which is the novel part of
  this work, rests on the Pace (1988) loop-entropy term and the network model,
  and on nothing else.

### Tested

Step 5 was run end to end on **hen lysozyme (2LYZ**, 129 residues, four
disulfides, watch set 35/52/101/108) as a generality check. It completes in
about 12 minutes and the PrP-specific machinery disables itself cleanly rather
than comparing against the wrong reference:

```
vs AlloSigMA Table 4: skipped: ... specific to human PrP (1QM2) and this
                      structure does not contain its residues
vs real Eris values : too few overlapping mutations
cv_scheme           : 5-fold K-fold (only 2 secondary-structure groups present ...)
```

The scientific output — rescue scores, distal ranking, dual-site search,
architectures — is produced normally. Note that with four disulfides only the
first is used for the `inside`/`outside` labelling, so `cross_disulfide` there
describes C6–C127 alone.

### Sanity checks on a new structure

The setup lines printed at the start tell you whether parsing worked:

```
residues 125-228 (n=104)
disulfides: [('C179', 'C214', 2.04)]
```

If the residue count is wrong, the chain ID is wrong. If `disulfides: []` on a
protein you know has one, the file has no `SG` atoms and the entire
cysteine-specific analysis is inert.

---

## 10 · Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError: structures/1QM2.pdb` | Download it: `curl -o structures/1QM2.pdb https://files.rcsb.org/download/1QM2.pdb` |
| `No valid residues parsed` | Wrong `--chain`. Check with `grep ^ATOM file.pdb \| cut -c22 \| sort -u` |
| `No files matching '*_exhaustive_*.csv'` | Step 1 did not run or wrote elsewhere; pass `--ddg-csv` explicitly |
| `ModuleNotFoundError: sklearn` | `pip install scikit-learn` |
| `RuntimeWarning: divide by zero` in `small_probe_md.py` | **Harmless.** NumPy evaluates both branches of `np.where` before discarding the masked one. The zero eigenvalue is the elastic network's rigid-body mode and is correctly excluded |
| PyMOL renders missing, only `.pml` written | `pymol2` is not installed. Expected; open the scripts manually or `conda install -c conda-forge pymol-open-source` |
| Step 5 disulfide test says "undefined" | `--refine-top` too low. Keep it ≥ 300 |
| `Address already in use` on port 5000 | On macOS this is usually AirPlay Receiver; change the port at the bottom of `app.py` |
| `3Dmol or Plotly did not load` | `static/vendor/` is empty and there is no internet for the CDN fallback — see `README_app.md` |

---

## 11 · Provenance

**Prior work.** This project extends *"Computational analysis of human prion
protein's allosteric potential reveals potential pharmacological chaperone
binding site for V189I and V203I PrP<sup>Sc</sup>"* (Womack, Lenoir-Rhyne
University, 2024), which used the Eris, ProteinLens and AlloSigMA webservers
interactively. The published ΔΔG values (Supplementary Table 2) and AlloSigMA Δg
values (Table 4) from that report are transcribed into
`exhaustive_dual_site_ml.py` and used here as independent benchmarks.

**The Eris reference data.** `data/1QM2_eris_exhaustive.csv` is the full
per-mutation Eris output for 1QM2 from that earlier work — 1,839 rows, of which
1,818 are used. It supersedes the 43-value Supplementary Table 2 as the
benchmark. Three cleaning steps are applied in `load_eris_exhaustive()` and each
is documented there: three wild-type → wild-type rows are dropped (F141F, F175F
and F198F return +1.47, +5.34 and +5.88 kcal/mol where 0.00 is required by
definition, which sets the method's noise floor); residue Y226 is dropped
because its 18 values duplicate Y225's byte for byte; and 113 values sitting at
exactly +11.00 are flagged as censored at the tool's ceiling rather than treated
as measurements. Correlations are reported with and without the censored values.

> **Unresolved.** On the 43 mutations they share, Supplementary Table 2 and this
> exhaustive run agree only at ρ = 0.767, with a mean absolute difference of
> 1.65 kcal/mol, no exact matches, and seven sign flips — including E219K, one
> of the two protective variants. The likeliest explanation is that the table
> reports an average over four Eris trials while this file is a single run, but
> that is a hypothesis, not a finding. Nothing in this pipeline depends on either
> set of values; it is flagged here because it bears on the earlier report.

**What is new in this submission.** Steps 1–4 reimplement the webserver
workflows locally so the whole pipeline runs offline and reproducibly. Step 5,
the Woodbury solver, the cysteine-inclusive scan with an explicit disulfide term,
the exhaustive dual-site search, the ML architecture clustering, the validation
suite and the web app are new.

**Reproducibility.** Every number in §7 and §8 was produced by
`python exhaustive_dual_site_ml.py -i structures/1QM2.pdb` with default settings
and reproduces exactly on re-run. The figure panel titles are written from the
statistics at render time rather than hardcoded, so a figure cannot claim a
result the data does not support.

**Methods and assumptions:** `METHODS_step5.md`.
**Results, including the negative ones:** `RESULTS_step5.md`.

**Key references**

- Zahn R. *et al.* (2000) NMR solution structure of the human prion protein. *PNAS* **97**, 145–150. [PDB 1QM2]
- Soto P. *et al.* (2023) Insight into the conserved structural dynamics of the C-terminus of mammal PrP<sup>C</sup>. *Prion* **17**, 55–66.
- Amor B. *et al.* (2014) Uncovering allosteric pathways in caspase-1 using Markov transient analysis. *Mol. BioSyst.* **10**, 2247.
- Guarnera E. & Berezovsky I.N. — AlloSigMA, the allosteric signalling model this probing scheme follows.
- Yin S., Ding F. & Dokholyan N.V. (2007) Modeling backbone flexibility improves protein stability estimation. *Structure* **15**, 1567–1576. [Eris]
- Pace C.N. *et al.* (1988) Conformational stability and activity of ribonuclease T1 with zero, one, and two intact disulfide bonds. *J. Biol. Chem.* **263**, 11820–11825. [the disulfide entropy term]
- Bahar I., Atilgan A.R. & Erman B. (1997) Direct evaluation of thermal fluctuations in proteins using a single-parameter harmonic potential. *Folding & Design* **2**, 173–181. [GNM]

**AI assistance.** Parts of this codebase — step 5, the Woodbury formulation, the
validation suite and the web app — were developed with the assistance of a large
language model, which this course permits. All results were produced by running
the code in this repository; the benchmarks against the published Eris and
AlloSigMA numbers in §8 were run specifically to test the code rather than to
confirm it, and the two failures they surfaced are reported as found.
