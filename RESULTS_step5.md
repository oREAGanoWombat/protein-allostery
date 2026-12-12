# Step 5 — results

Run of 2026-12-09 on model 1, chain A of PDB **1QM2**, residues 125–228 (n = 104).
1,976 point mutations (cysteine included) × 104 probe sites = **205,504 exact
evaluations**; 5,356 residue pairs scored with both probes bound at once.
Total runtime **9 min 15 s** on 2 CPU cores.

Every number below came out of `exhaustive_dual_site_ml.py`. Several of them are
negative results. They are reported as found.

---

## 1. The exhaustive scan is exact, not approximate

| | per perturbation | full tensor |
|---|---|---|
| full `scipy.linalg.eigh` | 2.73 ms | 9.3 min |
| Woodbury low-rank update | 0.082 ms | **0.28 min** |

Max relative difference between the two, over random mutation + probe
perturbations: **0.0** — identical to machine precision. The speedup is 33×, and
it is what makes the dual-site search possible at all.

---

## 2. Three ML-proposed binding architectures

k-means (k = 3) on the 99 best dual-site pairs, clustered by per-residue rescue
profile, anchor span, cooperativity and whether the pair crosses the disulfide.

| | anchors | sides | span | mean rescue | cooperativity | crosses bridge | suggested modality |
|---|---|---|---|---|---|---|---|
| **ARCH-1** | P158 + N197 | outside / inside | 17.5 Å | −0.430 | **−0.006** | 63 % of cluster | linked / bivalent fragment pair |
| **ARCH-2** | T193 + N197 | inside / inside | 8.7 Å | −0.471 | +0.035 | 0 % | single small molecule |
| **ARCH-3** | I184 + F198 | inside / inside | 11.9 Å | −0.447 | +0.030 | 0 % | single small molecule |

ARCH-2 and ARCH-3 rescue hardest at N197; ARCH-3 shifts its strongest response
to V199. The modality column is a stated distance heuristic, not a model output.

---

## 3. The disulfide hypothesis: not supported as stated, with one refinement

**Raw rescue — the hypothesis fails.**

| | n | median dual-site rescue |
|---|---|---|
| crosses the C179–C214 macrocycle | 150 | −0.376 kcal/mol |
| both anchors on one side | 150 | −0.417 kcal/mol |

One-sided Mann–Whitney for "crossing pairs rescue more": **p = 1.000**. Crossing
pairs rescue *less*, not more. The best pair overall, **T188 + N197**
(−0.546 kcal/mol, 9.25 Å), sits entirely inside the macrocycle. The best crossing
pair, **Y157 + N197** (−0.480 kcal/mol, 15.1 Å), ranks 30th of 300.

**Cooperativity — a weak signal in the hypothesis's favour.**

Cooperativity = dual-probe rescue − (sum of the two single-probe rescues).
Negative means the two sites genuinely act together rather than competing.

| cluster | mean cooperativity | % crossing |
|---|---|---|
| ARCH-1 | **−0.006** (synergistic) | 63 % |
| ARCH-2 | +0.035 (anti-cooperative) | 0 % |
| ARCH-3 | +0.030 (anti-cooperative) | 0 % |

Across all 99 clustered pairs, crossing vs cooperativity: Spearman **−0.188,
p = 0.062**. Marginal, one test, not corrected for anything.

**The honest statement for the talk:** two sites on opposite sides of the
disulfide do not rigidify the misfold-prone region more than two sites on the
same side. But they are the only ones that cooperate rather than compete, which
is a different and weaker claim than the one in the 2024 report, and it rests on
a marginal p-value.

Separately, the **Fiedler partition of the contact network does not place C179
and C214 on opposite sides** at all (both fall in the same spectral community).
So the "two subdomains separated by the disulfide" picture is not recovered by
the network's own spectral structure; the partition used here is the literal
covalent macrocycle (residues 180–213 inside).

---

## 4. Which sites actually matter — and a correction to the 2024 proposal

Ranking all 104 sites by mean rescue over all 1,976 mutations:

| thesis-proposed site | rank of 104 | mean rescue |
|---|---|---|
| N197 (Site B) | **1** | −0.375 |
| G195 (Site B) | **7** | −0.217 |
| Y149 (Site B) | 67 | −0.005 |
| M166 (Site A) | 97 | −0.001 |
| D167 (Site A) | 102 | −0.000 |

**Site B's loop residues are confirmed; Site A is not.** M166 and D167 rank among
the three *weakest* sites in the entire protein on this measure. That contradicts
the 2024 proposal and is worth saying out loud rather than quietly dropping.

A probe on the watch set rigidifies it by direct contact, so the top of that list
is partly circular. Filtering to sites >8 Å and >4 residues from every watched
residue gives the **distal** ranking — the one that supports an allosteric claim:

| site | element | side of bridge | mean rescue | distance to watch set |
|---|---|---|---|---|
| **Y157** | loop after α1 | outside | −0.122 | 9.9 Å |
| **R156** | loop after α1 | outside | −0.110 | 12.4 Å |
| **H155** | loop after α1 | outside | −0.099 | 15.1 Å |
| T183 | α2 | inside | −0.058 | 10.3 Å |
| R208 | α3 | inside | −0.054 | 9.0 Å |

The **H155–P158 patch** is a new candidate: a contiguous, solvent-facing,
genuinely distal surface outside the disulfide loop, and the only distal site
that pairs productively with N197 across the bridge (it *is* ARCH-1). R156 is
also the site of the HGMD dementia variant R156C.

---

## 5. Cysteine — what Eris could not score

38 mutations break the C179–C214 bridge. The disulfide entropy term alone
(Pace 1988, 35-residue loop) contributes **+3.78 kcal/mol** of destabilisation.
Under the repaired ddG scan (section 6) these are decisively the worst class in
the protein: median **+6.13 kcal/mol** versus −0.08 for everything else.

Eleven X→C substitutions place a new thiol within 7 Å of a native SG and could
scramble the native bridge: **V161C, Y162C, Y163C, V176C, V180C, I182C, T183C,
V210C, E211C, M213C, Q217C**. Clustering in α2/α3 around the bridge, as expected.
R156C — a real HGMD variant — is *not* among them.

---

## 6. Two validations, honestly

### 6a. Against AlloSigMA (Table 4 of the 2024 report), 63 published values

| comparison | Spearman ρ | p |
|---|---|---|
| all 63 values | +0.340 | 0.0065 |
| the 39 *constraining* values only | **+0.441** | 0.0050 |
| the 9 probe-site means | +0.483 | 0.19 |

Sign agreement was only 62 %, and **that is explained, not excused**. A purely
stiffening probe can never increase a fluctuation anywhere: adding springs makes
Γ larger in the Loewner order, so Γ⁺ gets smaller, so every MSF can only fall.
Numerical check across all 104 probe sites: max Δg anywhere = **−8.8 × 10⁻⁵**,
never positive. AlloSigMA reports *positive* Δg for probes at 127, 129 and 172 —
exactly 24 of the 63 values, which is exactly the 38 % disagreement. This model
structurally cannot reproduce those, so the fair comparison is the constraining
subset, where ρ = 0.44.

Where it matters most, the two methods agree: **197 and 195 are ranked 1 and 2 by
both**. Magnitudes differ by ~5× (−0.375 here vs −2.02 published), so this map
ranks sites but does not quote free energies.

### 6b. The local ddG surrogate does not reproduce Eris — and this affects Step 1

Your Supplementary Table 2 has 43 real Eris values. Benchmarking against them:

| | vs Eris Trial 4 | vs Eris trial average |
|---|---|---|
| `exhaustive_ddg_scan.py` (your current Step 1) | +0.105 (p = 0.50) | +0.238 (p = 0.13) |
| Step 5 scan with the old asymmetric behaviour | +0.165 (p = 0.29) | +0.342 (p = 0.025) |
| **Step 5 + symmetric relaxation (shipped default)** | −0.014 (p = 0.93) | +0.082 (p = 0.60) |

**None of these is a working stand-in for Eris.** Worse, the distributions are
wrong in a diagnosable way: Eris calls 67 % of these mutations destabilising;
`exhaustive_ddg_scan.py` calls 26 %, and reports values down to
**−807 kcal/mol** (G131A, G131D, G131S, G131V).

Two causes, both inherited:

1. **Asymmetric relaxation.** The mutant side chain is BFGS-relaxed; the wild
   type is scored where the structure puts it. Every substitution is therefore
   credited with relieving clashes the wild type was never allowed to relax out
   of. Relaxing both identically (`relax_wt=True`, now the default) brings the
   scan to 48 % destabilising with a bounded range of [−21, +27] and makes
   disulfide-breaking mutations correctly the worst class.
2. **Unbounded Lennard-Jones between residue centroids.** σ is the sum of two
   effective side-chain radii (~5.8 Å), but centroid separations are routinely
   4–5 Å, so the r⁻¹² wall fires spuriously. The fix in (1) bounds the damage but
   does not remove the cause.

Fixing (1) repairs the *distribution* but does not rescue the *correlation*. The
conclusion is the uncomfortable one: a residue-centroid surrogate cannot stand in
for an all-atom ΔΔG predictor, and the ΔΔG values in Step 1 should not be quoted
as energies.

**What this does and does not affect.** Nothing else in Step 5 touches ΔΔG — the
mutation × probe tensor, the dual-site search and the ML all perturb the network
through side-chain *volume*. Sections 1–5 stand independently of this problem.
What it does affect is any claim in the pipeline that rests on the ΔΔG numbers
themselves.

For the same reason, the HGMD test fails: the 42 specific pathogenic variants are
**not** more destabilising than other substitutions (median −0.347 vs −0.046,
p = 0.83). Given 6b, that is a statement about the surrogate, not about PrP.

> **Reproducibility note.** `relax_wt=True` is now the shipped default, so a fresh
> run reproduces the **third** row of the table above (ρ = −0.014 / +0.082) and
> the HGMD numbers just quoted. The second row (ρ = +0.165 / +0.342) and any ΔΔG
> magnitudes quoted from the 2026-12-09 01:17 run were produced with the old
> asymmetric behaviour, kept here only to show what the bug was doing. Under the
> fixed default: median ΔΔG −0.06, 48 % destabilising, range [−21, +27];
> G127V = −0.58 and E219K = +1.40 for the two protective variants.

---

## 7. The supervised model works, but mostly rediscovers distance

Gradient boosting predicting a site's mean rescue from structure alone,
leave-one-secondary-structure-element-out CV:

- **CV R² = 0.669**, Spearman 0.865
- permutation null (200 shuffles): mean R² = −0.558, **p = 0.005**

So the skill is real. But the feature importances are blunt about *why*:

| feature | importance |
|---|---|
| distance to watch-set centroid | 0.632 |
| min distance to watch set | 0.274 |
| Fiedler coordinate | 0.079 |
| everything else (degree, burial, MSF, contacts, distance to disulfide) | < 0.01 combined |

**Over 90 % of the predictive power is proximity.** The model is largely learning
"probes near the α2–α3 loop rigidify the α2–α3 loop." The one non-trivial
contributor is the Fiedler coordinate at 0.079 — the spectral position in the
network, which is not a distance. Present this as "rescue is dominated by
proximity, with a small residual spectral contribution," not as structural
discovery.

---

## 8. What to say, and what not to

**Defensible:**
- The exhaustive cross-product is complete and exact; the linear algebra that makes it affordable is the real contribution.
- Site B of the 2024 proposal (195, 197) is confirmed and ranks first.
- Site A (166, 167) is not supported — it ranks near the bottom.
- H155–R156–Y157 is a new distal candidate, and the only one that pairs across the bridge.
- Cysteine is now scannable, and breaking the bridge is the single worst class of mutation.
- The disulfide hypothesis, as stated, is not supported; a weaker cooperativity version survives at p = 0.062.

**Do not say:**
- any ΔΔG in kcal/mol as if it were calibrated;
- that the method "reproduces AlloSigMA" — it reproduces the ranking of the constraining subset, with magnitudes 5× too small;
- that the ML "discovered" the architectures' structural determinants — it mostly found distance;
- that a high-scoring site is a druggable pocket. No chemistry, no shape complementarity, no docking has been done.

**Obvious next step:** take the three architectures' anchor pairs to actual
docking against the 1QM2 surface, which is the gap between "rigidifying here
would help" and "a molecule can bind here."
