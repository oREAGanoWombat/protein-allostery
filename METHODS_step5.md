# Step 5 — Exhaustive cysteine-inclusive mutation × probe scan

Methods note for `exhaustive_dual_site_ml.py`. Results live in the timestamped
`*_summary.json` written by each run; nothing in this file is a result.

## 1. What this step adds to the thesis pipeline

The 2024 study scanned point mutations with Eris, picked two mutations of
interest (V189I, V203I), found candidate regulatory residues by Markov
transient analysis in ProteinLens, and tested a handful of them by simulated
3-residue probe binding in AlloSigMA. Three limits followed from the webservers
rather than from the biology:

| Limit in the 2024 work | Cause | What Step 5 does instead |
|---|---|---|
| Cysteine excluded from the ddG scan | Eris cannot score disulfide free energy | Explicit disulfide term, so C179 and C214 are scanned |
| Probes tested at 9 hand-picked sites | Each AlloSigMA job is submitted by hand | Probe placed at every residue, for every mutant |
| Two sites proposed by inspection of a probing map | No way to score two probes at once | Every residue pair scored with both probes bound simultaneously |

## 2. Network model

A residue-level network is built from model 1, chain A of the input structure.
Edge weights follow `ml_allosteric_chaperone.build_weighted_protein_graph`:
peptide bonds at 350, heavy-atom contacts within 4.8 Å weighted by contact
count and closest approach, with bonuses for hydrogen-bond-capable pairs and
salt bridges. Disulfides detected by SG–SG distance ≤ 2.5 Å are added at
covalent strength. Weights are log-compressed into Gaussian network model
spring constants.

**Mutation as a perturbation.** Following AlloSigMA's UP/DOWN scheme but
continuous in side-chain volume, every edge at the mutated residue is rescaled
by `tanh(Δvolume / 80 Å³)`, so added bulk stiffens local contacts and lost bulk
loosens them, saturating at ±one spring constant. If the mutated residue is a
disulfide cysteine the bridge is deleted outright.

**Probe as a perturbation.** A 3-residue probe at site *j* stiffens every edge
made by residues *j−1, j, j+1* by a factor of 3.5, matching
`small_probe_md.compute_2d_allosteric_probing_map`.

**Response.** `Δg = RT ln(MSF_perturbed / MSF_free)` at each watched residue,
AlloSigMA's sign convention: negative = conformational restriction.

**Rescue.** For mutant *m* and site *s*,
`R(m,s) = mean_watch Δg(m + probe s) − mean_watch Δg(m)`.
Negative R means the probe restores rigidity the mutation removed.

## 3. Why the exhaustive scan is affordable

Naively, each (mutant, probe) pair needs one eigendecomposition of the N × N
Kirchhoff matrix: 205,504 of them for the single-site tensor and ~10.6 million
for the dual-site search.

Both perturbations only rescale a few edges, so each is a low-rank update

```
Γ_pert = Γ_wt + U diag(d) Uᵀ ,    U = [ … (e_i − e_j) … ]
```

Every column of U is orthogonal to the all-ones vector, so the Kirchhoff
nullspace survives and the deflated matrix `Γ + J/n` stays invertible. The
Sherman–Morrison–Woodbury identity then gives

```
(Γ̃ + U D Uᵀ)⁻¹ = A − A U (D⁻¹ + Uᵀ A U)⁻¹ Uᵀ A ,   A = Γ̃⁻¹
```

so each perturbation costs one *m* × *m* solve, where *m* is the number of
touched edges (typically 30–70), rather than an N × N eigendecomposition. The
mean-square fluctuations are only needed at the watched residues, so the full
inverse is never formed. This is exact, not an approximation — the unit test in
the development log reproduces `scipy.linalg.eigh` to machine precision.

## 4. Two partitions of the fold

- **Covalent partition** — residues enclosed by the C179–C214 macrocycle are
  *inside*, the N- and C-terminal flanks *outside*. This is the literal reading
  of "opposite sides of the disulfide bridge."
- **Spectral partition** — sign of the Fiedler vector (second Laplacian
  eigenvector) with the disulfide removed. If the bridge is the hinge between
  two dynamical subdomains, the two cysteines should land on opposite sides.

Both are computed and reported. The dual-site search labels each pair with
whether it spans the bridge; it does not *require* that it does, so the
"opposite sides" hypothesis is tested rather than assumed.

## 5. Dual-site search

All C(N,2) residue pairs are scored with both probes bound at once, which
captures cooperativity — the dual response minus the sum of the two singles —
instead of assuming additivity. Two stages keep this tractable:

1. every pair against a representative mutant panel (all disulfide-breaking
   mutants, the mutations of interest, the most destabilising mutants, and a
   seeded random sample);
2. the best `--refine-top` pairs rescored against all N × 19 mutants.

`--full-dual` scores every pair against every mutant with no screening stage.

## 6. Machine learning, in two roles

**Supervised — what makes a site work.** Gradient boosting predicts a site's
mean rescue from structural descriptors alone (Fiedler coordinate, degree,
contact count, burial, wild-type fluctuation, distance to the disulfide,
distance to the watch set). Validation is leave-one-secondary-structure-element-out,
so the model is never tested on the helix it was trained on, and skill is
reported against a 200-fold label-permutation null. The point is the feature
importances: *which* structural property predicts rescue.

**Unsupervised — three architectures.** The high-scoring dual-site landscape is
clustered on each pair's per-residue rescue *profile*, anchor span,
cooperativity and whether it spans the disulfide. Pairs that rigidify the same
elements in the same way group together; each cluster's medoid is reported as
that architecture's representative, with a suggested drug modality from the
anchor span (< 12 Å single small molecule; 12–25 Å linked or bivalent fragment
pair; > 25 Å macrocyclic peptide or bifunctional scaffold). The clustering
discovers the *grouping*; the modality mapping is a stated heuristic, not a
model output.

## 7. Validation

- **Against AlloSigMA.** The single-probe map is correlated against the 63
  published Δg values in Table 4 of the 2024 report (9 probe sites × 7
  responding residues). This is an external check: the ENM here and the
  AlloSigMA webserver are independent implementations.
- **Against HGMD.** Worst-case ΔΔG per residue is compared between HGMD
  pathogenic positions and the rest (one-sided Mann–Whitney), asking whether
  the cysteine-inclusive scan recovers known disease biology.

## 8. Known limitations — state these in the talk

1. **The ΔΔG scan is not a calibrated free energy — and it is now benchmarked.**
   Against the 43 real Eris values in Supplementary Table 2, neither this scan
   nor the original `exhaustive_ddg_scan.py` reproduces the webserver it
   replaces (Spearman 0.08–0.34 depending on variant). `validate_against_eris()`
   prints the agreement on every run so the number is never out of sight. The
   original also carries an asymmetric-relaxation bug — the mutant side chain is
   BFGS-relaxed, the wild type is not — which made 74 % of all mutations look
   stabilising and produced values down to −807 kcal/mol. `relax_wt=True` (now
   the default) repairs the distribution but not the correlation. See
   `RESULTS_step5.md` §6b. **Nothing else in Step 5 depends on ΔΔG:** the
   mutation × probe tensor, the dual-site search and the ML all perturb the
   network through side-chain volume.
2. **The probe is a stiffening operator, not a ligand.** No chemistry, no
   shape complementarity, no docking. A high-scoring site says "rigidifying
   here would help", not "this pocket binds a drug." Docking is the next step.
3. **The GNM has no sequence specificity in its response.** Mutation identity
   enters only through side-chain volume, so two different substitutions of
   equal volume give the same network perturbation.
4. **Probing on the watch set is partly circular.** A probe at 196 stiffens
   195–197 by direct contact. `distal_site_ranking()` filters to sites that are
   remote in both sequence and space; use that ranking for allosteric claims.
5. **PrP folds under kinetic control.** Every method here is equilibrium
   thermodynamics on the native basin. It can say which perturbations rigidify
   the native fold; it cannot say what they do to the folding *pathway*, which
   is where the 2024 report already flagged the G127V contradiction.
6. **One structure, one model.** Results are for model 1 of 1QM2. The NMR
   ensemble spread is not propagated.

## 9. Reproducing

```bash
python exhaustive_dual_site_ml.py -i structures/1QM2.pdb -o results/exhaustive_ml
# or, as part of the whole pipeline:
python master.py -i structures/1QM2.pdb --pathogenic-residues 189 203
```

Dependencies beyond the existing pipeline: `scikit-learn`.
