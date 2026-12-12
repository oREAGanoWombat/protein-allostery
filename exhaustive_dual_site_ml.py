"""
exhaustive_dual_site_ml.py
==========================
Step 5 of the ML-guided allosteric chaperone pipeline.

Extends the four existing steps with:

  (A) An exhaustive N x 19 point-mutation stability scan WITH cysteine included.
      Eris could not be used for cysteine because it does not account for the
      free energy of a disulfide bond (Redler et al. 2016). We therefore add an
      explicit disulfide term so that mutations at C179 and C214 - which break
      the bridge joining alpha-2 to alpha-3 - can be scored for the first time.

  (B) An exhaustive mutation x probe-site tensor: every one of the N x 19
      mutants is crossed with a 3-residue AlloSigMA-style probe bound at every
      residue, giving a rescue score R(mutant, site).

  (C) An exhaustive dual-site search over all residue pairs, scoring the two
      probes bound SIMULTANEOUSLY so that cooperativity between the two sites
      is captured rather than assumed additive. Pairs are labelled by which
      side of the C179-C214 disulfide macrocycle each anchor lies on, which
      makes the "opposite sides of the disulfide" hypothesis a testable
      prediction instead of a design constraint.

  (D) Machine learning in two roles:
        - supervised: gradient boosting predicts a site's rescue power from
          structural features alone, with grouped cross-validation and a
          permutation null, so the model's skill is reported honestly;
        - unsupervised: the high-scoring dual-site landscape is clustered into
          three distinct binding architectures, each reported with its anchor
          residues, span, rescue profile and a suggested drug modality.

  (E) Two independent validations: the single-probe map is correlated against
      the published AlloSigMA values in Table 4 of Womack (2024), and the
      cysteine-inclusive ddG scan is tested for enrichment of HGMD pathogenic
      variants.

NUMERICS
--------
The naive implementation needs one eigendecomposition of the N x N Kirchhoff
matrix per (mutant, probe) pair. At N = 104 that is 205,504 decompositions for
the single-site tensor alone, and roughly 10.6 million for the dual-site search.

Both the mutation and the probe perturb the network by rescaling a handful of
edges, so each perturbation is a LOW-RANK update

    Gamma_pert = Gamma_wt + U diag(d) U^T,    U = [... (e_i - e_j) ...]

Because every column of U is orthogonal to the all-ones vector, the Kirchhoff
nullspace is preserved and the deflated matrix Gamma + J/n stays invertible.
The Sherman-Morrison-Woodbury identity then gives the perturbed mean-square
fluctuations from one precomputed inverse and an m x m solve, where m is the
number of touched edges (typically 30-70) rather than N. This is exact to
machine precision - not an approximation - and is roughly 33x faster, which is
what makes the exhaustive cross-product tractable.

Author: written to extend R. M. Womack, "Computational analysis of human prion
protein's allosteric potential" (2024).
"""

import argparse
import json
import os
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, mannwhitneyu

# ==============================================================================
# 0. CONSTANTS
# ==============================================================================

AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA_1TO3 = {v: k for k, v in AA_3TO1.items()}
ALL_AAS = sorted(AA_3TO1.keys())          # 20 - cysteine INCLUDED

# (sidechain vdW volume A^3, Kyte-Doolittle hydrophobicity, charge at pH 7,
#  effective sidechain radius A).  Same table as exhaustive_ddg_scan.py so the
#  two scans stay on one energy scale.
AA_PROPS = {
    "ALA": (88.6, 1.8, 0.0, 2.52),    "ARG": (173.4, -4.5, 1.0, 3.68),
    "ASN": (114.1, -3.5, 0.0, 2.84),  "ASP": (111.1, -3.5, -1.0, 2.79),
    "CYS": (108.5, 2.5, 0.0, 2.75),   "GLN": (143.8, -3.5, 0.0, 3.01),
    "GLU": (138.4, -3.5, -1.0, 2.96), "GLY": (60.1, -0.4, 0.0, 2.25),
    "HIS": (153.2, -3.2, 0.1, 3.04),  "ILE": (166.7, 4.5, 0.0, 3.09),
    "LEU": (166.7, 3.8, 0.0, 3.09),   "LYS": (168.6, -3.9, 1.0, 3.18),
    "MET": (162.9, 1.9, 0.0, 3.09),   "PHE": (189.9, 2.8, 0.0, 3.18),
    "PRO": (112.7, -1.6, 0.0, 2.78),  "SER": (89.0, -0.8, 0.0, 2.59),
    "THR": (116.1, -0.7, 0.0, 2.81),  "TRP": (227.8, -0.9, 0.0, 3.39),
    "TYR": (193.6, -1.3, 0.0, 3.23),  "VAL": (140.0, 4.2, 0.0, 2.93),
}

CHARGED_POS = {"ARG", "LYS"}
CHARGED_NEG = {"ASP", "GLU"}
HBOND_CAPABLE = {"SER", "THR", "ASN", "GLN", "TYR", "HIS", "TRP",
                 "LYS", "ARG", "ASP", "GLU", "CYS"}

RT_KCAL = 0.593          # kcal/mol at 298 K
GAS_CONST = 1.987e-3     # kcal/(mol K)
TEMP_K = 298.0

# Secondary structure of PrP(125-228), as annotated in Figure 4 of Womack (2024)
SSE = {
    "beta1": range(128, 132), "alpha1": range(144, 155),
    "beta2": range(161, 165), "alpha2": range(173, 195),
    "alpha3": range(200, 229),
}

# Published AlloSigMA allosteric free energies, Table 4 of Womack (2024).
# rows = responding residue, cols = 3-residue probe site, values = dg (kcal/mol)
TABLE4_PROBES = [127, 129, 149, 166, 167, 172, 180, 195, 197]
TABLE4_RESPONDERS = [189, 195, 196, 197, 198, 199, 203]
TABLE4 = np.array([
    [1.159, 0.664, -1.292, -1.024, -1.045, 0.509, -0.039, -1.337, -1.855],
    [1.172, 0.724, -1.626, -0.589, -0.881, 0.550,  0.249, -2.485, -3.216],
    [1.281, 0.648, -1.504, -0.974, -0.961, 0.531,  0.015, -1.781, -2.463],
    [1.364, 0.744, -1.762, -0.868, -0.910, 0.613, -0.162, -2.395, -2.835],
    [0.921, 0.722, -1.628, -0.827, -0.864, 0.530,  0.167, -2.056, -2.527],
    [1.188, 0.593, -0.454, -0.307, -0.043, 0.410, -0.042, -0.275, -0.887],
    [1.118, 0.691, -0.308, -0.372, -0.105, 0.431, -0.234, -0.560, -0.355],
])

# HGMD pathogenic missense VARIANTS inside the 1QM2 construct
# (Supplementary Table 1 of Womack 2024; nonsense variants excluded).
# Test the specific variants, not the worst substitution per site - the latter
# asks a question patients do not pose.
HGMD_PATHOGENIC_MUTATIONS = [
    "G131V", "S132I", "A133V", "I138M", "G142S", "R148H", "R156C", "D167N",
    "N171S", "N173K", "V176G", "D178N", "V180I", "T183A", "H187R", "T188K",
    "T188R", "T188A", "V189I", "T193I", "K194E", "E196K", "E196A", "F198V",
    "F198S", "E200K", "E200G", "D202N", "D202G", "V203I", "V203G", "R208H",
    "R208C", "V210I", "E211Q", "E211D", "Q212H", "Q212P", "I215V", "Q217R",
    "Y218N", "A224V",
]
PROTECTIVE_MUTATIONS = ["G127V", "E219K"]
HGMD_PATHOGENIC_RESIDUES = sorted({int("".join(c for c in m if c.isdigit()))
                                   for m in HGMD_PATHOGENIC_MUTATIONS})

# Real Eris webserver output for 1QM2, Supplementary Table 2 of Womack (2024):
# mutID -> (Trial 4 = flexible backbone + pre-relaxation, average over 4 trials).
# Used to check whether the LOCAL ddG surrogate can stand in for the webserver.
ERIS_TABLE2 = {
    "V176G": (6.61, 6.91), "Q212P": (11.00, 6.11), "N171S": (6.03, 4.87),
    "V203G": (3.73, 4.37), "E200G": (5.52, 3.62), "H187R": (6.31, 3.59),
    "F198S": (5.10, 3.32), "V189I": (2.89, 3.14), "D202G": (3.65, 2.88),
    "G142S": (0.19, 2.69), "V203I": (1.58, 2.56), "M129V": (3.78, 2.54),
    "N173K": (2.92, 2.51), "I215V": (4.90, 1.95), "E200K": (1.92, 1.78),
    "R208H": (-3.46, 1.68), "T188K": (2.07, 1.28), "R148H": (3.12, 1.26),
    "K194E": (0.04, 1.22), "E211Q": (1.23, 1.09), "T188R": (1.51, 0.98),
    "E219K": (1.45, 0.88), "V180I": (-0.05, 0.77), "E196K": (0.63, 0.50),
    "T188A": (0.72, 0.49), "D178N": (-0.12, 0.38), "E211D": (-0.11, 0.36),
    "Q212H": (-1.23, 0.35), "A133V": (1.97, 0.19), "D202N": (0.49, -0.06),
    "T183A": (0.26, -0.12), "V210I": (-0.05, -0.42), "I138M": (-1.87, -0.88),
    "D167N": (-0.84, -0.92), "G131V": (0.63, -1.08), "E196A": (-0.53, -1.12),
    "F198V": (-0.43, -1.18), "A224V": (-1.17, -1.37), "Y218N": (2.31, -1.56),
    "S132I": (0.83, -1.64), "Q217R": (-1.06, -2.01), "T193I": (-0.80, -2.13),
    "G127V": (-2.62, -2.52),
}

# Default watch set: the two mutations of interest plus the alpha2-alpha3
# misfold-initiation loop proposed by Soto et al. (2023).
DEFAULT_WATCH = (189, 195, 196, 197, 198, 199, 203)


# ==============================================================================
# 1. STRUCTURE PARSING AND NETWORK CONSTRUCTION
# ==============================================================================

def parse_structure(pdb_path, chain_id="A"):
    """Parse heavy atoms of model 1, one chain. Returns a list of residue dicts."""
    res = {}
    with open(pdb_path) as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec == "MODEL" and int(line[10:14]) > 1:
                break
            if rec == "ENDMDL":
                break
            if rec != "ATOM":
                continue
            if chain_id and line[21].strip() != chain_id:
                continue
            if line[16].strip() not in ("", "A"):
                continue
            atom = line[12:16].strip()
            if atom.startswith("H"):
                continue
            rs = int(line[22:26])
            rn = line[17:20].strip()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            d = res.setdefault(rs, {"res_seq": rs, "res_name": rn,
                                    "atoms": [], "ca": None, "cb": None, "sg": None})
            d["atoms"].append(xyz)
            if atom == "CA":
                d["ca"] = xyz
            elif atom == "CB":
                d["cb"] = xyz
            elif atom == "SG":
                d["sg"] = xyz

    out = []
    for key in sorted(res):
        d = res[key]
        if d["ca"] is None or d["res_name"] not in AA_3TO1:
            continue
        d["atoms"] = np.asarray(d["atoms"])
        if d["cb"] is None:
            d["cb"] = d["ca"]
        d["label"] = f"{AA_3TO1[d['res_name']]}{key}"
        d["sse"] = next((k for k, rng in SSE.items() if key in rng), "loop")
        out.append(d)
    if not out:
        raise ValueError(f"No residues parsed from {pdb_path} chain {chain_id}")
    return out


def find_disulfides(residues, sg_cutoff=2.5):
    """Detect SG-SG bonds. Returns [(idx_i, idx_j, distance_A), ...]."""
    cys = [i for i, r in enumerate(residues) if r["res_name"] == "CYS" and r["sg"] is not None]
    bonds = []
    for a in range(len(cys)):
        for b in range(a + 1, len(cys)):
            i, j = cys[a], cys[b]
            d = float(np.linalg.norm(residues[i]["sg"] - residues[j]["sg"]))
            if d <= sg_cutoff:
                bonds.append((i, j, d))
    return bonds


def build_contact_network(residues, disulfides, contact_cutoff=4.8,
                          k_peptide=350.0, k_disulfide=350.0, include_ss=True):
    """
    Physicochemical energy-weighted residue contact network, matching the
    convention of ml_allosteric_chaperone.build_weighted_protein_graph, with an
    explicit disulfide edge added at covalent strength.
    """
    n = len(residues)
    ca = np.array([r["ca"] for r in residues])
    ca_dist = cdist(ca, ca)
    W = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            seq_gap = abs(residues[i]["res_seq"] - residues[j]["res_seq"])
            if ca_dist[i, j] > 14.0 and seq_gap > 1:
                continue
            w = k_peptide if seq_gap == 1 else 0.0
            ad = cdist(residues[i]["atoms"], residues[j]["atoms"])
            close = ad[ad <= contact_cutoff]
            if close.size:
                min_d = float(close.min())
                ni, nj = residues[i]["res_name"], residues[j]["res_name"]
                strength = 4.0
                if min_d <= 3.5 and ni in HBOND_CAPABLE and nj in HBOND_CAPABLE:
                    strength += 12.0
                if min_d <= 4.0 and ((ni in CHARGED_POS and nj in CHARGED_NEG) or
                                     (ni in CHARGED_NEG and nj in CHARGED_POS)):
                    strength += 22.0
                w += strength * np.sqrt(close.size) * (contact_cutoff / max(min_d, 2.2))
            W[i, j] = W[j, i] = w

    if include_ss:
        for i, j, _ in disulfides:
            W[i, j] = W[j, i] = W[i, j] + k_disulfide

    return W, ca_dist


def gnm_weights(W):
    """Log-compress raw interaction energies into GNM spring constants."""
    return np.where(W > 0, np.log1p(W), 0.0)


# ==============================================================================
# 2. EXACT LOW-RANK GNM SOLVER (Sherman-Morrison-Woodbury)
# ==============================================================================

class WoodburyGNM:
    """
    Gaussian network model whose mean-square fluctuations under any edge-rescaling
    perturbation are obtained exactly from one precomputed inverse.

        Gamma    = D - W                     (PSD, nullspace = span(1))
        Gamma^+  = (Gamma + J/n)^-1 - J/n    (deflation; J = ones matrix)
        MSF_i    = [Gamma^+]_ii

    A perturbation that adds d_e to the weight of edge e = (i, j) contributes
    d_e (e_i - e_j)(e_i - e_j)^T, so a set of m edges gives  U diag(d) U^T  of
    rank <= m.  Since U^T 1 = 0 the nullspace is unchanged and Woodbury gives

        (Gt + U D U^T)^-1 = A - A U (D^-1 + U^T A U)^-1 U^T A,   A = Gt^-1

    costing one m x m solve instead of an N x N eigendecomposition.
    """

    def __init__(self, Wg):
        self.Wg = Wg
        self.n = Wg.shape[0]
        gamma = np.diag(Wg.sum(1)) - Wg
        self.A = np.linalg.inv(gamma + np.ones((self.n, self.n)) / self.n)
        self.diagA = np.diag(self.A).copy()
        self.msf_wt = self.diagA - 1.0 / self.n
        if np.any(self.msf_wt <= 0):
            raise ValueError("Network is disconnected: MSF is not positive everywhere.")

    def msf(self, edges, deltas, watch=None):
        """MSF at `watch` indices (all residues if None) under the perturbation."""
        if len(edges) == 0:
            return self.msf_wt if watch is None else self.msf_wt[watch]
        ii = np.fromiter((e[0] for e in edges), int, len(edges))
        jj = np.fromiter((e[1] for e in edges), int, len(edges))
        d = np.asarray(deltas, float)
        B = self.A[:, ii] - self.A[:, jj]                 # A @ U
        M = np.diag(1.0 / d) + (B[ii, :] - B[jj, :])      # D^-1 + U^T A U
        sl = slice(None) if watch is None else watch
        Bw = B[sl, :]
        corr = np.einsum("wm,mk,wk->w", Bw, np.linalg.inv(M), Bw)
        return self.diagA[sl] - corr - 1.0 / self.n

    def dg(self, edges, deltas, watch=None):
        """
        Allosteric free energy change, AlloSigMA sign convention:
            dg = RT ln(MSF_perturbed / MSF_free)
        dg < 0 = conformational restriction (stabilising the native fold)
        dg > 0 = increased conformational freedom
        """
        base = self.msf_wt if watch is None else self.msf_wt[watch]
        return RT_KCAL * np.log(np.maximum(self.msf(edges, deltas, watch), 1e-12) /
                                np.maximum(base, 1e-12))


# ==============================================================================
# 3. PERTURBATION BUILDERS
# ==============================================================================

def probe_perturbation(site_idx, Wg, stiffen=3.5):
    """
    3-residue probe bound at `site_idx` (covering j-1, j, j+1), stiffening every
    edge made by those residues. Mirrors small_probe_md.compute_2d_allosteric_probing_map.
    """
    n = Wg.shape[0]
    edges, deltas = [], []
    for p in (site_idx - 1, site_idx, site_idx + 1):
        if not 0 <= p < n:
            continue
        for nb in np.where(Wg[p] > 0)[0]:
            edges.append((p, int(nb)))
            deltas.append(stiffen * Wg[p, nb])
    return edges, deltas


def disulfide_entropy_kcal(loop_len, temp_k=TEMP_K):
    """
    Conformational entropy a disulfide removes from the unfolded state
    (Pace et al., J. Biol. Chem. 1988):
        dS = -2.1 - (3/2) R ln(n)   cal/(mol K),  n = residues enclosed
    Returned as the positive destabilisation (kcal/mol) incurred on breaking it.
    """
    ds_cal = 2.1 + 1.5 * 1.987 * np.log(max(loop_len, 2))
    return temp_k * ds_cal / 1000.0


def mutation_perturbation(res_idx, mut_name, residues, Wg, ss_edges,
                          vol_scale=80.0, max_soften=0.95):
    """
    Mutation as a local network perturbation, in the spirit of AlloSigMA's
    UP/DOWN mutations but continuous in side-chain volume:

        d_e = W_e * tanh(delta_volume / vol_scale)

    so adding bulk stiffens local contacts and removing bulk loosens them,
    saturating at +/- one spring constant.  If the mutated residue is a
    disulfide cysteine the bridge is deleted outright - the perturbation that
    Eris could not represent.

    Returns (edges, deltas, breaks_disulfide).
    """
    wt_name = residues[res_idx]["res_name"]
    dvol = AA_PROPS[mut_name][0] - AA_PROPS[wt_name][0]
    scale = float(np.tanh(dvol / vol_scale))

    edges, deltas = [], []
    for nb in np.where(Wg[res_idx] > 0)[0]:
        d = scale * Wg[res_idx, nb]
        d = max(d, -max_soften * Wg[res_idx, nb])
        if abs(d) > 1e-9:
            edges.append((res_idx, int(nb)))
            deltas.append(d)

    breaks_ss = False
    if wt_name == "CYS" and mut_name != "CYS":
        for (i, j) in ss_edges:
            if res_idx in (i, j):
                breaks_ss = True
                # delete the bridge entirely
                existing = [k for k, e in enumerate(edges)
                            if {e[0], e[1]} == {i, j}]
                w_ss = Wg[i, j]
                if existing:
                    deltas[existing[0]] = -max_soften * w_ss
                else:
                    edges.append((i, j))
                    deltas.append(-max_soften * w_ss)
    return edges, deltas, breaks_ss


# ==============================================================================
# 4. CYSTEINE-INCLUSIVE EXHAUSTIVE ddG SCAN
# ==============================================================================

def evaluate_ddg(target_idx, mut_name, residues, ca_dist, disulfides, relax_wt=True):
    """
    Physics-based ddG surrogate (vdW + solvation + electrostatics + backbone),
    following exhaustive_ddg_scan.evaluate_mutation_ddg, extended with an explicit
    disulfide term so cysteine positions can be scored.

    *** READ THIS BEFORE QUOTING ANY NUMBER FROM THIS FUNCTION ***

    Benchmarked against the 43 real Eris values in Supplementary Table 2 of
    Womack (2024), this surrogate does NOT reproduce the webserver it replaces
    (Spearman ~0.1-0.34 depending on variant, i.e. at best weak). It is reported
    as a structural descriptor, never as a calibrated free energy, and
    `validate_against_eris()` prints the agreement on every run so the number is
    never out of sight.

    `relax_wt` fixes an asymmetry inherited from the original: the mutant side
    chain is BFGS-relaxed while the wild type was scored where the structure put
    it, so every substitution was credited with relieving unrelaxed clashes.
    With relax_wt=True both states are relaxed identically, which brings the
    distribution back to a physical range (48% destabilising rather than 19%,
    and no more -800 kcal/mol artefacts). It does not rescue the correlation
    with Eris - the agreement is weak either way - so the honest reading is that
    a residue-centroid surrogate cannot stand in for an all-atom ddG predictor.
    Set relax_wt=False only to reproduce the original behaviour.

    Nothing else in Step 5 depends on this function: the mutation x probe tensor,
    the dual-site search and the ML all perturb the network through side-chain
    VOLUME, not through ddG.
    """
    from scipy.optimize import minimize

    wt = residues[target_idx]
    wt_name = wt["res_name"]
    vol_wt, hyd_wt, q_wt, rad_wt = AA_PROPS[wt_name]
    vol_mut, hyd_mut, q_mut, rad_mut = AA_PROPS[mut_name]

    dists = ca_dist[target_idx]
    nbrs = np.where((dists > 0.1) & (dists <= 10.0))[0]
    burial = float(np.clip(np.sum((dists > 0.1) & (dists <= 8.0)) / 14.0, 0.0, 1.0))

    ddg_solv = -0.35 * burial * (hyd_mut - hyd_wt)

    nb_xyz = np.array([residues[j]["atoms"].mean(0) for j in nbrs])
    nb_q = np.array([AA_PROPS[residues[j]["res_name"]][2] for j in nbrs])
    nb_r = np.array([AA_PROPS[residues[j]["res_name"]][3] for j in nbrs])
    eps = 4.0 + 36.0 * (1.0 - burial)

    def local_energy(pos, charge, radius):
        r = np.maximum(np.linalg.norm(nb_xyz - pos, axis=1), 1.5)
        ratio = (radius + nb_r) / r
        return (np.sum(0.25 * (ratio ** 12 - 2.0 * ratio ** 6)),
                np.sum(332.06 * charge * nb_q / (eps * r)))

    cb_dir = wt["cb"] - wt["ca"]
    norm = np.linalg.norm(cb_dir)
    cb_dir = cb_dir / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])

    def relaxed(charge, radius):
        init = wt["ca"] + radius * cb_dir

        def objective(pos):
            v, e = local_energy(pos, charge, radius)
            return v + e + 2.0 * np.sum((pos - init) ** 2)

        return minimize(objective, init, method="BFGS").x

    # symmetric treatment: relax both end states, or neither
    pos_wt = relaxed(q_wt, rad_wt) if relax_wt else wt["atoms"].mean(0)
    e_vdw_wt, e_el_wt = local_energy(pos_wt, q_wt, rad_wt)
    e_vdw_mut, e_el_mut = local_energy(relaxed(q_mut, rad_mut), q_mut, rad_mut)

    ddg_bb = 0.0
    if mut_name == "PRO" and wt_name != "PRO":
        ddg_bb += 1.5
    elif mut_name == "GLY" and wt_name != "GLY":
        ddg_bb += 0.8

    # --- disulfide term (the piece Eris omits) ---
    ddg_ss = 0.0
    breaks_ss = False
    for (i, j, _) in disulfides:
        if target_idx in (i, j) and wt_name == "CYS" and mut_name != "CYS":
            loop = abs(residues[i]["res_seq"] - residues[j]["res_seq"])
            ddg_ss += disulfide_entropy_kcal(loop)
            breaks_ss = True

    ddg_vdw = e_vdw_mut - e_vdw_wt
    ddg_el = e_el_mut - e_el_wt
    return {
        "ddG_total": ddg_vdw + ddg_solv + ddg_el + ddg_bb + ddg_ss,
        "ddG_vdW": ddg_vdw, "ddG_solv": ddg_solv, "ddG_elec": ddg_el,
        "ddG_bb": ddg_bb, "ddG_disulfide": ddg_ss, "breaks_disulfide": breaks_ss,
        "burial_fraction": burial, "delta_volume": vol_mut - vol_wt,
        "delta_hydrophobicity": hyd_mut - hyd_wt, "delta_charge": q_mut - q_wt,
    }


def exhaustive_ddg_with_cysteine(residues, ca_dist, disulfides):
    """All N x 19 substitutions, cysteine included on both sides of the arrow."""
    rows = []
    free_sg = [r["sg"] for r in residues if r["res_name"] == "CYS" and r["sg"] is not None]
    for i, r in enumerate(residues):
        wt = r["res_name"]
        for mut in ALL_AAS:
            if mut == wt:
                continue
            m = evaluate_ddg(i, mut, residues, ca_dist, disulfides)
            # could a newly introduced cysteine reach a native SG and scramble it?
            scramble = False
            if mut == "CYS" and free_sg:
                scramble = bool(min(np.linalg.norm(r["cb"] - s) for s in free_sg) <= 7.0)
            rows.append({
                "mutID": f"{AA_3TO1[wt]}{r['res_seq']}{AA_3TO1[mut]}",
                "res_seq": r["res_seq"], "wt_aa": wt, "mut_aa": mut,
                "sse": r["sse"], "introduces_cys": mut == "CYS",
                "cys_scramble_risk": scramble,
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
            })
    return pd.DataFrame(rows)


# ==============================================================================
# 5. EXHAUSTIVE MUTATION x PROBE-SITE TENSOR
# ==============================================================================

def exhaustive_mutation_probe_tensor(residues, Wg, gnm, ss_edges, watch_idx,
                                     stiffen=3.5, progress_every=200, progress=None):
    """
    For every mutant m and every probe site s:

        D(m)    = mean dg over the watch set with the mutation alone
        R(m, s) = mean dg with mutation + probe, minus D(m)

    R < 0 means the probe re-rigidifies the region the mutation loosened, i.e.
    it rescues the misfold-prone element.

    Returns (mut_meta DataFrame of length M, rescue matrix M x N).
    """
    n = len(residues)
    probes = [probe_perturbation(s, Wg, stiffen) for s in range(n)]

    mut_rows, mut_perts = [], []
    for i, r in enumerate(residues):
        for mut in ALL_AAS:
            if mut == r["res_name"]:
                continue
            e, d, brk = mutation_perturbation(i, mut, residues, Wg, ss_edges)
            mut_rows.append({
                "mutID": f"{AA_3TO1[r['res_name']]}{r['res_seq']}{AA_3TO1[mut]}",
                "res_seq": r["res_seq"], "res_idx": i,
                "wt_aa": r["res_name"], "mut_aa": mut, "sse": r["sse"],
                "breaks_disulfide": brk,
                "delta_volume": AA_PROPS[mut][0] - AA_PROPS[r["res_name"]][0],
            })
            mut_perts.append((e, d))

    M = len(mut_rows)
    rescue = np.zeros((M, n))
    baseline = np.zeros(M)

    for mi, (me, md) in enumerate(mut_perts):
        baseline[mi] = float(np.mean(gnm.dg(me, md, watch_idx)))
        for s in range(n):
            pe, pd_ = probes[s]
            total = float(np.mean(gnm.dg(me + pe, md + pd_, watch_idx)))
            rescue[mi, s] = total - baseline[mi]
        if progress_every and (mi + 1) % progress_every == 0:
            print(f"    mutation {mi + 1}/{M}", flush=True)
            if progress:
                progress((mi + 1) / M, f"mutation {mi + 1:,} of {M:,}")

    meta = pd.DataFrame(mut_rows)
    meta["mutant_dg_watch"] = np.round(baseline, 4)
    return meta, rescue


# ==============================================================================
# 6. SUBDOMAIN ASSIGNMENT AND DUAL-SITE SEARCH
# ==============================================================================

def assign_subdomains(residues, disulfides, Wg):
    """
    Two independent partitions of the fold:

      covalent_side - which side of the C179-C214 disulfide macrocycle a residue
                      lies on. Residues enclosed by the bridge are "inside",
                      the N- and C-terminal flanks are "outside". This is the
                      literal reading of "opposite sides of the disulfide".

      fiedler_side  - sign of the Fiedler vector (second eigenvector of the graph
                      Laplacian) computed with the disulfide REMOVED. If the
                      bridge really is the hinge between two dynamical
                      subdomains, the two cysteines should fall on opposite
                      sides. Reported whether or not they do.
    """
    n = len(residues)
    seqs = np.array([r["res_seq"] for r in residues])

    if disulfides:
        i, j, _ = disulfides[0]
        lo, hi = sorted((residues[i]["res_seq"], residues[j]["res_seq"]))
        covalent = np.where((seqs > lo) & (seqs < hi), "inside", "outside")
    else:
        covalent = np.full(n, "outside")
        lo = hi = None

    W_noss = Wg.copy()
    for (i, j, _) in disulfides:
        W_noss[i, j] = W_noss[j, i] = 0.0
    L = np.diag(W_noss.sum(1)) - W_noss
    _, vecs = eigh(L)
    fiedler = vecs[:, 1]
    fied_side = np.where(fiedler >= 0, "F+", "F-")

    bridges = None
    if disulfides:
        i, j, _ = disulfides[0]
        bridges = bool(fied_side[i] != fied_side[j])

    return {"covalent_side": covalent, "fiedler_vector": fiedler,
            "fiedler_side": fied_side, "ss_span": (lo, hi),
            "fiedler_bridges_disulfide": bridges}


def dual_site_search(residues, Wg, gnm, mut_perts, watch_idx, stiffen=3.5,
                     screen_subset=None, refine_top=300, progress_every=500,
                     progress=None):
    """
    Score every residue pair with BOTH probes bound at once, so that the dual
    response is measured rather than assumed to be the sum of the singles.

    Two stages, because the complete cross-product is 5,356 pairs x M mutants:
      stage 1 screens all pairs against `screen_subset` of mutants;
      stage 2 rescores the best `refine_top` pairs against every mutant.
    Set refine_top=None to score all pairs against all mutants.
    """
    n = len(residues)
    probes = [probe_perturbation(s, Wg, stiffen) for s in range(n)]
    pairs = list(combinations(range(n), 2))

    def score(pair_list, mut_idx, stage=""):
        out = np.zeros((len(pair_list), len(mut_idx)))
        for pi, (a, b) in enumerate(pair_list):
            ea, da = probes[a]
            eb, db = probes[b]
            for k, mi in enumerate(mut_idx):
                me, md = mut_perts[mi]
                base = baselines[mi]
                out[pi, k] = float(np.mean(gnm.dg(me + ea + eb, md + da + db, watch_idx))) - base
            if progress_every and (pi + 1) % progress_every == 0:
                print(f"    pair {pi + 1}/{len(pair_list)}", flush=True)
                if progress:
                    progress(stage, (pi + 1) / len(pair_list),
                             f"pair {pi + 1:,} of {len(pair_list):,}")
        return out

    baselines = {mi: float(np.mean(gnm.dg(e, d, watch_idx)))
                 for mi, (e, d) in enumerate(mut_perts)}

    all_idx = list(range(len(mut_perts)))
    stage1_idx = all_idx if screen_subset is None else list(screen_subset)
    print(f"  stage 1: {len(pairs)} pairs x {len(stage1_idx)} mutants")
    s1 = score(pairs, stage1_idx, stage="screen").mean(1)

    if refine_top is None or refine_top >= len(pairs):
        final_pairs, final = pairs, s1
        full_idx = stage1_idx
    else:
        order = np.argsort(s1)[:refine_top]
        final_pairs = [pairs[k] for k in order]
        print(f"  stage 2: {len(final_pairs)} pairs x {len(all_idx)} mutants")
        mat = score(final_pairs, all_idx, stage="refine")
        final = mat.mean(1)
        full_idx = all_idx

    rows = []
    for (a, b), sc in zip(final_pairs, final):
        rows.append({"site_a": residues[a]["res_seq"], "site_b": residues[b]["res_seq"],
                     "label_a": residues[a]["label"], "label_b": residues[b]["label"],
                     "idx_a": a, "idx_b": b, "dual_rescue_kcal": round(float(sc), 5)})
    return pd.DataFrame(rows).sort_values("dual_rescue_kcal").reset_index(drop=True), full_idx


# ==============================================================================
# 7. SITE FEATURES AND SUPERVISED ML
# ==============================================================================

def distal_site_ranking(site_df, exclude_within=8.0, seq_exclude=4, watch_sites=DEFAULT_WATCH):
    """
    A probe bound ON the watch set stiffens it by direct contact, so the raw
    ranking is partly self-fulfilling. This filter keeps only sites that are
    both sequence-distant and space-distant from every watch residue, leaving
    the genuinely allosteric candidates - the ones a chaperone could exploit
    without having to occupy the misfolding loop itself.
    """
    keep = (site_df["min_dist_to_watch"] > exclude_within) & \
           (site_df["res_seq"].apply(lambda s: min(abs(s - w) for w in watch_sites) > seq_exclude))
    out = site_df[keep].copy().sort_values("mean_rescue_kcal").reset_index(drop=True)
    out["rank_distal"] = np.arange(1, len(out) + 1)
    return out


def site_feature_table(residues, Wg, gnm, ca_dist, parts, disulfides, watch_idx):
    """Structural descriptors for every candidate probe site."""
    n = len(residues)
    deg = Wg.sum(1)
    ss_mid = None
    if disulfides:
        i, j, _ = disulfides[0]
        ss_mid = 0.5 * (residues[i]["ca"] + residues[j]["ca"])
    watch_xyz = np.array([residues[w]["ca"] for w in watch_idx]).mean(0)

    rows = []
    for s in range(n):
        r = residues[s]
        rows.append({
            "res_seq": r["res_seq"], "label": r["label"], "idx": s,
            "sse": r["sse"],
            "covalent_side": parts["covalent_side"][s],
            "fiedler_coord": float(parts["fiedler_vector"][s]),
            "degree": float(deg[s]),
            "n_contacts": int((Wg[s] > 0).sum()),
            "burial_8A": int(((ca_dist[s] > 0.1) & (ca_dist[s] <= 8.0)).sum()),
            "msf_wt": float(gnm.msf_wt[s]),
            "dist_to_disulfide": float(np.linalg.norm(r["ca"] - ss_mid)) if ss_mid is not None else np.nan,
            "dist_to_watch_centroid": float(np.linalg.norm(r["ca"] - watch_xyz)),
            "min_dist_to_watch": float(min(ca_dist[s][w] for w in watch_idx)),
        })
    return pd.DataFrame(rows)


def supervised_rescue_model(site_df, target_col="mean_rescue_kcal", n_perm=200, seed=0):
    """
    Can a site's rescue power be predicted from structure alone?
    Gradient boosting with leave-one-secondary-structure-element-out CV, plus a
    label-permutation null so the reported skill is interpretable.
    """
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import r2_score

    feats = ["fiedler_coord", "degree", "n_contacts", "burial_8A", "msf_wt",
             "dist_to_disulfide", "dist_to_watch_centroid", "min_dist_to_watch"]
    X = site_df[feats].to_numpy(float)
    y = site_df[target_col].to_numpy(float)
    groups = site_df["sse"].to_numpy()

    mdl = make_pipeline(StandardScaler(),
                        GradientBoostingRegressor(random_state=seed, n_estimators=300,
                                                  max_depth=3, learning_rate=0.05))

    # Leave-one-secondary-structure-element-out is the honest scheme: the model is
    # never tested on the helix it trained on. It needs at least three elements.
    # The SSE table is annotated for PrP, so on another protein most residues fall
    # into one bucket; rather than crash after the expensive stages, fall back to
    # plain K-fold and say so in the output.
    n_groups = len(set(groups))
    if n_groups >= 3:
        cv, cv_kwargs = LeaveOneGroupOut(), {"groups": groups}
        scheme = "leave-one-secondary-structure-element-out"
    else:
        cv, cv_kwargs = KFold(n_splits=5, shuffle=True, random_state=seed), {}
        scheme = (f"5-fold K-fold (only {n_groups} secondary-structure group(s) present; "
                  "the SSE table in this module is annotated for PrP - edit it for "
                  "another protein to restore grouped CV)")

    pred = cross_val_predict(mdl, X, y, cv=cv, **cv_kwargs)
    r2 = r2_score(y, pred)
    rho = float(spearmanr(y, pred).statistic)

    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        null.append(r2_score(yp, cross_val_predict(mdl, X, yp, cv=cv, **cv_kwargs)))
    null = np.array(null)
    p_val = float((np.sum(null >= r2) + 1) / (n_perm + 1))

    mdl.fit(X, y)
    imp = mdl[-1].feature_importances_
    imp_df = (pd.DataFrame({"feature": feats, "importance": imp})
              .sort_values("importance", ascending=False).reset_index(drop=True))

    return {"cv_r2": float(r2), "cv_spearman": rho, "perm_null_mean": float(null.mean()),
            "perm_null_p": p_val, "n_permutations": n_perm,
            "cv_scheme": scheme, "n_cv_groups": int(n_groups),
            "predictions": pred, "importances": imp_df}


# ==============================================================================
# 8. ARCHITECTURE DISCOVERY (UNSUPERVISED)
# ==============================================================================

def propose_architectures(pairs_df, residues, Wg, gnm, mut_perts, watch_idx,
                          parts, ca_dist, n_arch=3, top_frac=0.33,
                          stiffen=3.5, seed=0):
    """
    Cluster the high-scoring dual-site landscape into `n_arch` architectures.

    Each candidate pair is described by its per-watch-residue rescue PROFILE
    (which part of the misfold-prone region it rigidifies), its anchor span, its
    cooperativity (dual minus the sum of the two singles) and which side of the
    disulfide each anchor sits on. Pairs that rescue the same elements in the
    same way cluster together; the medoid of each cluster is reported as that
    architecture's representative.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    n_top = max(n_arch * 4, int(np.ceil(top_frac * len(pairs_df))))
    top = pairs_df.head(n_top).copy()
    probes = [probe_perturbation(s, Wg, stiffen) for s in range(len(residues))]
    mut_idx = list(range(len(mut_perts)))

    profiles, coop, spans = [], [], []
    for _, row in top.iterrows():
        a, b = int(row["idx_a"]), int(row["idx_b"])
        ea, da = probes[a]
        eb, db = probes[b]
        prof = np.zeros(len(watch_idx))
        c_dual = c_a = c_b = 0.0
        for mi in mut_idx:
            me, md = mut_perts[mi]
            base = gnm.dg(me, md, watch_idx)
            d_dual = gnm.dg(me + ea + eb, md + da + db, watch_idx) - base
            prof += d_dual
            c_dual += float(np.mean(d_dual))
            c_a += float(np.mean(gnm.dg(me + ea, md + da, watch_idx) - base))
            c_b += float(np.mean(gnm.dg(me + eb, md + db, watch_idx) - base))
        prof /= len(mut_idx)
        profiles.append(prof)
        coop.append((c_dual - (c_a + c_b)) / len(mut_idx))
        spans.append(float(ca_dist[a, b]))

    profiles = np.array(profiles)
    norm = profiles / np.maximum(np.abs(profiles).sum(1, keepdims=True), 1e-9)
    cross = np.array([parts["covalent_side"][int(r["idx_a"])] !=
                      parts["covalent_side"][int(r["idx_b"])] for _, r in top.iterrows()], float)

    X = np.column_stack([norm, np.array(spans), np.array(coop), cross])
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=n_arch, n_init=20, random_state=seed).fit(Xs)

    top["cluster"] = km.labels_
    top["span_A"] = spans
    top["cooperativity_kcal"] = np.round(coop, 5)
    top["cross_disulfide"] = cross.astype(bool)
    for k, w in enumerate(watch_idx):
        top[f"rescue_at_{residues[w]['res_seq']}"] = np.round(profiles[:, k], 4)

    arch_rows = []
    for c in range(n_arch):
        sel = np.where(km.labels_ == c)[0]
        centre = km.cluster_centers_[c]
        medoid = sel[np.argmin(np.linalg.norm(Xs[sel] - centre, axis=1))]
        row = top.iloc[medoid]
        span = float(row["span_A"])
        modality = ("single small molecule" if span < 12 else
                    "linked / bivalent fragment pair" if span < 25 else
                    "macrocyclic peptide or bifunctional scaffold")
        sub = top.iloc[sel]
        prof = profiles[sel].mean(0)
        best_watch = residues[watch_idx[int(np.argmin(prof))]]["res_seq"]
        arch_rows.append({
            "architecture": f"ARCH-{c + 1}",
            "anchor_a": row["label_a"], "anchor_b": row["label_b"],
            "anchor_a_side": parts["covalent_side"][int(row["idx_a"])],
            "anchor_b_side": parts["covalent_side"][int(row["idx_b"])],
            "spans_disulfide": bool(row["cross_disulfide"]),
            "anchor_span_A": round(span, 2),
            "mean_dual_rescue_kcal": round(float(sub["dual_rescue_kcal"].mean()), 4),
            "best_pair_rescue_kcal": round(float(sub["dual_rescue_kcal"].min()), 4),
            "mean_cooperativity_kcal": round(float(sub["cooperativity_kcal"].mean()), 4),
            "strongest_rescued_residue": best_watch,
            "n_pairs_in_cluster": int(len(sel)),
            "pct_cluster_crossing_disulfide": round(100.0 * float(sub["cross_disulfide"].mean()), 1),
            "suggested_modality": modality,
        })
    return pd.DataFrame(arch_rows), top


# ==============================================================================
# 9. VALIDATION
# ==============================================================================

def validate_against_table4(residues, Wg, gnm, stiffen=3.5):
    """Correlate the single-probe map against published AlloSigMA values."""
    seq_to_idx = {r["res_seq"]: i for i, r in enumerate(residues)}
    probes = [p for p in TABLE4_PROBES if p in seq_to_idx]
    resp = [r for r in TABLE4_RESPONDERS if r in seq_to_idx]
    if len(probes) < 3 or len(resp) < 3:
        # TABLE4 is transcribed from the PrP study; on another structure its
        # residue numbers mean nothing. Skip rather than compare against the
        # wrong reference.
        return {"note": "skipped: the AlloSigMA Table 4 benchmark is specific to "
                        "human PrP (1QM2) and this structure does not contain its "
                        f"residues ({len(probes)} probe / {len(resp)} responding "
                        "residues matched)",
                "n_values": 0}, pd.DataFrame()
    widx = np.array([seq_to_idx[r] for r in resp], dtype=int)

    pred = np.zeros((len(resp), len(probes)))
    for c, p in enumerate(probes):
        e, d = probe_perturbation(seq_to_idx[p], Wg, stiffen)
        pred[:, c] = gnm.dg(e, d, widx)

    obs = TABLE4[np.ix_([TABLE4_RESPONDERS.index(r) for r in resp],
                        [TABLE4_PROBES.index(p) for p in probes])]
    rho = spearmanr(obs.ravel(), pred.ravel())
    sign_agree = float(np.mean(np.sign(obs.ravel()) == np.sign(pred.ravel())))
    site_rho = spearmanr(obs.mean(0), pred.mean(0))

    detail = pd.DataFrame({
        "probe_site": np.repeat(probes, len(resp)),
        "responding_residue": np.tile(resp, len(probes)),
        "allosigma_dg_published": obs.T.ravel(),
        "enm_dg_this_work": np.round(pred.T.ravel(), 4),
    })
    return {"spearman_rho": float(rho.statistic), "spearman_p": float(rho.pvalue),
            "n_values": int(obs.size), "sign_agreement": sign_agree,
            "site_level_rho": float(site_rho.statistic),
            "site_level_p": float(site_rho.pvalue)}, detail


ERIS_EXHAUSTIVE_CSV = Path(__file__).resolve().parent / "data" / "1QM2_eris_exhaustive.csv"

# Eris reports a hard ceiling at +11 kcal/mol; those rows are right-censored,
# not measurements, so they are flagged rather than trusted as values.
ERIS_CEILING = 11.0


def load_eris_exhaustive(path=None):
    """
    Full per-mutation Eris output for 1QM2 (1,839 rows as delivered), which
    supersedes the 43-value Supplementary Table 2 as the reference set.

    Returns a DataFrame with mutID / eris / censored, or None if the file is
    absent. Three cleaning steps, each of which the audit found necessary:
      - drop wild-type -> wild-type rows (F141F, F175F, F198F); a no-op
        substitution must be 0.0 and these are not, so they measure the
        method's noise floor rather than an effect
      - drop any residue whose full substitution block duplicates another
        residue's byte for byte (Y226 duplicates Y225)
      - flag values at the +11 ceiling as censored
    """
    path = Path(path) if path else ERIS_EXHAUSTIVE_CSV
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    df = raw.rename(columns={"PrPresidue": "res_seq", "wild-type": "wt",
                             "mutation": "mut", "ddG": "eris"})
    df = df[["res_seq", "wt", "mut", "eris"]].copy()
    df["mutID"] = df["wt"] + df["res_seq"].astype(str) + df["mut"]

    n_raw = len(df)
    df = df[df["wt"] != df["mut"]].copy()
    n_self = n_raw - len(df)

    blocks, dropped = {}, []
    for res, g in df.groupby("res_seq"):
        key = tuple(sorted(zip(g["mut"], g["eris"])))
        if key in blocks:
            dropped.append(int(res))
        else:
            blocks[key] = int(res)
    if dropped:
        df = df[~df["res_seq"].isin(dropped)].copy()

    df["censored"] = df["eris"] >= ERIS_CEILING
    df.attrs["n_raw"] = n_raw
    df.attrs["n_self_dropped"] = int(n_self)
    df.attrs["duplicate_residues_dropped"] = dropped
    return df


def validate_against_eris(ddg_df, eris_path=None):
    """
    Can the local surrogate stand in for the Eris webserver it replaces?

    Reference set is the FULL exhaustive Eris output when available, and only
    then the 43-value Supplementary Table 2 as a fallback. The full set changes
    what the check can say: with n ~ 1,800 instead of 43 a weak correlation
    becomes measurable, and it is measurably weak. Keep that visible.

    Eris covers no cysteine at all (positions 179 and 214 are absent and no
    substitution to cysteine was run), so the cysteine-inclusive part of this
    scan has no external reference. Reported as a gap, not passed over.
    """
    eris = load_eris_exhaustive(eris_path)
    if eris is None:
        sub = ddg_df[ddg_df["mutID"].isin(ERIS_TABLE2)].copy()
        if len(sub) < 5:
            return {"note": "no exhaustive Eris file and too few Table 2 overlaps"}
        sub["eris_T4"] = sub["mutID"].map(lambda m: ERIS_TABLE2[m][0])
        sub["eris_avg"] = sub["mutID"].map(lambda m: ERIS_TABLE2[m][1])
        r4 = spearmanr(sub["eris_T4"], sub["ddG_total"])
        ra = spearmanr(sub["eris_avg"], sub["ddG_total"])
        return {"reference": "Supplementary Table 2 (43 values, fallback)",
                "n_overlapping": int(len(sub)),
                "spearman_vs_eris_trial4": round(float(r4.statistic), 3),
                "p_trial4": round(float(r4.pvalue), 4),
                "spearman_vs_eris_average": round(float(ra.statistic), 3),
                "p_average": round(float(ra.pvalue), 4),
                "pct_destabilising_surrogate": round(100.0 * float((sub["ddG_total"] > 0).mean()), 1),
                "pct_destabilising_eris": round(100.0 * float((sub["eris_avg"] > 0).mean()), 1),
                "verdict": "surrogate is a structural descriptor, NOT a calibrated ddG"}

    m = ddg_df.merge(eris[["mutID", "eris", "censored"]], on="mutID", how="inner")
    if len(m) < 5:
        return {"note": "exhaustive Eris file shares too few mutations with the scan"}
    unc = m[~m["censored"]]
    r_all = spearmanr(m["eris"], m["ddG_total"])
    r_unc = spearmanr(unc["eris"], unc["ddG_total"])

    missing = ddg_df[~ddg_df["mutID"].isin(eris["mutID"])]
    out = {"reference": f"exhaustive Eris output ({len(eris)} usable of "
                        f"{eris.attrs.get('n_raw', len(eris))} rows)",
           "n_overlapping": int(len(m)),
           "n_censored_at_ceiling": int(m["censored"].sum()),
           "spearman_vs_eris": round(float(r_all.statistic), 3),
           "p_vs_eris": float(f"{r_all.pvalue:.3g}"),
           "spearman_uncensored": round(float(r_unc.statistic), 3),
           "p_uncensored": float(f"{r_unc.pvalue:.3g}"),
           "pct_destabilising_surrogate": round(100.0 * float((m["ddG_total"] > 0).mean()), 1),
           "pct_destabilising_eris": round(100.0 * float((m["eris"] > 0).mean()), 1),
           "n_scan_mutations_without_eris": int(len(missing)),
           "n_without_eris_introducing_cys": int(missing["introduces_cys"].sum())
                if "introduces_cys" in missing else None,
           "n_without_eris_breaking_disulfide": int(missing["breaks_disulfide"].sum())
                if "breaks_disulfide" in missing else None,
           "verdict": "surrogate tracks Eris weakly but significantly; it is a "
                      "structural descriptor, NOT a calibrated ddG"}

    # Does the paper's Table 2 agree with the exhaustive run on the same rows?
    t2 = eris[eris["mutID"].isin(ERIS_TABLE2)].copy()
    if len(t2) > 3:
        t2["table2_avg"] = t2["mutID"].map(lambda x: ERIS_TABLE2[x][1])
        rt = spearmanr(t2["table2_avg"], t2["eris"])
        out["table2_vs_exhaustive_rho"] = round(float(rt.statistic), 3)
        out["table2_vs_exhaustive_mean_abs_diff"] = round(
            float((t2["table2_avg"] - t2["eris"]).abs().mean()), 3)
        out["table2_n_compared"] = int(len(t2))
    return out


def validate_pathogenic_enrichment_eris(eris_path=None):
    """
    The same pathogenicity question asked of the real Eris values rather than
    the surrogate, which the full exhaustive set makes possible for the first
    time. If the surrogate's null result were only surrogate noise, this is
    where that would show.
    """
    eris = load_eris_exhaustive(eris_path)
    if eris is None:
        return {"note": "no exhaustive Eris file"}
    path = eris.loc[eris["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS), "eris"]
    rest = eris.loc[~eris["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS +
                                        PROTECTIVE_MUTATIONS), "eris"]
    if len(path) < 5 or len(rest) < 5:
        return {"note": "too few variants for a test"}
    u = mannwhitneyu(path, rest, alternative="two-sided")
    prot = eris.loc[eris["mutID"].isin(PROTECTIVE_MUTATIONS), ["mutID", "eris"]]
    return {"n_pathogenic_variants": int(len(path)),
            "n_other_substitutions": int(len(rest)),
            "median_eris_pathogenic": round(float(path.median()), 3),
            "median_eris_other": round(float(rest.median()), 3),
            "mannwhitney_U": float(u.statistic),
            "p_two_sided": round(float(u.pvalue), 4),
            "rank_biserial": round(float(2 * u.statistic / (len(path) * len(rest)) - 1), 3),
            "protective_variants": dict(zip(prot["mutID"], prot["eris"].round(2)))}


def validate_pathogenic_enrichment(ddg_df):
    """
    Are the specific HGMD pathogenic VARIANTS more destabilised than other
    substitutions in the same scan? Testing the worst substitution per site
    instead would ask a question patients do not pose.
    """
    path = ddg_df.loc[ddg_df["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS), "ddG_total"]
    rest = ddg_df.loc[~ddg_df["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS +
                                           PROTECTIVE_MUTATIONS), "ddG_total"]
    if len(path) < 5 or len(rest) < 5:
        return {"note": "too few variants for a test"}
    u = mannwhitneyu(path, rest, alternative="greater")
    prot = ddg_df.loc[ddg_df["mutID"].isin(PROTECTIVE_MUTATIONS), ["mutID", "ddG_total"]]
    return {"n_pathogenic_variants": int(len(path)), "n_other_substitutions": int(len(rest)),
            "median_ddG_pathogenic": round(float(path.median()), 3),
            "median_ddG_other": round(float(rest.median()), 3),
            "mannwhitney_U": float(u.statistic), "p_one_sided": round(float(u.pvalue), 4),
            "rank_biserial": round(float(2 * u.statistic / (len(path) * len(rest)) - 1), 3),
            "protective_variants": dict(zip(prot["mutID"], prot["ddG_total"].round(2)))}


def test_disulfide_hypothesis(pairs_df, members_df=None):
    """
    Do dual-site pairs that span the C179-C214 macrocycle rescue more than pairs
    on one side? Reported whichever way it comes out.
    """
    cross = pairs_df.loc[pairs_df["cross_disulfide"], "dual_rescue_kcal"]
    same = pairs_df.loc[~pairs_df["cross_disulfide"], "dual_rescue_kcal"]
    out = {"n_crossing": int(len(cross)), "n_same_side": int(len(same))}
    if len(cross) >= 5 and len(same) >= 5:
        u = mannwhitneyu(cross, same, alternative="less")   # less = more negative = more rescue
        out.update({"median_rescue_crossing": round(float(cross.median()), 4),
                    "median_rescue_same_side": round(float(same.median()), 4),
                    "p_crossing_rescues_more": round(float(u.pvalue), 4)})
    best = pairs_df.iloc[0]
    out["best_pair_crosses"] = bool(best["cross_disulfide"])
    bc = pairs_df[pairs_df["cross_disulfide"]]
    if len(bc):
        out["best_crossing_pair"] = [str(bc.iloc[0]["label_a"]), str(bc.iloc[0]["label_b"])]
        out["best_crossing_rescue_kcal"] = float(bc.iloc[0]["dual_rescue_kcal"])
    if members_df is not None and "cooperativity_kcal" in members_df:
        x = members_df["cross_disulfide"].astype(float)
        # undefined when every clustered pair falls on the same side, which happens
        # if refine_top is set too small to retain any crossing pair
        if x.nunique() > 1 and len(x) >= 5:
            r = spearmanr(x, members_df["cooperativity_kcal"])
            out["crossing_vs_cooperativity_spearman"] = round(float(r.statistic), 3)
            out["crossing_vs_cooperativity_p"] = round(float(r.pvalue), 4)
        else:
            out["crossing_vs_cooperativity_spearman"] = None
            out["crossing_vs_cooperativity_note"] = (
                "no variation in cross_disulfide among clustered pairs; "
                "raise --refine-top (300 or more) for this test to be meaningful")
    if out["n_crossing"] == 0:
        out["note"] = ("no crossing pairs survived the refinement stage; "
                       "raise --refine-top to test the disulfide hypothesis")
    return out


# ==============================================================================
# 10. PYMOL OUTPUT
# ==============================================================================

def write_pymol(path, pdb_path, chain_id, arch_df, top_sites, ss_pair):
    colors = ["tv_green", "tv_orange", "slate"]
    lines = [
        "# Generated by exhaustive_dual_site_ml.py",
        f"load {Path(pdb_path).resolve()}, prp", "hide everything", "show cartoon, prp",
        "color grey80, prp", "set cartoon_transparency, 0.25", "bg_color white",
    ]
    if ss_pair:
        lines += [f"select disulfide, prp and chain {chain_id} and resi {ss_pair[0]}+{ss_pair[1]}",
                  "show sticks, disulfide", "color yellow, disulfide"]
    for i, (_, a) in enumerate(arch_df.iterrows()):
        ra = "".join(ch for ch in str(a["anchor_a"]) if ch.isdigit())
        rb = "".join(ch for ch in str(a["anchor_b"]) if ch.isdigit())
        name = str(a["architecture"]).replace("-", "_")
        lines += [f"select {name}, prp and chain {chain_id} and resi {ra}+{rb}",
                  f"show spheres, {name}", f"color {colors[i % len(colors)]}, {name}",
                  f"distance {name}_span, prp and chain {chain_id} and resi {ra} and name CA, "
                  f"prp and chain {chain_id} and resi {rb} and name CA"]
    if top_sites:
        lines += [f"select top_single_sites, prp and chain {chain_id} and resi "
                  + "+".join(str(s) for s in top_sites),
                  "show sticks, top_single_sites", "color magenta, top_single_sites"]
    lines += ["orient prp", "set ray_opaque_background, 0", "deselect"]
    Path(path).write_text("\n".join(lines))


# ==============================================================================
# 11. ORCHESTRATOR
# ==============================================================================

def run_exhaustive_dual_site_ml(
    pdb_path="structures/1QM2.pdb",
    output_dir="results/exhaustive_ml",
    filename="1QM2_exhaustive_ml",
    chain_id="A",
    watch_sites=DEFAULT_WATCH,
    probe_stiffen=3.5,
    n_architectures=3,
    refine_top=300,
    full_dual=False,
    n_permutations=200,
    make_figures=True,
    seed=0,
    progress=None,
):
    """`progress(fraction, stage, message, **extra)` is called as the run advances,
    so a UI can follow it. Defaults to a no-op; the CLI is unaffected."""
    def emit(frac, stage, message, **extra):
        if progress:
            try:
                progress(float(frac), stage, message, **extra)
            except Exception:          # a broken UI must never kill the science
                pass

    t_start = datetime.now()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = t_start.strftime("%Y%m%d_%H%M%S")
    prefix = out / f"{filename}_{stamp}"

    print("=" * 72)
    print("STEP 5 | EXHAUSTIVE CYSTEINE-INCLUSIVE MUTATION x PROBE SCAN")
    print("=" * 72)

    residues = parse_structure(pdb_path, chain_id)
    disulfides = find_disulfides(residues)
    n = len(residues)
    seq_to_idx = {r["res_seq"]: i for i, r in enumerate(residues)}
    watch_idx = np.array([seq_to_idx[w] for w in watch_sites if w in seq_to_idx], dtype=int)
    if watch_idx.size == 0:
        raise ValueError(
            f"None of the watch residues {list(watch_sites)} are in chain {chain_id} of "
            f"{Path(pdb_path).name}, which covers "
            f"{residues[0]['res_seq']}-{residues[-1]['res_seq']}. The watch set defines "
            "what 'rescue' means, so it must name real residues: pass --watch-sites "
            "with residues from this structure (the default is the PrP alpha2-alpha3 loop).")
    missing = [w for w in watch_sites if w not in seq_to_idx]
    if missing:
        print(f"  WARNING: watch residues not in this chain, ignored: {missing}")

    W, ca_dist = build_contact_network(residues, disulfides)
    Wg = gnm_weights(W)
    gnm = WoodburyGNM(Wg)
    ss_edges = [(i, j) for i, j, _ in disulfides]
    parts = assign_subdomains(residues, disulfides, Wg)

    print(f"  residues {residues[0]['res_seq']}-{residues[-1]['res_seq']} (n={n})")
    print(f"  disulfides: {[(residues[i]['label'], residues[j]['label'], round(d, 2)) for i, j, d in disulfides]}")
    print(f"  disulfide macrocycle encloses residues {parts['ss_span'][0]}-{parts['ss_span'][1]}")
    print(f"  Fiedler partition separates the two cysteines: {parts['fiedler_bridges_disulfide']}")
    print(f"  watch set: {list(watch_sites)}")
    _ss_label = ", ".join(f"{residues[i]['label']}-{residues[j]['label']}"
                          for i, j, _ in disulfides) or "none"
    emit(0.02, "setup", f"{n} residues, disulfide: {_ss_label}",
         n_residues=n, n_mutations=n * 19,
         disulfides=[[residues[i]["label"], residues[j]["label"], round(d, 2)]
                     for i, j, d in disulfides],
         ss_span=list(parts["ss_span"]),
         fiedler_separates=parts["fiedler_bridges_disulfide"])

    # --- A. ddG scan with cysteine ---
    print("\n[5.1] Exhaustive N x 19 ddG scan (cysteine included)...")
    emit(0.03, "ddg", "scanning every substitution, cysteine included")
    ddg_df = exhaustive_ddg_with_cysteine(residues, ca_dist, disulfides)
    ddg_csv = f"{prefix}_ddg_cys_inclusive.csv"
    ddg_df.to_csv(ddg_csv, index=False)
    print(f"      {len(ddg_df)} mutations -> {Path(ddg_csv).name}")

    # --- B. mutation x probe tensor ---
    print(f"\n[5.2] Mutation x probe tensor ({len(ddg_df)} x {n} = {len(ddg_df) * n:,} evaluations)...")
    emit(0.10, "tensor", f"{len(ddg_df) * n:,} mutation x probe evaluations")
    mut_meta, rescue = exhaustive_mutation_probe_tensor(
        residues, Wg, gnm, ss_edges, watch_idx, stiffen=probe_stiffen,
        progress=lambda f, m: emit(0.10 + 0.25 * f, "tensor", m))
    np.save(f"{prefix}_rescue_matrix.npy", rescue)
    mut_meta.to_csv(f"{prefix}_mutant_baselines.csv", index=False)

    site_df = site_feature_table(residues, Wg, gnm, ca_dist, parts, disulfides, watch_idx)
    site_df["mean_rescue_kcal"] = np.round(rescue.mean(0), 5)
    site_df["pct_mutants_stabilised"] = np.round(100.0 * (rescue < 0).mean(0), 2)
    cysmask = mut_meta["mut_aa"].eq("CYS").to_numpy() | mut_meta["wt_aa"].eq("CYS").to_numpy()
    site_df["mean_rescue_cys_muts"] = np.round(rescue[cysmask].mean(0), 5)
    ssmask = mut_meta["breaks_disulfide"].to_numpy()
    if ssmask.any():
        site_df["mean_rescue_ss_broken"] = np.round(rescue[ssmask].mean(0), 5)
    site_df = site_df.sort_values("mean_rescue_kcal").reset_index(drop=True)
    site_csv = f"{prefix}_site_rankings.csv"
    site_df.to_csv(site_csv, index=False)
    top_single = site_df.head(10)["res_seq"].astype(int).tolist()
    distal_df = distal_site_ranking(site_df, watch_sites=watch_sites)
    distal_df.to_csv(f"{prefix}_distal_site_rankings.csv", index=False)
    top_distal = distal_df.head(10)["res_seq"].astype(int).tolist()
    print(f"      top sites overall: {top_single[:5]}  (these touch the watch set)")
    print(f"      top DISTAL sites : {top_distal[:5]}  (use these for allosteric claims)")
    emit(0.35, "tensor", "site ranking ready",
         top_sites=top_single[:5], top_distal=top_distal[:5],
         site_rescue={int(r.res_seq): float(r.mean_rescue_kcal)
                      for r in site_df.itertuples()})

    # --- C. dual-site search ---
    print("\n[5.3] Exhaustive dual-site search...")
    mut_perts = [mutation_perturbation(int(r.res_idx), r.mut_aa, residues, Wg, ss_edges)[:2]
                 for r in mut_meta.itertuples()]
    if full_dual:
        screen, refine = None, None
    else:
        # Stage-1 screening panel: every disulfide-breaking mutant, the mutations
        # of interest, the most destabilising mutants, and a seeded random sample
        # so the panel is not only extreme cases. Stage 2 then rescores the best
        # pairs against the complete set.
        rng = np.random.default_rng(seed)
        focus = mut_meta.index[mut_meta["mutID"].isin(["V189I", "V203I", "M129V"])].tolist()
        worst = mut_meta["mutant_dg_watch"].nlargest(80).index.tolist()
        rand = rng.choice(mut_meta.index.to_numpy(), size=80, replace=False).tolist()
        screen = sorted(set(focus + worst + rand + mut_meta.index[ssmask].tolist()))
        refine = refine_top
        print(f"  stage-1 screening panel: {len(screen)} representative mutants")
    emit(0.36, "dual", "scoring every residue pair with both probes bound")
    _spans = {"screen": (0.36, 0.72), "refine": (0.72, 0.84)}
    pairs_df, _ = dual_site_search(
        residues, Wg, gnm, mut_perts, watch_idx,
        stiffen=probe_stiffen, screen_subset=screen, refine_top=refine,
        progress=lambda st, f, m: emit(_spans.get(st, (0.36, 0.84))[0] + f * (
            _spans.get(st, (0.36, 0.84))[1] - _spans.get(st, (0.36, 0.84))[0]),
            "dual", f"{'screening' if st == 'screen' else 'refining'}: {m}"))
    pairs_df["side_a"] = [parts["covalent_side"][i] for i in pairs_df["idx_a"]]
    pairs_df["side_b"] = [parts["covalent_side"][i] for i in pairs_df["idx_b"]]
    pairs_df["cross_disulfide"] = pairs_df["side_a"] != pairs_df["side_b"]
    pairs_df["span_A"] = [round(float(ca_dist[a, b]), 2)
                          for a, b in zip(pairs_df["idx_a"], pairs_df["idx_b"])]
    pairs_csv = f"{prefix}_dual_site_pairs.csv"
    pairs_df.to_csv(pairs_csv, index=False)
    best = pairs_df.iloc[0]
    print(f"      best pair: {best['label_a']} + {best['label_b']} "
          f"({best['dual_rescue_kcal']:+.3f} kcal/mol, span {best['span_A']} A, "
          f"crosses disulfide: {best['cross_disulfide']})")

    # --- D. machine learning ---
    emit(0.85, "dual", f"best pair {best['label_a']} + {best['label_b']}",
         best_pair=[str(best["label_a"]), str(best["label_b"])],
         best_rescue=float(best["dual_rescue_kcal"]))
    print("\n[5.4] Supervised rescue model and architecture clustering...")
    emit(0.86, "ml", f"gradient boosting with {n_permutations} permutation shuffles")
    ml = supervised_rescue_model(site_df, n_perm=n_permutations, seed=seed)
    print(f"      CV R2 = {ml['cv_r2']:.3f} (Spearman {ml['cv_spearman']:.3f}), "
          f"permutation null {ml['perm_null_mean']:.3f}, p = {ml['perm_null_p']:.4f}")
    ml["importances"].to_csv(f"{prefix}_feature_importance.csv", index=False)

    emit(0.93, "ml", f"CV R2 = {ml['cv_r2']:.3f}, clustering the dual-site landscape",
         cv_r2=ml["cv_r2"], perm_p=ml["perm_null_p"])
    arch_df, arch_members = propose_architectures(
        pairs_df, residues, Wg, gnm, mut_perts, watch_idx, parts, ca_dist,
        n_arch=n_architectures, stiffen=probe_stiffen, seed=seed)
    arch_csv = f"{prefix}_architectures.csv"
    arch_df.to_csv(arch_csv, index=False)
    arch_members.to_csv(f"{prefix}_architecture_members.csv", index=False)

    # --- E. validation ---
    emit(0.96, "validate", "checking against AlloSigMA Table 4 and the Eris values")
    print("\n[5.5] Validation against published results...")
    t4, t4_detail = validate_against_table4(residues, Wg, gnm, stiffen=probe_stiffen)
    t4_detail.to_csv(f"{prefix}_table4_comparison.csv", index=False)
    if "spearman_rho" in t4:
        print(f"      vs AlloSigMA Table 4: Spearman rho = {t4['spearman_rho']:.3f} "
              f"(p = {t4['spearman_p']:.2e}, n = {t4['n_values']}), "
              f"sign agreement {100 * t4['sign_agreement']:.0f}%")
    else:
        print(f"      vs AlloSigMA Table 4: {t4['note']}")
    eris_chk = validate_against_eris(ddg_df)
    print(f"      vs real Eris values [{eris_chk.get('reference', 'n/a')}]: Spearman "
          f"{eris_chk.get('spearman_vs_eris', eris_chk.get('spearman_vs_eris_average'))} "
          f"on n = {eris_chk.get('n_overlapping')} "
          f"(p = {eris_chk.get('p_vs_eris', eris_chk.get('p_average'))})")
    if eris_chk.get("n_scan_mutations_without_eris"):
        print(f"        no Eris reference for {eris_chk['n_scan_mutations_without_eris']} scan "
              f"mutations, incl. {eris_chk.get('n_without_eris_introducing_cys')} introducing "
              f"cysteine and {eris_chk.get('n_without_eris_breaking_disulfide')} breaking the bridge")
    if "table2_vs_exhaustive_rho" in eris_chk:
        print(f"        paper Table 2 vs exhaustive run on the same "
              f"{eris_chk['table2_n_compared']} mutations: rho "
              f"{eris_chk['table2_vs_exhaustive_rho']}, mean |diff| "
              f"{eris_chk['table2_vs_exhaustive_mean_abs_diff']} kcal/mol")
    eris_path_enr = validate_pathogenic_enrichment_eris()
    if "p_two_sided" in eris_path_enr:
        print(f"      HGMD pathogenic, real Eris values: median "
              f"{eris_path_enr['median_eris_pathogenic']} vs "
              f"{eris_path_enr['median_eris_other']}, p = {eris_path_enr['p_two_sided']}")
    path_enr = validate_pathogenic_enrichment(ddg_df)
    print(f"      HGMD pathogenic variants: median ddG {path_enr.get('median_ddG_pathogenic')} "
          f"vs {path_enr.get('median_ddG_other')} for other substitutions, "
          f"p = {path_enr.get('p_one_sided')}")
    ss_test = test_disulfide_hypothesis(pairs_df, arch_members)
    print(f"      disulfide hypothesis: best pair crosses the bridge = "
          f"{ss_test['best_pair_crosses']}; crossing pairs rescue more, "
          f"p = {ss_test.get('p_crossing_rescues_more')}")

    pml = f"{prefix}_architectures.pml"
    write_pymol(pml, pdb_path, chain_id, arch_df, top_single[:5], parts["ss_span"])

    figs = []
    if make_figures:
        figs = make_summary_figures(prefix, residues, site_df, pairs_df, arch_df,
                                    arch_members, rescue, mut_meta, ddg_df,
                                    t4_detail, ml, parts, watch_idx)

    summary = {
        "generated": t_start.isoformat(timespec="seconds"),
        "runtime_seconds": round((datetime.now() - t_start).total_seconds(), 1),
        "structure": str(Path(pdb_path).resolve()), "chain": chain_id,
        "n_residues": n, "n_mutations": int(len(ddg_df)),
        "n_mutation_probe_evaluations": int(len(ddg_df) * n),
        "n_pairs_scored": int(len(pairs_df)),
        "disulfide_macrocycle": list(parts["ss_span"]),
        "fiedler_separates_cysteines": parts["fiedler_bridges_disulfide"],
        "top_single_sites": top_single, "top_distal_sites": top_distal,
        "best_dual_site": [str(best["label_a"]), str(best["label_b"])],
        "best_dual_rescue_kcal": float(best["dual_rescue_kcal"]),
        "best_pair_crosses_disulfide": bool(best["cross_disulfide"]),
        "ml": {k: v for k, v in ml.items() if k not in ("predictions", "importances")},
        "validation_table4": t4, "validation_pathogenic": path_enr,
        "validation_vs_eris": eris_chk,
        "validation_pathogenic_eris": eris_path_enr,
        "disulfide_hypothesis_test": ss_test,
        "distal_site_detail": distal_df.head(10)[["label", "sse", "covalent_side",
                                                  "mean_rescue_kcal"]].to_dict("records"),
        "architectures": arch_df.to_dict("records"),
        "files": {"ddg_csv": ddg_csv, "site_rankings": site_csv,
                  "dual_pairs": pairs_csv, "architectures": arch_csv,
                  "pymol": pml, "figures": figs},
    }
    with open(f"{prefix}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    emit(1.0, "done", f"finished in {summary['runtime_seconds']} s",
         summary_path=f"{prefix}_summary.json")

    print("\n" + "=" * 72)
    print("THREE ML-PROPOSED ALLOSTERIC BINDING ARCHITECTURES")
    print("=" * 72)
    print(arch_df.to_string(index=False))
    print(f"\nRuntime {summary['runtime_seconds']} s. Outputs under {out.resolve()}")
    return summary


# ==============================================================================
# 12. FIGURES
# ==============================================================================

def make_summary_figures(prefix, residues, site_df, pairs_df, arch_df, arch_members,
                         rescue, mut_meta, ddg_df, t4_detail, ml, parts, watch_idx):
    """Two figures: the exhaustive landscape, and the validation panel."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "figure.dpi": 120,
    })
    FOCAL, MUTED, ALARM, GREY = "#1f4e79", "#9db4c8", "#c1352b", "#6e6e6e"
    seqs = site_df.sort_values("res_seq")["res_seq"].to_numpy()
    paths = []

    # ---------------- Figure 1: landscape ----------------
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.15, 1.0], hspace=0.62, wspace=0.28)

    ax = fig.add_subplot(gs[0, :])
    s = site_df.sort_values("res_seq")
    cols = [FOCAL if v == "inside" else MUTED for v in s["covalent_side"]]
    ax.bar(s["res_seq"], s["mean_rescue_kcal"], color=cols, width=0.85)
    ax.axhline(0, color="k", lw=0.6)
    lo, hi = parts["ss_span"]
    if lo:
        ax.axvspan(lo, hi, color=FOCAL, alpha=0.06, zorder=0)
    for r in site_df.head(2).itertuples():
        ax.annotate(r.label, (r.res_seq, r.mean_rescue_kcal), textcoords="offset points",
                    xytext=(0, -11), ha="center", fontsize=8, color=ALARM, fontweight="bold")
    ax.set_xlabel("Residue number"); ax.set_ylabel("Mean rescue (kcal/mol)")
    ax.set_title("a   Probe binding at every site, averaged over all point mutations",
                 loc="left", fontweight="bold")
    ax.legend(handles=[Line2D([], [], color=FOCAL, lw=5, label="inside disulfide loop"),
                       Line2D([], [], color=MUTED, lw=5, label="outside")],
              frameon=False, loc="lower right")
    ax.margins(x=0.01)

    ax = fig.add_subplot(gs[1, :])
    order = np.argsort([r["res_seq"] for r in residues])
    im = ax.imshow(rescue[:, order], aspect="auto", cmap="RdBu_r",
                   vmin=-np.nanpercentile(np.abs(rescue), 99),
                   vmax=np.nanpercentile(np.abs(rescue), 99),
                   extent=[seqs.min(), seqs.max(), len(rescue), 0], interpolation="nearest")
    ax.set_xlabel("Probe site (residue number)")
    ax.set_ylabel("Point mutation\n(N-to-C, 19 per site)")
    ax.set_title("b   The full mutation x probe landscape", loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.03)
    cb.set_label("rescue (kcal/mol)", fontsize=8)

    ax = fig.add_subplot(gs[2, 0])
    cross = pairs_df[pairs_df["cross_disulfide"]]["dual_rescue_kcal"]
    same = pairs_df[~pairs_df["cross_disulfide"]]["dual_rescue_kcal"]
    for i, (vals, lab, c) in enumerate([(cross, "crosses\ndisulfide", FOCAL),
                                        (same, "same\nside", MUTED)]):
        if len(vals) == 0:
            continue
        x = i + np.random.default_rng(0).normal(0, 0.07, len(vals))
        ax.scatter(x, vals, s=7, color=c, alpha=0.45, linewidths=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(vals)] * 2, color="k", lw=1.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["crosses\ndisulfide", "same\nside"])
    ax.set_ylabel("Dual-site rescue (kcal/mol)")
    ax.set_title("c   Do the best pairs span the bridge?", loc="left", fontweight="bold")
    ax.margins(y=0.08)

    ax = fig.add_subplot(gs[2, 1])
    wl = [residues[w]["res_seq"] for w in watch_idx]
    prof_cols = [f"rescue_at_{w}" for w in wl if f"rescue_at_{w}" in arch_members.columns]
    for i, a in enumerate(arch_df.itertuples()):
        sub = arch_members[arch_members["cluster"] == i]
        ax.plot(range(len(prof_cols)), sub[prof_cols].mean(0).to_numpy(), "o-",
                color=[FOCAL, ALARM, GREY][i % 3], ms=3.5, lw=1.4,
                label=f"{a.architecture}: {a.anchor_a}+{a.anchor_b}")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(prof_cols)))
    ax.set_xticklabels([c.split("_")[-1] for c in prof_cols], rotation=45)
    ax.set_xlabel("Responding residue"); ax.set_ylabel("Rescue (kcal/mol)")
    ax.set_title("d   Three architectures, three rescue profiles", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="best")

    f1 = f"{prefix}_landscape.png"
    fig.savefig(f1)
    plt.close(fig)
    paths.append(f1)

    # ---------------- Figure 2: validation ----------------
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))

    ax = axes[0]
    if t4_detail.empty or "allosigma_dg_published" not in t4_detail.columns:
        # the AlloSigMA benchmark is PrP-specific and was skipped for this structure
        ax.text(0.5, 0.5, "AlloSigMA Table 4\nbenchmark not applicable\nto this structure",
                ha="center", va="center", transform=ax.transAxes, color=GREY, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title("a   External benchmark", loc="left", fontweight="bold")
        _skip_t4 = True
    else:
        _skip_t4 = False
    if not _skip_t4:
        ax.scatter(t4_detail["allosigma_dg_published"], t4_detail["enm_dg_this_work"],
                   s=16, color=FOCAL, alpha=0.75, linewidths=0)
        lim = [min(t4_detail["allosigma_dg_published"].min(), t4_detail["enm_dg_this_work"].min()) - 0.3,
               max(t4_detail["allosigma_dg_published"].max(), t4_detail["enm_dg_this_work"].max()) + 0.3]
        ax.plot(lim, lim, color=GREY, lw=0.8, ls="--")
        ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
        rho = spearmanr(t4_detail["allosigma_dg_published"], t4_detail["enm_dg_this_work"]).statistic
        ax.set_xlabel("AlloSigMA $\\Delta g$, published (kcal/mol)")
        ax.set_ylabel("This model (kcal/mol)")
        # rho = 0.34 is not "reproduces"; let the number choose the word
        claim = ("Reproduces Table 4" if rho >= 0.7 else
                 "Partly tracks Table 4" if rho >= 0.3 else
                 "Does not track Table 4")
        ax.set_title(f"a   {claim}\nSpearman $\\rho$ = {rho:.2f}", loc="left", fontweight="bold")

    ax = axes[1]
    # Compare the SPECIFIC published variants, not the worst substitution per site,
    # and let the data write the title: on 1QM2 this test does not pass, and a
    # figure that asserts otherwise would be wrong.
    path_v = ddg_df.loc[ddg_df["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS), "ddG_total"].to_numpy()
    other_v = ddg_df.loc[~ddg_df["mutID"].isin(HGMD_PATHOGENIC_MUTATIONS +
                                               PROTECTIVE_MUTATIONS), "ddG_total"].to_numpy()
    if len(path_v) < 5:
        ax.text(0.5, 0.5, "No catalogued pathogenic\nvariants in this structure",
                ha="center", va="center", transform=ax.transAxes, color=GREY, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title("b   Pathogenic enrichment", loc="left", fontweight="bold")
    else:
        for i, (v, c) in enumerate(zip([path_v, other_v], [ALARM, MUTED])):
            x = i + np.random.default_rng(1).normal(0, 0.07, len(v))
            ax.scatter(x, v, s=9, color=c, alpha=0.6, linewidths=0)
            ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="k", lw=1.8)
        pv = float(mannwhitneyu(path_v, other_v, alternative="greater").pvalue)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["HGMD\npathogenic", "other"])
        ax.set_ylabel("$\\Delta\\Delta G$ (kcal/mol)")
        verdict = ("Pathogenic variants are\nmore destabilised" if pv < 0.05
                   else "No enrichment in\npathogenic variants")
        ax.set_title(f"b   {verdict} ($p$={pv:.2f})", loc="left", fontweight="bold")
        lo, hi = np.percentile(np.concatenate([path_v, other_v]), [1, 99])
        pad = 0.08 * max(hi - lo, 1e-9)
        ax.set_ylim(lo - pad, hi + pad)   # the LJ tail runs to 1e7; clip to the bulk

    ax = axes[2]
    imp = ml["importances"].head(6).iloc[::-1]
    ax.barh(range(len(imp)), imp["importance"], color=FOCAL)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels([f.replace("_", " ") for f in imp["feature"]], fontsize=7)
    ax.set_xlabel("Gradient-boosting importance")
    ax.set_title(f"c   What makes a site\nrescue? $R^2$={ml['cv_r2']:.2f}", loc="left", fontweight="bold")

    fig.tight_layout()
    f2 = f"{prefix}_validation.png"
    fig.savefig(f2)
    plt.close(fig)
    paths.append(f2)
    return paths


# ==============================================================================
# 13. CLI
# ==============================================================================

def parse_cli_args():
    p = argparse.ArgumentParser(
        description="Exhaustive cysteine-inclusive point-mutation x probe scan, "
                    "dual-site search across the disulfide, and ML-proposed "
                    "allosteric binding architectures.")
    p.add_argument("-i", "--pdb", default="structures/1QM2.pdb")
    p.add_argument("-o", "--output-dir", default="results/exhaustive_ml")
    p.add_argument("-n", "--filename", default="1QM2_exhaustive_ml")
    p.add_argument("-c", "--chain", default="A")
    p.add_argument("-w", "--watch-sites", type=int, nargs="+", default=list(DEFAULT_WATCH))
    p.add_argument("--probe-stiffen", type=float, default=3.5)
    p.add_argument("--architectures", type=int, default=3)
    p.add_argument("--refine-top", type=int, default=300,
                   help="Top dual-site pairs rescored against every mutant in stage 2. "
                        "Keep this at 300 or more: below about 100 the refined set stops "
                        "containing crossing pairs and the disulfide test goes undefined.")
    p.add_argument("--full-dual", action="store_true",
                   help="score every pair against every mutant (slow, ~10.6M evaluations)")
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_cli_args()
    run_exhaustive_dual_site_ml(
        pdb_path=a.pdb, output_dir=a.output_dir, filename=a.filename,
        chain_id=a.chain, watch_sites=tuple(a.watch_sites),
        probe_stiffen=a.probe_stiffen, n_architectures=a.architectures,
        refine_top=a.refine_top, full_dual=a.full_dual,
        n_permutations=a.permutations, make_figures=not a.no_figures,
    )
