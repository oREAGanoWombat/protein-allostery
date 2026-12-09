import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import expm, eigh
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, Ridge, QuantileRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score, mean_squared_error


# ==============================================================================
# 1. PDB ATOMISTIC/RESIDUE INTERACTION GRAPH & MARKOV TRANSIENT SOLVER
# ==============================================================================

AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

CHARGED_POS = {"ARG", "LYS", "HIS"}
CHARGED_NEG = {"ASP", "GLU"}
HBOND_DONOR_ACCEPTOR = {"ASN", "GLN", "SER", "THR", "TYR", "HIS", "ASP", "GLU", "ARG", "LYS", "TRP"}


def parse_pdb_for_network(pdb_path, chain_id="A"):
    """
    Parses Model 1 heavy atoms from a PDB file to construct both residue C-alpha
    coordinates and heavy-atom contact graphs (mirroring ProteinLens graph construction).
    """
    residues = {}
    with open(pdb_path, "r") as f:
        for line in f:
            rec = line[:6].strip()
            if rec == "MODEL":
                if int(line[10:14].strip()) > 1:
                    break
            elif rec == "ENDMDL":
                break
            elif rec == "ATOM":
                if chain_id and line[21].strip() != chain_id:
                    continue
                if line[16].strip() not in ("", "A"):
                    continue
                atom_name = line[12:16].strip()
                if atom_name.startswith("H"):
                    continue
                res_seq = int(line[22:26].strip())
                res_name = line[17:20].strip()
                coord = np.array([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
                entry = residues.setdefault(res_seq, {"res_name": res_name, "atoms": [], "ca": None})
                entry["atoms"].append(coord)
                if atom_name == "CA":
                    entry["ca"] = coord

    sorted_seqs = [r for r in sorted(residues.keys()) if residues[r]["ca"] is not None]
    if not sorted_seqs:
        raise ValueError(f"No valid residues parsed from {pdb_path} (Chain {chain_id}).")

    res_list = []
    for r in sorted_seqs:
        res_name = residues[r]["res_name"]
        one_letter = AA_3TO1.get(res_name, "X")
        res_list.append({
            "res_seq": r,
            "res_name": res_name,
            "label": f"{one_letter}{r}",
            "ca": residues[r]["ca"],
            "atoms": np.array(residues[r]["atoms"]),
        })

    return res_list


def build_weighted_protein_graph(res_list, contact_cutoff=4.8):
    """
    Constructs a physicochemical energy-weighted adjacency matrix A (kJ/mol scale):
    - Covalent peptide backbone bonds between adjacent sequence residues (weight = 350.0)
    - Non-covalent heavy-atom contacts within contact_cutoff Å weighted by interaction type
      (salt bridges, hydrogen bonds, hydrophobic/vdW packing).
    """
    n = len(res_list)
    A = np.zeros((n, n), dtype=float)
    ca_coords = np.array([r["ca"] for r in res_list])
    ca_dist = cdist(ca_coords, ca_coords)

    for i in range(n):
        for j in range(i + 1, n):
            # Quick C-alpha filter before all-atom pairwise check
            if ca_dist[i, j] > 14.0 and abs(res_list[i]["res_seq"] - res_list[j]["res_seq"]) > 1:
                continue

            weight = 0.0
            # Covalent peptide bond between sequential neighbors
            if abs(res_list[i]["res_seq"] - res_list[j]["res_seq"]) == 1:
                weight += 350.0

            # Heavy-atom non-covalent contact detection
            atom_dists = cdist(res_list[i]["atoms"], res_list[j]["atoms"])
            close_contacts = atom_dists[atom_dists <= contact_cutoff]
            if close_contacts.size > 0:
                min_d = float(np.min(close_contacts))
                n_contacts = int(close_contacts.size)

                res_i = res_list[i]["res_name"]
                res_j = res_list[j]["res_name"]

                # Base van der Waals / hydrophobic packing weight
                pair_strength = 4.0
                # Hydrogen-bond bonus
                if min_d <= 3.5 and (res_i in HBOND_DONOR_ACCEPTOR and res_j in HBOND_DONOR_ACCEPTOR):
                    pair_strength += 12.0
                # Salt-bridge electrostatic bonus
                if min_d <= 4.0 and (
                    (res_i in CHARGED_POS and res_j in CHARGED_NEG) or
                    (res_i in CHARGED_NEG and res_j in CHARGED_POS)
                ):
                    pair_strength += 22.0

                weight += pair_strength * np.sqrt(n_contacts) * (contact_cutoff / max(min_d, 2.2))

            A[i, j] = weight
            A[j, i] = weight

    return A, ca_dist


def compute_markov_transient_times(A, ca_dist, res_list, source_res_seq, quantile=0.99):
    """
    Solves continuous-time Markov diffusion dp/dt = -L p initialized at source_res_seq,
    computes characteristic transient time t_{1/2} for every residue, and fits a
    quantile regression boundary at the specified quantile (default 0.99) to identify
    significantly coupled regulatory residues.
    """
    seq_to_idx = {r["res_seq"]: idx for idx, r in enumerate(res_list)}
    if source_res_seq not in seq_to_idx:
        raise ValueError(f"Source residue {source_res_seq} not found in PDB structure.")

    src_idx = seq_to_idx[source_res_seq]
    n = len(res_list)

    # Degree vector and stationary distribution pi_i = d_i / sum(d)
    degrees = np.sum(A, axis=1)
    degrees = np.maximum(degrees, 1e-8)
    pi = degrees / np.sum(degrees)

    # Random-walk Laplacian L_rw = I - D^{-1} A; symmetrize via L_sym = D^{-1/2} L D^{-1/2}
    inv_sqrt_d = 1.0 / np.sqrt(degrees)
    L_sym = np.eye(n) - (A * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    evals, evecs = eigh(L_sym)
    evals = np.maximum(evals, 0.0)

    # Initial probability vector concentrated on source residue
    p0 = np.zeros(n)
    p0[src_idx] = 1.0
    p0_tilde = p0 * inv_sqrt_d
    coeffs = evecs.T @ p0_tilde
    sqrt_d = np.sqrt(degrees)

    def prob_at_time(t):
        # p(t) = D^{1/2} V exp(-Lambda t) V^T D^{-1/2} p0
        return sqrt_d * (evecs @ (np.exp(-evals * t) * coeffs))

    # Adaptive logarithmic + linear time grid to pinpoint half-maximal arrival t_{1/2}
    # Use the slowest non-zero relaxation mode (1 / lambda_2) to scale the horizon
    lambda_2 = float(evals[1]) if len(evals) > 1 and evals[1] > 1e-8 else 0.01
    t_max = max(500.0, 6.0 / lambda_2)
    t_grid = np.unique(np.concatenate([
        np.linspace(0.0, 5.0, 200),
        np.geomspace(5.0, t_max, 1200)
    ]))

    # Compute P(t) across all time steps: shape (T, N)
    exp_factors = np.exp(-np.outer(t_grid, evals))  # (T, N)
    P_traj = (exp_factors * coeffs[None, :]) @ evecs.T * sqrt_d[None, :]

    # Characteristic transient time t_{1/2}: time to reach 50% of stationary probability pi_i
    # (or 50% of peak transient probability for near-source nodes that overshoot pi_i)
    t_half = np.zeros(n)
    for i in range(n):
        if i == src_idx:
            t_half[i] = 0.0
            continue
        target_level = 0.5 * pi[i]
        reached = np.where(P_traj[:, i] >= target_level)[0]
        if reached.size > 0:
            idx_hit = reached[0]
            if idx_hit == 0:
                t_half[i] = float(t_grid[0])
            else:
                # Linear interpolation between grid points for smooth t_{1/2}
                t0, t1 = t_grid[idx_hit - 1], t_grid[idx_hit]
                p_prev, p_curr = P_traj[idx_hit - 1, i], P_traj[idx_hit, i]
                frac = (target_level - p_prev) / max(p_curr - p_prev, 1e-12)
                t_half[i] = float(t0 + np.clip(frac, 0.0, 1.0) * (t1 - t0))
        else:
            t_half[i] = float(t_max)

    # Scale t_{1/2} to match ProteinLens step units (~0 to 6000 steps)
    if np.max(t_half) > 0:
        t_half_scaled = t_half * (6000.0 / np.max(t_half))
    else:
        t_half_scaled = t_half

    distances = ca_dist[src_idx]

    # Quantile Regression on polynomial distance features (Koenker & Hallock 2001)
    # In ProteinLens, Quantile 0.99 of connectivity corresponds to the lower envelope
    # (tau = 1 - quantile = 0.01) of transient time t_{1/2} vs. Euclidean distance.
    tau = float(np.clip(1.0 - quantile, 0.005, 0.5))
    poly = PolynomialFeatures(degree=3, include_bias=True)
    X_dist = poly.fit_transform(distances.reshape(-1, 1))

    qr = QuantileRegressor(quantile=tau, alpha=0.001, solver="highs")
    qr.fit(X_dist, t_half_scaled)
    t_envelope = np.maximum(0.0, qr.predict(X_dist))

    # Anchor envelope at 0 for distance = 0
    t_envelope[src_idx] = 0.0

    # Residues on or below the quantile boundary (plus top fastest residuals) are significant
    residuals = t_half_scaled - t_envelope
    # Ensure source residue + top ~3-4% fastest-communicating residues are flagged cleanly
    n_target_sig = max(3, int(np.ceil((1.0 - quantile) * n)) + 1)
    threshold_res = np.partition(residuals, n_target_sig - 1)[n_target_sig - 1]
    is_significant = (residuals <= max(threshold_res, 1e-6)) | (np.arange(n) == src_idx)

    # Normalized communication relevance score in [0, 1] (higher = faster arrival for its distance)
    rel_raw = -residuals
    rel_norm = (rel_raw - np.min(rel_raw)) / max(np.max(rel_raw) - np.min(rel_raw), 1e-8)

    out_df = pd.DataFrame({
        "res_seq": [r["res_seq"] for r in res_list],
        "res_name": [r["res_name"] for r in res_list],
        "res_label": [r["label"] for r in res_list],
        "source_res_seq": source_res_seq,
        "source_label": res_list[src_idx]["label"],
        "distance_from_source_A": np.round(distances, 3),
        "t_half": np.round(t_half_scaled, 2),
        "quantile_envelope_t_half": np.round(t_envelope, 2),
        "transient_residual": np.round(residuals, 2),
        "markov_relevance_score": np.round(rel_norm, 4),
        "is_significant_transient": is_significant.astype(int),
        "is_source": (np.arange(n) == src_idx).astype(int),
    })

    # Smooth curve coordinates for plotting
    d_grid = np.linspace(0.0, float(np.max(distances)), 250)
    t_curve = np.maximum(0.0, qr.predict(poly.transform(d_grid.reshape(-1, 1))))
    t_curve[0] = 0.0

    return out_df, (d_grid, t_curve)


def compute_enm_allosteric_constraining(A, res_list, target_sites=(189, 203), misfold_loop=(195, 196, 197, 198, 199)):
    """
    Computes an Elastic-Network / Gaussian Network Model (GNM) allosteric probing response
    (analogous to AlloSigMA's simulated 3-residue probe binding):
    Stiffening springs around candidate binding residue j measures how strongly it
    constrains thermal fluctuations (dg_constrain < 0) at the mutation source sites
    and the alpha2-alpha3 misfolding initiation loop.
    """
    n = len(res_list)
    seq_to_idx = {r["res_seq"]: idx for idx, r in enumerate(res_list)}

    # Unperturbed Kirchhoff matrix Gamma = D - A_binary/weighted
    W = np.where(A > 0, np.log1p(A), 0.0)
    Gamma_wt = np.diag(np.sum(W, axis=1)) - W
    # Pseudoinverse via eigendecomposition (skip zero mode)
    evals, evecs = eigh(Gamma_wt)
    inv_evals = np.where(evals > 1e-6, 1.0 / evals, 0.0)
    Gamma_inv_wt = (evecs * inv_evals[None, :]) @ evecs.T
    msf_wt = np.diag(Gamma_inv_wt)

    watch_idxs = [seq_to_idx[r] for r in set(target_sites).union(set(misfold_loop)) if r in seq_to_idx]
    if not watch_idxs:
        watch_idxs = list(range(n))

    dg_scores = []
    for j in range(n):
        # Probe stiffening around residue j and its immediate sequence neighbors (3-residue probe)
        probe_idxs = [k for k in (j - 1, j, j + 1) if 0 <= k < n]
        Gamma_pert = Gamma_wt.copy()
        stiff_factor = 3.0
        for p in probe_idxs:
            nbrs = np.where(W[p] > 0)[0]
            for nb in nbrs:
                delta_w = stiff_factor * W[p, nb]
                Gamma_pert[p, nb] -= delta_w
                Gamma_pert[nb, p] -= delta_w
                Gamma_pert[p, p] += delta_w
                Gamma_pert[nb, nb] += delta_w

        ev_p, evec_p = eigh(Gamma_pert)
        inv_ev_p = np.where(ev_p > 1e-6, 1.0 / ev_p, 0.0)
        msf_pert = np.sum((evec_p ** 2) * inv_ev_p[None, :], axis=1)

        # Negative dG indicates conformational restriction (stabilizing the native fold)
        ratio = np.maximum(msf_pert[watch_idxs] / np.maximum(msf_wt[watch_idxs], 1e-8), 1e-4)
        dg_allosteric = float(np.mean(0.593 * np.log(ratio)))  # RT * ln(MSF_bound / MSF_free) in kcal/mol
        dg_scores.append(round(dg_allosteric, 4))

    return pd.DataFrame({
        "res_seq": [r["res_seq"] for r in res_list],
        "enm_allosteric_dg_kcal": dg_scores,
    })


# ==============================================================================
# 2. DIMENSIONALITY REDUCTION (SVD / PCA) & SUPERVISED ML MODELS
# ==============================================================================

def run_pca_and_supervised_ml(ml_df):
    """
    Runs SVD-based Principal Component Analysis (PCA) and trains supervised ML
    models (Pathogenicity Classifiers & Stability Sensitivity Regressors) on the
    engineered energetic + structural dataset.
    """
    candidate_features = [
        "ddG_total", "ddG_vdW", "ddG_solv", "ddG_elec", "ddG_bb",
        "burial_fraction", "delta_volume", "delta_hydrophobicity", "delta_charge",
        "abs_ddG_total", "abs_delta_volume", "abs_delta_hydrophobicity",
        "charge_magnitude_shift", "is_buried_core", "phi_deg", "psi_deg",
        "ss_is_helix", "ss_is_sheet", "ss_is_loop", "contacts_8A", "contacts_12A",
        "dist_to_misfold_loop_A", "dist_to_chaperone_site_A", "dist_to_disulfide_A",
        "site_mean_ddG", "site_std_ddG", "site_max_ddG", "site_min_ddG",
        "neighborhood_8A_mean_ddG",
    ]
    feature_cols = [c for c in candidate_features if c in ml_df.columns]

    X_df = ml_df[feature_cols].copy()
    X_df = X_df.fillna(X_df.median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df.values)

    # --- A. Dimensionality Reduction via Singular Value Decomposition (X = U Sigma V^T) ---
    U, S, Vt = np.linalg.svd(X_scaled, full_matrices=False)
    explained_var_ratio = (S ** 2) / np.sum(S ** 2)
    pc_scores = U * S[None, :]  # Projections onto principal components

    pca_df = ml_df[["mutID", "res_seq", "wt_aa", "mut_aa", "ddG_total", "is_pathogenic", "pathogenicity_source"]].copy()
    for k in range(min(5, pc_scores.shape[1])):
        pca_df[f"PC{k + 1}"] = np.round(pc_scores[:, k], 4)

    loadings_df = pd.DataFrame(
        Vt[:5, :].T,
        index=feature_cols,
        columns=[f"PC{k + 1}_loading" for k in range(min(5, Vt.shape[0]))],
    ).reset_index().rename(columns={"index": "feature"})

    # --- B. Supervised Classification (Predicting Pathogenicity Probability) ---
    y_cls = ml_df["is_pathogenic"].astype(int).values
    n_pos = int(np.sum(y_cls))
    n_splits = min(5, max(2, n_pos))

    clf_lr = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5, random_state=42)
    clf_rf = RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42)

    if n_pos >= 2 and (len(y_cls) - n_pos) >= 2:
        cv_cls = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_prob_lr = cross_val_predict(clf_lr, X_scaled, y_cls, cv=cv_cls, method="predict_proba")[:, 1]
        oof_prob_rf = cross_val_predict(clf_rf, X_scaled, y_cls, cv=cv_cls, method="predict_proba")[:, 1]
        auc_lr = roc_auc_score(y_cls, oof_prob_lr)
        auc_rf = roc_auc_score(y_cls, oof_prob_rf)
        ap_rf = average_precision_score(y_cls, oof_prob_rf)
    else:
        clf_lr.fit(X_scaled, y_cls)
        clf_rf.fit(X_scaled, y_cls)
        oof_prob_lr = clf_lr.predict_proba(X_scaled)[:, 1]
        oof_prob_rf = clf_rf.predict_proba(X_scaled)[:, 1]
        auc_lr, auc_rf, ap_rf = np.nan, np.nan, np.nan

    clf_rf.fit(X_scaled, y_cls)
    clf_lr.fit(X_scaled, y_cls)
    feature_importances = pd.DataFrame({
        "feature": feature_cols,
        "rf_importance": clf_rf.feature_importances_,
        "lr_abs_coef": np.abs(clf_lr.coef_[0]),
    }).sort_values(by="rf_importance", ascending=False)

    # --- C. Supervised Regression (Predicting Site/Mutation Stability Impact from Structural Features) ---
    reg_cols = [c for c in feature_cols if not c.startswith("ddG_") and c != "abs_ddG_total"]
    X_reg = StandardScaler().fit_transform(X_df[reg_cols].values)
    y_reg = np.clip(ml_df["ddG_total"].values, -30.0, 40.0)

    cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_ridge = Ridge(alpha=10.0)
    reg_rf = RandomForestRegressor(n_estimators=250, random_state=42)

    oof_pred_ridge = cross_val_predict(reg_ridge, X_reg, y_reg, cv=cv_reg)
    oof_pred_rf = cross_val_predict(reg_rf, X_reg, y_reg, cv=cv_reg)

    r2_ridge = r2_score(y_reg, oof_pred_ridge)
    r2_rf = r2_score(y_reg, oof_pred_rf)
    rmse_rf = float(np.sqrt(mean_squared_error(y_reg, oof_pred_rf)))

    pred_df = pca_df.copy()
    pred_df["prob_pathogenic_LR"] = np.round(oof_prob_lr, 4)
    pred_df["prob_pathogenic_RF"] = np.round(oof_prob_rf, 4)
    pred_df["pred_ddG_Ridge"] = np.round(oof_pred_ridge, 4)
    pred_df["pred_ddG_RF"] = np.round(oof_pred_rf, 4)

    metrics_summary = {
        "pca_explained_var": explained_var_ratio,
        "clf_auc_lr": auc_lr,
        "clf_auc_rf": auc_rf,
        "clf_ap_rf": ap_rf,
        "reg_r2_ridge": r2_ridge,
        "reg_r2_rf": r2_rf,
        "reg_rmse_rf": rmse_rf,
    }

    return pred_df, loadings_df, feature_importances, metrics_summary


# ==============================================================================
# 3. PROTEINLENS-STYLE PLOTTING & PYMOL 3D RENDERING
# ==============================================================================

def plot_proteinlens_relevance(rel_df, curve_data, quantile, output_png):
    """
    Generates a publication-quality 2D scatter + quantile envelope plot matching
    ProteinLens's 'Residue Relevance @ Quantile 0.99' output.
    """
    d_grid, t_curve = curve_data
    src_label = rel_df["source_label"].iloc[0]

    other = rel_df[rel_df["is_significant_transient"] == 0]
    sig = rel_df[rel_df["is_significant_transient"] == 1]

    n_sig = len(sig)
    pct_sig = 100.0 * n_sig / max(len(rel_df), 1)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)

    # Background non-significant residues
    ax.scatter(
        other["distance_from_source_A"],
        other["t_half"],
        color="#E2E2E5",
        s=55,
        alpha=0.85,
        edgecolors="none",
        label="Other residues",
        zorder=2,
    )

    # Quantile regression boundary curve
    ax.plot(
        d_grid,
        t_curve,
        color="#C95264",
        linewidth=2.2,
        zorder=3,
    )

    # Significant fast-communicating residues on/below quantile fit
    ax.scatter(
        sig["distance_from_source_A"],
        sig["t_half"],
        color="#C95264",
        s=68,
        alpha=0.95,
        edgecolors="white",
        linewidth=0.6,
        label=f"Significant residues\n[# = {n_sig} / {pct_sig:.1f}%]",
        zorder=4,
    )

    # Annotate significant residues cleanly
    for _, row in sig.iterrows():
        lbl = f"{row['res_label']} (src)" if row["is_source"] == 1 else row["res_label"]
        ax.annotate(
            lbl,
            (row["distance_from_source_A"], row["t_half"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8.5,
            fontweight="bold",
            color="#333333",
        )

    ax.set_title(
        f"Residue Relevance @ Quantile {quantile:.2f} (Source: {src_label})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Distance from source residues [Å]", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"$\mathbf{t_{1/2}}$ (Characteristic transient time)", fontsize=11, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.tick_params(labelsize=10)

    leg = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=10,
    )
    for text in leg.get_texts():
        text.set_fontweight("bold")

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pca_and_ml_summary(pred_df, feat_imp_df, metrics, chaperone_df, output_png):
    """
    Generates a 4-panel ML & SVD/PCA summary figure:
      (A) PCA projection (PC1 vs PC2) colored by pathogenicity & protective status
      (B) SVD Scree Plot (cumulative variance explained)
      (C) Top Supervised ML Feature Importances
      (D) Allosteric Chaperone Site Ranking (Markov Relevance vs ENM Constraining dG)
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=300)

    # Panel A: PCA Projection
    ax = axes[0, 0]
    benign = pred_df[pred_df["pathogenicity_source"] == "Unknown_or_Benign"]
    patho = pred_df[pred_df["is_pathogenic"] == 1]
    prot = pred_df[pred_df["pathogenicity_source"] == "Protective_Variant"]

    ax.scatter(benign["PC1"], benign["PC2"], c="#D0D3D4", s=22, alpha=0.6, label="Unlabeled / Benign")
    ax.scatter(patho["PC1"], patho["PC2"], c="#C95264", s=55, edgecolors="black", linewidth=0.5, label="Pathogenic (HGMD)")
    if not prot.empty:
        ax.scatter(prot["PC1"], prot["PC2"], c="#2E86C1", s=75, marker="^", edgecolors="black", linewidth=0.6, label="Protective (G127V/E219K)")

    ev = metrics["pca_explained_var"]
    ax.set_title("A. SVD / PCA Latent Feature Space", fontsize=11.5, fontweight="bold")
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% variance)", fontsize=10)
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% variance)", fontsize=10)
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: SVD Explained Variance Scree
    ax = axes[0, 1]
    n_pcs = min(12, len(ev))
    pcs = np.arange(1, n_pcs + 1)
    ax.bar(pcs, ev[:n_pcs] * 100, color="#5D6D7E", alpha=0.85, label="Individual PC %")
    ax.plot(pcs, np.cumsum(ev[:n_pcs]) * 100, color="#C95264", marker="o", linewidth=2, label="Cumulative %")
    ax.set_title("B. SVD Singular Value Variance Spectrum", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Principal Component Index", fontsize=10)
    ax.set_ylabel("Variance Explained (%)", fontsize=10)
    ax.set_xticks(pcs)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel C: Supervised ML Feature Importances
    ax = axes[1, 0]
    top_f = feat_imp_df.head(10).iloc[::-1]
    ax.barh(top_f["feature"], top_f["rf_importance"], color="#2E7D32", alpha=0.88)
    ax.set_title(
        f"C. Supervised Classifier Top Predictors\n(RF ROC-AUC = {metrics['clf_auc_rf']:.3f} | Regressor R² = {metrics['reg_r2_rf']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Random Forest Gini Importance", fontsize=10)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Chaperone Candidate Site Landscape
    ax = axes[1, 1]
    sc = ax.scatter(
        chaperone_df["mean_markov_relevance"],
        chaperone_df["enm_allosteric_dg_kcal"],
        c=chaperone_df["chaperone_target_score"],
        cmap="viridis",
        s=55,
        edgecolors="black",
        linewidth=0.4,
    )
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    top_chap = chaperone_df.head(6)
    for _, row in top_chap.iterrows():
        ax.annotate(
            row["res_label"],
            (row["mean_markov_relevance"], row["enm_allosteric_dg_kcal"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8.5,
            fontweight="bold",
        )
    plt.colorbar(sc, ax=ax, label="Chaperone Target Score")
    ax.set_title("D. Allosteric Chaperone Site Candidate Map", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Mean Markov Coupling to Source Sites", fontsize=10)
    ax.set_ylabel(r"ENM Constraining Response $\Delta g$ [kcal/mol]", fontsize=10)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_proteinlens_3d_pymol(pdb_file, chain_id, rel_df, png_path, pse_path, pml_path):
    """
    Renders a 3D PyMOL structure matching ProteinLens's visual style:
      - White cartoon backbone
      - Forest-green spheres for the source residue (e.g., V189 or V203)
      - Firebrick red spheres for the significant regulatory residues
    """
    src_res = [str(int(r)) for r in rel_df.loc[rel_df["is_source"] == 1, "res_seq"]]
    sig_res = [
        str(int(r)) for r in rel_df.loc[
            (rel_df["is_significant_transient"] == 1) & (rel_df["is_source"] == 0),
            "res_seq"
        ]
    ]

    commands = [
        f"load {pdb_file.as_posix()}, protein",
        "split_states protein, 1, 1",
        "delete protein",
        "set_name protein_0001, protein",
        f"remove not (chain {chain_id} and polymer.protein)",
        "bg_color white",
        "set ray_opaque_background, 1",
        "set antialias, 2",
        "set cartoon_fancy_helices, 0",
        "set cartoon_smooth_loops, 1",
        "set sphere_quality, 3",
        "hide everything",
        "show cartoon, protein",
        "color white, protein",
    ]

    if src_res:
        commands.extend([
            f"select source_site, chain {chain_id} and resi {'+'.join(src_res)}",
            "show spheres, source_site and not elem H",
            "color forest, source_site",
        ])

    if sig_res:
        commands.extend([
            f"select significant_sites, chain {chain_id} and resi {'+'.join(sig_res)}",
            "show spheres, significant_sites and not elem H",
            "color firebrick, significant_sites",
        ])

    commands.extend([
        "deselect",
        "orient protein",
        "zoom protein, 4",
        f"save {pse_path.as_posix()}",
        "ray 1600, 1400",
        f"png {png_path.as_posix()}, dpi=300",
    ])

    with open(pml_path, "w") as f:
        f.write("\n".join(commands) + "\n")

    try:
        import pymol2
        with pymol2.PyMOL() as pm:
            for cmd_line in commands:
                pm.cmd.do(cmd_line)
        return True
    except ImportError:
        return False


# ==============================================================================
# 4. MASTER-CALLABLE PIPELINE ENTRY POINT
# ==============================================================================

def run_ml_allosteric_pipeline(
    pdb_path,
    ml_features_csv,
    output_dir,
    filename,
    chain_id="A",
    source_sites=(189, 203),
    quantile=0.99,
):
    """
    Executes SVD/PCA dimensionality reduction, supervised pathogenicity classification
    and stability regression, ProteinLens-style Markov transient relevance (t_{1/2})
    at the specified quantile, and ML-guided allosteric chaperone site ranking.
    """
    pdb_file = Path(pdb_path).resolve()
    feat_file = Path(ml_features_csv).resolve()

    if not pdb_file.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    if not feat_file.is_file():
        raise FileNotFoundError(f"ML features CSV not found: {feat_file}")

    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = out_dir_path / f"{Path(filename).stem}_{timestamp}"

    ml_df = pd.read_csv(feat_file)
    res_list = parse_pdb_for_network(pdb_file, chain_id=chain_id)
    A, ca_dist = build_weighted_protein_graph(res_list)

    # 1. SVD / PCA & Supervised ML Classification/Regression
    pred_df, loadings_df, feat_imp_df, metrics = run_pca_and_supervised_ml(ml_df)

    # 2. Markov Transient Analysis per Source Site (e.g., V189 and V203)
    all_relevance_dfs = []
    per_source_outputs = {}

    for src_res in source_sites:
        rel_df, curve_data = compute_markov_transient_times(
            A=A,
            ca_dist=ca_dist,
            res_list=res_list,
            source_res_seq=int(src_res),
            quantile=quantile,
        )
        all_relevance_dfs.append(rel_df)

        src_label = rel_df["source_label"].iloc[0]
        rel_csv = Path(f"{prefix}_{src_label}_transient_q{quantile:.2f}.csv")
        rel_png = Path(f"{prefix}_{src_label}_relevance_q{quantile:.2f}.png")
        pymol_png = Path(f"{prefix}_{src_label}_3d.png")
        pymol_pse = Path(f"{prefix}_{src_label}_session.pse")
        pymol_pml = Path(f"{prefix}_{src_label}_commands.pml")

        rel_df.to_csv(rel_csv, index=False)
        plot_proteinlens_relevance(rel_df, curve_data, quantile, rel_png)
        rendered_3d = render_proteinlens_3d_pymol(
            pdb_file, chain_id, rel_df, pymol_png, pymol_pse, pymol_pml
        )

        sig_hits = rel_df[(rel_df["is_significant_transient"] == 1) & (rel_df["is_source"] == 0)]
        print(f"\n[Source {src_label}] Significant Regulatory Sites @ Quantile {quantile:.2f}:")
        for _, r in sig_hits.iterrows():
            print(
                f"  -> {r['res_label']:5s} | dist = {r['distance_from_source_A']:5.2f} Å | "
                f"t_1/2 = {r['t_half']:7.2f} | relevance = {r['markov_relevance_score']:.3f}"
            )

        per_source_outputs[int(src_res)] = {
            "relevance_df": rel_df,
            "csv": rel_csv,
            "plot_2d": rel_png,
            "render_3d": pymol_png if rendered_3d else pymol_pml,
        }

    # 3. ENM Allosteric Probing & ML-Guided Chaperone Site Ranking
    enm_df = compute_enm_allosteric_constraining(A, res_list, target_sites=source_sites)

    combined_rel = pd.concat(all_relevance_dfs, ignore_index=True)
    markov_agg = combined_rel.groupby(["res_seq", "res_name", "res_label"], as_index=False).agg(
        mean_markov_relevance=("markov_relevance_score", "mean"),
        max_markov_relevance=("markov_relevance_score", "max"),
        times_flagged_significant=("is_significant_transient", "sum"),
        min_t_half=("t_half", "min"),
    )

    site_ml_agg = pred_df.groupby("res_seq", as_index=False).agg(
        mean_pathogenic_prob=("prob_pathogenic_RF", "mean"),
        site_mean_ddG=("ddG_total", "mean"),
    )
    site_struct_cols = ["res_seq", "sec_struct", "burial_fraction", "dist_to_misfold_loop_A"]
    site_struct = ml_df[[c for c in site_struct_cols if c in ml_df.columns]].drop_duplicates("res_seq")

    chap_df = (
        markov_agg
        .merge(enm_df, on="res_seq", how="left")
        .merge(site_ml_agg, on="res_seq", how="left")
        .merge(site_struct, on="res_seq", how="left")
    )

    # Exclude native CYS (not in site_ml_agg) and the source mutation sites themselves
    chap_df = chap_df[
        chap_df["mean_pathogenic_prob"].notna() & (~chap_df["res_seq"].isin(source_sites))
    ].copy()

    # Composite Chaperone Target Score:
    # Rewards: (1) high Markov communication to mutation sites, (2) negative ENM dG (constraining),
    # (3) surface accessibility (1 - burial_fraction) for small-molecule binding,
    # (4) proximity to alpha2-alpha3 misfold loop, and (5) low native pathogenic liability.
    constrain_norm = np.clip(-chap_df["enm_allosteric_dg_kcal"], 0.0, None)
    if constrain_norm.max() > 0:
        constrain_norm = constrain_norm / constrain_norm.max()

    surface_access = 1.0 - chap_df["burial_fraction"].fillna(0.5)
    loop_prox = 1.0 / (1.0 + chap_df["dist_to_misfold_loop_A"].fillna(15.0) / 10.0)
    safety_factor = 1.0 - chap_df["mean_pathogenic_prob"].fillna(0.0)

    chap_df["chaperone_target_score"] = np.round(
        0.35 * chap_df["mean_markov_relevance"]
        + 0.30 * constrain_norm
        + 0.15 * surface_access
        + 0.10 * loop_prox
        + 0.10 * safety_factor,
        4,
    )
    chap_df = chap_df.sort_values(by="chaperone_target_score", ascending=False).reset_index(drop=True)

    # 4. Save All Tables & Diagnostic Figures
    pred_csv = Path(f"{prefix}_pca_ml_predictions.csv")
    loadings_csv = Path(f"{prefix}_pca_loadings.csv")
    chap_csv = Path(f"{prefix}_chaperone_site_rankings.csv")
    diag_png = Path(f"{prefix}_pca_ml_diagnostics.png")

    pred_df.to_csv(pred_csv, index=False)
    loadings_df.to_csv(loadings_csv, index=False)
    chap_df.to_csv(chap_csv, index=False)
    plot_pca_and_ml_summary(pred_df, feat_imp_df, metrics, chap_df, diag_png)

    print("\n=== SVD / PCA & Supervised ML Summary ===")
    print(f"  Top 3 PCs Variance Explained : {metrics['pca_explained_var'][:3].round(4).tolist()}")
    print(f"  Pathogenicity Classifier AUC : RF = {metrics['clf_auc_rf']:.4f} | LR = {metrics['clf_auc_lr']:.4f}")
    print(f"  Stability Regressor CV R²    : RF = {metrics['reg_r2_rf']:.4f} (RMSE = {metrics['reg_rmse_rf']:.3f})")
    print("\n=== Top 10 Ranked Allosteric Chaperone Candidate Sites ===")
    cols_show = [
        "res_label", "sec_struct", "chaperone_target_score",
        "mean_markov_relevance", "enm_allosteric_dg_kcal", "burial_fraction"
    ]
    print(chap_df[cols_show].head(10).to_string(index=False))
    print(f"\nOutputs saved with prefix: {prefix.resolve()}")

    return {
        "predictions_df": pred_df,
        "loadings_df": loadings_df,
        "chaperone_rankings_df": chap_df,
        "per_source": per_source_outputs,
        "diagnostics_png": diag_png,
    }


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="SVD/PCA, Supervised ML, and ProteinLens-style Markov Transient Chaperone Site Mapper."
    )
    parser.add_argument("-i", "--pdb", required=True, help="Path to input .pdb file (e.g., ./structures/1QM2.pdb)")
    parser.add_argument("-f", "--features-csv", required=True, help="Path to *_ml_features.csv from Module 3")
    parser.add_argument("-o", "--output-dir", required=True, help="Path to output folder")
    parser.add_argument("-n", "--filename", required=True, help="Base filename for timestamped outputs")
    parser.add_argument("-c", "--chain", default="A", help="Protein chain ID (default: A)")
    parser.add_argument(
        "-s", "--source-sites",
        type=int,
        nargs="+",
        default=[189, 203],
        help="Source mutation residue numbers to analyze (default: 189 203)",
    )
    parser.add_argument(
        "-q", "--quantile",
        type=float,
        default=0.99,
        help="Quantile threshold for Markov transient relevance curve (default: 0.99)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_cli_args()
    run_ml_allosteric_pipeline(
        pdb_path=args.pdb,
        ml_features_csv=args.features_csv,
        output_dir=args.output_dir,
        filename=args.filename,
        chain_id=args.chain,
        source_sites=args.source_sites,
        quantile=args.quantile,
    )