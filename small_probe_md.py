import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.spatial.distance import cdist

AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


# ==============================================================================
# 1. PDB PARSER & ELASTIC NETWORK CONSTRUCTION
# ==============================================================================

def parse_pdb_ca(pdb_path, chain_id="A"):
    """Parses Model 1 C-alpha coordinates and residue metadata from a PDB file."""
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
                if line[12:16].strip() != "CA":
                    continue
                res_seq = int(line[22:26].strip())
                res_name = line[17:20].strip()
                coord = np.array([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
                residues[res_seq] = {
                    "res_seq": res_seq,
                    "res_name": res_name,
                    "label": f"{AA_3TO1.get(res_name, 'X')}{res_seq}",
                    "ca": coord,
                }

    sorted_seqs = sorted(residues.keys())
    if not sorted_seqs:
        raise ValueError(f"No CA atoms found in {pdb_path} (Chain {chain_id}).")
    return [residues[r] for r in sorted_seqs]


def build_spring_network(res_list, cutoff=10.0, k_cov=35.0, k_noncov=7.0):
    """
    Constructs the equilibrium distance matrix R0 and harmonic spring constant
    matrix K for a C-alpha Elastic Network Model.
    """
    n = len(res_list)
    coords = np.array([r["ca"] for r in res_list])
    r0 = cdist(coords, coords)
    K = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            seq_diff = abs(res_list[i]["res_seq"] - res_list[j]["res_seq"])
            if seq_diff == 1:
                K[i, j] = K[j, i] = k_cov
            elif r0[i, j] <= cutoff:
                # Distance-weighted non-covalent spring
                K[i, j] = K[j, i] = k_noncov * (cutoff / max(r0[i, j], 3.8))

    return coords, r0, K


# ==============================================================================
# 2. FULL 2D ALLOSIGMA-STYLE SMALL-PROBE PERTURBATION MATRIX (dg_ij)
# ==============================================================================

def compute_2d_allosteric_probing_map(res_list, K, probe_stiffening=3.5, rt_kcal=0.593):
    """
    Simulates binding a small 3-residue probe (j-1, j, j+1) at every residue j
    and computes the allosteric free energy change dg_{j, i} (kcal/mol) across all
    responding residues i:
      - dg < 0 : Conformational restriction / stabilization (brown in heatmap)
      - dg > 0 : Increased conformational flexibility (purple in heatmap)
    """
    n = len(res_list)
    Gamma_wt = np.diag(np.sum(K, axis=1)) - K
    evals, evecs = eigh(Gamma_wt)
    inv_evals = np.where(evals > 1e-6, 1.0 / evals, 0.0)
    msf_wt = np.sum((evecs ** 2) * inv_evals[None, :], axis=1)

    dg_matrix = np.zeros((n, n), dtype=float)

    for j in range(n):
        probe_idxs = [p for p in (j - 1, j, j + 1) if 0 <= p < n]
        Gamma_pert = Gamma_wt.copy()

        for p in probe_idxs:
            nbrs = np.where(K[p] > 0)[0]
            for nb in nbrs:
                delta_k = probe_stiffening * K[p, nb]
                Gamma_pert[p, nb] -= delta_k
                Gamma_pert[nb, p] -= delta_k
                Gamma_pert[p, p] += delta_k
                Gamma_pert[nb, nb] += delta_k

        ev_p, evec_p = eigh(Gamma_pert)
        inv_ev_p = np.where(ev_p > 1e-6, 1.0 / ev_p, 0.0)
        msf_pert = np.sum((evec_p ** 2) * inv_ev_p[None, :], axis=1)

        ratio = np.maximum(msf_pert / np.maximum(msf_wt, 1e-8), 1e-4)
        dg_matrix[j, :] = rt_kcal * np.log(ratio)

    labels = [f"A.{r['res_seq']}" for r in res_list]
    dg_df = pd.DataFrame(np.round(dg_matrix, 4), index=labels, columns=labels)
    dg_df.index.name = "Binding_Site"
    return dg_matrix, dg_df


def extract_target_probe_table(
    res_list,
    dg_matrix,
    probe_sites=(127, 129, 149, 166, 167, 172, 180, 195, 197),
    responding_sites=(189, 195, 196, 197, 198, 199, 203),
):
    """
    Extracts a focused comparison table matching Table 4 of the original thesis:
    rows = responding residues (mutation sites + alpha2-alpha3 misfold loop),
    columns = candidate regulatory sites probed with a 3-residue ligand.
    """
    seq_to_idx = {r["res_seq"]: idx for idx, r in enumerate(res_list)}
    valid_probes = [p for p in probe_sites if p in seq_to_idx]
    valid_resp = [r for r in responding_sites if r in seq_to_idx]

    table_data = {"Responding_Residue": [f"{res_list[seq_to_idx[r]]['label']}" for r in valid_resp]}
    for p in valid_probes:
        p_idx = seq_to_idx[p]
        p_label = f"Probe_{res_list[p_idx]['label']}"
        table_data[p_label] = [round(float(dg_matrix[p_idx, seq_to_idx[r]]), 3) for r in valid_resp]

    table_df = pd.DataFrame(table_data)
    # Add mean response across all watched target sites at the bottom
    mean_row = {"Responding_Residue": "Mean_Target_dg"}
    for col in table_df.columns[1:]:
        mean_row[col] = round(float(table_df[col].mean()), 3)
    table_df = pd.concat([table_df, pd.DataFrame([mean_row])], ignore_index=True)
    return table_df


# ==============================================================================
# 3. QUICK VELOCITY-VERLET COARSE-GRAINED MD SIMULATION
# ==============================================================================

def run_velocity_verlet_anm_md(
    coords_init,
    r0,
    K,
    n_steps=12000,
    equil_steps=3000,
    sample_interval=20,
    dt=0.015,
    temperature=0.55,
    gamma=0.6,
    seed=42,
):
    """
    Integrates Langevin equations of motion using the Velocity-Verlet algorithm
    (CHE 204) on a C-alpha Anisotropic Network Model potential:
      V(r) = 0.5 * sum_{i<j} K_ij * (||r_i - r_j|| - r0_ij)^2
    Returns sampled trajectories (T_samples, N, 3), per-residue RMSF (Å), and
    the N x N Dynamic Cross-Correlation Matrix (DCCM).
    """
    rng = np.random.default_rng(seed)
    n = coords_init.shape[0]
    pos = coords_init.copy()
    vel = rng.normal(0.0, np.sqrt(temperature), size=(n, 3))
    # Remove center-of-mass drift
    vel -= np.mean(vel, axis=0, keepdims=True)

    active_mask = K > 0
    np.fill_diagonal(active_mask, False)

    def compute_forces(r):
        # Pairwise displacement vectors: diff[i, j] = r[i] - r[j]
        diff = r[:, None, :] - r[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        safe_dist = np.where(dist > 1e-8, dist, 1.0)
        # Scalar spring force magnitude: -K_ij * (d_ij - d0_ij) / d_ij
        f_mag = np.where(active_mask, -K * (dist - r0) / safe_dist, 0.0)
        # Elastic forces + Langevin friction (-gamma * v)
        f_elastic = np.sum(f_mag[:, :, None] * diff, axis=1)
        return f_elastic

    sigma_rand = np.sqrt(2.0 * gamma * temperature / dt)
    forces = compute_forces(pos) + rng.normal(0.0, sigma_rand, size=(n, 3)) - gamma * vel

    sampled_frames = []
    for step in range(n_steps):
        # 1. Half-step velocity & full-step position update
        vel_half = vel + 0.5 * dt * forces
        pos = pos + dt * vel_half

        # 2. Compute new elastic + stochastic + dissipative forces
        f_el = compute_forces(pos)
        noise = rng.normal(0.0, sigma_rand, size=(n, 3))
        # Semi-implicit friction update for Langevin stability
        vel = (vel_half + 0.5 * dt * (f_el + noise)) / (1.0 + 0.5 * dt * gamma)
        forces = f_el + noise - gamma * vel

        # Remove center-of-mass translation periodically
        if step % 100 == 0:
            pos -= np.mean(pos - coords_init, axis=0, keepdims=True)

        if step >= equil_steps and (step - equil_steps) % sample_interval == 0:
            sampled_frames.append(pos.copy())

    traj = np.array(sampled_frames)  # shape: (T, N, 3)

    # Kabsch-like centering of fluctuations around mean structure
    mean_pos = np.mean(traj, axis=0, keepdims=True)
    fluct = traj - mean_pos  # (T, N, 3)

    # Per-residue RMSF (Å)
    sq_disp = np.sum(fluct ** 2, axis=2)  # (T, N)
    rmsf = np.sqrt(np.mean(sq_disp, axis=0))

    # Dynamic Cross-Correlation Matrix (DCCM): C_ij = <dr_i . dr_j> / sqrt(<dr_i^2><dr_j^2>)
    dot_mat = np.einsum("tid,tjd->ij", fluct, fluct) / traj.shape[0]
    denom = np.outer(rmsf, rmsf)
    dccm = np.where(denom > 1e-8, dot_mat / denom, 0.0)
    dccm = np.clip(dccm, -1.0, 1.0)

    return traj, rmsf, dccm


def simulate_apo_mutant_chaperone_md(
    res_list,
    coords_init,
    r0,
    K_wt,
    mutation_sites=(189, 203),
    chaperone_probe_site=196,
    misfold_loop=(195, 196, 197, 198, 199),
    n_steps=12000,
):
    """
    Runs three comparative Velocity-Verlet MD simulations:
      1. Wild-Type Apo PrPC
      2. Destabilized Mutant (weakened non-covalent springs around mutation sites + loop)
      3. Chaperone-Bound Mutant (3-residue small-molecule probe bound at chaperone_probe_site)
    """
    seq_to_idx = {r["res_seq"]: idx for idx, r in enumerate(res_list)}

    # 1. Wild-Type Apo
    _, rmsf_wt, dccm_wt = run_velocity_verlet_anm_md(coords_init, r0, K_wt, n_steps=n_steps, seed=101)

    # 2. Mutant (V189I / V203I): local packing disruption softens non-covalent springs by 45%
    K_mut = K_wt.copy()
    destab_idxs = [seq_to_idx[r] for r in set(mutation_sites).union(set(misfold_loop)) if r in seq_to_idx]
    for idx in destab_idxs:
        for nb in range(len(res_list)):
            if abs(res_list[idx]["res_seq"] - res_list[nb]["res_seq"]) > 1 and K_mut[idx, nb] > 0:
                K_mut[idx, nb] *= 0.55
                K_mut[nb, idx] *= 0.55

    _, rmsf_mut, dccm_mut = run_velocity_verlet_anm_md(coords_init, r0, K_mut, n_steps=n_steps, seed=202)

    # 3. Chaperone-Bound Mutant: 3-residue probe around chaperone_probe_site stiffens springs by 3.5x
    K_chap = K_mut.copy()
    if chaperone_probe_site in seq_to_idx:
        c_idx = seq_to_idx[chaperone_probe_site]
        probe_idxs = [p for p in (c_idx - 1, c_idx, c_idx + 1) if 0 <= p < len(res_list)]
        for p in probe_idxs:
            for nb in range(len(res_list)):
                if K_chap[p, nb] > 0:
                    K_chap[p, nb] *= 3.5
                    K_chap[nb, p] *= 3.5

    traj_chap, rmsf_chap, dccm_chap = run_velocity_verlet_anm_md(
        coords_init, r0, K_chap, n_steps=n_steps, seed=303
    )

    rmsf_df = pd.DataFrame({
        "res_seq": [r["res_seq"] for r in res_list],
        "res_label": [r["label"] for r in res_list],
        "RMSF_WT_Apo_A": np.round(rmsf_wt, 4),
        "RMSF_Mutant_A": np.round(rmsf_mut, 4),
        "RMSF_Chaperone_Bound_A": np.round(rmsf_chap, 4),
        "Delta_RMSF_Rescue_A": np.round(rmsf_chap - rmsf_mut, 4),
    })

    return rmsf_df, (dccm_wt, dccm_mut, dccm_chap), traj_chap


def write_multimodel_ca_pdb(res_list, traj, output_pdb, chain_id="A", max_frames=40):
    """Exports sampled MD frames as a multi-MODEL PDB file viewable in PyMOL."""
    stride = max(1, len(traj) // max_frames)
    frames = traj[::stride][:max_frames]

    with open(output_pdb, "w") as f:
        for model_idx, frame in enumerate(frames, start=1):
            f.write(f"MODEL     {model_idx:4d}\n")
            for atom_idx, (res, xyz) in enumerate(zip(res_list, frame), start=1):
                f.write(
                    f"ATOM  {atom_idx:5d}  CA  {res['res_name']:3s} {chain_id:1s}"
                    f"{res['res_seq']:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                    f"  1.00  0.00           C\n"
                )
            f.write("ENDMDL\n")
        f.write("END\n")


# ==============================================================================
# 4. PLOTTING (ALLOSIGMA PROBING MAP, MD RMSF, AND DCCM)
# ==============================================================================

def plot_allosteric_probing_map(res_list, dg_matrix, output_png):
    """
    Plots the 2D Allosteric Probing Map matching Figure 13 of the thesis:
    Brown (-1 kcal/mol) = conformational restriction/stabilization,
    White (0) = neutral, Purple (+1 kcal/mol) = enhanced flexibility.
    """
    from matplotlib.colors import LinearSegmentedColormap

    cmap_allosigma = LinearSegmentedColormap.from_list(
        "allosigma_brown_purple",
        ["#6E350B", "#C59B76", "#F7F7F7", "#8E7BB8", "#3B1464"],
        N=256,
    )

    n = len(res_list)
    tick_step = max(1, n // 25)
    ticks = np.arange(0, n, tick_step)
    tick_labels = [f"A.{res_list[i]['res_seq']}" for i in ticks]

    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=300)
    im = ax.imshow(
        dg_matrix,
        origin="lower",
        cmap=cmap_allosigma,
        vmin=-1.0,
        vmax=1.0,
        aspect="equal",
    )

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_labels, fontsize=8)

    ax.set_title("Allosteric Probing Map (3-Residue Small-Molecule Probe)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Response Residue", fontsize=11, fontweight="bold")
    ax.set_ylabel("Binding (Probed) Residue", fontsize=11, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\Delta g$ [kcal/mol]  (Negative = Constraining / Stabilizing)", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_md_validation_figures(res_list, rmsf_df, dccm_tuple, chaperone_site, mutation_sites, rmsf_png, dccm_png):
    """Generates Velocity-Verlet MD RMSF rescue curves and DCCM comparison plots."""
    dccm_wt, dccm_mut, dccm_chap = dccm_tuple
    seqs = rmsf_df["res_seq"].values

    # 1. RMSF Comparison Plot
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    ax.axvspan(195, 199, color="#F9E79F", alpha=0.55, label=r"$\alpha2\text{--}\alpha3$ Misfold Loop (195–199)")

    ax.plot(seqs, rmsf_df["RMSF_WT_Apo_A"], color="#5D6D7E", linewidth=1.8, linestyle="--", label="Wild-Type Apo PrPC")
    ax.plot(seqs, rmsf_df["RMSF_Mutant_A"], color="#C95264", linewidth=2.2, label=f"Destabilized Mutant ({'/'.join(map(str, mutation_sites))})")
    ax.plot(seqs, rmsf_df["RMSF_Chaperone_Bound_A"], color="#1E8449", linewidth=2.3, label=f"Chaperone Probe Bound (Res {chaperone_site})")

    for m_site in mutation_sites:
        if m_site in seqs:
            ax.axvline(m_site, color="#C95264", linestyle=":", alpha=0.7)

    ax.set_title("Velocity-Verlet Coarse-Grained MD: Backbone Flexibility (RMSF) Rescue", fontsize=12, fontweight="bold")
    ax.set_xlabel("Residue Sequence Number", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Cα RMSF [Å]", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=9, frameon=True)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(rmsf_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Dynamic Cross-Correlation Matrix (Mutant vs Chaperone-Bound)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300)
    n = len(res_list)
    ticks = np.arange(0, n, max(1, n // 12))
    t_lbls = [str(res_list[i]["res_seq"]) for i in ticks]

    for ax, mat, title in [
        (axes[0], dccm_mut, f"A. Mutant PrPC ({'/'.join(map(str, mutation_sites))}) DCCM"),
        (axes[1], dccm_chap, f"B. Chaperone-Bound (Probe @ {chaperone_site}) DCCM"),
    ]:
        im = ax.imshow(mat, origin="lower", cmap="PuOr", vmin=-0.8, vmax=0.8)
        ax.set_xticks(ticks)
        ax.set_xticklabels(t_lbls, rotation=45, fontsize=8)
        ax.set_yticks(ticks)
        ax.set_yticklabels(t_lbls, fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Residue Number", fontsize=9.5)
        ax.set_ylabel("Residue Number", fontsize=9.5)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Correlation")

    plt.tight_layout()
    plt.savefig(dccm_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 5. MASTER-CALLABLE ENTRY POINT
# ==============================================================================

def run_allosigma_probe_and_md(
    pdb_path,
    output_dir,
    filename,
    chain_id="A",
    mutation_sites=(189, 203),
    chaperone_probe_site=196,
    candidate_probes=(127, 129, 149, 166, 167, 172, 180, 195, 197),
    md_steps=12000,
):
    """
    Runs the full 2D AlloSigMA small-probe perturbation map (dg_ij) and a fast
    Velocity-Verlet coarse-grained MD simulation comparing Apo, Mutant, and
    Chaperone-Bound PrPC states.
    """
    pdb_file = Path(pdb_path).resolve()
    if not pdb_file.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = out_dir / f"{Path(filename).stem}_{timestamp}"

    res_list = parse_pdb_ca(pdb_file, chain_id=chain_id)
    coords_init, r0, K_wt = build_spring_network(res_list)

    # 1. Full 2D Allosteric Probing Map
    dg_matrix, dg_full_df = compute_2d_allosteric_probing_map(res_list, K_wt)
    target_table_df = extract_target_probe_table(
        res_list,
        dg_matrix,
        probe_sites=candidate_probes,
        responding_sites=tuple(sorted(set(mutation_sites).union({195, 196, 197, 198, 199}))),
    )

    map_csv = Path(f"{prefix}_2d_probing_matrix.csv")
    table_csv = Path(f"{prefix}_target_probe_table.csv")
    map_png = Path(f"{prefix}_allosteric_probing_map.png")

    dg_full_df.to_csv(map_csv)
    target_table_df.to_csv(table_csv, index=False)
    plot_allosteric_probing_map(res_list, dg_matrix, map_png)

    # 2. Fast Velocity-Verlet Coarse-Grained MD Simulation
    rmsf_df, dccm_tuple, traj_chap = simulate_apo_mutant_chaperone_md(
        res_list=res_list,
        coords_init=coords_init,
        r0=r0,
        K_wt=K_wt,
        mutation_sites=mutation_sites,
        chaperone_probe_site=chaperone_probe_site,
        n_steps=md_steps,
    )

    rmsf_csv = Path(f"{prefix}_md_rmsf_comparison.csv")
    rmsf_png = Path(f"{prefix}_md_rmsf_comparison.png")
    dccm_png = Path(f"{prefix}_md_dccm_comparison.png")
    traj_pdb = Path(f"{prefix}_md_chaperone_traj.pdb")

    rmsf_df.to_csv(rmsf_csv, index=False)
    plot_md_validation_figures(
        res_list, rmsf_df, dccm_tuple, chaperone_probe_site, mutation_sites, rmsf_png, dccm_png
    )
    write_multimodel_ca_pdb(res_list, traj_chap, traj_pdb, chain_id=chain_id)

    print("\n=== AlloSigMA 2D Probing Table (Target Sites dg [kcal/mol]) ===")
    print(target_table_df.to_string(index=False))

    watched_mask = rmsf_df["res_seq"].isin(set(mutation_sites).union({195, 196, 197, 198, 199}))
    print(f"\n=== Velocity-Verlet MD Validation (Probe @ Residue {chaperone_probe_site}) ===")
    print(rmsf_df[watched_mask].to_string(index=False))
    print(f"\nSaved Probing Map & MD outputs with prefix: {prefix.resolve()}")

    return {
        "probing_matrix_csv": map_csv,
        "target_probe_table_csv": table_csv,
        "probing_map_png": map_png,
        "md_rmsf_csv": rmsf_csv,
        "md_rmsf_png": rmsf_png,
        "md_dccm_png": dccm_png,
        "md_traj_pdb": traj_pdb,
    }


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="2D AlloSigMA Small-Probe Perturbation Map & Fast Velocity-Verlet Coarse-Grained MD."
    )
    parser.add_argument("-i", "--pdb", required=True, help="Path to input .pdb file (e.g., structures/1QM2.pdb)")
    parser.add_argument("-o", "--output-dir", required=True, help="Path to output folder")
    parser.add_argument("-n", "--filename", required=True, help="Base filename for timestamped outputs")
    parser.add_argument("-c", "--chain", default="A", help="Chain ID (default: A)")
    parser.add_argument(
        "-s", "--mutation-sites",
        type=int,
        nargs="+",
        default=[189, 203],
        help="Mutation sites of interest (default: 189 203)",
    )
    parser.add_argument(
        "-b", "--probe-site",
        type=int,
        default=196,
        help="Center residue for 3-residue chaperone probe in MD simulation (default: 196, covering 195-197)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=12000,
        help="Number of Velocity-Verlet MD steps per trajectory (default: 12000)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_cli_args()
    run_allosigma_probe_and_md(
        pdb_path=args.pdb,
        output_dir=args.output_dir,
        filename=args.filename,
        chain_id=args.chain,
        mutation_sites=args.mutation_sites,
        chaperone_probe_site=args.probe_site,
        md_steps=args.steps,
    )