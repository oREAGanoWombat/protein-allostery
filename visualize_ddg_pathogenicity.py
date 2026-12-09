import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


# ==============================================================================
# 1. PDB GEOMETRY & STRUCTURAL FEATURE EXTRACTION
# ==============================================================================

def _dihedral_angle(p0, p1, p2, p3):
    """Computes dihedral angle in degrees from four 3D coordinates."""
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    b1_norm = np.linalg.norm(b1)
    if b1_norm < 1e-8:
        return np.nan
    b1 /= b1_norm

    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def _classify_secondary_structure(phi, psi):
    """Assigns coarse secondary structure class from backbone phi/psi angles."""
    if np.isnan(phi) or np.isnan(psi):
        return "Loop_Turn"
    if -100.0 <= phi <= -30.0 and -75.0 <= psi <= -10.0:
        return "Helix"
    if -170.0 <= phi <= -70.0 and (psi >= 90.0 or psi <= -120.0):
        return "Sheet"
    return "Loop_Turn"


def extract_pdb_structural_features(
    pdb_path,
    chain_id="A",
    misfold_loop_residues=(195, 196, 197, 198, 199),
    chaperone_residues=(149, 166, 167, 195, 197),
    disulfide_residues=(179, 214),
):
    """
    Parses Model 1 of a PDB file and computes per-residue structural descriptors
    (phi/psi angles, secondary structure, contact density, and distances to key
    allosteric/misfolding landmarks).
    """
    residues = {}
    with open(pdb_path, "r") as f:
        for line in f:
            record = line[:6].strip()
            if record == "MODEL":
                if int(line[10:14].strip()) > 1:
                    break
            elif record == "ENDMDL":
                break
            elif record == "ATOM":
                if chain_id and line[21].strip() != chain_id:
                    continue
                if line[16].strip() not in ("", "A"):
                    continue
                atom_name = line[12:16].strip()
                if atom_name not in ("N", "CA", "C", "O"):
                    continue
                res_seq = int(line[22:26].strip())
                coord = np.array([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
                residues.setdefault(res_seq, {})[atom_name] = coord

    sorted_seqs = [r for r in sorted(residues.keys()) if "CA" in residues[r]]
    if not sorted_seqs:
        raise ValueError(f"No valid CA atoms found in {pdb_path} (Chain {chain_id}).")

    ca_coords = np.array([residues[r]["CA"] for r in sorted_seqs])
    dist_mat = cdist(ca_coords, ca_coords)
    seq_to_idx = {r: idx for idx, r in enumerate(sorted_seqs)}

    def min_dist_to_set(idx, target_res_list):
        target_idxs = [seq_to_idx[r] for r in target_res_list if r in seq_to_idx]
        if not target_idxs:
            return np.nan
        return float(np.min(dist_mat[idx, target_idxs]))

    feature_rows = []
    for i, res_seq in enumerate(sorted_seqs):
        bb = residues[res_seq]

        # Compute phi (C_{i-1} - N_i - CA_i - C_i)
        phi = np.nan
        if i > 0 and sorted_seqs[i - 1] == res_seq - 1:
            prev_bb = residues[sorted_seqs[i - 1]]
            if "C" in prev_bb and all(k in bb for k in ("N", "CA", "C")):
                phi = _dihedral_angle(prev_bb["C"], bb["N"], bb["CA"], bb["C"])

        # Compute psi (N_i - CA_i - C_i - N_{i+1})
        psi = np.nan
        if i < len(sorted_seqs) - 1 and sorted_seqs[i + 1] == res_seq + 1:
            next_bb = residues[sorted_seqs[i + 1]]
            if all(k in bb for k in ("N", "CA", "C")) and "N" in next_bb:
                psi = _dihedral_angle(bb["N"], bb["CA"], bb["C"], next_bb["N"])

        sec_struct = _classify_secondary_structure(phi, psi)
        dists = dist_mat[i]

        feature_rows.append({
            "res_seq": res_seq,
            "phi_deg": round(phi, 2) if not np.isnan(phi) else np.nan,
            "psi_deg": round(psi, 2) if not np.isnan(psi) else np.nan,
            "sec_struct": sec_struct,
            "ss_is_helix": int(sec_struct == "Helix"),
            "ss_is_sheet": int(sec_struct == "Sheet"),
            "ss_is_loop": int(sec_struct == "Loop_Turn"),
            "contacts_8A": int(np.sum((dists > 0.1) & (dists <= 8.0))),
            "contacts_12A": int(np.sum((dists > 0.1) & (dists <= 12.0))),
            "dist_to_misfold_loop_A": round(min_dist_to_set(i, misfold_loop_residues), 3),
            "dist_to_chaperone_site_A": round(min_dist_to_set(i, chaperone_residues), 3),
            "dist_to_disulfide_A": round(min_dist_to_set(i, disulfide_residues), 3),
        })

    return pd.DataFrame(feature_rows), dist_mat, sorted_seqs


# ==============================================================================
# 2. PATHOGENICITY MERGER & ML FEATURE MATRIX BUILDER
# ==============================================================================

def parse_pathogenicity_inputs(
    pathogenic_mutations=None,
    pathogenic_residues=None,
    protective_mutations=None,
    pathogenicity_file=None,
):
    """
    Consolidates user-specified pathogenic mutations, pathogenic residue positions,
    protective variants, and/or an external HGMD CSV/Excel table.
    """
    path_muts = {m.strip().upper() for m in (pathogenic_mutations or []) if m.strip()}
    path_res = {int(r) for r in (pathogenic_residues or [])}
    prot_muts = {m.strip().upper() for m in (protective_mutations or []) if m.strip()}
    phenotype_map = {}

    if pathogenicity_file:
        p_file = Path(pathogenicity_file)
        if not p_file.is_file():
            raise FileNotFoundError(f"Pathogenicity file not found: {p_file}")

        if p_file.suffix.lower() in (".xlsx", ".xls"):
            ext_df = pd.read_excel(p_file)
        else:
            ext_df = pd.read_csv(p_file)

        # Normalize column lookup (supports mutID / mutation / variant and res_seq / codon / position)
        cols_lower = {c.lower().strip(): c for c in ext_df.columns}
        mut_col = next((cols_lower[k] for k in ("mutid", "mutation", "variant", "aa_change") if k in cols_lower), None)
        res_col = next((cols_lower[k] for k in ("res_seq", "codon", "codon_number", "position", "resi") if k in cols_lower), None)
        pheno_col = next((cols_lower[k] for k in ("phenotype", "clinical_significance", "label", "class") if k in cols_lower), None)

        for _, row in ext_df.iterrows():
            pheno_str = str(row[pheno_col]).strip() if pheno_col and pd.notna(row[pheno_col]) else "Pathogenic"
            is_protective = "resist" in pheno_str.lower() or "protect" in pheno_str.lower()

            if mut_col and pd.notna(row[mut_col]):
                m_id = str(row[mut_col]).strip().upper()
                if is_protective:
                    prot_muts.add(m_id)
                else:
                    path_muts.add(m_id)
                phenotype_map[m_id] = pheno_str

            if res_col and pd.notna(row[res_col]):
                try:
                    r_num = int(float(row[res_col]))
                    if not is_protective:
                        path_res.add(r_num)
                except ValueError:
                    pass

    if not path_muts and not path_res:
        raise ValueError(
            "No pathogenic mutations or residues were specified. "
            "Provide --pathogenic-mutations, --pathogenic-residues, or --pathogenicity-file."
        )

    return path_muts, path_res, prot_muts, phenotype_map


def engineer_ml_dataset(ddg_df, struct_df, dist_mat, sorted_seqs, path_muts, path_res, prot_muts, phenotype_map):
    """
    Merges exhaustive ddG energetics, PDB structural descriptors, site-level
    stability aggregates, and pathogenicity labels into an ML-ready DataFrame.
    """
    df = ddg_df.copy()
    df["mutID_upper"] = df["mutID"].str.strip().str.upper()

    # 1. Assign Pathogenicity Labels & Clinical Annotations
    def classify_row(row):
        m_id = row["mutID_upper"]
        r_seq = int(row["res_seq"])
        if m_id in prot_muts:
            return 0, "Protective_Variant", phenotype_map.get(m_id, "Protective / Disease-Resistant")
        if m_id in path_muts:
            return 1, "Pathogenic_Mutation", phenotype_map.get(m_id, "User-Specified Pathogenic Mutation")
        if r_seq in path_res:
            return 1, "Pathogenic_Site_Variant", "At User-Specified Pathogenic Residue"
        return 0, "Unknown_or_Benign", "Unlabeled / Non-Pathogenic"

    classified = df.apply(classify_row, axis=1)
    df["is_pathogenic"] = [c[0] for c in classified]
    df["pathogenicity_source"] = [c[1] for c in classified]
    df["clinical_phenotype"] = [c[2] for c in classified]

    # 2. Site-Level Stability Aggregates (how sensitive is each residue across all 18 mutations?)
    site_stats = df.groupby("res_seq")["ddG_total"].agg(
        site_mean_ddG="mean",
        site_std_ddG="std",
        site_max_ddG="max",
        site_min_ddG="min",
    ).reset_index()

    # Local 3D neighborhood mean ddG within 8 Å
    seq_to_idx = {r: idx for idx, r in enumerate(sorted_seqs)}
    site_mean_map = dict(zip(site_stats["res_seq"], site_stats["site_mean_ddG"]))
    local_env_ddg = {}
    for i, r_seq in enumerate(sorted_seqs):
        nbr_idxs = np.where((dist_mat[i] > 0.1) & (dist_mat[i] <= 8.0))[0]
        nbr_vals = [site_mean_map[sorted_seqs[j]] for j in nbr_idxs if sorted_seqs[j] in site_mean_map]
        local_env_ddg[r_seq] = float(np.mean(nbr_vals)) if nbr_vals else site_mean_map.get(r_seq, 0.0)

    site_stats["neighborhood_8A_mean_ddG"] = site_stats["res_seq"].map(local_env_ddg)

    # 3. Physicochemical & Energetic Derived Features
    df["abs_ddG_total"] = df["ddG_total"].abs()
    df["abs_delta_volume"] = df["delta_volume"].abs()
    df["abs_delta_hydrophobicity"] = df["delta_hydrophobicity"].abs()
    df["charge_magnitude_shift"] = df["delta_charge"].abs()
    df["is_buried_core"] = (df["burial_fraction"] >= 0.70).astype(int)

    # Merge structural and site-level descriptors
    df = df.merge(struct_df, on="res_seq", how="left")
    df = df.merge(site_stats, on="res_seq", how="left")

    # Distance to nearest specified pathogenic residue (3D spatial clustering feature)
    all_path_residues = sorted(
        set(df.loc[df["is_pathogenic"] == 1, "res_seq"].astype(int)).union(path_res)
    )
    path_idxs = [seq_to_idx[r] for r in all_path_residues if r in seq_to_idx]
    if path_idxs:
        min_path_dist = {}
        for i, r_seq in enumerate(sorted_seqs):
            # Exclude self-distance (0.0) if r_seq is itself a pathogenic residue
            other_idxs = [idx for idx in path_idxs if idx != i]
            min_path_dist[r_seq] = float(np.min(dist_mat[i, other_idxs])) if other_idxs else 0.0
        df["dist_to_nearest_pathogenic_A"] = df["res_seq"].map(min_path_dist).round(3)
    else:
        df["dist_to_nearest_pathogenic_A"] = np.nan

    df.drop(columns=["mutID_upper"], inplace=True)
    return df, all_path_residues


# ==============================================================================
# 3. PYMOL 3D VISUALIZATION (REPLACES RAW EXTREME VISUALIZATION)
# ==============================================================================

def build_timestamped_paths(output_dir, filename):
    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    base_name = Path(filename).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = out_dir_path / f"{base_name}_{timestamp}"

    return {
        "ml_features_csv": Path(f"{prefix}_ml_features.csv"),
        "pathogenic_csv": Path(f"{prefix}_pathogenic_variants.csv"),
        "pathogenic_png": Path(f"{prefix}_pathogenic_sites.png"),
        "landscape_png": Path(f"{prefix}_stability_landscape.png"),
        "session_pse": Path(f"{prefix}_pathogenic_session.pse"),
        "script_pml": Path(f"{prefix}_pathogenic_commands.pml"),
    }


def generate_pathogenicity_pml_commands(
    pdb_file,
    chain_id,
    ml_df,
    pathogenic_residues,
    protective_residues,
    chaperone_sites,
    paths,
    width=1800,
    height=1400,
):
    """
    Generates PyMOL commands highlighting user-specified pathogenic sites (magenta),
    protective/polymorphic sites (orange), and candidate chaperone pockets (cyan),
    followed by a whole-protein site-sensitivity heatmap.
    """
    path_res_str = [str(int(r)) for r in pathogenic_residues]
    prot_res_str = [str(int(r)) for r in protective_residues if int(r) not in pathogenic_residues]
    chap_res_str = [
        str(int(r)) for r in (chaperone_sites or [])
        if int(r) not in pathogenic_residues and int(r) not in protective_residues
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
        "set cartoon_fancy_helices, 1",
        "set cartoon_smooth_loops, 1",
        "set label_size, 18",
        "set label_font_id, 7",
        "set label_outline_color, white",
        "set label_color, black",
        "set label_position, [0, 0, 2.5]",
        "hide everything",
        "show cartoon, protein",
        "color gray85, protein",
    ]

    # 1. Highlight Specified Pathogenic Sites in Magenta
    if path_res_str:
        commands.extend([
            f"select pathogenic_sites, chain {chain_id} and resi {'+'.join(path_res_str)}",
            "show sticks, pathogenic_sites and not (name C+N+O)",
            "show spheres, pathogenic_sites and name CA",
            "set sphere_scale, 0.48, pathogenic_sites",
            "color magenta, pathogenic_sites",
            "util.cnc pathogenic_sites",
        ])

        # Label each pathogenic residue with its highest-impact pathogenic mutID and ddG
        path_only_df = ml_df[ml_df["is_pathogenic"] == 1]
        for r_seq in pathogenic_residues:
            sub = path_only_df[path_only_df["res_seq"] == r_seq]
            if not sub.empty:
                # Pick exact mutation match if present, else highest |ddG| at that site
                exact = sub[sub["pathogenicity_source"] == "Pathogenic_Mutation"]
                rep = exact.iloc[0] if not exact.empty else sub.loc[sub["abs_ddG_total"].idxmax()]
                sign = "+" if rep["ddG_total"] >= 0 else ""
                lbl = f"{rep['mutID']} ({sign}{rep['ddG_total']:.1f})"
            else:
                lbl = f"Res {r_seq} (Pathogenic)"
            commands.append(
                f'label chain {chain_id} and resi {int(r_seq)} and name CA, "{lbl}"'
            )

    # 2. Highlight Protective / Polymorphic Variants in Orange
    if prot_res_str:
        commands.extend([
            f"select protective_sites, chain {chain_id} and resi {'+'.join(prot_res_str)}",
            "show sticks, protective_sites and not (name C+N+O)",
            "show spheres, protective_sites and name CA",
            "set sphere_scale, 0.42, protective_sites",
            "color brightorange, protective_sites",
            "util.cnc protective_sites",
        ])
        prot_df = ml_df[ml_df["pathogenicity_source"] == "Protective_Variant"]
        for r_seq in protective_residues:
            if r_seq in pathogenic_residues:
                continue
            sub = prot_df[prot_df["res_seq"] == r_seq]
            lbl = f"{sub.iloc[0]['mutID']} (Protective)" if not sub.empty else f"Res {r_seq}"
            commands.append(
                f'label chain {chain_id} and resi {int(r_seq)} and name CA, "{lbl}"'
            )

    # 3. Highlight Candidate Chaperone Binding Sites in Cyan
    if chap_res_str:
        commands.extend([
            f"select chaperone_pockets, chain {chain_id} and resi {'+'.join(chap_res_str)}",
            "show sticks, chaperone_pockets and not (name C+N+O)",
            "color cyan, chaperone_pockets",
            "util.cnc chaperone_pockets",
        ])

    commands.extend([
        "deselect",
        "orient protein",
        "zoom protein, 4",
        f"save {paths['session_pse'].as_posix()}",
        f"ray {width}, {height}",
        f"png {paths['pathogenic_png'].as_posix()}, dpi=300",
        # View 2: Site-level mean ddG spectrum with pathogenic residues shown as sticks
        "hide labels",
        "hide spheres",
        "alter protein, b=0.0",
    ])

    site_mean_ddg = ml_df.groupby("res_seq")["ddG_total"].mean().to_dict()
    for res_seq, mean_val in site_mean_ddg.items():
        clamped = float(np.clip(mean_val, -25.0, 25.0))
        commands.append(f"alter chain {chain_id} and resi {int(res_seq)}, b={clamped:.3f}")

    commands.extend([
        "spectrum b, blue_white_red, protein, minimum=-25, maximum=25",
        f"ray {width}, {height}",
        f"png {paths['landscape_png'].as_posix()}, dpi=300",
    ])

    return commands


def run_pathogenicity_pipeline(
    pdb_path,
    ddg_csv_path,
    output_dir,
    filename,
    chain_id="A",
    pathogenic_mutations=None,
    pathogenic_residues=None,
    protective_mutations=None,
    pathogenicity_file=None,
    chaperone_sites=(149, 166, 167, 195, 197),
):
    """
    Master-callable entry point that replaces raw extreme visualization whenever
    pathogenicity annotations are provided. Engineers structural + energetic ML
    features, labels pathogenic variants, exports CSVs, and renders PyMOL figures.
    """
    pdb_file = Path(pdb_path).resolve()
    csv_file = Path(ddg_csv_path).resolve()

    if not pdb_file.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    if not csv_file.is_file():
        raise FileNotFoundError(f"ddG CSV file not found: {csv_file}")

    ddg_df = pd.read_csv(csv_file)
    path_muts, path_res, prot_muts, phenotype_map = parse_pathogenicity_inputs(
        pathogenic_mutations=pathogenic_mutations,
        pathogenic_residues=pathogenic_residues,
        protective_mutations=protective_mutations,
        pathogenicity_file=pathogenicity_file,
    )

    struct_df, dist_mat, sorted_seqs = extract_pdb_structural_features(
        pdb_file,
        chain_id=chain_id,
        chaperone_residues=chaperone_sites or (),
    )

    ml_df, all_path_residues = engineer_ml_dataset(
        ddg_df=ddg_df,
        struct_df=struct_df,
        dist_mat=dist_mat,
        sorted_seqs=sorted_seqs,
        path_muts=path_muts,
        path_res=path_res,
        prot_muts=prot_muts,
        phenotype_map=phenotype_map,
    )

    paths = build_timestamped_paths(output_dir, filename)
    ml_df.to_csv(paths["ml_features_csv"], index=False)

    pathogenic_subset = ml_df[ml_df["is_pathogenic"] == 1].sort_values(
        by="ddG_total", ascending=False
    )
    pathogenic_subset.to_csv(paths["pathogenic_csv"], index=False)

    protective_residues = sorted(
        set(ml_df.loc[ml_df["pathogenicity_source"] == "Protective_Variant", "res_seq"].astype(int))
    )

    pml_commands = generate_pathogenicity_pml_commands(
        pdb_file=pdb_file,
        chain_id=chain_id,
        ml_df=ml_df,
        pathogenic_residues=all_path_residues,
        protective_residues=protective_residues,
        chaperone_sites=chaperone_sites,
        paths=paths,
    )

    with open(paths["script_pml"], "w") as f:
        f.write("\n".join(pml_commands) + "\n")

    print(f"Engineered {ml_df.shape[1]} ML features across {len(ml_df)} mutations.")
    print(f"Labeled {len(pathogenic_subset)} pathogenic entries across {len(all_path_residues)} residue sites: {all_path_residues}")
    print(f"  ML Feature Matrix CSV : {paths['ml_features_csv'].resolve()}")
    print(f"  Pathogenic Subset CSV : {paths['pathogenic_csv'].resolve()}")

    try:
        import pymol2
        with pymol2.PyMOL() as pm:
            for cmd_line in pml_commands:
                pm.cmd.do(cmd_line)
        print("PyMOL pathogenicity 3D renders generated successfully:")
        print(f"  Pathogenic Sites PNG  : {paths['pathogenic_png'].resolve()}")
        print(f"  Stability Heatmap PNG : {paths['landscape_png'].resolve()}")
        print(f"  PyMOL Session (.pse)  : {paths['session_pse'].resolve()}")
    except ImportError:
        print("Warning: 'pymol2' not found in this Python environment.")
        print(f"Saved PyMOL command script to: {paths['script_pml'].resolve()}")
        print(f"Run manually via: pymol -cq {paths['script_pml'].resolve()}")

    return {
        "paths": paths,
        "ml_features_df": ml_df,
        "pathogenic_df": pathogenic_subset,
        "pathogenic_residues": all_path_residues,
    }


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Merge pathogenicity labels, engineer structural/energetic ML features, and visualize pathogenic sites in PyMOL."
    )
    parser.add_argument("-i", "--pdb", required=True, help="Path to input .pdb file")
    parser.add_argument("-d", "--ddg-csv", required=True, help="Path to exhaustive ddG scan .csv file")
    parser.add_argument("-o", "--output-dir", required=True, help="Path to output folder")
    parser.add_argument("-n", "--filename", required=True, help="Base filename for outputs")
    parser.add_argument("-c", "--chain", default="A", help="Protein chain ID (default: A)")
    parser.add_argument(
        "--pathogenic-mutations",
        nargs="*",
        default=[],
        help="List of known pathogenic mutations (e.g., V189I V203I D178N E200K V210I)",
    )
    parser.add_argument(
        "--pathogenic-residues",
        type=int,
        nargs="*",
        default=[],
        help="List of residue numbers known to harbor pathogenic mutations (e.g., 189 203 178)",
    )
    parser.add_argument(
        "--protective-mutations",
        nargs="*",
        default=["G127V", "E219K"],
        help="Optional protective/disease-resistant variants to highlight in orange (default: G127V E219K)",
    )
    parser.add_argument(
        "--pathogenicity-file",
        default=None,
        help="Optional CSV or Excel file containing pathogenic mutations/residues (e.g., HGMD export)",
    )
    parser.add_argument(
        "--chaperone-sites",
        type=int,
        nargs="*",
        default=[149, 166, 167, 195, 197],
        help="Candidate pharmacological chaperone sites to overlay in cyan (default: 149 166 167 195 197)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_cli_args()
    run_pathogenicity_pipeline(
        pdb_path=args.pdb,
        ddg_csv_path=args.ddg_csv,
        output_dir=args.output_dir,
        filename=args.filename,
        chain_id=args.chain,
        pathogenic_mutations=args.pathogenic_mutations,
        pathogenic_residues=args.pathogenic_residues,
        protective_mutations=args.protective_mutations,
        pathogenicity_file=args.pathogenicity_file,
        chaperone_sites=args.chaperone_sites,
    )