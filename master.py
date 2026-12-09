import argparse
import json
from datetime import datetime
from pathlib import Path
import pandas as pd

# Import entry points from your four project modules
from exhaustive_ddg_scan import run_exhaustive_scan
from visualize_ddg import run_ddg_visualization
from visualize_ddg_pathogenicity import run_pathogenicity_pipeline
from ml_allosteric_chaperone import run_ml_allosteric_pipeline


def find_newest_file(folder_path, pattern):
    """Returns the most recently modified file matching pattern in folder_path."""
    folder = Path(folder_path)
    matches = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No files matching '{pattern}' found in {folder.resolve()}")
    return matches[0]


def run_master_pipeline(
    pdb_path="structures/1QM2.pdb",
    results_root="results",
    prefix_name="1QM2",
    chain_id="A",
    ddg_csv_path=None,
    pathogenicity_file=None,
    pathogenic_mutations=None,
    pathogenic_residues=None,
    protective_mutations=("G127V", "E219K"),
    chaperone_sites=(149, 166, 167, 195, 197),
    source_sites=(189, 203),
    quantile=0.99,
    top_n_extremes=5,
    auto_label_top_k=0,
):
    """
    End-to-end orchestrator for ML-guided identification of allosteric chaperone sites:
      1. Exhaustive non-cysteine ddG scan (or loads existing scan CSV)
      2. Conditional branch:
           - If pathogenicity info is provided -> Pathogenicity PyMOL mapping + ML feature engineering
           - Otherwise -> Raw top stabilizing/destabilizing PyMOL visualization
      3. SVD/PCA, Supervised ML, Markov transient relevance (t_{1/2}), and chaperone site ranking
    """
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdb_file = Path(pdb_path).resolve()
    if not pdb_file.is_file():
        raise FileNotFoundError(f"Input PDB file not found: {pdb_file}")

    root = Path(results_root)
    dir_scans = root / "ddg_scans"
    dir_vis = root / "visualizations"
    dir_feat = root / "ml_features"
    dir_ml = root / "allosteric_ml"

    for d in (dir_scans, dir_vis, dir_feat, dir_ml):
        d.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_timestamp": run_timestamp,
        "pdb_file": str(pdb_file),
        "chain_id": chain_id,
        "outputs": {},
    }

    print("=" * 72)
    print(f"MASTER PIPELINE STARTED | Structure: {pdb_file.name} (Chain {chain_id})")
    print("=" * 72)

    # --------------------------------------------------------------------------
    # STEP 1: Exhaustive Point-Mutation ddG Scan
    # --------------------------------------------------------------------------
    if ddg_csv_path:
        active_ddg_csv = Path(ddg_csv_path).resolve()
        if not active_ddg_csv.is_file():
            raise FileNotFoundError(f"Specified ddG CSV not found: {active_ddg_csv}")
        print(f"\n[Step 1/3] Reusing existing ddG scan: {active_ddg_csv.name}")
    else:
        print("\n[Step 1/3] Running exhaustive non-cysteine point-mutation scan...")
        run_exhaustive_scan(
            pdb_path=str(pdb_file),
            output_dir=str(dir_scans),
            filename=f"{prefix_name}_exhaustive",
            chain_id=chain_id,
        )
        active_ddg_csv = find_newest_file(dir_scans, f"{prefix_name}_exhaustive_*.csv")

    manifest["outputs"]["ddg_scan_csv"] = str(active_ddg_csv)

    # --------------------------------------------------------------------------
    # STEP 2: Conditional Routing (Pathogenicity Pipeline vs. Raw ddG Extremes)
    # --------------------------------------------------------------------------
    has_pathogenicity = bool(
        pathogenicity_file
        or (pathogenic_mutations and len(pathogenic_mutations) > 0)
        or (pathogenic_residues and len(pathogenic_residues) > 0)
    )

    # Optional fallback for uncharacterized proteins without clinical mutation data
    effective_path_residues = list(pathogenic_residues or [])
    if not has_pathogenicity and auto_label_top_k > 0:
        scan_df = pd.read_csv(active_ddg_csv)
        top_destab_res = (
            scan_df.groupby("res_seq")["ddG_total"]
            .max()
            .nlargest(auto_label_top_k)
            .index.astype(int)
            .tolist()
        )
        effective_path_residues = top_destab_res
        has_pathogenicity = True
        print(
            f"\n[Notice] Auto-labeled top {auto_label_top_k} destabilizing residues "
            f"as pseudo-pathogenic sites: {effective_path_residues}"
        )

    if has_pathogenicity:
        print("\n[Step 2/3] Pathogenicity annotations detected -> Running Pathogenicity & Feature Pipeline...")
        step2_res = run_pathogenicity_pipeline(
            pdb_path=str(pdb_file),
            ddg_csv_path=str(active_ddg_csv),
            output_dir=str(dir_feat),
            filename=f"{prefix_name}_hgmd",
            chain_id=chain_id,
            pathogenic_mutations=pathogenic_mutations,
            pathogenic_residues=effective_path_residues,
            protective_mutations=list(protective_mutations) if protective_mutations else [],
            pathogenicity_file=pathogenicity_file,
            chaperone_sites=list(chaperone_sites) if chaperone_sites else [],
        )
        ml_features_csv = Path(step2_res["paths"]["ml_features_csv"]).resolve()
        manifest["branch_taken"] = "pathogenicity_feature_pipeline"
        manifest["outputs"]["ml_features_csv"] = str(ml_features_csv)
        manifest["outputs"]["pathogenic_variants_csv"] = str(step2_res["paths"]["pathogenic_csv"])
        manifest["outputs"]["pathogenic_pymol_script"] = str(step2_res["paths"]["script_pml"])

        # ----------------------------------------------------------------------
        # STEP 3: SVD/PCA, Supervised ML & Allosteric Chaperone Site Ranking
        # ----------------------------------------------------------------------
        print("\n[Step 3/3] Running SVD/PCA, Supervised ML, and Markov Transient Chaperone Analysis...")
        step3_res = run_ml_allosteric_pipeline(
            pdb_path=str(pdb_file),
            ml_features_csv=str(ml_features_csv),
            output_dir=str(dir_ml),
            filename=f"{prefix_name}_chaperone_analysis",
            chain_id=chain_id,
            source_sites=list(source_sites),
            quantile=quantile,
        )
        manifest["outputs"]["ml_diagnostics_png"] = str(step3_res["diagnostics_png"])
        manifest["outputs"]["per_source_sites"] = {
            str(src): {k: str(v) for k, v in info.items() if k != "relevance_df"}
            for src, info in step3_res["per_source"].items()
        }

    else:
        print("\n[Step 2/3] No pathogenicity annotations provided -> Running Raw ddG Extreme Visualization...")
        step2_res = run_ddg_visualization(
            pdb_path=str(pdb_file),
            ddg_csv_path=str(active_ddg_csv),
            output_dir=str(dir_vis),
            filename=f"{prefix_name}_ddg_map",
            chain_id=chain_id,
            top_n=top_n_extremes,
            unique_sites=True,
            reference_sites=list(chaperone_sites) if chaperone_sites else None,
        )
        manifest["branch_taken"] = "raw_ddg_visualization_only"
        manifest["outputs"]["top_extremes_csv"] = str(step2_res["paths"]["summary_csv"])
        manifest["outputs"]["ddg_pymol_script"] = str(step2_res["paths"]["script_pml"])

        print(
            "\n[Step 3/3] Skipped supervised ML classification because no pathogenicity labels were provided.\n"
            "           To run Step 3, pass --pathogenicity-file, --pathogenic-mutations, "
            "--pathogenic-residues, or --auto-label-top-k 5."
        )

    # Save master execution manifest
    manifest_path = root / f"{prefix_name}_master_run_{run_timestamp}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 72)
    print(f"MASTER PIPELINE COMPLETE | Manifest saved to: {manifest_path.resolve()}")
    print("=" * 72)
    return manifest


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Master Orchestrator for ML-Guided Identification of Allosteric Chaperone Sites."
    )
    # Core I/O Arguments
    parser.add_argument(
        "-i", "--pdb",
        default="structures/1QM2.pdb",
        help="Path to input .pdb structure (default: structures/1QM2.pdb)",
    )
    parser.add_argument(
        "-o", "--results-dir",
        default="results",
        help="Root directory for organized outputs (default: results)",
    )
    parser.add_argument(
        "-n", "--name",
        default="1QM2",
        help="Base prefix for output files (default: 1QM2)",
    )
    parser.add_argument(
        "-c", "--chain",
        default="A",
        help="Protein chain ID to analyze (default: A)",
    )
    parser.add_argument(
        "--ddg-csv",
        default=None,
        help="Optional path to an existing exhaustive ddG CSV to skip Step 1 recomputation",
    )

    # Pathogenicity / Clinical Annotation Arguments (Triggers Pathogenicity + ML Branch)
    parser.add_argument(
        "-p", "--pathogenicity-file",
        default=None,
        help="Path to formatted pathogenicity CSV/Excel file (e.g., data/HGMD_PRNP_mutations.csv)",
    )
    parser.add_argument(
        "--pathogenic-mutations",
        nargs="*",
        default=[],
        help="Specific pathogenic point mutations (e.g., V189I V203I D178N E200K)",
    )
    parser.add_argument(
        "--pathogenic-residues",
        type=int,
        nargs="*",
        default=[],
        help="Specific residue numbers known to harbor pathogenic mutations (e.g., 189 203 178)",
    )
    parser.add_argument(
        "--protective-mutations",
        nargs="*",
        default=["G127V", "E219K"],
        help="Protective/disease-resistant variants to highlight in orange (default: G127V E219K)",
    )
    parser.add_argument(
        "--auto-label-top-k",
        type=int,
        default=0,
        help="If >0 and no pathogenicity inputs are given, auto-labels top K destabilizing sites so Step 3 ML still runs",
    )

    # Allosteric & Visualization Parameters
    parser.add_argument(
        "-s", "--source-sites",
        type=int,
        nargs="+",
        default=[189, 203],
        help="Source mutation residue numbers for Markov transient analysis (default: 189 203)",
    )
    parser.add_argument(
        "-q", "--quantile",
        type=float,
        default=0.99,
        help="Quantile threshold for Markov transient relevance curve (default: 0.99)",
    )
    parser.add_argument(
        "--chaperone-sites",
        type=int,
        nargs="*",
        default=[149, 166, 167, 195, 197],
        help="Reference candidate chaperone sites to overlay in PyMOL (default: 149 166 167 195 197)",
    )
    parser.add_argument(
        "-k", "--top-n-extremes",
        type=int,
        default=5,
        help="Number of top stabilizing/destabilizing sites to show when pathogenicity is omitted (default: 5)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_cli_args()
    run_master_pipeline(
        pdb_path=args.pdb,
        results_root=args.results_dir,
        prefix_name=args.name,
        chain_id=args.chain,
        ddg_csv_path=args.ddg_csv,
        pathogenicity_file=args.pathogenicity_file,
        pathogenic_mutations=args.pathogenic_mutations,
        pathogenic_residues=args.pathogenic_residues,
        protective_mutations=args.protective_mutations,
        chaperone_sites=args.chaperone_sites,
        source_sites=args.source_sites,
        quantile=args.quantile,
        top_n_extremes=args.top_n_extremes,
        auto_label_top_k=args.auto_label_top_k,
    )