import argparse
import json
from datetime import datetime
from pathlib import Path
import pandas as pd

# Import entry points from your five project modules
from exhaustive_ddg_scan import run_exhaustive_scan
from visualize_ddg import run_ddg_visualization
from visualize_ddg_pathogenicity import run_pathogenicity_pipeline
from ml_allosteric_chaperone import run_ml_allosteric_pipeline
from small_probe_md import run_allosigma_probe_and_md
from exhaustive_dual_site_ml import run_exhaustive_dual_site_ml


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
    probe_site=None,
    md_steps=12000,
    skip_md=False,
    skip_exhaustive=False,
    watch_sites=(189, 195, 196, 197, 198, 199, 203),
    n_architectures=3,
    refine_top=300,
    full_dual=False,
):
    """
    End-to-end orchestrator for ML-guided identification and biophysical validation
    of allosteric chaperone sites:
      1. Exhaustive non-cysteine ddG scan (or loads existing scan CSV)
      2. Conditional branch:
         - If pathogenicity info is provided -> Pathogenicity PyMOL mapping + ML feature engineering
         - Otherwise -> Raw top stabilizing/destabilizing PyMOL visualization
      3. SVD/PCA, Supervised ML, Markov transient relevance (t_{1/2}), and chaperone site ranking
      4. 2D AlloSigMA small-probe perturbation map (dg_ij) + Velocity-Verlet coarse-grained MD
      5. Exhaustive N x 19 (cysteine included) mutation x all-site probe tensor,
         dual-site search across the C179-C214 disulfide, and three ML-proposed
         allosteric binding architectures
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
    dir_md = root / "allosigma_md"
    dir_exh = root / "exhaustive_ml"

    for d in (dir_scans, dir_vis, dir_feat, dir_ml, dir_md, dir_exh):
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
        print(f"\n[Step 1/5] Reusing existing ddG scan: {active_ddg_csv.name}")
    else:
        print("\n[Step 1/5] Running exhaustive non-cysteine point-mutation scan...")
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

    ml_top_site = None
    ml_top_candidates = []

    if has_pathogenicity:
        print("\n[Step 2/5] Pathogenicity annotations detected -> Running Pathogenicity & Feature Pipeline...")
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
        print("\n[Step 3/5] Running SVD/PCA, Supervised ML, and Markov Transient Chaperone Analysis...")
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

        rankings_df = step3_res.get("chaperone_rankings_df")
        if rankings_df is not None and not rankings_df.empty:
            ml_top_site = int(rankings_df.iloc[0]["res_seq"])
            ml_top_candidates = rankings_df.head(5)["res_seq"].astype(int).tolist()
            manifest["outputs"]["chaperone_rankings_csv"] = str(step3_res.get("chaperone_rankings_csv", ""))

    else:
        print("\n[Step 2/5] No pathogenicity annotations provided -> Running Raw ddG Extreme Visualization...")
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
            "\n[Step 3/5] Skipped supervised ML classification because no pathogenicity labels were provided.\n"
            "           To run Step 3, pass --pathogenicity-file, --pathogenic-mutations, "
            "--pathogenic-residues, or --auto-label-top-k 5."
        )

    # --------------------------------------------------------------------------
    # STEP 4: 2D AlloSigMA Small-Probe Map & Velocity-Verlet Coarse-Grained MD
    # --------------------------------------------------------------------------
    if skip_md:
        print("\n[Step 4/5] Skipped AlloSigMA probing map & Velocity-Verlet MD (--skip-md enabled).")
    else:
        # Resolve probe site: explicit CLI override > #1 ML-ranked site > first chaperone site > 196
        if probe_site is not None:
            active_probe_site = int(probe_site)
            probe_origin = "CLI --probe-site override"
        elif ml_top_site is not None:
            active_probe_site = ml_top_site
            probe_origin = "Top ML-ranked chaperone site (Step 3)"
        elif chaperone_sites and len(chaperone_sites) > 0:
            active_probe_site = int(chaperone_sites[0])
            probe_origin = "First reference chaperone site"
        else:
            active_probe_site = 196
            probe_origin = "Default alpha2-alpha3 loop center"

        # Include thesis benchmark sites, reference chaperone sites, and top ML candidates in Table 4
        thesis_probes = {127, 129, 149, 166, 167, 172, 180, 195, 197}
        combined_probes = sorted(
            thesis_probes.union(set(chaperone_sites or [])).union(set(ml_top_candidates)).union({active_probe_site})
        )

        print(
            f"\n[Step 4/5] Running 2D AlloSigMA Probing Map & Velocity-Verlet MD "
            f"(Probe @ Res {active_probe_site} [{probe_origin}], {md_steps} steps)..."
        )
        step4_res = run_allosigma_probe_and_md(
            pdb_path=str(pdb_file),
            output_dir=str(dir_md),
            filename=f"{prefix_name}_probe_md",
            chain_id=chain_id,
            mutation_sites=list(source_sites),
            chaperone_probe_site=active_probe_site,
            candidate_probes=tuple(combined_probes),
            md_steps=md_steps,
        )
        manifest["outputs"]["allosigma_and_md"] = {
            "active_probe_site": active_probe_site,
            "probe_origin": probe_origin,
            **{k: str(v) for k, v in step4_res.items()},
        }

    # --------------------------------------------------------------------------
    # STEP 5: Exhaustive cysteine-inclusive mutation x probe scan, dual-site
    #         search across the disulfide, and ML-proposed binding architectures
    # --------------------------------------------------------------------------
    if skip_exhaustive:
        print("\n[Step 5/5] Skipped exhaustive mutation x probe scan (--skip-exhaustive enabled).")
    else:
        print("\n[Step 5/5] Running exhaustive N x 19 (cysteine included) x all-site probe scan...")
        step5_res = run_exhaustive_dual_site_ml(
            pdb_path=str(pdb_file),
            output_dir=str(dir_exh),
            filename=f"{prefix_name}_exhaustive_ml",
            chain_id=chain_id,
            watch_sites=tuple(watch_sites),
            n_architectures=n_architectures,
            refine_top=refine_top,
            full_dual=full_dual,
        )
        manifest["outputs"]["exhaustive_dual_site_ml"] = step5_res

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
        description="Master Orchestrator for ML-Guided Identification & MD Validation of Allosteric Chaperone Sites."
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
        help="Source mutation residue numbers for Markov transient analysis & MD destabilization (default: 189 203)",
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

    # AlloSigMA Small-Probe & Velocity-Verlet MD Arguments (Step 4)
    parser.add_argument(
        "-b", "--probe-site",
        type=int,
        default=None,
        help="Center residue for 3-residue chaperone probe in MD (default: auto-selects #1 ML-ranked site)",
    )
    parser.add_argument(
        "--md-steps",
        type=int,
        default=12000,
        help="Number of Velocity-Verlet MD steps per trajectory (default: 12000)",
    )
    parser.add_argument(
        "--skip-md",
        action="store_true",
        help="Skip Step 4 (2D AlloSigMA probing map & Velocity-Verlet MD simulation)",
    )

    # Exhaustive Cysteine-Inclusive Scan & ML Architecture Arguments (Step 5)
    parser.add_argument(
        "--skip-exhaustive",
        action="store_true",
        help="Skip Step 5 (exhaustive N x 19 mutation x all-site probe scan & ML architectures)",
    )
    parser.add_argument(
        "-w", "--watch-sites",
        type=int, nargs="+",
        default=[189, 195, 196, 197, 198, 199, 203],
        help="Residues whose rigidity defines rescue in Step 5 "
             "(default: mutation sites 189/203 plus the alpha2-alpha3 misfold loop)",
    )
    parser.add_argument(
        "--architectures",
        type=int, default=3,
        help="Number of binding architectures to cluster out of the dual-site landscape (default: 3)",
    )
    parser.add_argument(
        "--refine-top",
        type=int, default=300,
        help="Top dual-site pairs rescored against every mutant in Step 5 stage 2 (default: 300)",
    )
    parser.add_argument(
        "--full-dual",
        action="store_true",
        help="Step 5: score every residue pair against every mutant (~10.6M evaluations, slow)",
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
        probe_site=args.probe_site,
        md_steps=args.md_steps,
        skip_md=args.skip_md,
        skip_exhaustive=args.skip_exhaustive,
        watch_sites=tuple(args.watch_sites),
        n_architectures=args.architectures,
        refine_top=args.refine_top,
        full_dual=args.full_dual,
    )