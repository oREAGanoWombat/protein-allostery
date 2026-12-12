import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd


def extract_extreme_mutations(df, top_n=5, unique_sites=True):
    """
    Extracts the top_n most stabilizing (lowest ddG_total) and top_n most
    destabilizing (highest ddG_total) mutations from the exhaustive scan DataFrame.
    """
    if unique_sites:
        # Pick the single most stabilizing and most destabilizing mutation per residue position
        stabilizing_pool = df.loc[df.groupby('res_seq')['ddG_total'].idxmin()]
        destabilizing_pool = df.loc[df.groupby('res_seq')['ddG_total'].idxmax()]
    else:
        stabilizing_pool = df
        destabilizing_pool = df

    top_stabilizing = stabilizing_pool.nsmallest(top_n, 'ddG_total').copy()
    top_destabilizing = destabilizing_pool.nlargest(top_n, 'ddG_total').copy()

    # Prevent overlap if a residue appears in both sets (possible only for tiny proteins)
    overlap = set(top_stabilizing['res_seq']).intersection(set(top_destabilizing['res_seq']))
    if overlap:
        top_destabilizing = destabilizing_pool[
            ~destabilizing_pool['res_seq'].isin(overlap)
        ].nlargest(top_n, 'ddG_total').copy()

    return top_stabilizing, top_destabilizing


def build_timestamped_paths(output_dir, filename):
    """
    Creates the output directory and returns timestamped paths for PNG renders,
    PyMOL session (.pse), and PyMOL command script (.pml).
    """
    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    base_name = Path(filename).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = out_dir_path / f"{base_name}_{timestamp}"

    return {
        'hotspots_png': Path(f"{prefix}_hotspots.png"),
        'heatmap_png': Path(f"{prefix}_heatmap.png"),
        'session_pse': Path(f"{prefix}_session.pse"),
        'script_pml': Path(f"{prefix}_commands.pml"),
        'summary_csv': Path(f"{prefix}_top_extremes.csv"),
    }


def generate_pml_commands(
    pdb_file,
    chain_id,
    top_stabilizing,
    top_destabilizing,
    mean_ddg_by_res,
    paths,
    reference_sites=None,
    width=1800,
    height=1400,
):
    """
    Builds a list of PyMOL commands to style the protein, highlight stabilizing/destabilizing
    mutations, save an interactive .pse session, and ray-trace high-resolution figures.
    """
    stab_res = [str(int(r)) for r in top_stabilizing['res_seq']]
    destab_res = [str(int(r)) for r in top_destabilizing['res_seq']]

    stab_sel = f"chain {chain_id} and resi {'+'.join(stab_res)}"
    destab_sel = f"chain {chain_id} and resi {'+'.join(destab_res)}"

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
        "color gray80, protein",
        # Stabilizing hotspots (Cyan)
        f"select top_stabilizing, {stab_sel}",
        "show sticks, top_stabilizing and not (name C+N+O)",
        "show spheres, top_stabilizing and name CA",
        "set sphere_scale, 0.45, top_stabilizing",
        "color cyan, top_stabilizing",
        "util.cnc top_stabilizing",
        # Destabilizing hotspots (Firebrick Red)
        f"select top_destabilizing, {destab_sel}",
        "show sticks, top_destabilizing and not (name C+N+O)",
        "show spheres, top_destabilizing and name CA",
        "set sphere_scale, 0.45, top_destabilizing",
        "color firebrick, top_destabilizing",
        "util.cnc top_destabilizing",
    ]

    # Label each highlighted C-alpha with its top mutation ID and ddG value
    for _, row in top_stabilizing.iterrows():
        r_seq = int(row['res_seq'])
        lbl = f"{row['mutID']} ({row['ddG_total']:.1f})"
        commands.append(
            f'label chain {chain_id} and resi {r_seq} and name CA, "{lbl}"'
        )

    for _, row in top_destabilizing.iterrows():
        r_seq = int(row['res_seq'])
        lbl = f"{row['mutID']} (+{row['ddG_total']:.1f})"
        commands.append(
            f'label chain {chain_id} and resi {r_seq} and name CA, "{lbl}"'
        )

    # Optional overlay of known allosteric/chaperone target residues (e.g., 149, 166, 167, 195, 197)
    if reference_sites:
        ref_clean = [
            str(r) for r in reference_sites
            if str(r) not in stab_res and str(r) not in destab_res
        ]
        if ref_clean:
            commands.extend([
                f"select allosteric_sites, chain {chain_id} and resi {'+'.join(ref_clean)}",
                "show sticks, allosteric_sites and not (name C+N+O)",
                "color tv_yellow, allosteric_sites",
                "util.cnc allosteric_sites",
            ])

    commands.extend([
        "deselect",
        "orient protein",
        "zoom protein, 4",
        f"save {paths['session_pse'].as_posix()}",
        f"ray {width}, {height}",
        f"png {paths['hotspots_png'].as_posix()}, dpi=300",
        # Second view: B-factor stability heatmap across the full backbone
        "hide labels",
        "hide sticks",
        "hide spheres",
        "alter protein, b=0.0",
    ])

    # Clamp extreme B-factor values to [-25, +25] kcal/mol so color gradient remains readable
    for res_seq, mean_ddg in mean_ddg_by_res.items():
        clamped_val = float(np.clip(mean_ddg, -25.0, 25.0))
        commands.append(
            f"alter chain {chain_id} and resi {int(res_seq)}, b={clamped_val:.3f}"
        )

    commands.extend([
        "spectrum b, blue_white_red, protein, minimum=-25, maximum=25",
        f"ray {width}, {height}",
        f"png {paths['heatmap_png'].as_posix()}, dpi=300",
    ])

    return commands


def run_ddg_visualization(
    pdb_path,
    ddg_csv_path,
    output_dir,
    filename,
    chain_id='A',
    top_n=5,
    unique_sites=True,
    reference_sites=None,
):
    """
    Main pipeline entry point: reads exhaustive ddG results, identifies the most
    stabilizing and destabilizing sites, exports a summary CSV, and renders 3D figures via PyMOL.
    """
    pdb_file = Path(pdb_path).resolve()
    csv_file = Path(ddg_csv_path).resolve()

    if not pdb_file.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    if not csv_file.is_file():
        raise FileNotFoundError(f"ddG CSV file not found: {csv_file}")

    df = pd.read_csv(csv_file)
    required_cols = {'mutID', 'res_seq', 'wt_aa', 'mut_aa', 'ddG_total'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input CSV missing required columns: {required_cols - set(df.columns)}")

    top_stab, top_destab = extract_extreme_mutations(
        df, top_n=top_n, unique_sites=unique_sites
    )
    mean_ddg_by_res = df.groupby('res_seq')['ddG_total'].mean().to_dict()

    paths = build_timestamped_paths(output_dir, filename)

    # Save a combined summary table of the plotted mutations
    top_stab['category'] = 'Most_Stabilizing'
    top_destab['category'] = 'Most_Destabilizing'
    summary_df = pd.concat([top_stab, top_destab], ignore_index=True)
    summary_df.to_csv(paths['summary_csv'], index=False)

    pml_commands = generate_pml_commands(
        pdb_file=pdb_file,
        chain_id=chain_id,
        top_stabilizing=top_stab,
        top_destabilizing=top_destab,
        mean_ddg_by_res=mean_ddg_by_res,
        paths=paths,
        reference_sites=reference_sites,
    )

    # Always write the reproducible .pml script
    with open(paths['script_pml'], 'w') as f:
        f.write("\n".join(pml_commands) + "\n")

    # Execute headless PyMOL rendering if pymol2 is installed in the active environment
    try:
        import pymol2
        with pymol2.PyMOL() as pm:
            for cmd_line in pml_commands:
                pm.cmd.do(cmd_line)
        print("PyMOL 3D renders and session generated successfully:")
        print(f"  Hotspots PNG : {paths['hotspots_png'].resolve()}")
        print(f"  Heatmap PNG  : {paths['heatmap_png'].resolve()}")
        print(f"  PyMOL Session: {paths['session_pse'].resolve()}")
    except ImportError:
        print("Warning: 'pymol2' is not installed in this Python interpreter.")
        print(f"Saved PyMOL command script to: {paths['script_pml'].resolve()}")
        print(f"Run manually via: pymol -cq {paths['script_pml'].resolve()}")

    print(f"  Summary CSV  : {paths['summary_csv'].resolve()}")
    return {
        'paths': paths,
        'top_stabilizing': top_stab,
        'top_destabilizing': top_destab,
    }


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Visualize top stabilizing and destabilizing mutations on a 3D protein structure via PyMOL."
    )
    parser.add_argument(
        "-i", "--pdb",
        required=True,
        help="Path to the input .pdb file (e.g., ./structures/1QM2.pdb)"
    )
    parser.add_argument(
        "-d", "--ddg-csv",
        required=True,
        help="Path to the exhaustive ddG scan .csv file"
    )
    parser.add_argument(
        "-o", "--output-dir",
        required=True,
        help="Path to the output folder"
    )
    parser.add_argument(
        "-n", "--filename",
        required=True,
        help="Base filename for outputs (timestamp will be appended)"
    )
    parser.add_argument(
        "-c", "--chain",
        default="A",
        help="Protein chain ID to visualize (default: A)"
    )
    parser.add_argument(
        "-k", "--top-n",
        type=int,
        default=5,
        help="Number of top stabilizing and destabilizing sites to display (default: 5)"
    )
    parser.add_argument(
        "--allow-duplicate-sites",
        action="store_true",
        help="Rank raw mutations instead of selecting the top substitution per unique residue"
    )
    parser.add_argument(
        "--ref-sites",
        type=int,
        nargs="*",
        default=[149, 166, 167, 189, 195, 197, 203],
        help="Optional residue numbers to highlight in yellow as reference allosteric/mutation sites"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_cli_args()
    run_ddg_visualization(
        pdb_path=args.pdb,
        ddg_csv_path=args.ddg_csv,
        output_dir=args.output_dir,
        filename=args.filename,
        chain_id=args.chain,
        top_n=args.top_n,
        unique_sites=not args.allow_duplicate_sites,
        reference_sites=args.ref_sites,
    )