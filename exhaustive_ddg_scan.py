import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

# 19 Standard Amino Acids (CYS strictly excluded)
AA_3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H',
    'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M',
    'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T',
    'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}
VALID_AAS = sorted(AA_3TO1.keys())

# Physicochemical parameters per residue:
# (Sidechain van der Waals volume [Å^3], hydrophobicity, formal charge at pH 7, effective sidechain radius [Å])
AA_PROPS = {
    'ALA': (88.6,   1.8,  0.0, 2.52),
    'ARG': (173.4, -4.5,  1.0, 3.68),
    'ASN': (114.1, -3.5,  0.0, 2.84),
    'ASP': (111.1, -3.5, -1.0, 2.79),
    'CYS': (108.5,  2.5,  0.0, 2.75),  # Included for neighbor interactions only; excluded from mutations
    'GLN': (143.8, -3.5,  0.0, 3.01),
    'GLU': (138.4, -3.5, -1.0, 2.96),
    'GLY': (60.1,  -0.4,  0.0, 2.25),
    'HIS': (153.2, -3.2,  0.1, 3.04),
    'ILE': (166.7,  4.5,  0.0, 3.09),
    'LEU': (166.7,  3.8,  0.0, 3.09),
    'LYS': (168.6, -3.9,  1.0, 3.18),
    'MET': (162.9,  1.9,  0.0, 3.09),
    'PHE': (189.9,  2.8,  0.0, 3.18),
    'PRO': (112.7, -1.6,  0.0, 2.78),
    'SER': (89.0,  -0.8,  0.0, 2.59),
    'THR': (116.1, -0.7,  0.0, 2.81),
    'TRP': (227.8, -0.9,  0.0, 3.39),
    'TYR': (193.6, -1.3,  0.0, 3.23),
    'VAL': (140.0,  4.2,  0.0, 2.93),
}


def parse_pdb(pdb_path, chain_id='A'):
    """
    Parses ATOM records from a PDB file (takes Model 1 if NMR ensemble).
    Returns residue metadata and backbone/sidechain centroids.
    """
    atoms = []
    in_model_1 = True

    with open(pdb_path, 'r') as f:
        for line in f:
            record = line[:6].strip()
            if record == 'MODEL':
                model_num = int(line[10:14].strip())
                if model_num > 1:
                    break
            elif record == 'ENDMDL' and in_model_1:
                break
            elif record == 'ATOM':
                res_name = line[17:20].strip()
                chain = line[21].strip()
                if chain_id and chain != chain_id:
                    continue
                alt_loc = line[16].strip()
                if alt_loc not in ('', 'A'):
                    continue

                atom_name = line[12:16].strip()
                res_seq = int(line[22:26].strip())
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                atoms.append((res_seq, res_name, atom_name, np.array([x, y, z])))

    residues = {}
    for res_seq, res_name, atom_name, coord in atoms:
        if res_seq not in residues:
            residues[res_seq] = {'res_name': res_name, 'backbone': {}, 'sidechain': []}
        if atom_name in ('N', 'CA', 'C', 'O'):
            residues[res_seq]['backbone'][atom_name] = coord
        elif not atom_name.startswith('H'):
            residues[res_seq]['sidechain'].append(coord)

    parsed_residues = []
    for res_seq in sorted(residues.keys()):
        data = residues[res_seq]
        bb = data['backbone']
        if 'CA' not in bb:
            continue

        ca_coord = bb['CA']
        if 'N' in bb and 'C' in bb:
            v_n = bb['N'] - ca_coord
            v_c = bb['C'] - ca_coord
            v_n /= np.linalg.norm(v_n)
            v_c /= np.linalg.norm(v_c)
            bisector = v_n + v_c
            perp = np.cross(v_n, v_c)
            cb_dir = -0.58 * (bisector / np.linalg.norm(bisector)) + 0.81 * (perp / np.linalg.norm(perp))
            cb_dir /= np.linalg.norm(cb_dir)
        else:
            cb_dir = np.array([1.0, 0.0, 0.0])

        sc_centroid = np.mean(data['sidechain'], axis=0) if data['sidechain'] else ca_coord + 1.5 * cb_dir

        parsed_residues.append({
            'res_seq': res_seq,
            'res_name': data['res_name'],
            'ca': ca_coord,
            'cb_dir': cb_dir,
            'sc_centroid': sc_centroid
        })

    return parsed_residues


def evaluate_mutation_ddg(target_idx, mut_res_name, residues, ca_dist_matrix):
    """
    Computes physical energy components and estimates ddG (kcal/mol) for a single point mutation.
    Uses local BFGS relaxation of the mutant sidechain centroid to resolve minor steric clashes.
    """
    wt_res = residues[target_idx]
    wt_name = wt_res['res_name']

    vol_wt, hydro_wt, q_wt, rad_wt = AA_PROPS[wt_name]
    vol_mut, hydro_mut, q_mut, rad_mut = AA_PROPS[mut_res_name]

    dists = ca_dist_matrix[target_idx]
    neighbor_indices = np.where((dists > 0.1) & (dists <= 10.0))[0]

    # 1. Burial / Solvent Accessibility Proxy
    burial_count = np.sum((dists > 0.1) & (dists <= 8.0))
    burial_fraction = np.clip(burial_count / 14.0, 0.0, 1.0)

    # 2. Solvation / Hydrophobic Transfer Free Energy
    ddg_solv = -0.35 * burial_fraction * (hydro_mut - hydro_wt)

    # 3. Electrostatic & Steric Interaction Energy
    neighbor_coords = np.array([residues[j]['sc_centroid'] for j in neighbor_indices])
    neighbor_charges = np.array([AA_PROPS[residues[j]['res_name']][2] for j in neighbor_indices])
    neighbor_radii = np.array([AA_PROPS[residues[j]['res_name']][3] for j in neighbor_indices])

    eps_eff = 4.0 + 36.0 * (1.0 - burial_fraction)

    def local_energy(sc_pos, charge, radius):
        r_ij = np.linalg.norm(neighbor_coords - sc_pos, axis=1)
        r_ij = np.maximum(r_ij, 1.5)
        sigma_ij = radius + neighbor_radii

        ratio = sigma_ij / r_ij
        e_vdw = np.sum(0.25 * (ratio**12 - 2.0 * ratio**6))
        e_elec = np.sum(332.06 * (charge * neighbor_charges) / (eps_eff * r_ij))
        return e_vdw, e_elec

    e_vdw_wt, e_elec_wt = local_energy(wt_res['sc_centroid'], q_wt, rad_wt)
    init_mut_pos = wt_res['ca'] + rad_mut * wt_res['cb_dir']

    def objective(pos):
        e_v, e_e = local_energy(pos, q_mut, rad_mut)
        tether = 2.0 * np.sum((pos - init_mut_pos)**2)
        return e_v + e_e + tether

    res_opt = minimize(objective, init_mut_pos, method='BFGS')
    e_vdw_mut, e_elec_mut = local_energy(res_opt.x, q_mut, rad_mut)

    ddg_vdw = e_vdw_mut - e_vdw_wt
    ddg_elec = e_elec_mut - e_elec_wt

    # 4. Backbone Entropy / Rigidity Penalty
    ddg_bb = 0.0
    if mut_res_name == 'PRO' and wt_name != 'PRO':
        ddg_bb += 1.5
    elif mut_res_name == 'GLY' and wt_name != 'GLY':
        ddg_bb += 0.8

    ddg_total = ddg_vdw + ddg_solv + ddg_elec + ddg_bb

    return {
        'ddG_total': round(ddg_total, 4),
        'ddG_vdW': round(ddg_vdw, 4),
        'ddG_solv': round(ddg_solv, 4),
        'ddG_elec': round(ddg_elec, 4),
        'ddG_bb': round(ddg_bb, 4),
        'burial_fraction': round(burial_fraction, 3),
        'delta_volume': round(vol_mut - vol_wt, 2),
        'delta_hydrophobicity': round(hydro_mut - hydro_wt, 2),
        'delta_charge': round(q_mut - q_wt, 1)
    }


def build_timestamped_output_path(output_dir, filename):
    """
    Ensures the output directory exists and constructs a full file path
    with a unique YYYYMMDD_HHMMSS timestamp appended before the .csv extension.
    """
    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    base_name = Path(filename).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_name = f"{base_name}_{timestamp}.csv"

    return out_dir_path / timestamped_name


def run_exhaustive_scan(pdb_path, output_dir, filename, chain_id='A'):
    """
    Runs an exhaustive single-point mutation scan across all non-cysteine residues in a PDB file
    and exports results to a timestamped CSV file.
    """
    pdb_file = Path(pdb_path)
    if not pdb_file.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    output_path = build_timestamped_output_path(output_dir, filename)

    residues = parse_pdb(pdb_file, chain_id=chain_id)
    if not residues:
        raise ValueError(f"No valid residues parsed from {pdb_file} (Chain {chain_id}).")

    ca_coords = np.array([r['ca'] for r in residues])
    ca_dist_matrix = cdist(ca_coords, ca_coords)

    results = []
    skipped_cys = []

    for idx, res in enumerate(residues):
        wt_name = res['res_name']
        res_seq = res['res_seq']

        if wt_name == 'CYS':
            skipped_cys.append(f"C{res_seq}")
            continue

        if wt_name not in AA_3TO1:
            continue

        wt_1letter = AA_3TO1[wt_name]

        for mut_name in VALID_AAS:
            if mut_name == wt_name:
                continue

            mut_1letter = AA_3TO1[mut_name]
            mut_id = f"{wt_1letter}{res_seq}{mut_1letter}"

            metrics = evaluate_mutation_ddg(idx, mut_name, residues, ca_dist_matrix)

            row = {
                'mutID': mut_id,
                'res_seq': res_seq,
                'wt_aa': wt_name,
                'mut_aa': mut_name,
                **metrics
            }
            results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)

    print(f"Scan complete for: {pdb_file.resolve()} (Chain {chain_id})")
    print(f"Excluded native Cysteine positions: {skipped_cys}")
    print(f"Total non-CYS single-point mutations evaluated: {len(df)}")
    print(f"Results saved to: {output_path.resolve()}")
    return df


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Exhaustive non-cysteine point mutation ddG scanner for PDB structures."
    )
    parser.add_argument(
        "-i", "--pdb",
        required=True,
        help="Path to the input .pdb file (e.g., data/1QM2.pdb)"
    )
    parser.add_argument(
        "-o", "--output-dir",
        required=True,
        help="Path to the output folder (created automatically if it does not exist)"
    )
    parser.add_argument(
        "-n", "--filename",
        required=True,
        help="Base filename for the output CSV (e.g., 1QM2_scan or 1QM2_scan.csv)"
    )
    parser.add_argument(
        "-c", "--chain",
        default="A",
        help="Protein chain ID to analyze (default: A)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_cli_args()
    run_exhaustive_scan(
        pdb_path=args.pdb,
        output_dir=args.output_dir,
        filename=args.filename,
        chain_id=args.chain
    )