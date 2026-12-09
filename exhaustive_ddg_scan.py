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
# (Sidechain van der Waals volume [Å^3], Wimley-White/Kyte-Doolittle hydrophobicity, formal charge at pH 7, effective sidechain radius [Å])
AA_PROPS = {
    'ALA': (88.6,   1.8,  0.0, 2.52),
    'ARG': (173.4, -4.5,  1.0, 3.68),
    'ASN': (114.1, -3.5,  0.0, 2.84),
    'ASP': (111.1, -3.5, -1.0, 2.79),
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
                # Skip alternative conformations other than 'A' or blank
                alt_loc = line[16].strip()
                if alt_loc not in ('', 'A'):
                    continue

                atom_name = line[12:16].strip()
                res_seq = int(line[22:26].strip())
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                atoms.append((res_seq, res_name, atom_name, np.array([x, y, z])))

    # Group coordinates by residue
    residues = {}
    for res_seq, res_name, atom_name, coord in atoms:
        if res_seq not in residues:
            residues[res_seq] = {'res_name': res_name, 'backbone': {}, 'sidechain': []}
        if atom_name in ('N', 'CA', 'C', 'O'):
            residues[res_seq]['backbone'][atom_name] = coord
        elif not atom_name.startswith('H'):
            residues[res_seq]['sidechain'].append(coord)

    # Build structured arrays for fast vectorized distance calculations
    parsed_residues = []
    for res_seq in sorted(residues.keys()):
        data = residues[res_seq]
        bb = data['backbone']
        if 'CA' not in bb:
            continue

        ca_coord = bb['CA']
        # Estimate ideal C-beta vector from N, CA, C backbone frame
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

    # Identify neighboring residues within 10.0 Å of target C-alpha
    dists = ca_dist_matrix[target_idx]
    neighbor_indices = np.where((dists > 0.1) & (dists <= 10.0))[0]

    # 1. Burial / Solvent Accessibility Proxy (number of neighbors within 8 Å)
    burial_count = np.sum((dists > 0.1) & (dists <= 8.0))
    burial_fraction = np.clip(burial_count / 14.0, 0.0, 1.0)

    # 2. Solvation / Hydrophobic Transfer Free Energy (dG_solv)
    # Burying hydrophobic residues stabilizes (-ddG); burying polar/charged residues destabilizes (+ddG)
    ddg_solv = -0.35 * burial_fraction * (hydro_mut - hydro_wt)

    # 3. Electrostatic Interaction Energy (dE_elec)
    neighbor_coords = np.array([residues[j]['sc_centroid'] for j in neighbor_indices])
    neighbor_charges = np.array([AA_PROPS[residues[j]['res_name']][2] for j in neighbor_indices])
    neighbor_radii = np.array([AA_PROPS[residues[j]['res_name']][3] for j in neighbor_indices])

    # Effective dielectric scales from 4 (buried core) to 40 (solvent-exposed surface)
    eps_eff = 4.0 + 36.0 * (1.0 - burial_fraction)

    def local_energy(sc_pos, charge, radius):
        r_ij = np.linalg.norm(neighbor_coords - sc_pos, axis=1)
        r_ij = np.maximum(r_ij, 1.5)  # Prevent division by zero
        sigma_ij = radius + neighbor_radii

        # Softened Lennard-Jones repulsive clash term (Eris-style repulsive dampening)
        ratio = sigma_ij / r_ij
        e_vdw = np.sum(0.25 * (ratio**12 - 2.0 * ratio**6))

        # Screened Coulombic term (332.06 converts e^2/Å to kcal/mol)
        e_elec = np.sum(332.06 * (charge * neighbor_charges) / (eps_eff * r_ij))
        return e_vdw, e_elec

    # Wild-type baseline local energy
    e_vdw_wt, e_elec_wt = local_energy(wt_res['sc_centroid'], q_wt, rad_wt)

    # Initial mutant sidechain placement along C-beta vector scaled by sidechain radius
    init_mut_pos = wt_res['ca'] + rad_mut * wt_res['cb_dir']

    # Relax mutant sidechain position via BFGS with a harmonic tether to ideal C-beta geometry
    def objective(pos):
        e_v, e_e = local_energy(pos, q_mut, rad_mut)
        tether = 2.0 * np.sum((pos - init_mut_pos)**2)
        return e_v + e_e + tether

    res_opt = minimize(objective, init_mut_pos, method='BFGS')
    e_vdw_mut, e_elec_mut = local_energy(res_opt.x, q_mut, rad_mut)

    ddg_vdw = e_vdw_mut - e_vdw_wt
    ddg_elec = e_elec_mut - e_elec_wt

    # 4. Backbone Entropy / Rigidity Penalty (Proline/Glycine adjustments)
    ddg_bb = 0.0
    if mut_res_name == 'PRO' and wt_name != 'PRO':
        ddg_bb += 1.5  # Backbone phi-angle restriction penalty
    elif mut_res_name == 'GLY' and wt_name != 'GLY':
        ddg_bb += 0.8  # Unfolded state conformational entropy gain destabilizes native fold

    # Total estimated ddG (positive = destabilizing, negative = stabilizing)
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


def run_exhaustive_scan(pdb_path, chain_id='A', output_csv='prp_exhaustive_mutations.csv'):
    """
    Runs an exhaustive single-point mutation scan across all non-cysteine residues in a PDB file.
    """
    residues = parse_pdb(pdb_path, chain_id=chain_id)
    ca_coords = np.array([r['ca'] for r in residues])
    ca_dist_matrix = cdist(ca_coords, ca_coords)

    results = []
    skipped_cys = []

    for idx, res in enumerate(residues):
        wt_name = res['res_name']
        res_seq = res['res_seq']

        # Exclude native Cysteine positions (e.g., C179 and C214 in 1QM2)
        if wt_name == 'CYS':
            skipped_cys.append(f"C{res_seq}")
            continue

        if wt_name not in AA_3TO1:
            continue

        wt_1letter = AA_3TO1[wt_name]

        # Iterate through all 18 possible non-cysteine target substitutions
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
    df.to_csv(output_csv, index=False)

    print(f"Scan complete for {pdb_path} (Chain {chain_id})")
    print(f"Excluded native Cysteine positions: {skipped_cys}")
    print(f"Total non-CYS single-point mutations evaluated: {len(df)}")
    print(f"Results saved to: {output_csv}")
    return df


if __name__ == "__main__":
    # Example usage with your 1QM2 structure:
    df_mutations = run_exhaustive_scan("1QM2.pdb", chain_id="A", output_csv="1QM2_exhaustive_scan.csv")
    print(df_mutations.head(10))