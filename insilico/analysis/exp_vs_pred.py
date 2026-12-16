#!/usr/bin/env python3
"""
Compare Experimental and Predicted PDB Structures

This script performs comprehensive comparison between experimental and predicted structures:
1. Sequence alignment to calculate residue offset
2. Structural alignment in same coordinate system
3. Ligand RMSD calculation
4. Backbone RMSD calculation
5. Binding site RMSD calculation (residues within 5Å of ligand)
6. Key residue-ligand distance comparison (de March et al. 2024 residues)
7. Binding pocket contact analysis

Usage:
    python comparing_exp_pred.py

Output:
    - Detailed comparison results (JSON)
    - RMSD metrics (backbone, binding site, ligand)
    - Key residue distance analysis
    - Contact overlap statistics
"""

import json
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align, rms
from Bio import pairwise2
from Bio.Seq import Seq
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

RECEPTORS_CONFIG = {
    'OR51E2': {
        'exp_pdb': '/workspace/datasets/OR51E2/8f76.pdb',
        'pred_pdb': '/workspace/datasets/OR51E2/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',  # Receptor chain in experimental structure
        'pred_chain': 'A',
        'ligand_resname': 'PPI',
        'class': 'I',
        'key_residue_gpcrdb': '6.59',  # R6x59 for Class I
        'key_residue_name': 'ARG'
    },
    'OR52cs': {
        'exp_pdb': '/workspace/datasets/OR52cs/8hti.pdb',
        'pred_pdb': '/workspace/datasets/OR52cs/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'R',  # Receptor chain in experimental structure (NOT A!)
        'pred_chain': 'A',
        'ligand_resname': 'OCA',
        'class': 'I',
        'key_residue_gpcrdb': '6.59',
        'key_residue_name': 'ARG'
    },
    'consOR1': {
        'exp_pdb': '/workspace/datasets/consOR1/8UXY.pdb',
        'pred_pdb': '/workspace/datasets/consOR1/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'XUQ',
        'class': 'II',
        'key_residues_gpcrdb': ['6.55', '45x51'],  # Y6x55 and D/E45x51
        'key_residues_names': ['TYR', ['ASP', 'GLU']]
    },
    'consOR2': {
        'exp_pdb': '/workspace/datasets/consOR2/8UY0.pdb',
        'pred_pdb': '/workspace/datasets/consOR2/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': '0WU',
        'class': 'II',
        'key_residues_gpcrdb': ['6.55', '45x51'],
        'key_residues_names': ['TYR', ['ASP', 'GLU']]
    },
    'consOR4': {
        'exp_pdb': '/workspace/datasets/consOR4/8UYQ.pdb',
        'pred_pdb': '/workspace/datasets/consOR4/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'XVT',
        'class': 'II',
        'key_residues_gpcrdb': ['6.55', '45x51'],
        'key_residues_names': ['TYR', ['ASP', 'GLU']]
    }
}

# GPCRdb TM references (for mapping generic numbering)
GPCRDB_TM_REFS = {
    'OR51E2': {1: 41, 2: 79, 3: 135, 4: 178, 5: 240, 6: 295, 7: 322},
    'OR52cs': {1: 44, 2: 82, 3: 138, 4: 181, 5: 243, 6: 298, 7: 322},
    'consOR1': {1: 35, 2: 73, 3: 129, 4: 169, 5: 231, 6: 283, 7: 310},
    'consOR2': {1: 33, 2: 71, 3: 130, 4: 171, 5: 232, 6: 284, 7: 311},
    'consOR4': {1: 36, 2: 74, 3: 133, 4: 174, 5: 236, 6: 289, 7: 316}
}

# ECL2 references for 45x51 mapping
GPCRDB_ECL2_REFS = {
    'OR51E2': 213,
    'OR52cs': 216,
    'consOR1': 203,
    'consOR2': 204,
    'consOR4': 207
}


# ============================================================================
# SEQUENCE ALIGNMENT AND OFFSET CALCULATION
# ============================================================================

def get_protein_sequence(pdb_file: str, chain: str = 'A') -> Tuple[str, List[int]]:
    """Extract protein sequence from PDB file (specific chain)"""
    u = mda.Universe(pdb_file)
    protein = u.select_atoms(f'protein and segid {chain}')

    sequence = ""
    resids = []

    for residue in protein.residues:
        # Convert 3-letter to 1-letter code
        aa_map = {
            'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
            'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
            'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
            'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
        }

        if residue.resname in aa_map:
            sequence += aa_map[residue.resname]
            resids.append(residue.resid)
        else:
            sequence += 'X'  # Unknown residue
            resids.append(residue.resid)

    return sequence, resids

def calculate_sequence_offset(exp_pdb: str, pred_pdb: str, exp_chain: str = 'A', pred_chain: str = 'A') -> Tuple[int, float, str]:
    """
    Calculate residue offset between experimental and predicted structures
    using sequence alignment

    Returns:
        offset: residue number offset (pred_resid = exp_resid + offset)
        identity: sequence identity percentage
        alignment: alignment string
    """
    exp_seq, exp_resids = get_protein_sequence(exp_pdb, chain=exp_chain)
    pred_seq, pred_resids = get_protein_sequence(pred_pdb, chain=pred_chain)

    # Perform global alignment
    alignments = pairwise2.align.globalxx(exp_seq, pred_seq)

    if not alignments:
        return 0, 0.0, "No alignment found"

    best_alignment = alignments[0]
    aligned_exp = best_alignment.seqA
    aligned_pred = best_alignment.seqB

    # Calculate sequence identity
    matches = sum(1 for a, b in zip(aligned_exp, aligned_pred) if a == b and a != '-')
    identity = 100.0 * matches / len(aligned_exp)

    # Calculate offset from all matching positions (use median for robustness)
    exp_pos = 0
    pred_pos = 0
    offsets = []

    for i, (e, p) in enumerate(zip(aligned_exp, aligned_pred)):
        if e != '-' and p != '-':
            if e == p:  # Matching residue
                offsets.append(pred_resids[pred_pos] - exp_resids[exp_pos])

        if e != '-':
            exp_pos += 1
        if p != '-':
            pred_pos += 1

    if len(offsets) == 0:
        offset = 0
    else:
        # Use median to be robust against outliers
        offset = int(np.median(offsets))

    # Format alignment string (first 100 chars)
    align_str = f"Exp: {aligned_exp[:100]}\nPred: {aligned_pred[:100]}\nIdentity: {identity:.1f}%"

    return offset, identity, align_str

# ============================================================================
# STRUCTURAL ALIGNMENT AND RMSD
# ============================================================================

def align_structures(exp_pdb: str, pred_pdb: str, exp_chain: str = 'A', pred_chain: str = 'A') -> Tuple[mda.Universe, mda.Universe, float]:
    """
    Align predicted structure to experimental structure
    Returns aligned universes and RMSD

    Uses common C-alpha atoms only (handles structures of different lengths)
    """
    exp = mda.Universe(exp_pdb)
    pred = mda.Universe(pred_pdb)

    # Get sequences to find common region
    exp_seq, exp_resids = get_protein_sequence(exp_pdb, chain=exp_chain)
    pred_seq, pred_resids = get_protein_sequence(pred_pdb, chain=pred_chain)

    # Perform alignment to find matching residues
    alignments = pairwise2.align.globalxx(exp_seq, pred_seq)
    best_align = alignments[0]
    aligned_exp = best_align.seqA
    aligned_pred = best_align.seqB

    # Find matching residue pairs
    exp_idx = 0
    pred_idx = 0
    matching_exp_resids = []
    matching_pred_resids = []

    for e, p in zip(aligned_exp, aligned_pred):
        if e != '-' and p != '-' and e == p:
            matching_exp_resids.append(exp_resids[exp_idx])
            matching_pred_resids.append(pred_resids[pred_idx])

        if e != '-':
            exp_idx += 1
        if p != '-':
            pred_idx += 1

    # Build selection strings for matching residues
    if len(matching_exp_resids) < 10:
        raise ValueError(f"Too few matching residues: {len(matching_exp_resids)}")

    # Use simple selection and manual alignment
    exp_cas = []
    pred_cas = []

    for exp_rid, pred_rid in zip(matching_exp_resids, matching_pred_resids):
        try:
            exp_ca = exp.select_atoms(f'name CA and resid {exp_rid} and segid {exp_chain}')
            pred_ca = pred.select_atoms(f'name CA and resid {pred_rid} and segid {pred_chain}')

            if len(exp_ca) == 1 and len(pred_ca) == 1:
                exp_cas.append(exp_ca[0])
                pred_cas.append(pred_ca[0])
        except:
            continue

    if len(exp_cas) < 10:
        raise ValueError(f"Too few matching CA atoms: {len(exp_cas)}")

    # Get positions
    exp_positions = np.array([atom.position for atom in exp_cas])
    pred_positions = np.array([atom.position for atom in pred_cas])

    # Calculate RMSD before alignment
    rmsd_before = rms.rmsd(pred_positions, exp_positions, superposition=False)

    # Perform alignment manually using Kabsch algorithm
    # Center both structures
    exp_center = exp_positions.mean(axis=0)
    pred_center = pred_positions.mean(axis=0)

    exp_centered = exp_positions - exp_center
    pred_centered = pred_positions - pred_center

    # Compute rotation matrix
    H = pred_centered.T @ exp_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure right-handed coordinate system
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Apply transformation to entire predicted structure
    pred_all_atoms = pred.select_atoms('all')
    pred_all_positions = pred_all_atoms.positions
    pred_all_centered = pred_all_positions - pred_center
    pred_all_rotated = pred_all_centered @ R.T
    pred_all_transformed = pred_all_rotated + exp_center
    pred_all_atoms.positions = pred_all_transformed

    # Calculate RMSD after alignment
    pred_positions_aligned = np.array([pred_cas[i].position for i in range(len(pred_cas))])
    rmsd = rms.rmsd(pred_positions_aligned, exp_positions, superposition=False)

    return exp, pred, rmsd

def calculate_ligand_rmsd(exp: mda.Universe, pred: mda.Universe, ligand_resname: str) -> Dict:
    """
    Calculate ligand positioning metrics using Hungarian atom matching.

    Uses optimal atom pairing (Hungarian algorithm with element penalty) to
    handle cases where atom ordering differs between exp and pred structures.

    Returns:
        Dictionary with:
        - center_distance: Distance between ligand centers (Å)
        - rmsd_heavy: RMSD of heavy atoms with Hungarian matching (Å)
        - rmsd_heavy_direct: Direct RMSD without atom reordering (Å)
        - n_exp_atoms: Number of exp ligand heavy atoms
        - n_pred_atoms: Number of pred ligand heavy atoms
    """
    from scipy.optimize import linear_sum_assignment

    try:
        # Get heavy atoms only (no hydrogens)
        exp_lig = exp.select_atoms(f'resname {ligand_resname} and not name H*')
        pred_lig = pred.select_atoms(f'(resname {ligand_resname} or resname LIG) and not name H*')

        # Fallback: try element-based H filtering if name-based gives 0
        if len(exp_lig) == 0:
            exp_lig = exp.select_atoms(f'resname {ligand_resname} and not element H')
        if len(pred_lig) == 0:
            pred_lig = pred.select_atoms(f'(resname {ligand_resname} or resname LIG) and not element H')

        if len(exp_lig) == 0 or len(pred_lig) == 0:
            return {
                'center_distance': None,
                'rmsd_heavy': None,
                'rmsd_heavy_direct': None,
                'n_exp_atoms': 0,
                'n_pred_atoms': 0
            }

        # Calculate center distance (always works)
        exp_center = exp_lig.positions.mean(axis=0)
        pred_center = pred_lig.positions.mean(axis=0)
        center_dist = np.linalg.norm(exp_center - pred_center)

        # Calculate RMSD only if same number of atoms
        rmsd_heavy = None
        rmsd_direct = None

        if len(exp_lig) == len(pred_lig):
            ep = exp_lig.positions
            pp = pred_lig.positions

            # Direct RMSD (original method, for comparison)
            rmsd_direct = float(rms.rmsd(pp, ep, superposition=False))

            # Hungarian matching with element penalty
            n_atoms = len(exp_lig)
            cost = np.linalg.norm(ep[:, None, :] - pp[None, :, :], axis=2)

            # Get element types for penalty
            try:
                exp_elements = [a.element.strip() for a in exp_lig]
            except:
                exp_elements = [a.name.strip()[0] for a in exp_lig]
            try:
                pred_elements = [a.element.strip() for a in pred_lig]
            except:
                pred_elements = [a.name.strip()[0] for a in pred_lig]

            for i in range(n_atoms):
                for j in range(n_atoms):
                    if exp_elements[i] != pred_elements[j]:
                        cost[i, j] += 1000.0

            row_ind, col_ind = linear_sum_assignment(cost)
            rmsd_hungarian = float(np.sqrt(np.mean(np.sum((ep[row_ind] - pp[col_ind])**2, axis=1))))

            # Use the better of direct vs Hungarian
            rmsd_heavy = min(rmsd_direct, rmsd_hungarian)

        return {
            'center_distance': center_dist,
            'rmsd_heavy': rmsd_heavy,
            'rmsd_heavy_direct': rmsd_direct,
            'n_exp_atoms': len(exp_lig),
            'n_pred_atoms': len(pred_lig)
        }
    except Exception as e:
        print(f"    Warning: Could not calculate ligand metrics: {e}")
        return {
            'center_distance': None,
            'rmsd_heavy': None,
            'rmsd_heavy_direct': None,
            'n_exp_atoms': 0,
            'n_pred_atoms': 0,
            'error': str(e)
        }

def calculate_binding_site_rmsd(exp: mda.Universe, pred: mda.Universe, ligand_resname: str,
                                offset: int, exp_chain: str = 'A', pred_chain: str = 'A',
                                cutoff: float = 5.0) -> Dict:
    """
    Calculate RMSD of binding site residues (residues within cutoff distance of ligand)

    Args:
        exp: Experimental structure (aligned)
        pred: Predicted structure (aligned)
        ligand_resname: Ligand residue name
        offset: Residue ID offset (pred_resid = exp_resid + offset)
        exp_chain: Experimental structure chain
        pred_chain: Predicted structure chain
        cutoff: Distance cutoff for defining binding site (Å)

    Returns:
        Dictionary with:
        - binding_site_rmsd_ca: RMSD of C-alpha atoms in binding site (Å)
        - binding_site_rmsd_heavy: RMSD of all heavy atoms in binding site (Å)
        - n_binding_site_residues: Number of binding site residues
        - binding_site_resids: List of experimental binding site residue IDs
    """
    try:
        # Get ligand
        exp_lig = exp.select_atoms(f'resname {ligand_resname}')
        if len(exp_lig) == 0:
            return {
                'binding_site_rmsd_ca': None,
                'binding_site_rmsd_heavy': None,
                'n_binding_site_residues': 0,
                'binding_site_resids': [],
                'error': 'Ligand not found in experimental structure'
            }

        # Get proteins
        exp_protein = exp.select_atoms(f'protein and segid {exp_chain}')
        pred_protein = pred.select_atoms(f'protein and segid {pred_chain}')

        # Find binding site residues in experimental structure
        binding_site_resids = []
        for residue in exp_protein.residues:
            min_dist = min([np.linalg.norm(atom.position - lig_atom.position)
                           for atom in residue.atoms
                           for lig_atom in exp_lig])
            if min_dist <= cutoff:
                binding_site_resids.append(residue.resid)

        if len(binding_site_resids) == 0:
            return {
                'binding_site_rmsd_ca': None,
                'binding_site_rmsd_heavy': None,
                'n_binding_site_residues': 0,
                'binding_site_resids': [],
                'error': f'No binding site residues found within {cutoff}Å'
            }

        # Collect C-alpha atoms and all heavy atoms for matching residues
        exp_ca_positions = []
        pred_ca_positions = []
        exp_heavy_positions = []
        pred_heavy_positions = []
        matched_resids = []

        for exp_resid in binding_site_resids:
            pred_resid = exp_resid + offset

            try:
                # Get C-alpha atoms
                exp_ca = exp.select_atoms(f'name CA and resid {exp_resid} and segid {exp_chain}')
                pred_ca = pred.select_atoms(f'name CA and resid {pred_resid} and segid {pred_chain}')

                if len(exp_ca) == 1 and len(pred_ca) == 1:
                    exp_ca_positions.append(exp_ca[0].position)
                    pred_ca_positions.append(pred_ca[0].position)
                    matched_resids.append(exp_resid)

                    # Get all heavy atoms (non-hydrogen) for this residue
                    exp_residue_heavy = exp.select_atoms(f'protein and resid {exp_resid} and segid {exp_chain} and not name H*')
                    pred_residue_heavy = pred.select_atoms(f'protein and resid {pred_resid} and segid {pred_chain} and not name H*')

                    # Only include if same number of heavy atoms
                    if len(exp_residue_heavy) == len(pred_residue_heavy) and len(exp_residue_heavy) > 0:
                        exp_heavy_positions.extend(exp_residue_heavy.positions)
                        pred_heavy_positions.extend(pred_residue_heavy.positions)
            except:
                continue

        if len(exp_ca_positions) < 3:
            return {
                'binding_site_rmsd_ca': None,
                'binding_site_rmsd_heavy': None,
                'n_binding_site_residues': len(binding_site_resids),
                'binding_site_resids': binding_site_resids,
                'error': f'Too few matching binding site residues: {len(exp_ca_positions)}'
            }

        # Calculate C-alpha RMSD
        exp_ca_array = np.array(exp_ca_positions)
        pred_ca_array = np.array(pred_ca_positions)
        rmsd_ca = rms.rmsd(pred_ca_array, exp_ca_array, superposition=False)

        # Calculate heavy atom RMSD if available
        rmsd_heavy = None
        if len(exp_heavy_positions) > 0 and len(exp_heavy_positions) == len(pred_heavy_positions):
            exp_heavy_array = np.array(exp_heavy_positions)
            pred_heavy_array = np.array(pred_heavy_positions)
            rmsd_heavy = rms.rmsd(pred_heavy_array, exp_heavy_array, superposition=False)

        return {
            'binding_site_rmsd_ca': rmsd_ca,
            'binding_site_rmsd_heavy': rmsd_heavy,
            'n_binding_site_residues': len(matched_resids),
            'binding_site_resids': matched_resids,
            'cutoff': cutoff
        }

    except Exception as e:
        return {
            'binding_site_rmsd_ca': None,
            'binding_site_rmsd_heavy': None,
            'n_binding_site_residues': 0,
            'binding_site_resids': [],
            'error': str(e)
        }

# ============================================================================
# KEY RESIDUE ANALYSIS
# ============================================================================

def gpcrdb_to_resid(receptor: str, gpcrdb: str, offset: int = 0) -> int:
    """Convert GPCRdb numbering to actual residue ID"""
    if 'x' in gpcrdb.lower():
        # Loop position like 45x51
        parts = gpcrdb.lower().split('x')
        loop_num = int(parts[0])
        offset_in_loop = int(parts[1])

        if loop_num == 45:  # ECL2
            ecl2_ref = GPCRDB_ECL2_REFS[receptor]
            resid = ecl2_ref + (offset_in_loop - 51)
            return resid
    else:
        # TM position like 6.55
        parts = gpcrdb.split('.')
        tm = int(parts[0])
        minor = int(parts[1])

        ref_pos = GPCRDB_TM_REFS[receptor][tm]
        resid = ref_pos + (minor - 50)
        return resid

    return None

def get_residue_ligand_distance(universe: mda.Universe, resid: int, ligand_resname: str) -> Optional[float]:
    """Calculate minimum distance from residue to ligand"""
    try:
        residue = universe.select_atoms(f'protein and resid {resid}')
        ligand = universe.select_atoms(f'resname {ligand_resname} or resname LIG')

        if len(residue) == 0 or len(ligand) == 0:
            return None

        # Calculate minimum distance
        distances = []
        for res_atom in residue:
            for lig_atom in ligand:
                dist = np.linalg.norm(res_atom.position - lig_atom.position)
                distances.append(dist)

        return min(distances) if distances else None
    except Exception as e:
        return None

def analyze_key_residues(receptor_name: str, exp: mda.Universe, pred: mda.Universe,
                         config: Dict, offset: int) -> Dict:
    """Analyze key residues from de March et al. 2024"""

    ligand_resname = config['ligand_resname']
    results = {}

    if config['class'] == 'I':
        # Class I: R6x59
        gpcrdb = config['key_residue_gpcrdb']
        resname = config['key_residue_name']

        resid_exp = gpcrdb_to_resid(receptor_name, gpcrdb)
        resid_pred = resid_exp + offset

        exp_dist = get_residue_ligand_distance(exp, resid_exp, ligand_resname)
        pred_dist = get_residue_ligand_distance(pred, resid_pred, ligand_resname)

        results[f'R{gpcrdb}'] = {
            'gpcrdb': gpcrdb,
            'expected_resname': resname,
            'exp_resid': resid_exp,
            'pred_resid': resid_pred,
            'exp_distance': exp_dist,
            'pred_distance': pred_dist,
            'distance_diff': abs(exp_dist - pred_dist) if (exp_dist and pred_dist) else None
        }

    else:  # Class II
        # Y6x55 and D/E45x51
        for i, gpcrdb in enumerate(config['key_residues_gpcrdb']):
            resnames = config['key_residues_names'][i]
            if not isinstance(resnames, list):
                resnames = [resnames]

            resid_exp = gpcrdb_to_resid(receptor_name, gpcrdb)
            resid_pred = resid_exp + offset

            exp_dist = get_residue_ligand_distance(exp, resid_exp, ligand_resname)
            pred_dist = get_residue_ligand_distance(pred, resid_pred, ligand_resname)

            key = f"{'Y' if 'TYR' in resnames else 'DE'}{gpcrdb}"

            results[key] = {
                'gpcrdb': gpcrdb,
                'expected_resnames': resnames,
                'exp_resid': resid_exp,
                'pred_resid': resid_pred,
                'exp_distance': exp_dist,
                'pred_distance': pred_dist,
                'distance_diff': abs(exp_dist - pred_dist) if (exp_dist and pred_dist) else None
            }

    return results

# ============================================================================
# POCKET CONTACT ANALYSIS
# ============================================================================

def analyze_pocket_contacts(exp: mda.Universe, pred: mda.Universe, ligand_resname: str,
                            offset: int, exp_chain: str = 'A', pred_chain: str = 'A') -> Dict:
    """
    Analyze binding pocket contacts with offset correction

    Args:
        exp: Experimental structure (aligned)
        pred: Predicted structure (aligned)
        ligand_resname: Ligand residue name
        offset: Residue ID offset (pred_resid = exp_resid + offset)
        exp_chain: Experimental structure chain
        pred_chain: Predicted structure chain

    Returns:
        Dictionary with contact analysis results
    """

    # Get ligands
    try:
        exp_lig = exp.select_atoms(f'resname {ligand_resname}')
        pred_lig = pred.select_atoms(f'resname {ligand_resname} or resname LIG')
    except:
        return {
            'n_exp_contacts': 0,
            'n_pred_contacts': 0,
            'n_common_contacts': 0,
            'contact_overlap_pct': 0.0,
            'error': 'Ligand not found'
        }

    if len(exp_lig) == 0 or len(pred_lig) == 0:
        return {
            'n_exp_contacts': 0,
            'n_pred_contacts': 0,
            'n_common_contacts': 0,
            'contact_overlap_pct': 0.0,
            'error': 'Ligand not found'
        }

    # Get proteins
    exp_protein = exp.select_atoms(f'protein and segid {exp_chain}')
    pred_protein = pred.select_atoms(f'protein and segid {pred_chain}')

    # Find contacts in experimental structure
    exp_contacts = {}
    for residue in exp_protein.residues:
        min_dist = min([np.linalg.norm(atom.position - lig_atom.position)
                       for atom in residue.atoms
                       for lig_atom in exp_lig])
        if min_dist <= 5.0:
            exp_contacts[residue.resid] = {
                'resid': residue.resid,
                'resname': residue.resname,
                'distance': min_dist
            }

    # Find contacts in predicted structure
    pred_contacts = {}
    for residue in pred_protein.residues:
        min_dist = min([np.linalg.norm(atom.position - lig_atom.position)
                       for atom in residue.atoms
                       for lig_atom in pred_lig])
        if min_dist <= 5.0:
            pred_contacts[residue.resid] = {
                'resid': residue.resid,
                'resname': residue.resname,
                'distance': min_dist
            }

    # Match contacts with offset correction
    # For each experimental contact, check if corresponding residue exists in predicted
    matched_contacts = []
    unmatched_exp = []

    for exp_resid, exp_data in exp_contacts.items():
        pred_resid_expected = exp_resid + offset

        if pred_resid_expected in pred_contacts:
            pred_data = pred_contacts[pred_resid_expected]
            matched_contacts.append({
                'exp_resid': exp_resid,
                'pred_resid': pred_resid_expected,
                'exp_resname': exp_data['resname'],
                'pred_resname': pred_data['resname'],
                'exp_distance': exp_data['distance'],
                'pred_distance': pred_data['distance'],
                'distance_diff': abs(exp_data['distance'] - pred_data['distance']),
                'resname_match': exp_data['resname'] == pred_data['resname']
            })
        else:
            unmatched_exp.append(exp_data)

    # Find predicted contacts that don't match experimental
    unmatched_pred = []
    exp_resids_expected = set(exp_resid + offset for exp_resid in exp_contacts.keys())
    for pred_resid in pred_contacts.keys():
        if pred_resid not in exp_resids_expected:
            unmatched_pred.append(pred_contacts[pred_resid])

    n_exp = len(exp_contacts)
    n_pred = len(pred_contacts)
    n_common = len(matched_contacts)
    overlap_pct = 100.0 * n_common / n_exp if n_exp > 0 else 0.0

    return {
        'n_exp_contacts': n_exp,
        'n_pred_contacts': n_pred,
        'n_common_contacts': n_common,
        'contact_overlap_pct': overlap_pct,
        'matched_contacts': matched_contacts,
        'unmatched_exp': unmatched_exp,
        'unmatched_pred': unmatched_pred,
        'avg_distance_diff': np.mean([c['distance_diff'] for c in matched_contacts]) if matched_contacts else 0.0,
        'resname_match_pct': 100.0 * sum(c['resname_match'] for c in matched_contacts) / len(matched_contacts) if matched_contacts else 0.0
    }

# ============================================================================
# MAIN COMPARISON FUNCTION
# ============================================================================

def compare_structures(receptor_name: str, config: Dict) -> Dict:
    """Perform comprehensive comparison between experimental and predicted structures"""

    print(f"\n{'='*80}")
    print(f"COMPARING: {receptor_name} (Class {config['class']})")
    print(f"{'='*80}\n")

    exp_pdb = config['exp_pdb']
    pred_pdb = config['pred_pdb']
    ligand = config['ligand_resname']

    print(f"  Experimental: {exp_pdb}")
    print(f"  Predicted:    {pred_pdb}")
    print(f"  Ligand:       {ligand}\n")

    results = {
        'receptor': receptor_name,
        'class': config['class'],
        'exp_pdb': exp_pdb,
        'pred_pdb': pred_pdb,
        'ligand_resname': ligand
    }

    # Get chain info
    exp_chain = config.get('exp_chain', 'A')
    pred_chain = config.get('pred_chain', 'A')

    # Step 1: Sequence alignment and offset calculation
    print("  [1/4] Calculating sequence offset...")
    offset, identity, alignment = calculate_sequence_offset(exp_pdb, pred_pdb, exp_chain, pred_chain)
    print(f"        Offset: {offset:+d} (pred_resid = exp_resid + {offset})")
    print(f"        Sequence identity: {identity:.1f}%\n")

    results['sequence_offset'] = offset
    results['sequence_identity'] = identity
    results['alignment'] = alignment

    # Step 2: Structural alignment
    print("  [2/4] Aligning structures (C-alpha)...")
    exp, pred, backbone_rmsd = align_structures(exp_pdb, pred_pdb, exp_chain, pred_chain)
    print(f"        Backbone RMSD (C-alpha): {backbone_rmsd:.2f} Å\n")

    results['backbone_rmsd'] = backbone_rmsd

    # Step 3: Ligand positioning
    print("  [3/4] Analyzing ligand positioning...")
    ligand_metrics = calculate_ligand_rmsd(exp, pred, ligand)
    results['ligand_metrics'] = ligand_metrics

    if ligand_metrics.get('center_distance') is not None:
        print(f"        Ligand center distance: {ligand_metrics['center_distance']:.2f} Å")
        if ligand_metrics.get('rmsd_heavy') is not None:
            print(f"        Ligand RMSD (heavy atoms): {ligand_metrics['rmsd_heavy']:.2f} Å")
        else:
            print(f"        Ligand RMSD: N/A (different atom counts: {ligand_metrics['n_exp_atoms']} vs {ligand_metrics['n_pred_atoms']})")
    else:
        print(f"        ⚠️  Could not analyze ligand positioning")
    print()

    # Step 3.5: Binding site RMSD
    print("  [3.5/6] Calculating binding site RMSD...")
    binding_site_metrics = calculate_binding_site_rmsd(exp, pred, ligand, offset, exp_chain, pred_chain, cutoff=5.0)
    results['binding_site_metrics'] = binding_site_metrics

    if binding_site_metrics.get('binding_site_rmsd_ca') is not None:
        print(f"        Binding site residues: {binding_site_metrics['n_binding_site_residues']} (≤{binding_site_metrics['cutoff']}Å)")
        print(f"        Binding site RMSD (C-alpha): {binding_site_metrics['binding_site_rmsd_ca']:.2f} Å")
        if binding_site_metrics.get('binding_site_rmsd_heavy') is not None:
            print(f"        Binding site RMSD (heavy atoms): {binding_site_metrics['binding_site_rmsd_heavy']:.2f} Å")
    else:
        if 'error' in binding_site_metrics:
            print(f"        ⚠️  {binding_site_metrics['error']}")
        else:
            print(f"        ⚠️  Could not calculate binding site RMSD")
    print()

    # Step 4: Key residue analysis
    print("  [4/6] Analyzing key residues (de March et al. 2024)...")
    key_residues = analyze_key_residues(receptor_name, exp, pred, config, offset)
    results['key_residues'] = key_residues

    for key, data in key_residues.items():
        print(f"        {key} (GPCRdb: {data['gpcrdb']}):")
        print(f"          Exp resid {data['exp_resid']}: {data['exp_distance']:.2f} Å" if data['exp_distance'] else f"          Exp resid {data['exp_resid']}: N/A")
        print(f"          Pred resid {data['pred_resid']}: {data['pred_distance']:.2f} Å" if data['pred_distance'] else f"          Pred resid {data['pred_resid']}: N/A")
        if data['distance_diff'] is not None:
            print(f"          Difference: {data['distance_diff']:.2f} Å")

    # Step 5: Binding pocket contact analysis (with offset correction)
    print(f"\n  [5/6] Analyzing binding pocket contacts (offset: {offset:+d})...")
    pocket_analysis = analyze_pocket_contacts(exp, pred, ligand, offset, exp_chain, pred_chain)
    results['pocket_contacts'] = pocket_analysis

    print(f"        Exp pocket: {pocket_analysis['n_exp_contacts']} residues (≤5Å)")
    print(f"        Pred pocket: {pocket_analysis['n_pred_contacts']} residues (≤5Å)")
    print(f"        Common contacts: {pocket_analysis['n_common_contacts']}/{pocket_analysis['n_exp_contacts']} ({pocket_analysis['contact_overlap_pct']:.1f}%)")

    print()

    return results

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*80)
    print("EXPERIMENTAL vs PREDICTED STRUCTURE COMPARISON")
    print("="*80)

    all_results = {}

    for receptor_name, config in RECEPTORS_CONFIG.items():
        try:
            result = compare_structures(receptor_name, config)
            all_results[receptor_name] = result
        except Exception as e:
            print(f"\n❌ Error processing {receptor_name}: {e}\n")
            all_results[receptor_name] = {'error': str(e)}

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80 + "\n")

    print(f"{'Receptor':<12} {'Backbone RMSD':<15} {'BS RMSD':<15} {'Lig Center Δ':<15} {'Ligand RMSD':<15} {'Seq Identity':<15} {'Contact Overlap':<15}")
    print("-" * 105)

    for receptor, data in all_results.items():
        if 'error' not in data:
            backbone = f"{data['backbone_rmsd']:.2f} Å" if data.get('backbone_rmsd') else "N/A"

            # Get binding site RMSD
            bs_metrics = data.get('binding_site_metrics', {})
            if bs_metrics.get('binding_site_rmsd_ca') is not None:
                bs_rmsd = f"{bs_metrics['binding_site_rmsd_ca']:.2f} Å"
            else:
                bs_rmsd = "N/A"

            # Get ligand metrics
            ligand_metrics = data.get('ligand_metrics', {})
            if ligand_metrics.get('center_distance') is not None:
                lig_center = f"{ligand_metrics['center_distance']:.2f} Å"
            else:
                lig_center = "N/A"

            if ligand_metrics.get('rmsd_heavy') is not None:
                lig_rmsd = f"{ligand_metrics['rmsd_heavy']:.2f} Å"
            else:
                lig_rmsd = "N/A"

            identity = f"{data['sequence_identity']:.1f}%" if data.get('sequence_identity') else "N/A"
            pocket = f"{data['pocket_contacts']['contact_overlap_pct']:.1f}%" if data.get('pocket_contacts') else "N/A"
            print(f"{receptor:<12} {backbone:<15} {bs_rmsd:<15} {lig_center:<15} {lig_rmsd:<15} {identity:<15} {pocket:<15}")

    # Save results
    output_file = '/workspace/datasets/results/comparison_exp_pred_results.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n✅ Results saved to: {output_file}")
    print("="*80 + "\n")

if __name__ == '__main__':
    main()
