#!/usr/bin/env python3
"""
Compare Two PDB Structures

This script performs comprehensive comparison between two PDB structures:
1. Sequence alignment to calculate residue offset
2. Structural alignment using Kabsch algorithm
3. Backbone RMSD calculation (entire protein C-alpha)
4. Ligand positioning analysis (center distance and RMSD)
5. Binding site RMSD calculation (residues within 5Å of ligand)
6. Binding pocket contact analysis

Usage:
    python compare_two_structures.py <exp_pdb> <pred_pdb> [options]

    Required:
        exp_pdb              Path to experimental/reference PDB file
        pred_pdb             Path to predicted/model PDB file

    Optional:
        --exp-chain CHAIN    Experimental structure chain ID (default: A)
        --pred-chain CHAIN   Predicted structure chain ID (default: A)
        --ligand NAME        Ligand residue name (default: auto-detect)
        --output FILE        Output JSON file (default: comparison_result.json)

Examples:
    # Basic usage with default chains (A)
    python compare_two_structures.py exp.pdb pred.pdb

    # Specify chains and ligand
    python compare_two_structures.py exp.pdb pred.pdb --exp-chain R --pred-chain A --ligand OCA

    # Custom output file
    python compare_two_structures.py exp.pdb pred.pdb --output my_results.json
"""

import json
import argparse
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import rms
from Bio import pairwise2
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# SEQUENCE ALIGNMENT AND OFFSET CALCULATION
# ============================================================================

def get_protein_sequence(pdb_file: str, chain: str = 'A') -> Tuple[str, List[int]]:
    """Extract protein sequence from PDB file (specific chain)"""
    u = mda.Universe(pdb_file)
    protein = u.select_atoms(f'protein and segid {chain}')

    sequence = ""
    resids = []

    aa_map = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }

    for residue in protein.residues:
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
    Align predicted structure to experimental structure using Kabsch algorithm
    Returns aligned universes and backbone RMSD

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

    if len(matching_exp_resids) < 10:
        raise ValueError(f"Too few matching residues: {len(matching_exp_resids)}")

    # Select C-alpha atoms for matching residues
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

    # Perform alignment using Kabsch algorithm
    # Center both structures
    exp_center = exp_positions.mean(axis=0)
    pred_center = pred_positions.mean(axis=0)

    exp_centered = exp_positions - exp_center
    pred_centered = pred_positions - pred_center

    # Compute rotation matrix via SVD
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


def detect_ligand(universe: mda.Universe) -> Optional[str]:
    """Auto-detect ligand residue name (non-protein, non-water residues)"""
    try:
        ligands = universe.select_atoms('not protein and not resname HOH SOL TIP3 WAT')
        if len(ligands) > 0:
            # Return most common non-protein residue
            resnames = [res.resname for res in ligands.residues]
            from collections import Counter
            most_common = Counter(resnames).most_common(1)[0][0]
            return most_common
    except:
        pass
    return None


def calculate_ligand_metrics(exp: mda.Universe, pred: mda.Universe, ligand_resname: str = None) -> Dict:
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
        # Auto-detect ligand if not specified
        if ligand_resname is None:
            ligand_resname = detect_ligand(exp)
            if ligand_resname is None:
                return {'error': 'No ligand found'}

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
                'ligand_resname': ligand_resname,
                'center_distance': None,
                'rmsd_heavy': None,
                'rmsd_heavy_direct': None,
                'n_exp_atoms': 0,
                'n_pred_atoms': 0,
                'error': 'Ligand not found in one or both structures'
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
            'ligand_resname': ligand_resname,
            'center_distance': center_dist,
            'rmsd_heavy': rmsd_heavy,
            'rmsd_heavy_direct': rmsd_direct,
            'n_exp_atoms': len(exp_lig),
            'n_pred_atoms': len(pred_lig)
        }
    except Exception as e:
        return {
            'ligand_resname': ligand_resname,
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
# POCKET CONTACT ANALYSIS
# ============================================================================

def analyze_pocket_contacts(exp: mda.Universe, pred: mda.Universe, ligand_resname: str,
                            offset: int, exp_chain: str = 'A', pred_chain: str = 'A',
                            cutoff: float = 5.0) -> Dict:
    """
    Analyze binding pocket contacts with offset correction

    Args:
        exp: Experimental structure (aligned)
        pred: Predicted structure (aligned)
        ligand_resname: Ligand residue name
        offset: Residue ID offset (pred_resid = exp_resid + offset)
        exp_chain: Experimental structure chain
        pred_chain: Predicted structure chain
        cutoff: Distance cutoff for contacts (Å)

    Returns:
        Dictionary with contact analysis results
    """
    # Get ligands
    try:
        exp_lig = exp.select_atoms(f'resname {ligand_resname}')
        pred_lig = pred.select_atoms(f'resname {ligand_resname} or resname LIG')
    except:
        return {'error': 'Ligand not found'}

    if len(exp_lig) == 0 or len(pred_lig) == 0:
        return {'error': 'Ligand not found'}

    # Get proteins
    exp_protein = exp.select_atoms(f'protein and segid {exp_chain}')
    pred_protein = pred.select_atoms(f'protein and segid {pred_chain}')

    # Find contacts in experimental structure
    exp_contacts = {}
    for residue in exp_protein.residues:
        min_dist = min([np.linalg.norm(atom.position - lig_atom.position)
                       for atom in residue.atoms
                       for lig_atom in exp_lig])
        if min_dist <= cutoff:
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
        if min_dist <= cutoff:
            pred_contacts[residue.resid] = {
                'resid': residue.resid,
                'resname': residue.resname,
                'distance': min_dist
            }

    # Match contacts with offset correction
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
        'cutoff': cutoff,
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

def compare_structures(exp_pdb: str, pred_pdb: str, exp_chain: str = 'A', pred_chain: str = 'A',
                      ligand_resname: str = None) -> Dict:
    """
    Perform comprehensive comparison between two structures

    Args:
        exp_pdb: Path to experimental/reference PDB file
        pred_pdb: Path to predicted/model PDB file
        exp_chain: Chain ID in experimental structure
        pred_chain: Chain ID in predicted structure
        ligand_resname: Ligand residue name (auto-detect if None)

    Returns:
        Dictionary with comparison results
    """
    print(f"\n{'='*80}")
    print(f"STRUCTURE COMPARISON")
    print(f"{'='*80}\n")

    print(f"  Experimental: {exp_pdb}")
    print(f"  Predicted:    {pred_pdb}")
    print(f"  Exp chain:    {exp_chain}")
    print(f"  Pred chain:   {pred_chain}\n")

    results = {
        'exp_pdb': exp_pdb,
        'pred_pdb': pred_pdb,
        'exp_chain': exp_chain,
        'pred_chain': pred_chain
    }

    # Step 1: Sequence alignment and offset calculation
    print("  [1/4] Calculating sequence offset...")
    offset, identity, alignment = calculate_sequence_offset(exp_pdb, pred_pdb, exp_chain, pred_chain)
    print(f"        Offset: {offset:+d} (pred_resid = exp_resid + {offset})")
    print(f"        Sequence identity: {identity:.1f}%\n")

    results['sequence_offset'] = offset
    results['sequence_identity'] = identity
    results['alignment'] = alignment

    # Step 2: Structural alignment
    print("  [2/4] Aligning structures (Kabsch algorithm on C-alpha)...")
    exp, pred, backbone_rmsd = align_structures(exp_pdb, pred_pdb, exp_chain, pred_chain)
    print(f"        Backbone RMSD (C-alpha): {backbone_rmsd:.2f} Å\n")

    results['backbone_rmsd'] = backbone_rmsd

    # Step 3: Ligand positioning
    print("  [3/5] Analyzing ligand positioning...")
    ligand_metrics = calculate_ligand_metrics(exp, pred, ligand_resname)
    results['ligand_metrics'] = ligand_metrics

    if 'error' in ligand_metrics:
        print(f"        ⚠️  {ligand_metrics['error']}")
    else:
        if ligand_resname is None and ligand_metrics.get('ligand_resname'):
            print(f"        Auto-detected ligand: {ligand_metrics['ligand_resname']}")
            ligand_resname = ligand_metrics['ligand_resname']

        if ligand_metrics.get('center_distance') is not None:
            print(f"        Ligand center distance: {ligand_metrics['center_distance']:.2f} Å")
            if ligand_metrics.get('rmsd_heavy') is not None:
                print(f"        Ligand RMSD (heavy atoms, Hungarian): {ligand_metrics['rmsd_heavy']:.2f} Å")
                if ligand_metrics.get('rmsd_heavy_direct') is not None:
                    print(f"        Ligand RMSD (heavy atoms, direct):    {ligand_metrics['rmsd_heavy_direct']:.2f} Å")
            else:
                print(f"        Ligand RMSD: N/A (different atom counts: {ligand_metrics['n_exp_atoms']} vs {ligand_metrics['n_pred_atoms']})")
    print()

    # Step 3.5: Binding site RMSD
    if ligand_resname and 'error' not in ligand_metrics:
        print(f"  [3.5/5] Calculating binding site RMSD...")
        binding_site_metrics = calculate_binding_site_rmsd(exp, pred, ligand_resname, offset, exp_chain, pred_chain, cutoff=5.0)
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

    # Step 4: Binding pocket contact analysis
    if ligand_resname and 'error' not in ligand_metrics:
        print(f"  [4/5] Analyzing binding pocket contacts (offset: {offset:+d})...")
        pocket_analysis = analyze_pocket_contacts(exp, pred, ligand_resname, offset, exp_chain, pred_chain)
        results['pocket_contacts'] = pocket_analysis

        if 'error' not in pocket_analysis:
            print(f"        Exp pocket: {pocket_analysis['n_exp_contacts']} residues (≤{pocket_analysis['cutoff']}Å)")
            print(f"        Pred pocket: {pocket_analysis['n_pred_contacts']} residues (≤{pocket_analysis['cutoff']}Å)")
            print(f"        Common contacts: {pocket_analysis['n_common_contacts']}/{pocket_analysis['n_exp_contacts']} ({pocket_analysis['contact_overlap_pct']:.1f}%)")
        else:
            print(f"        ⚠️  {pocket_analysis['error']}")
    else:
        print(f"  [4/5] Skipping pocket and binding site analysis (no ligand)")
        results['pocket_contacts'] = {'error': 'No ligand found'}
        results['binding_site_metrics'] = {'error': 'No ligand found'}

    print()

    return results


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Compare two PDB structures with sequence alignment, structural superposition, and ligand analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python compare_two_structures.py exp.pdb pred.pdb

  # Specify chains
  python compare_two_structures.py exp.pdb pred.pdb --exp-chain R --pred-chain A

  # Specify ligand and output
  python compare_two_structures.py exp.pdb pred.pdb --ligand OCA --output results.json
        """
    )

    parser.add_argument('exp_pdb', type=str,
                       help='Path to experimental/reference PDB file')
    parser.add_argument('pred_pdb', type=str,
                       help='Path to predicted/model PDB file')
    parser.add_argument('--exp-chain', type=str, default='A',
                       help='Chain ID in experimental structure (default: A)')
    parser.add_argument('--pred-chain', type=str, default='A',
                       help='Chain ID in predicted structure (default: A)')
    parser.add_argument('--ligand', type=str, default=None,
                       help='Ligand residue name (default: auto-detect)')
    parser.add_argument('--output', type=str, default='comparison_result.json',
                       help='Output JSON file (default: comparison_result.json)')

    args = parser.parse_args()

    # Perform comparison
    try:
        results = compare_structures(
            args.exp_pdb,
            args.pred_pdb,
            args.exp_chain,
            args.pred_chain,
            args.ligand
        )

        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print(f"{'='*80}")
        print(f"SUMMARY")
        print(f"{'='*80}\n")
        print(f"  Backbone RMSD:      {results.get('backbone_rmsd', 'N/A'):.2f} Å")
        print(f"  Sequence identity:  {results.get('sequence_identity', 'N/A'):.1f}%")
        print(f"  Sequence offset:    {results.get('sequence_offset', 'N/A'):+d}")

        if 'binding_site_metrics' in results and 'error' not in results['binding_site_metrics']:
            bs = results['binding_site_metrics']
            if bs.get('binding_site_rmsd_ca') is not None:
                print(f"  Binding site RMSD:  {bs['binding_site_rmsd_ca']:.2f} Å (C-alpha, {bs['n_binding_site_residues']} residues)")

        if 'ligand_metrics' in results and 'error' not in results['ligand_metrics']:
            lm = results['ligand_metrics']
            if lm.get('center_distance') is not None:
                print(f"  Ligand center dist: {lm['center_distance']:.2f} Å")
            if lm.get('rmsd_heavy') is not None:
                print(f"  Ligand RMSD:        {lm['rmsd_heavy']:.2f} Å (Hungarian matching)")

        if 'pocket_contacts' in results and 'error' not in results['pocket_contacts']:
            pc = results['pocket_contacts']
            print(f"  Contact overlap:    {pc['contact_overlap_pct']:.1f}% ({pc['n_common_contacts']}/{pc['n_exp_contacts']})")

        print(f"\n✅ Results saved to: {args.output}")
        print(f"{'='*80}\n")

    except Exception as e:
        print(f"\n❌ Error: {e}\n")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
