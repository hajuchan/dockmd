#!/usr/bin/env python3
"""
Calculate lDDT (Local Distance Difference Test) for GPCR structures

lDDT measures local structure quality by comparing inter-residue distances
between experimental and predicted structures.

For each residue i:
1. Find all residues j within R (15Å) in experimental structure
2. Calculate distance difference: |d_exp(i,j) - d_pred(i,j)|
3. Count preserved distances at thresholds: 0.5, 1.0, 2.0, 4.0 Å
4. lDDT(i) = average fraction of preserved distances

Usage:
    # Single receptor
    python calculate_lddt.py --receptor OR51E2 --output /workspace/results

    # All receptors
    python calculate_lddt.py --all --output /workspace/results

Reference:
    Mariani et al. (2013) "lDDT: a local superposition-free score for comparing protein structures"
    Bioinformatics 29(21): 2722-2728
"""

import numpy as np
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import json
import warnings
warnings.filterwarnings('ignore')

try:
    import MDAnalysis as mda
    from Bio import pairwise2
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install: pip install MDAnalysis biopython")
    exit(1)

# Import GPCRdb integration for BW numbering
import sys
sys.path.insert(0, '/workspace/code/holo_alternative')
from insilico.core.gpcrdb import (
    assign_bw_numbering_to_sequence,
    fetch_gpcrdb_numbering_by_pdb,
    interpolate_bw_gaps
)


# ============================================================================
# RECEPTOR CONFIGURATIONS
# ============================================================================

RECEPTORS_CONFIG = {
    'OR51E2': {
        'exp_pdb': '/workspace/datasets/OR51E2/8f76.pdb',
        'pred_pdb': '/workspace/datasets/OR51E2/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'or_class': 'I',
        'pdb_id': '8f76',
    },
    'OR52cs': {
        'exp_pdb': '/workspace/datasets/OR52cs/8hti.pdb',
        'pred_pdb': '/workspace/datasets/OR52cs/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'R',
        'pred_chain': 'A',
        'or_class': 'II',
        'pdb_id': '8hti',
    },
    'consOR1': {
        'exp_pdb': '/workspace/datasets/consOR1/8UXY.pdb',
        'pred_pdb': '/workspace/datasets/consOR1/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'or_class': 'I',
        'pdb_id': '8UXY',
    },
    'consOR2': {
        'exp_pdb': '/workspace/datasets/consOR2/8UY0.pdb',
        'pred_pdb': '/workspace/datasets/consOR2/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'or_class': 'I',
        'pdb_id': '8UY0',
    },
    'consOR4': {
        'exp_pdb': '/workspace/datasets/consOR4/8UYQ.pdb',
        'pred_pdb': '/workspace/datasets/consOR4/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'or_class': 'I',
        'pdb_id': '8UYQ',
    }
}


# ============================================================================
# SEQUENCE ALIGNMENT
# ============================================================================

def get_protein_sequence(pdb_file: str, chain: str = 'A') -> Tuple[str, List[int]]:
    """Extract protein sequence from PDB file"""
    u = mda.Universe(pdb_file)
    protein = u.select_atoms(f'protein and segid {chain}')

    aa_map = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }

    sequence = ""
    resids = []
    for residue in protein.residues:
        if residue.resname in aa_map:
            sequence += aa_map[residue.resname]
            resids.append(residue.resid)
        else:
            sequence += 'X'
            resids.append(residue.resid)

    return sequence, resids


def calculate_sequence_offset(exp_pdb: str, pred_pdb: str,
                              exp_chain: str = 'A', pred_chain: str = 'A') -> Tuple[int, float]:
    """Calculate residue offset between structures"""
    exp_seq, exp_resids = get_protein_sequence(exp_pdb, chain=exp_chain)
    pred_seq, pred_resids = get_protein_sequence(pred_pdb, chain=pred_chain)

    alignments = pairwise2.align.globalxx(exp_seq, pred_seq)
    if not alignments:
        return 0, 0.0

    best_alignment = alignments[0]
    aligned_exp = best_alignment.seqA
    aligned_pred = best_alignment.seqB

    # Sequence identity
    matches = sum(1 for a, b in zip(aligned_exp, aligned_pred) if a == b and a != '-')
    identity = 100.0 * matches / len(aligned_exp)

    # Calculate offset
    exp_pos = 0
    pred_pos = 0
    offsets = []

    for e, p in zip(aligned_exp, aligned_pred):
        if e != '-' and p != '-' and e == p:
            offsets.append(pred_resids[pred_pos] - exp_resids[exp_pos])
        if e != '-':
            exp_pos += 1
        if p != '-':
            pred_pos += 1

    offset = int(np.median(offsets)) if offsets else 0
    return offset, identity


def align_structures(exp_pdb: str, pred_pdb: str,
                    exp_chain: str = 'A', pred_chain: str = 'A') -> Tuple[mda.Universe, mda.Universe, float]:
    """Align predicted structure to experimental using Kabsch algorithm"""
    exp = mda.Universe(exp_pdb)
    pred = mda.Universe(pred_pdb)

    # Get matching residues via sequence alignment
    exp_seq, exp_resids = get_protein_sequence(exp_pdb, chain=exp_chain)
    pred_seq, pred_resids = get_protein_sequence(pred_pdb, chain=pred_chain)

    alignments = pairwise2.align.globalxx(exp_seq, pred_seq)
    best_align = alignments[0]
    aligned_exp = best_align.seqA
    aligned_pred = best_align.seqB

    # Find matching CA atoms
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

    # Get CA positions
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

    # Kabsch alignment
    exp_positions = np.array([atom.position for atom in exp_cas])
    pred_positions = np.array([atom.position for atom in pred_cas])

    exp_center = exp_positions.mean(axis=0)
    pred_center = pred_positions.mean(axis=0)

    exp_centered = exp_positions - exp_center
    pred_centered = pred_positions - pred_center

    # Rotation matrix
    H = pred_centered.T @ exp_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Apply to entire structure
    pred_all_atoms = pred.select_atoms('all')
    pred_all_positions = pred_all_atoms.positions
    pred_all_centered = pred_all_positions - pred_center
    pred_all_rotated = pred_all_centered @ R.T
    pred_all_transformed = pred_all_rotated + exp_center
    pred_all_atoms.positions = pred_all_transformed

    # Calculate RMSD
    pred_positions_aligned = np.array([pred_cas[i].position for i in range(len(pred_cas))])
    rmsd = np.sqrt(np.mean(np.sum((pred_positions_aligned - exp_positions)**2, axis=1)))

    return exp, pred, rmsd


# ============================================================================
# lDDT CALCULATION
# ============================================================================

def calculate_lddt_per_residue(exp_ca_positions: np.ndarray,
                               pred_ca_positions: np.ndarray,
                               inclusion_radius: float = 15.0,
                               thresholds: List[float] = [0.5, 1.0, 2.0, 4.0]) -> np.ndarray:
    """
    Calculate lDDT for each residue

    Args:
        exp_ca_positions: CA positions from experimental structure (N, 3)
        pred_ca_positions: CA positions from predicted structure (N, 3)
        inclusion_radius: Distance threshold for including pairs (default 15Å)
        thresholds: Distance difference thresholds (default [0.5, 1.0, 2.0, 4.0])

    Returns:
        lDDT scores for each residue (N,)
    """
    n_residues = len(exp_ca_positions)
    lddt_scores = np.zeros(n_residues)

    # Calculate all pairwise distances in experimental structure
    exp_dist_matrix = np.sqrt(np.sum((exp_ca_positions[:, None, :] - exp_ca_positions[None, :, :])**2, axis=2))

    # Calculate all pairwise distances in predicted structure
    pred_dist_matrix = np.sqrt(np.sum((pred_ca_positions[:, None, :] - pred_ca_positions[None, :, :])**2, axis=2))

    # Calculate distance differences
    dist_diff = np.abs(exp_dist_matrix - pred_dist_matrix)

    # For each residue
    for i in range(n_residues):
        # Find neighbors within inclusion radius in experimental structure
        neighbors = np.where((exp_dist_matrix[i] > 0) & (exp_dist_matrix[i] < inclusion_radius))[0]

        if len(neighbors) == 0:
            lddt_scores[i] = 0.0
            continue

        # For each threshold, count preserved distances
        preserved_counts = []
        for threshold in thresholds:
            preserved = np.sum(dist_diff[i, neighbors] < threshold)
            preserved_counts.append(preserved)

        # lDDT is average fraction of preserved distances across all thresholds
        lddt_scores[i] = np.mean(preserved_counts) / len(neighbors)

    return lddt_scores


def analyze_lddt_by_bw(lddt_scores: np.ndarray, matching_resids: List[int],
                       bw_mapping: Dict[int, str], verbose: bool = False) -> Dict:
    """
    Analyze lDDT scores by BW numbering regions

    Args:
        lddt_scores: lDDT scores for each residue
        matching_resids: List of residue IDs
        bw_mapping: Dictionary mapping residue ID to BW number
        verbose: Print detailed statistics

    Returns:
        Dictionary with BW-based analysis:
        - bw_lddt_mapping: Dict[str, float] - BW number to lDDT score
        - tm_statistics: TM helix statistics
        - loop_statistics: Loop statistics
        - key_positions: lDDT for conserved positions (x.50)
    """
    # Map BW numbers to lDDT scores
    bw_lddt_mapping = {}
    for resid, lddt_score in zip(matching_resids, lddt_scores):
        if resid in bw_mapping:
            bw_num = bw_mapping[resid]
            bw_lddt_mapping[bw_num] = float(lddt_score)

    # Analyze by TM helices
    tm_statistics = {}
    for tm_num in range(1, 8):
        tm_scores = []
        for bw, score in bw_lddt_mapping.items():
            major = bw.split('.')[0]
            if major.isdigit() and int(major) == tm_num:
                tm_scores.append(score)

        if tm_scores:
            tm_statistics[f'TM{tm_num}'] = {
                'mean': float(np.mean(tm_scores)),
                'median': float(np.median(tm_scores)),
                'std': float(np.std(tm_scores)),
                'min': float(np.min(tm_scores)),
                'max': float(np.max(tm_scores)),
                'n_residues': len(tm_scores)
            }

    # Analyze loops
    loop_statistics = {}
    loop_prefixes = {
        '12': 'ICL1',
        '23': 'ECL1',
        '34': 'ICL2',
        '45': 'ECL2',
        '56': 'ICL3',
        '67': 'ECL3'
    }

    for prefix, loop_name in loop_prefixes.items():
        loop_scores = []
        for bw, score in bw_lddt_mapping.items():
            if bw.startswith(prefix + '.'):
                loop_scores.append(score)

        if loop_scores:
            loop_statistics[loop_name] = {
                'mean': float(np.mean(loop_scores)),
                'median': float(np.median(loop_scores)),
                'std': float(np.std(loop_scores)),
                'min': float(np.min(loop_scores)),
                'max': float(np.max(loop_scores)),
                'n_residues': len(loop_scores)
            }

    # Extract key conserved positions (x.50)
    key_positions = {}
    for tm_num in range(1, 8):
        bw_key = f'{tm_num}.50'
        if bw_key in bw_lddt_mapping:
            key_positions[bw_key] = bw_lddt_mapping[bw_key]

    # Print statistics if verbose
    if verbose:
        print("\n    BW-based lDDT Analysis:")
        print("    " + "-" * 70)

        print("\n    TM Helix Statistics:")
        for tm_name in sorted(tm_statistics.keys(), key=lambda x: int(x[2:])):
            stats = tm_statistics[tm_name]
            print(f"      {tm_name}: mean={stats['mean']:.3f}, median={stats['median']:.3f}, "
                  f"n={stats['n_residues']}")

        if loop_statistics:
            print("\n    Loop Statistics:")
            for loop_name, stats in loop_statistics.items():
                print(f"      {loop_name}: mean={stats['mean']:.3f}, median={stats['median']:.3f}, "
                      f"n={stats['n_residues']}")

        if key_positions:
            print("\n    Key Conserved Positions (x.50):")
            for bw_key in sorted(key_positions.keys(), key=lambda x: float(x.split('.')[0])):
                print(f"      {bw_key}: lDDT = {key_positions[bw_key]:.3f}")

    return {
        'bw_lddt_mapping': bw_lddt_mapping,
        'tm_statistics': tm_statistics,
        'loop_statistics': loop_statistics,
        'key_positions': key_positions,
        'n_mapped': len(bw_lddt_mapping),
        'coverage': len(bw_lddt_mapping) / len(matching_resids) if matching_resids else 0
    }


def calculate_lddt(receptor_name: str, config: Dict) -> Dict:
    """
    Calculate lDDT for a receptor

    Returns:
        Dictionary with per-residue lDDT scores and statistics
    """
    print(f"\n{'='*80}")
    print(f"CALCULATING lDDT: {receptor_name}")
    print(f"{'='*80}\n")

    exp_pdb = config['exp_pdb']
    pred_pdb = config['pred_pdb']
    exp_chain = config['exp_chain']
    pred_chain = config['pred_chain']
    or_class = config.get('or_class', 'I')
    pdb_id = config.get('pdb_id')

    print(f"  Experimental: {exp_pdb}")
    print(f"  Predicted:    {pred_pdb}")
    print(f"  OR Class:     {or_class}")
    if pdb_id:
        print(f"  PDB ID:       {pdb_id}")
    print()

    # Calculate offset
    print("  [1/4] Calculating sequence offset...")
    offset, identity = calculate_sequence_offset(exp_pdb, pred_pdb, exp_chain, pred_chain)
    print(f"        Offset: {offset:+d}, Sequence identity: {identity:.1f}%\n")

    # Align structures
    print("  [2/4] Aligning structures...")
    exp, pred, rmsd = align_structures(exp_pdb, pred_pdb, exp_chain, pred_chain)
    print(f"        Backbone RMSD: {rmsd:.2f} Å\n")

    # Get matching residues
    exp_seq, exp_resids = get_protein_sequence(exp_pdb, chain=exp_chain)
    pred_seq, pred_resids = get_protein_sequence(pred_pdb, chain=pred_chain)

    # Assign BW numbering to experimental structure
    # Method 1 (Gold Standard): Try GPCRdb API first if PDB ID available
    print("  [3/4] Assigning BW numbering...")
    bw_mapping = None

    if pdb_id:
        print(f"        Attempting GPCRdb API (PDB: {pdb_id})...")
        try:
            bw_mapping_raw = fetch_gpcrdb_numbering_by_pdb(pdb_id, timeout=30)
            if bw_mapping_raw:
                # Normalize GPCRdb BW numbers: '1.50x50' -> '1.50'
                bw_mapping = {}
                for resid, bw_num in bw_mapping_raw.items():
                    # Remove 'x##' suffix from GPCRdb format
                    if 'x' in str(bw_num):
                        bw_normalized = str(bw_num).split('x')[0]
                        bw_mapping[resid] = bw_normalized
                    else:
                        bw_mapping[resid] = str(bw_num)

                # Fill gaps for complete coverage
                bw_mapping = interpolate_bw_gaps(bw_mapping, len(exp_seq), verbose=False)
                n_bw_assigned = len(bw_mapping)
                coverage_pct = 100.0 * n_bw_assigned / len(exp_seq) if exp_seq else 0
                print(f"        ✅ GPCRdb API: {n_bw_assigned}/{len(exp_seq)} residues ({coverage_pct:.1f}%)")
            else:
                print(f"        ⚠️  GPCRdb API failed, using fallback method...")
                bw_mapping = None
        except Exception as e:
            print(f"        ⚠️  GPCRdb API error: {e}")
            print(f"        Using fallback method...")
            bw_mapping = None

    # Method 2 (Fallback): Motif-based detection + alignment transfer
    if not bw_mapping:
        print(f"        Using motif-based detection + alignment fallback...")
        bw_mapping = assign_bw_numbering_to_sequence(
            exp_seq,
            or_class=or_class,
            resids=exp_resids,  # Pass PDB residue IDs for motif detection
            use_motifs=True,    # Enable motif-based anchor detection (95.9% accuracy)
            fill_gaps=True,
            verbose=False
        )
        n_bw_assigned = len(bw_mapping)
        coverage_pct = 100.0 * n_bw_assigned / len(exp_seq) if exp_seq else 0
        print(f"        BW coverage: {n_bw_assigned}/{len(exp_seq)} residues ({coverage_pct:.1f}%)")

    print()

    alignments = pairwise2.align.globalxx(exp_seq, pred_seq)
    best_align = alignments[0]
    aligned_exp = best_align.seqA
    aligned_pred = best_align.seqB

    # Find matching CA positions
    exp_idx = 0
    pred_idx = 0
    exp_ca_positions = []
    pred_ca_positions = []
    matching_resids = []

    exp_protein = exp.select_atoms(f'protein and segid {exp_chain}')
    pred_protein = pred.select_atoms(f'protein and segid {pred_chain}')

    for e, p in zip(aligned_exp, aligned_pred):
        if e != '-' and p != '-' and e == p:
            exp_resid = exp_resids[exp_idx]
            pred_resid = pred_resids[pred_idx]

            try:
                exp_ca = exp_protein.select_atoms(f'name CA and resid {exp_resid}')
                pred_ca = pred_protein.select_atoms(f'name CA and resid {pred_resid}')

                if len(exp_ca) == 1 and len(pred_ca) == 1:
                    exp_ca_positions.append(exp_ca[0].position)
                    pred_ca_positions.append(pred_ca[0].position)
                    matching_resids.append(exp_resid)
            except:
                pass

        if e != '-':
            exp_idx += 1
        if p != '-':
            pred_idx += 1

    exp_ca_positions = np.array(exp_ca_positions)
    pred_ca_positions = np.array(pred_ca_positions)

    print(f"  [4/4] Calculating lDDT for {len(matching_resids)} residues...")

    # Calculate lDDT
    lddt_scores = calculate_lddt_per_residue(exp_ca_positions, pred_ca_positions)

    # Statistics
    mean_lddt = np.mean(lddt_scores)
    median_lddt = np.median(lddt_scores)
    std_lddt = np.std(lddt_scores)

    # Count residues by quality
    very_good = np.sum(lddt_scores > 0.9)
    good = np.sum((lddt_scores > 0.7) & (lddt_scores <= 0.9))
    acceptable = np.sum((lddt_scores > 0.5) & (lddt_scores <= 0.7))
    poor = np.sum(lddt_scores <= 0.5)

    print(f"\n        Mean lDDT:   {mean_lddt:.3f}")
    print(f"        Median lDDT: {median_lddt:.3f}")
    print(f"        Std lDDT:    {std_lddt:.3f}")
    print(f"\n        Quality distribution:")
    print(f"          Very good (>0.9): {very_good:3d} ({100*very_good/len(lddt_scores):.1f}%)")
    print(f"          Good (>0.7):      {good:3d} ({100*good/len(lddt_scores):.1f}%)")
    print(f"          Acceptable (>0.5): {acceptable:3d} ({100*acceptable/len(lddt_scores):.1f}%)")
    print(f"          Poor (≤0.5):      {poor:3d} ({100*poor/len(lddt_scores):.1f}%)")

    # BW-based analysis
    bw_analysis = analyze_lddt_by_bw(lddt_scores, matching_resids, bw_mapping, verbose=True)

    results = {
        'receptor': receptor_name,
        'or_class': or_class,
        'exp_pdb': str(exp_pdb),
        'pred_pdb': str(pred_pdb),
        'sequence_offset': int(offset),
        'sequence_identity': float(identity),
        'backbone_rmsd': float(rmsd),
        'n_residues': int(len(matching_resids)),
        'residue_ids': [int(r) for r in matching_resids],
        'lddt_scores': [float(s) for s in lddt_scores],
        'statistics': {
            'mean': float(mean_lddt),
            'median': float(median_lddt),
            'std': float(std_lddt),
            'very_good_count': int(very_good),
            'good_count': int(good),
            'acceptable_count': int(acceptable),
            'poor_count': int(poor)
        },
        # BW numbering analysis
        'bw_analysis': {
            'bw_lddt_mapping': bw_analysis['bw_lddt_mapping'],
            'tm_statistics': bw_analysis['tm_statistics'],
            'loop_statistics': bw_analysis['loop_statistics'],
            'key_positions': bw_analysis['key_positions'],
            'n_mapped': bw_analysis['n_mapped'],
            'coverage': float(bw_analysis['coverage'])
        }
    }

    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Calculate lDDT for GPCR structures'
    )

    parser.add_argument('--receptor', type=str,
                       help='Single receptor to analyze')
    parser.add_argument('--all', action='store_true',
                       help='Analyze all receptors')
    parser.add_argument('--output', type=Path, required=True,
                       help='Output directory')

    args = parser.parse_args()

    # Determine which receptors to process
    if args.all:
        receptors_to_process = list(RECEPTORS_CONFIG.keys())
    elif args.receptor:
        receptors_to_process = [args.receptor]
    else:
        print("ERROR: Must specify --receptor or --all")
        return

    print("\n" + "="*80)
    print("lDDT CALCULATION FOR GPCR STRUCTURES")
    print("="*80)
    print(f"\nReceptors: {', '.join(receptors_to_process)}")
    print(f"Output: {args.output}\n")

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    # Calculate lDDT for each receptor
    all_results = {}

    for receptor_name in receptors_to_process:
        if receptor_name not in RECEPTORS_CONFIG:
            print(f"\nWARNING: {receptor_name} not in configuration")
            continue

        config = RECEPTORS_CONFIG[receptor_name]

        try:
            results = calculate_lddt(receptor_name, config)
            all_results[receptor_name] = results
        except Exception as e:
            print(f"\nERROR analyzing {receptor_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results[receptor_name] = {'error': str(e)}

    # Save results
    output_file = args.output / 'lddt_results.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✅ Results saved to: {output_file}")

    # Summary table - Overall statistics
    print("\n" + "="*100)
    print("SUMMARY TABLE - Overall lDDT Statistics")
    print("="*100)
    print(f"{'Receptor':<12} {'Class':<7} {'Mean lDDT':>10} {'Median':>10} {'Very Good':>12} {'Good':>8} {'Acceptable':>12} {'Poor':>8}")
    print("-"*100)

    for receptor, data in all_results.items():
        if 'error' not in data:
            stats = data['statistics']
            n_res = data['n_residues']
            or_class = data.get('or_class', 'N/A')

            mean_lddt = f"{stats['mean']:.3f}"
            median_lddt = f"{stats['median']:.3f}"
            very_good = f"{stats['very_good_count']}/{n_res}"
            good = f"{stats['good_count']}/{n_res}"
            acceptable = f"{stats['acceptable_count']}/{n_res}"
            poor = f"{stats['poor_count']}/{n_res}"

            print(f"{receptor:<12} {or_class:<7} {mean_lddt:>10} {median_lddt:>10} {very_good:>12} {good:>8} {acceptable:>12} {poor:>8}")

    print("="*100)

    # BW-based TM helix summary
    print("\n" + "="*100)
    print("BW-BASED TM HELIX lDDT STATISTICS")
    print("="*100)
    print(f"{'Receptor':<12} {'TM1':>8} {'TM2':>8} {'TM3':>8} {'TM4':>8} {'TM5':>8} {'TM6':>8} {'TM7':>8} {'TM Avg':>10}")
    print("-"*100)

    for receptor, data in all_results.items():
        if 'error' not in data and 'bw_analysis' in data:
            tm_stats = data['bw_analysis']['tm_statistics']
            tm_means = []
            tm_values = []

            for tm_num in range(1, 8):
                tm_name = f'TM{tm_num}'
                if tm_name in tm_stats:
                    mean_val = tm_stats[tm_name]['mean']
                    tm_values.append(f"{mean_val:.3f}")
                    tm_means.append(mean_val)
                else:
                    tm_values.append("N/A")

            tm_avg = f"{np.mean(tm_means):.3f}" if tm_means else "N/A"

            print(f"{receptor:<12} {tm_values[0]:>8} {tm_values[1]:>8} {tm_values[2]:>8} {tm_values[3]:>8} "
                  f"{tm_values[4]:>8} {tm_values[5]:>8} {tm_values[6]:>8} {tm_avg:>10}")

    print("="*100)

    # Key conserved positions summary
    print("\n" + "="*80)
    print("KEY CONSERVED POSITIONS (x.50) lDDT")
    print("="*80)
    print(f"{'Receptor':<12} {'1.50':>8} {'2.50':>8} {'3.50':>8} {'4.50':>8} {'5.50':>8} {'6.50':>8} {'7.50':>8}")
    print("-"*80)

    for receptor, data in all_results.items():
        if 'error' not in data and 'bw_analysis' in data:
            key_pos = data['bw_analysis']['key_positions']
            key_values = []

            for tm_num in range(1, 8):
                bw_key = f'{tm_num}.50'
                if bw_key in key_pos:
                    key_values.append(f"{key_pos[bw_key]:.3f}")
                else:
                    key_values.append("N/A")

            print(f"{receptor:<12} {key_values[0]:>8} {key_values[1]:>8} {key_values[2]:>8} {key_values[3]:>8} "
                  f"{key_values[4]:>8} {key_values[5]:>8} {key_values[6]:>8}")

    print("="*80)
    print("\nlDDT Quality Scale:")
    print("  Very good:  > 0.9")
    print("  Good:       > 0.7")
    print("  Acceptable: > 0.5")
    print("  Poor:       ≤ 0.5")
    print("\nKey Conserved Positions:")
    print("  x.50: Most conserved position in each TM helix")
    print("  1.50 (N-GN motif), 2.50 (LxxxD), 3.50 (DRY motif), etc.")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
