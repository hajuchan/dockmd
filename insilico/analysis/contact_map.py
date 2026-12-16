#!/usr/bin/env python3
"""
Calculate and Compare Contact Maps between Experimental and Predicted Structures

This script performs comprehensive contact map analysis:
1. Global contact map (entire protein C-alpha distances)
2. TM helix contact map (inter-helix interactions)
3. Binding site contact map (pocket residue interactions)
4. Contact map comparison metrics:
   - Contact overlap percentage
   - Jaccard index
   - Matthews Correlation Coefficient (MCC)
   - Precision, Recall, F1-score

Contact maps reveal the residue interaction network and provide insights into:
- Overall fold topology preservation
- Domain packing accuracy
- Long-range vs short-range interaction conservation

Usage:
    python calculate_contact_map.py

Output:
    - Contact map similarity metrics (JSON)
    - Contact matrices saved as numpy arrays
    - Visualization heatmaps (optional)

Author: Claude Code
"""

import json
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import rms
from Bio import pairwise2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Try to import matplotlib for visualization
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available, skipping visualizations")


# ============================================================================
# CONFIGURATION
# ============================================================================

RECEPTORS_CONFIG = {
    'OR51E2': {
        'exp_pdb': '/workspace/datasets/OR51E2/8f76.pdb',
        'pred_pdb': '/workspace/datasets/OR51E2/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'PPI',
        'class': 'I',
        # TM helix ranges (approximate, adjust based on actual structure)
        'tm_helices': {
            'TM1': (41, 65),
            'TM2': (79, 103),
            'TM3': (135, 159),
            'TM4': (178, 202),
            'TM5': (240, 264),
            'TM6': (295, 319),
            'TM7': (322, 346)
        }
    },
    'OR52cs': {
        'exp_pdb': '/workspace/datasets/OR52cs/8hti.pdb',
        'pred_pdb': '/workspace/datasets/OR52cs/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'R',
        'pred_chain': 'A',
        'ligand_resname': 'OCA',
        'class': 'I',
        'tm_helices': {
            'TM1': (44, 68),
            'TM2': (82, 106),
            'TM3': (138, 162),
            'TM4': (181, 205),
            'TM5': (243, 267),
            'TM6': (298, 322),
            'TM7': (322, 346)
        }
    },
    'consOR1': {
        'exp_pdb': '/workspace/datasets/consOR1/8UXY.pdb',
        'pred_pdb': '/workspace/datasets/consOR1/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'XUQ',
        'class': 'II',
        'tm_helices': {
            'TM1': (35, 59),
            'TM2': (73, 97),
            'TM3': (129, 153),
            'TM4': (169, 193),
            'TM5': (231, 255),
            'TM6': (283, 307),
            'TM7': (310, 334)
        }
    },
    'consOR2': {
        'exp_pdb': '/workspace/datasets/consOR2/8UY0.pdb',
        'pred_pdb': '/workspace/datasets/consOR2/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': '0WU',
        'class': 'II',
        'tm_helices': {
            'TM1': (33, 57),
            'TM2': (71, 95),
            'TM3': (130, 154),
            'TM4': (171, 195),
            'TM5': (232, 256),
            'TM6': (284, 308),
            'TM7': (311, 335)
        }
    },
    'consOR4': {
        'exp_pdb': '/workspace/datasets/consOR4/8UYQ.pdb',
        'pred_pdb': '/workspace/datasets/consOR4/holo_output/phase3_structure_fix/BEST_fixed.pdb',
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'XVT',
        'class': 'II',
        'tm_helices': {
            'TM1': (36, 60),
            'TM2': (74, 98),
            'TM3': (133, 157),
            'TM4': (174, 198),
            'TM5': (236, 260),
            'TM6': (289, 313),
            'TM7': (316, 340)
        }
    }
}


# ============================================================================
# SEQUENCE ALIGNMENT FUNCTIONS
# ============================================================================

def get_protein_sequence(pdb_file: str, chain: str = 'A') -> Tuple[str, List[int]]:
    """Extract protein sequence from PDB file"""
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
            sequence += 'X'
            resids.append(residue.resid)

    return sequence, resids


def calculate_sequence_offset(exp_pdb: str, pred_pdb: str, exp_chain: str = 'A', pred_chain: str = 'A') -> Tuple[int, List[Tuple[int, int]]]:
    """
    Calculate residue offset and matching residue pairs

    Returns:
        offset: median offset
        matching_pairs: list of (exp_resid, pred_resid) tuples
    """
    exp_seq, exp_resids = get_protein_sequence(exp_pdb, chain=exp_chain)
    pred_seq, pred_resids = get_protein_sequence(pred_pdb, chain=pred_chain)

    alignments = pairwise2.align.globalxx(exp_seq, pred_seq)

    if not alignments:
        return 0, []

    best_alignment = alignments[0]
    aligned_exp = best_alignment.seqA
    aligned_pred = best_alignment.seqB

    # Find matching residue pairs
    exp_pos = 0
    pred_pos = 0
    offsets = []
    matching_pairs = []

    for e, p in zip(aligned_exp, aligned_pred):
        if e != '-' and p != '-' and e == p:
            offsets.append(pred_resids[pred_pos] - exp_resids[exp_pos])
            matching_pairs.append((exp_resids[exp_pos], pred_resids[pred_pos]))

        if e != '-':
            exp_pos += 1
        if p != '-':
            pred_pos += 1

    offset = int(np.median(offsets)) if offsets else 0

    return offset, matching_pairs


# ============================================================================
# CONTACT MAP CALCULATION
# ============================================================================

def calculate_distance_matrix(pdb_file: str, chain: str = 'A', atom_type: str = 'CA') -> Tuple[np.ndarray, List[int]]:
    """
    Calculate pairwise distance matrix for specified atoms

    Args:
        pdb_file: Path to PDB file
        chain: Chain ID
        atom_type: Atom type ('CA' for C-alpha, 'CB' for C-beta)

    Returns:
        distance_matrix: NxN distance matrix (Å)
        resids: List of residue IDs
    """
    u = mda.Universe(pdb_file)

    # Select atoms
    if atom_type == 'CA':
        atoms = u.select_atoms(f'protein and name CA and segid {chain}')
    elif atom_type == 'CB':
        # For GLY, use CA instead of CB
        atoms = u.select_atoms(f'protein and (name CB or (resname GLY and name CA)) and segid {chain}')
    else:
        raise ValueError(f"Unsupported atom_type: {atom_type}")

    positions = atoms.positions
    resids = [atom.resid for atom in atoms]

    # Calculate pairwise distances
    n = len(positions)
    dist_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            dist = np.linalg.norm(positions[i] - positions[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist

    return dist_matrix, resids


def distance_to_contact_map(distance_matrix: np.ndarray, cutoff: float = 8.0,
                            min_sequence_separation: int = 4) -> np.ndarray:
    """
    Convert distance matrix to binary contact map

    Args:
        distance_matrix: NxN distance matrix
        cutoff: Distance cutoff for contacts (Å)
        min_sequence_separation: Minimum residue separation along sequence

    Returns:
        contact_map: Binary NxN array (1 = contact, 0 = no contact)
    """
    n = distance_matrix.shape[0]
    contact_map = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(i + min_sequence_separation, n):
            if distance_matrix[i, j] <= cutoff:
                contact_map[i, j] = 1
                contact_map[j, i] = 1

    return contact_map


def extract_matching_contact_map(contact_map: np.ndarray, resids: List[int],
                                 matching_pairs: List[Tuple[int, int]],
                                 reference: str = 'exp') -> np.ndarray:
    """
    Extract contact map for matching residues only

    Args:
        contact_map: Full contact map
        resids: List of residue IDs corresponding to contact map indices
        matching_pairs: List of (exp_resid, pred_resid) tuples
        reference: 'exp' or 'pred' - which residue IDs to use

    Returns:
        matched_contact_map: Contact map with only matching residues
    """
    # Create mapping from resid to index
    resid_to_idx = {rid: idx for idx, rid in enumerate(resids)}

    # Get list of matching resids
    if reference == 'exp':
        matching_resids = [pair[0] for pair in matching_pairs]
    else:
        matching_resids = [pair[1] for pair in matching_pairs]

    # Find indices of matching residues
    matching_indices = [resid_to_idx[rid] for rid in matching_resids if rid in resid_to_idx]

    # Extract submatrix
    n = len(matching_indices)
    matched_map = np.zeros((n, n), dtype=int)

    for i, idx_i in enumerate(matching_indices):
        for j, idx_j in enumerate(matching_indices):
            matched_map[i, j] = contact_map[idx_i, idx_j]

    return matched_map


# ============================================================================
# CONTACT MAP COMPARISON METRICS
# ============================================================================

def compare_contact_maps(exp_map: np.ndarray, pred_map: np.ndarray) -> Dict:
    """
    Calculate comprehensive comparison metrics between two contact maps

    Args:
        exp_map: Experimental contact map (binary)
        pred_map: Predicted contact map (binary)

    Returns:
        Dictionary with comparison metrics
    """
    # Flatten upper triangle (excluding diagonal)
    n = exp_map.shape[0]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)

    exp_flat = exp_map[mask]
    pred_flat = pred_map[mask]

    # Calculate confusion matrix elements
    tp = np.sum((exp_flat == 1) & (pred_flat == 1))  # True Positives
    tn = np.sum((exp_flat == 0) & (pred_flat == 0))  # True Negatives
    fp = np.sum((exp_flat == 0) & (pred_flat == 1))  # False Positives
    fn = np.sum((exp_flat == 1) & (pred_flat == 0))  # False Negatives

    # Calculate metrics
    total = tp + tn + fp + fn

    # Accuracy
    accuracy = (tp + tn) / total if total > 0 else 0.0

    # Precision (positive predictive value)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # Recall (sensitivity, true positive rate)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # Jaccard index (Intersection over Union)
    jaccard = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    # Matthews Correlation Coefficient (MCC)
    mcc_num = (tp * tn) - (fp * fn)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = mcc_num / mcc_den if mcc_den > 0 else 0.0

    # Contact overlap percentage (of experimental contacts)
    contact_overlap = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0

    # Number of contacts
    n_exp_contacts = int(tp + fn)
    n_pred_contacts = int(tp + fp)
    n_common_contacts = int(tp)

    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'jaccard_index': float(jaccard),
        'mcc': float(mcc),
        'contact_overlap_pct': float(contact_overlap),
        'n_exp_contacts': n_exp_contacts,
        'n_pred_contacts': n_pred_contacts,
        'n_common_contacts': n_common_contacts,
        'confusion_matrix': {
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn)
        }
    }


# ============================================================================
# SPECIALIZED CONTACT MAPS
# ============================================================================

def calculate_tm_helix_contacts(exp_map: np.ndarray, pred_map: np.ndarray,
                                exp_resids: List[int], pred_resids: List[int],
                                tm_helices: Dict, offset: int) -> Dict:
    """
    Calculate inter-TM helix contacts

    Args:
        exp_map: Experimental contact map
        pred_map: Predicted contact map
        exp_resids: Experimental residue IDs
        pred_resids: Predicted residue IDs
        tm_helices: Dictionary of TM helix ranges
        offset: Residue offset

    Returns:
        Dictionary with TM-TM contact statistics
    """
    results = {}

    # Create residue-to-index mappings
    exp_resid_to_idx = {rid: idx for idx, rid in enumerate(exp_resids)}
    pred_resid_to_idx = {rid: idx for idx, rid in enumerate(pred_resids)}

    tm_names = list(tm_helices.keys())

    for i, tm1_name in enumerate(tm_names):
        for tm2_name in tm_names[i+1:]:
            tm1_range = tm_helices[tm1_name]
            tm2_range = tm_helices[tm2_name]

            # Get residues in each TM helix (experimental)
            tm1_exp_resids = list(range(tm1_range[0], tm1_range[1] + 1))
            tm2_exp_resids = list(range(tm2_range[0], tm2_range[1] + 1))

            # Get residues in each TM helix (predicted, with offset)
            tm1_pred_resids = [r + offset for r in tm1_exp_resids]
            tm2_pred_resids = [r + offset for r in tm2_exp_resids]

            # Count contacts in experimental structure
            exp_contacts = 0
            for r1 in tm1_exp_resids:
                if r1 not in exp_resid_to_idx:
                    continue
                for r2 in tm2_exp_resids:
                    if r2 not in exp_resid_to_idx:
                        continue
                    idx1 = exp_resid_to_idx[r1]
                    idx2 = exp_resid_to_idx[r2]
                    if exp_map[idx1, idx2] == 1:
                        exp_contacts += 1

            # Count contacts in predicted structure
            pred_contacts = 0
            for r1 in tm1_pred_resids:
                if r1 not in pred_resid_to_idx:
                    continue
                for r2 in tm2_pred_resids:
                    if r2 not in pred_resid_to_idx:
                        continue
                    idx1 = pred_resid_to_idx[r1]
                    idx2 = pred_resid_to_idx[r2]
                    if pred_map[idx1, idx2] == 1:
                        pred_contacts += 1

            pair_name = f"{tm1_name}-{tm2_name}"
            results[pair_name] = {
                'exp_contacts': exp_contacts,
                'pred_contacts': pred_contacts,
                'difference': pred_contacts - exp_contacts
            }

    return results


def calculate_binding_site_contact_map(pdb_file: str, chain: str, ligand_resname: str,
                                       cutoff_ligand: float = 5.0, cutoff_contact: float = 8.0) -> Tuple[np.ndarray, List[int]]:
    """
    Calculate contact map for binding site residues only

    Args:
        pdb_file: Path to PDB file
        chain: Chain ID
        ligand_resname: Ligand residue name
        cutoff_ligand: Distance cutoff for defining binding site (Å)
        cutoff_contact: Distance cutoff for contacts (Å)

    Returns:
        contact_map: Binary contact map for binding site
        binding_site_resids: List of binding site residue IDs
    """
    u = mda.Universe(pdb_file)

    # Get ligand and protein
    try:
        ligand = u.select_atoms(f'resname {ligand_resname}')
        protein = u.select_atoms(f'protein and segid {chain}')
    except:
        return np.array([]), []

    if len(ligand) == 0:
        return np.array([]), []

    # Find binding site residues
    binding_site_resids = []
    for residue in protein.residues:
        min_dist = min([np.linalg.norm(atom.position - lig_atom.position)
                       for atom in residue.atoms
                       for lig_atom in ligand])
        if min_dist <= cutoff_ligand:
            binding_site_resids.append(residue.resid)

    if len(binding_site_resids) < 2:
        return np.array([]), []

    # Get C-alpha positions for binding site residues
    ca_atoms = []
    for resid in binding_site_resids:
        ca = u.select_atoms(f'name CA and resid {resid} and segid {chain}')
        if len(ca) == 1:
            ca_atoms.append(ca[0])

    if len(ca_atoms) < 2:
        return np.array([]), []

    # Calculate distance matrix
    positions = np.array([atom.position for atom in ca_atoms])
    resids = [atom.resid for atom in ca_atoms]

    n = len(positions)
    dist_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            dist = np.linalg.norm(positions[i] - positions[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist

    # Convert to contact map
    contact_map = (dist_matrix <= cutoff_contact).astype(int)
    # Remove diagonal
    np.fill_diagonal(contact_map, 0)

    return contact_map, resids


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_contact_maps(exp_map: np.ndarray, pred_map: np.ndarray,
                          output_prefix: str, title: str = "Contact Map Comparison"):
    """
    Create visualization of experimental, predicted, and difference contact maps

    Args:
        exp_map: Experimental contact map
        pred_map: Predicted contact map
        output_prefix: Prefix for output files
        title: Plot title
    """
    if not MATPLOTLIB_AVAILABLE:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Experimental
    im1 = axes[0].imshow(exp_map, cmap='Blues', interpolation='nearest', vmin=0, vmax=1)
    axes[0].set_title('Experimental', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Residue Index')
    axes[0].set_ylabel('Residue Index')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Predicted
    im2 = axes[1].imshow(pred_map, cmap='Blues', interpolation='nearest', vmin=0, vmax=1)
    axes[1].set_title('Predicted', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Residue Index')
    axes[1].set_ylabel('Residue Index')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Difference (Predicted - Experimental)
    diff_map = pred_map.astype(float) - exp_map.astype(float)
    im3 = axes[2].imshow(diff_map, cmap='RdBu_r', interpolation='nearest', vmin=-1, vmax=1)
    axes[2].set_title('Difference (Pred - Exp)', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Residue Index')
    axes[2].set_ylabel('Residue Index')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04,
                label='Red: Missing contacts, Blue: Extra contacts')

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    output_file = f"{output_prefix}_contact_map.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"    Saved visualization: {output_file}")


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def analyze_contact_maps(receptor_name: str, config: Dict) -> Dict:
    """
    Comprehensive contact map analysis for a receptor

    Args:
        receptor_name: Name of receptor
        config: Configuration dictionary

    Returns:
        Dictionary with all contact map results
    """
    print(f"\n{'='*80}")
    print(f"CONTACT MAP ANALYSIS: {receptor_name}")
    print(f"{'='*80}\n")

    exp_pdb = config['exp_pdb']
    pred_pdb = config['pred_pdb']
    exp_chain = config.get('exp_chain', 'A')
    pred_chain = config.get('pred_chain', 'A')

    results = {
        'receptor': receptor_name,
        'exp_pdb': exp_pdb,
        'pred_pdb': pred_pdb
    }

    # Step 1: Calculate sequence offset
    print("  [1/5] Calculating sequence offset...")
    offset, matching_pairs = calculate_sequence_offset(exp_pdb, pred_pdb, exp_chain, pred_chain)
    print(f"        Offset: {offset:+d}, Matching residues: {len(matching_pairs)}\n")

    results['offset'] = offset
    results['n_matching_residues'] = len(matching_pairs)

    # Step 2: Global contact map
    print("  [2/5] Calculating global contact maps...")

    # Calculate distance matrices
    exp_dist, exp_resids = calculate_distance_matrix(exp_pdb, exp_chain, 'CA')
    pred_dist, pred_resids = calculate_distance_matrix(pred_pdb, pred_chain, 'CA')

    # Convert to contact maps (8Å cutoff)
    exp_contact = distance_to_contact_map(exp_dist, cutoff=8.0, min_sequence_separation=4)
    pred_contact = distance_to_contact_map(pred_dist, cutoff=8.0, min_sequence_separation=4)

    # Extract matching residues
    exp_matched = extract_matching_contact_map(exp_contact, exp_resids, matching_pairs, 'exp')
    pred_matched = extract_matching_contact_map(pred_contact, pred_resids, matching_pairs, 'pred')

    print(f"        Exp contact map: {exp_matched.shape[0]}×{exp_matched.shape[0]}")
    print(f"        Pred contact map: {pred_matched.shape[0]}×{pred_matched.shape[0]}")

    # Compare contact maps
    global_metrics = compare_contact_maps(exp_matched, pred_matched)
    results['global_contact_map'] = global_metrics

    print(f"        Jaccard index: {global_metrics['jaccard_index']:.3f}")
    print(f"        MCC: {global_metrics['mcc']:.3f}")
    print(f"        F1-score: {global_metrics['f1_score']:.3f}")
    print(f"        Contact overlap: {global_metrics['contact_overlap_pct']:.1f}%\n")

    # Step 3: TM helix contacts
    print("  [3/5] Analyzing TM helix contacts...")
    if 'tm_helices' in config:
        tm_contacts = calculate_tm_helix_contacts(
            exp_contact, pred_contact, exp_resids, pred_resids,
            config['tm_helices'], offset
        )
        results['tm_helix_contacts'] = tm_contacts

        # Print summary
        for pair_name, pair_data in tm_contacts.items():
            print(f"        {pair_name}: Exp={pair_data['exp_contacts']}, "
                  f"Pred={pair_data['pred_contacts']}, Δ={pair_data['difference']:+d}")
        print()
    else:
        print("        Skipping (TM helix ranges not defined)\n")

    # Step 4: Binding site contact map
    print("  [4/5] Calculating binding site contact maps...")
    ligand = config.get('ligand_resname')

    if ligand:
        exp_bs_map, exp_bs_resids = calculate_binding_site_contact_map(
            exp_pdb, exp_chain, ligand, cutoff_ligand=5.0, cutoff_contact=8.0
        )

        # For predicted structure, adjust ligand selection
        pred_lig = ligand if ligand != 'LIG' else ligand
        pred_bs_map, pred_bs_resids = calculate_binding_site_contact_map(
            pred_pdb, pred_chain, pred_lig, cutoff_ligand=5.0, cutoff_contact=8.0
        )

        if len(exp_bs_resids) > 1 and len(pred_bs_resids) > 1:
            # Match binding site residues using offset
            exp_bs_set = set(exp_bs_resids)
            pred_bs_expected = set(r + offset for r in exp_bs_resids)
            pred_bs_set = set(pred_bs_resids)

            common_bs_exp = sorted(list(exp_bs_set & set(r for r in exp_bs_resids if r + offset in pred_bs_set)))
            common_bs_pred = [r + offset for r in common_bs_exp]

            if len(common_bs_exp) > 1:
                # Extract matched binding site contact maps
                exp_bs_idx_map = {rid: idx for idx, rid in enumerate(exp_bs_resids)}
                pred_bs_idx_map = {rid: idx for idx, rid in enumerate(pred_bs_resids)}

                exp_bs_indices = [exp_bs_idx_map[r] for r in common_bs_exp if r in exp_bs_idx_map]
                pred_bs_indices = [pred_bs_idx_map[r] for r in common_bs_pred if r in pred_bs_idx_map]

                if len(exp_bs_indices) > 1 and len(pred_bs_indices) > 1:
                    n = len(exp_bs_indices)
                    exp_bs_matched = np.zeros((n, n), dtype=int)
                    pred_bs_matched = np.zeros((n, n), dtype=int)

                    for i, idx_i in enumerate(exp_bs_indices):
                        for j, idx_j in enumerate(exp_bs_indices):
                            exp_bs_matched[i, j] = exp_bs_map[idx_i, idx_j]

                    for i, idx_i in enumerate(pred_bs_indices):
                        for j, idx_j in enumerate(pred_bs_indices):
                            pred_bs_matched[i, j] = pred_bs_map[idx_i, idx_j]

                    bs_metrics = compare_contact_maps(exp_bs_matched, pred_bs_matched)
                    results['binding_site_contact_map'] = bs_metrics

                    print(f"        Binding site residues: {len(common_bs_exp)}")
                    print(f"        Jaccard index: {bs_metrics['jaccard_index']:.3f}")
                    print(f"        Contact overlap: {bs_metrics['contact_overlap_pct']:.1f}%\n")
                else:
                    print(f"        Too few common binding site residues\n")
                    results['binding_site_contact_map'] = {'error': 'Too few common residues'}
            else:
                print(f"        Too few common binding site residues\n")
                results['binding_site_contact_map'] = {'error': 'Too few common residues'}
        else:
            print(f"        Binding site not found or too small\n")
            results['binding_site_contact_map'] = {'error': 'Binding site not found'}
    else:
        print(f"        Skipping (no ligand specified)\n")

    # Step 5: Visualization
    print("  [5/5] Creating visualizations...")
    if MATPLOTLIB_AVAILABLE:
        output_dir = Path('/workspace/datasets/results/contact_maps')
        output_dir.mkdir(parents=True, exist_ok=True)

        output_prefix = output_dir / receptor_name
        visualize_contact_maps(
            exp_matched, pred_matched,
            str(output_prefix),
            f"{receptor_name} - Global Contact Map (C-alpha, 8Å cutoff)"
        )
    else:
        print("        Skipping (matplotlib not available)\n")

    # Save contact map matrices for visualization
    output_dir = Path('/workspace/datasets/results/contact_maps')
    output_dir.mkdir(parents=True, exist_ok=True)

    contact_map_data = {
        'receptor': receptor_name,
        'exp_contact_map': exp_matched.tolist(),
        'pred_contact_map': pred_matched.tolist(),
        'difference_map': (pred_matched.astype(int) - exp_matched.astype(int)).tolist(),
        'residue_indices': list(range(len(exp_matched))),
        'n_residues': len(exp_matched),
        'contact_cutoff': 8.0,
        'min_sequence_separation': 4,
        'metrics': global_metrics
    }

    contact_map_json = output_dir / f"{receptor_name}_contact_map_data.json"
    with open(contact_map_json, 'w') as f:
        json.dump(contact_map_data, f, indent=2)

    print(f"    Saved contact map data: {contact_map_json}")

    print()

    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*80)
    print("CONTACT MAP ANALYSIS FOR ALL OLFACTORY RECEPTORS")
    print("="*80)

    all_results = {}

    for receptor_name, config in RECEPTORS_CONFIG.items():
        try:
            result = analyze_contact_maps(receptor_name, config)
            all_results[receptor_name] = result
        except Exception as e:
            print(f"\n❌ Error processing {receptor_name}: {e}\n")
            import traceback
            traceback.print_exc()
            all_results[receptor_name] = {'error': str(e)}

    # Summary table
    print("\n" + "="*80)
    print("SUMMARY: CONTACT MAP METRICS")
    print("="*80 + "\n")

    print(f"{'Receptor':<12} {'N_residues':<12} {'Jaccard':<10} {'MCC':<10} {'F1':<10} {'Contact Overlap':<16}")
    print("-" * 80)

    for receptor, data in all_results.items():
        if 'error' not in data and 'global_contact_map' in data:
            n_res = data.get('n_matching_residues', 0)
            gcm = data['global_contact_map']
            jaccard = f"{gcm['jaccard_index']:.3f}"
            mcc = f"{gcm['mcc']:.3f}"
            f1 = f"{gcm['f1_score']:.3f}"
            overlap = f"{gcm['contact_overlap_pct']:.1f}%"

            print(f"{receptor:<12} {n_res:<12} {jaccard:<10} {mcc:<10} {f1:<10} {overlap:<16}")

    # Save results
    output_file = '/workspace/datasets/results/contact_map_analysis.json'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n✅ Results saved to: {output_file}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
