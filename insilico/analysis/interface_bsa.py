#!/usr/bin/env python3
"""
Calculate Interface Buried Surface Area (BSA) for GPCR complexes

Supports two analysis modes:
1. G-protein mode: GPCR-G protein interface BSA
2. Ligand mode: Ligand-receptor interface BSA

Compares predicted vs experimental structures

Usage (G-protein mode):
python /workspace/code/holo_alternative/calculate_interface_bsa.py \
  --mode gprotein \
  --multi-or \
  --or-list OR51E2 OR52cs consOR1 consOR2 consOR4 \
  --output /workspace/results \
  --plot

Usage (Ligand mode):
python /workspace/code/holo_alternative/calculate_interface_bsa.py \
  --mode ligand \
  --multi-or \
  --or-list OR51E2 OR52cs consOR1 consOR2 consOR4 \
  --output /workspace/results \
  --plot
"""

import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import MDAnalysis as mda
    from MDAnalysis.analysis import distances
    from MDAnalysis.analysis.contacts import Contacts
    from MDAnalysis.analysis import rms
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install: pip install MDAnalysis")
    exit(1)

try:
    import freesasa
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install: pip install freesasa")
    exit(1)

try:
    from Bio import pairwise2
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install: pip install biopython")
    exit(1)


def get_protein_sequence(pdb_file: str, chain: str = 'A') -> Tuple[str, List[int]]:
    """
    Extract protein sequence and residue IDs from PDB file

    Returns:
        Tuple of (sequence string, list of residue IDs)
    """
    aa_codes = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }

    u = mda.Universe(pdb_file)
    protein = u.select_atoms(f'protein and segid {chain}')

    residues = {}
    for atom in protein:
        if atom.resid not in residues:
            residues[atom.resid] = atom.resname

    sequence = ""
    resids = []
    for resid in sorted(residues.keys()):
        resname = residues[resid]
        if resname in aa_codes:
            sequence += aa_codes[resname]
            resids.append(resid)
        else:
            sequence += 'X'  # Unknown residue
            resids.append(resid)

    return sequence, resids


def align_structures(exp_pdb: str, pred_pdb: str, exp_chain: str = 'A', pred_chain: str = 'A') -> Tuple[mda.Universe, mda.Universe, float]:
    """
    Align predicted structure to experimental structure using sequence alignment and Kabsch algorithm

    Returns:
        Tuple of (experimental universe, aligned predicted universe, RMSD)
    """
    exp = mda.Universe(exp_pdb)
    pred = mda.Universe(pred_pdb)

    # Get sequences to find common region
    exp_seq, exp_resids = get_protein_sequence(exp_pdb, chain=exp_chain)
    pred_seq, pred_resids = get_protein_sequence(pred_pdb, chain=pred_chain)

    print(f"  Exp sequence length: {len(exp_seq)} residues")
    print(f"  Pred sequence length: {len(pred_seq)} residues")

    # Perform sequence alignment to find matching residues
    alignments = pairwise2.align.globalxx(exp_seq, pred_seq)
    if len(alignments) == 0:
        raise ValueError("No sequence alignment found")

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

    print(f"  Matching residues: {len(matching_exp_resids)}")

    if len(matching_exp_resids) < 10:
        raise ValueError(f"Too few matching residues: {len(matching_exp_resids)}")

    # Build selection for matching C-alpha atoms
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

    print(f"  Alignment RMSD: {rmsd:.2f} Å")

    return exp, pred, rmsd


def calculate_sasa(universe: mda.Universe, selection: str) -> float:
    """
    Calculate Solvent Accessible Surface Area using FreeSASA

    Args:
        universe: MDAnalysis Universe
        selection: Atom selection string

    Returns:
        SASA in Ų
    """
    import tempfile
    import os

    atoms = universe.select_atoms(selection)

    if len(atoms) == 0:
        return 0.0

    # Write atoms to temporary PDB file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp:
        tmp_path = tmp.name
        for atom in atoms:
            # PDB format: ATOM, serial, name, resname, chain, resid, x, y, z, occupancy, tempfactor, element
            pdb_line = f"ATOM  {atom.index:5d}  {atom.name:<4s}{atom.resname:>3s} {atom.segid:1s}{atom.resid:4d}    {atom.position[0]:8.3f}{atom.position[1]:8.3f}{atom.position[2]:8.3f}  1.00  0.00          {atom.name[0]:>2s}\n"
            tmp.write(pdb_line)
        tmp.write("END\n")

    # Calculate SASA using FreeSASA
    try:
        structure = freesasa.Structure(tmp_path)
        result = freesasa.calc(structure)
        sasa = result.totalArea()
    except Exception as e:
        print(f"  Warning: FreeSASA calculation failed: {e}")
        sasa = 0.0
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return sasa


def find_ligand(universe: mda.Universe, gpcr_chain: str):
    """
    Find ligand atoms in the structure

    Looks for HETATM records that are not water, ions, or standard residues
    and are close to the GPCR chain

    Prioritizes 'LIG' resname for predicted structures, excludes 'UNK'

    Args:
        universe: MDAnalysis Universe
        gpcr_chain: GPCR chain ID

    Returns:
        Ligand AtomGroup or None
    """
    from typing import Optional

    # Common non-ligand residues to exclude
    exclude_resnames = [
        'HOH', 'WAT', 'TIP', 'TIP3',  # Water
        'NA', 'CL', 'K', 'MG', 'CA', 'ZN', 'MN', 'FE',  # Ions
        'SO4', 'PO4', 'GOL', 'EDO', 'PEG',  # Common crystallization additives
        'UNK',  # Unknown residues - often not the actual ligand
    ]

    try:
        # First priority: Look for 'LIG' resname (common in predicted structures)
        try:
            lig_selection = universe.select_atoms("resname LIG")
            if len(lig_selection) > 0:
                print(f"  Found ligand: LIG (resid {lig_selection[0].resid}, {len(lig_selection)} atoms)")
                return lig_selection
        except:
            pass

        # Try to select HETATM records (excluding common non-ligands)
        hetatm = universe.select_atoms("not (protein or resname " + " ".join(exclude_resnames) + ")")

        if len(hetatm) == 0:
            print("  ⚠️  No ligand found (no HETATM records)")
            return None

        # Find ligand closest to GPCR
        gpcr = universe.select_atoms(f"protein and chainID {gpcr_chain}")

        if len(gpcr) == 0:
            print(f"  ⚠️  GPCR chain {gpcr_chain} not found")
            return None

        # Group by residue and find closest to GPCR
        ligand_residues = {}
        for atom in hetatm:
            key = (atom.resname, atom.resid, atom.segid)
            if key not in ligand_residues:
                ligand_residues[key] = []
            ligand_residues[key].append(atom.index)

        # Find the residue with closest atom to GPCR
        min_dist = float('inf')
        closest_ligand_indices = None
        closest_resname = None

        for reskey, atom_indices in ligand_residues.items():
            resname, resid, segid = reskey
            lig_atoms = universe.atoms[atom_indices]
            dist_array = distances.distance_array(lig_atoms.positions, gpcr.positions)
            min_d = np.min(dist_array)

            if min_d < min_dist:
                min_dist = min_d
                closest_ligand_indices = atom_indices
                closest_resname = resname

        if closest_ligand_indices is None:
            print("  ⚠️  No ligand close to GPCR found")
            return None

        ligand = universe.atoms[closest_ligand_indices]
        print(f"  Found ligand: {ligand[0].resname} (resid {ligand[0].resid}, {len(ligand)} atoms, min dist to GPCR: {min_dist:.1f} Å)")

        return ligand

    except Exception as e:
        print(f"  ⚠️  Error finding ligand: {e}")
        return None


def calculate_ligand_receptor_bsa(pdb_file: Path, gpcr_chain: str, ligand_resname: str = None,
                                   is_predicted: bool = False) -> Dict:
    """
    Calculate buried surface area between ligand and receptor

    BSA = SASA(ligand) + SASA(receptor) - SASA(complex)

    Args:
        pdb_file: Path to PDB file
        gpcr_chain: GPCR chain ID
        ligand_resname: Optional ligand residue name for explicit selection
        is_predicted: If True, also search for 'LIG' resname (for predicted structures)

    Returns:
        Dictionary with BSA results or None if failed
    """
    print(f"\nAnalyzing: {pdb_file.name}")

    try:
        u = mda.Universe(str(pdb_file))
    except Exception as e:
        print(f"  ERROR loading PDB: {e}")
        return None

    # Find ligand - use explicit resname if provided (comparing_exp_pred.py approach)
    if ligand_resname:
        try:
            if is_predicted:
                # For predicted structures, look for both the experimental ligand name and 'LIG'
                ligand = u.select_atoms(f'(resname {ligand_resname} or resname LIG) and not name H*')
            else:
                # For experimental structures, use the specific ligand name
                ligand = u.select_atoms(f'resname {ligand_resname} and not name H*')

            if len(ligand) == 0:
                print(f"  ⚠️  Ligand {ligand_resname} not found, falling back to auto-detection")
                ligand = find_ligand(u, gpcr_chain)
            else:
                print(f"  Found ligand: {ligand[0].resname} (resid {ligand[0].resid}, {len(ligand)} heavy atoms)")
        except Exception as e:
            print(f"  ⚠️  Error selecting ligand {ligand_resname}: {e}")
            ligand = find_ligand(u, gpcr_chain)
    else:
        # Fallback to auto-detection
        ligand = find_ligand(u, gpcr_chain)

    if ligand is None:
        return None

    # Get GPCR
    gpcr = u.select_atoms(f"protein and chainID {gpcr_chain}")
    if len(gpcr) == 0:
        print(f"  ERROR: GPCR chain {gpcr_chain} not found")
        return None

    print(f"  GPCR chain {gpcr_chain}: {len(gpcr)} atoms")

    # Calculate SASA
    print("  Calculating SASA...")

    # Create selections for SASA calculation
    ligand_indices = " ".join(str(i) for i in ligand.indices)
    gpcr_indices = " ".join(str(i) for i in gpcr.indices)

    sasa_ligand = calculate_sasa(u, f"index {ligand_indices}")
    sasa_gpcr = calculate_sasa(u, f"index {gpcr_indices}")
    sasa_complex = calculate_sasa(u, f"index {ligand_indices} {gpcr_indices}")

    # Buried Surface Area
    bsa = sasa_ligand + sasa_gpcr - sasa_complex

    # Calculate interface contacts
    cutoff = 4.5  # Interface cutoff in Angstroms
    dist_array = distances.distance_array(ligand.positions, gpcr.positions)
    contacts_mask = dist_array < cutoff
    contact_indices = np.argwhere(contacts_mask)
    n_contacts = len(contact_indices)

    # Find contacting residues
    contacting_residues = set()
    for lig_idx, gpcr_idx in contact_indices[:100]:  # Limit to first 100
        gpcr_atom = gpcr[gpcr_idx]
        contacting_residues.add((int(gpcr_atom.resid), str(gpcr_atom.resname)))

    print(f"  SASA ligand: {sasa_ligand:.1f} Ų")
    print(f"  SASA GPCR: {sasa_gpcr:.1f} Ų")
    print(f"  SASA complex: {sasa_complex:.1f} Ų")
    print(f"  Interface BSA: {bsa:.1f} Ų")
    print(f"  Interface contacts: {n_contacts}")
    print(f"  Contacting residues: {len(contacting_residues)}")

    return {
        'pdb_file': str(pdb_file),
        'ligand_resname': str(ligand[0].resname),
        'ligand_natoms': len(ligand),
        'gpcr_chain': gpcr_chain,
        'gpcr_natoms': len(gpcr),
        'sasa_ligand': float(sasa_ligand),
        'sasa_gpcr': float(sasa_gpcr),
        'sasa_complex': float(sasa_complex),
        'buried_surface_area': float(bsa),
        'n_interface_contacts': int(n_contacts),
        'n_contacting_residues': len(contacting_residues),
        'contacting_residues': sorted(list(contacting_residues))
    }


def calculate_interface_bsa(pdb_file: Path, chain1: str, chain2: str) -> Dict:
    """
    Calculate buried surface area at protein-protein interface

    BSA = SASA(chain1) + SASA(chain2) - SASA(complex)

    Args:
        pdb_file: Path to PDB file
        chain1: First chain ID (e.g., GPCR)
        chain2: Second chain ID (e.g., G-protein)

    Returns:
        Dictionary with BSA data
    """
    print(f"\nProcessing: {pdb_file.name}")
    print(f"  Chains: {chain1} (GPCR) - {chain2} (G-protein)")

    u = mda.Universe(str(pdb_file))

    # Select chains (try both chainID and segid)
    chain1_atoms = u.select_atoms(f"protein and chainID {chain1}")
    if len(chain1_atoms) == 0:
        chain1_atoms = u.select_atoms(f"protein and segid {chain1}")

    chain2_atoms = u.select_atoms(f"protein and chainID {chain2}")
    if len(chain2_atoms) == 0:
        chain2_atoms = u.select_atoms(f"protein and segid {chain2}")

    if len(chain1_atoms) == 0 or len(chain2_atoms) == 0:
        print(f"  ERROR: Could not find chains {chain1} or {chain2}")
        return None

    print(f"  Chain {chain1}: {len(chain1_atoms)} atoms")
    print(f"  Chain {chain2}: {len(chain2_atoms)} atoms")

    # Calculate SASA for isolated chains and complex
    # Note: This is simplified - for accurate SASA use FreeSASA
    sasa_chain1 = calculate_sasa(u, f"protein and chainID {chain1}")
    sasa_chain2 = calculate_sasa(u, f"protein and chainID {chain2}")
    sasa_complex = calculate_sasa(u, f"protein and (chainID {chain1} or chainID {chain2})")

    # Buried Surface Area
    bsa = sasa_chain1 + sasa_chain2 - sasa_complex

    # Calculate interface contacts efficiently using vectorized distance calculation
    cutoff = 4.5  # Interface cutoff in Angstroms

    # Calculate all pairwise distances at once
    dist_array = distances.distance_array(chain1_atoms.positions, chain2_atoms.positions)

    # Find contacts below cutoff
    contacts_mask = dist_array < cutoff
    contact_indices = np.argwhere(contacts_mask)

    n_contacts = len(contact_indices)

    # Store first 10 contacts for reference
    contact_pairs = []
    for idx1, idx2 in contact_indices[:10]:
        atom1 = chain1_atoms[idx1]
        atom2 = chain2_atoms[idx2]
        contact_pairs.append({
            'chain1_res': int(atom1.resid),
            'chain1_resname': str(atom1.resname),
            'chain2_res': int(atom2.resid),
            'chain2_resname': str(atom2.resname),
            'distance': float(dist_array[idx1, idx2])
        })

    print(f"  SASA chain {chain1}: {sasa_chain1:.1f} Ų")
    print(f"  SASA chain {chain2}: {sasa_chain2:.1f} Ų")
    print(f"  SASA complex: {sasa_complex:.1f} Ų")
    print(f"  Interface BSA: {bsa:.1f} Ų")
    print(f"  Interface contacts: {n_contacts}")

    return {
        'pdb_file': str(pdb_file),
        'chain1': chain1,
        'chain2': chain2,
        'sasa_chain1': float(sasa_chain1),
        'sasa_chain2': float(sasa_chain2),
        'sasa_complex': float(sasa_complex),
        'buried_surface_area': float(bsa),
        'n_interface_contacts': int(n_contacts),
        'contact_pairs_sample': contact_pairs[:10]  # First 10 for reference
    }


def compare_structures(predicted_bsa: Dict, experimental_bsa: Dict) -> Dict:
    """Compare BSA between predicted and experimental structures"""

    if predicted_bsa is None or experimental_bsa is None:
        return None

    bsa_diff = predicted_bsa['buried_surface_area'] - experimental_bsa['buried_surface_area']
    bsa_ratio = predicted_bsa['buried_surface_area'] / experimental_bsa['buried_surface_area']

    contact_diff = predicted_bsa['n_interface_contacts'] - experimental_bsa['n_interface_contacts']

    comparison = {
        'predicted_bsa': predicted_bsa['buried_surface_area'],
        'experimental_bsa': experimental_bsa['buried_surface_area'],
        'bsa_difference': float(bsa_diff),
        'bsa_ratio': float(bsa_ratio),
        'predicted_contacts': predicted_bsa['n_interface_contacts'],
        'experimental_contacts': experimental_bsa['n_interface_contacts'],
        'contact_difference': contact_diff
    }

    print("\n" + "="*70)
    print("COMPARISON: Predicted vs Experimental")
    print("="*70)
    print(f"Predicted BSA:     {predicted_bsa['buried_surface_area']:7.1f} Ų")
    print(f"Experimental BSA:  {experimental_bsa['buried_surface_area']:7.1f} Ų")
    print(f"Difference:        {bsa_diff:7.1f} Ų ({100*bsa_diff/experimental_bsa['buried_surface_area']:+.1f}%)")
    print(f"Ratio (pred/exp):  {bsa_ratio:7.3f}")
    print(f"\nPredicted contacts:    {predicted_bsa['n_interface_contacts']}")
    print(f"Experimental contacts: {experimental_bsa['n_interface_contacts']}")
    print(f"Difference:            {contact_diff:+d}")
    print("="*70)

    return comparison


def plot_bsa_comparison(results: Dict, output_path: Path):
    """Plot BSA comparison between predicted and experimental"""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: BSA comparison
    ax = axes[0]
    categories = ['Predicted', 'Experimental']
    bsa_values = [
        results['predicted']['buried_surface_area'],
        results['experimental']['buried_surface_area']
    ]

    colors = ['#3498db', '#e74c3c']
    bars = ax.bar(categories, bsa_values, color=colors, edgecolor='black', linewidth=2, alpha=0.7)

    # Add value labels on bars
    for bar, val in zip(bars, bsa_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.0f} Ų',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylabel('Buried Surface Area (Ų)', fontsize=13, fontweight='bold')
    ax.set_title('Interface BSA: Predicted vs Experimental', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Plot 2: Contact count comparison
    ax = axes[1]
    contact_values = [
        results['predicted']['n_interface_contacts'],
        results['experimental']['n_interface_contacts']
    ]

    bars = ax.bar(categories, contact_values, color=colors, edgecolor='black', linewidth=2, alpha=0.7)

    # Add value labels on bars
    for bar, val in zip(bars, contact_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val}',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylabel('Number of Interface Contacts', fontsize=13, fontweight='bold')
    ax.set_title('Interface Contacts: Predicted vs Experimental', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Comparison plot saved: {output_path}")


def find_or_structures(dataset_root: Path, or_name: str):
    """Find predicted and experimental structures for an OR"""
    or_dir = dataset_root / or_name

    # Configuration based on comparing_exp_pred.py and interface contact analysis
    config = {
        'OR51E2': {'exp_pdb': '8f76.pdb', 'exp_gpcr_chain': 'A', 'exp_gprotein_chain': 'X', 'pred_gpcr_chain': 'A', 'ligand_resname': 'PPI'},
        'OR52cs': {'exp_pdb': '8hti.pdb', 'exp_gpcr_chain': 'R', 'exp_gprotein_chain': 'A', 'pred_gpcr_chain': 'A', 'ligand_resname': 'OCA'},  # G-protein is chain A!
        'consOR1': {'exp_pdb': '8UXY.pdb', 'exp_gpcr_chain': 'A', 'exp_gprotein_chain': 'X', 'pred_gpcr_chain': 'A', 'ligand_resname': 'XUQ'},
        'consOR2': {'exp_pdb': '8UY0.pdb', 'exp_gpcr_chain': 'A', 'exp_gprotein_chain': 'X', 'pred_gpcr_chain': 'A', 'ligand_resname': '0WU'},
        'consOR4': {'exp_pdb': '8UYQ.pdb', 'exp_gpcr_chain': 'A', 'exp_gprotein_chain': 'X', 'pred_gpcr_chain': 'A', 'ligand_resname': 'XVT'}
    }

    # Find predicted structure
    predicted = or_dir / "holo_output" / "phase3_structure_fix" / "BEST_fixed.pdb"
    if not predicted.exists():
        predicted = or_dir / "holo_output" / "phase1_cofolding" / "boltz2" / "boltz2_best.pdb"

    # Find experimental structure using config
    or_config = config.get(or_name, {})
    if 'exp_pdb' in or_config:
        experimental = or_dir / or_config['exp_pdb']
    else:
        # Fallback to finding any PDB file
        experimental = None
        for pdb_file in or_dir.glob("*.pdb"):
            if not any(x in str(pdb_file) for x in ['holo', 'output', 'phase', 'results']):
                experimental = pdb_file
                break

    # Return structure paths and chain info
    return predicted, experimental, or_config


def calculate_multi_or_bsa(dataset_root: Path, or_list: list,
                           pred_gpcr: str, pred_gprotein: str,
                           exp_gpcr: str, exp_gprotein: str,
                           do_alignment: bool = True) -> dict:
    """Calculate BSA for multiple ORs with optional alignment"""
    results = {'ors': {}}

    for or_name in or_list:
        print(f"\n{'='*70}")
        print(f"Processing: {or_name}")
        print(f"{'='*70}")

        pred_pdb, exp_pdb, or_config = find_or_structures(dataset_root, or_name)

        if not pred_pdb or not pred_pdb.exists():
            print(f"  ⚠️  Predicted structure not found")
            continue
        if not exp_pdb or not exp_pdb.exists():
            print(f"  ⚠️  Experimental structure not found")
            continue

        # Use OR-specific chains if available in config
        exp_gpcr_chain = or_config.get('exp_gpcr_chain', exp_gpcr)
        exp_gprotein_chain = or_config.get('exp_gprotein_chain', exp_gprotein)

        print(f"  Predicted:    {pred_pdb.name} (chains {pred_gpcr}-{pred_gprotein})")
        print(f"  Experimental: {exp_pdb.name} (chains {exp_gpcr_chain}-{exp_gprotein_chain})")

        # Align structures if requested
        rmsd = None
        if do_alignment:
            try:
                print(f"\n  Aligning structures...")
                exp_u, pred_u, rmsd = align_structures(
                    str(exp_pdb), str(pred_pdb),
                    exp_gpcr_chain, pred_gpcr
                )

                # Save aligned structures temporarily
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', suffix='_aligned_pred.pdb', delete=False) as tmp_pred:
                    pred_aligned_path = tmp_pred.name
                    pred_u.atoms.write(pred_aligned_path)

                with tempfile.NamedTemporaryFile(mode='w', suffix='_aligned_exp.pdb', delete=False) as tmp_exp:
                    exp_aligned_path = tmp_exp.name
                    exp_u.atoms.write(exp_aligned_path)

                # Calculate BSA on aligned structures
                pred_bsa = calculate_interface_bsa(Path(pred_aligned_path), pred_gpcr, pred_gprotein)
                exp_bsa = calculate_interface_bsa(Path(exp_aligned_path), exp_gpcr_chain, exp_gprotein_chain)

                # Clean up temp files
                import os
                os.unlink(pred_aligned_path)
                os.unlink(exp_aligned_path)

            except Exception as e:
                print(f"  ⚠️  Alignment failed: {e}")
                print(f"  Falling back to unaligned BSA calculation")
                pred_bsa = calculate_interface_bsa(pred_pdb, pred_gpcr, pred_gprotein)
                exp_bsa = calculate_interface_bsa(exp_pdb, exp_gpcr_chain, exp_gprotein_chain)
        else:
            pred_bsa = calculate_interface_bsa(pred_pdb, pred_gpcr, pred_gprotein)
            exp_bsa = calculate_interface_bsa(exp_pdb, exp_gpcr_chain, exp_gprotein_chain)

        if pred_bsa and exp_bsa:
            pred_val = pred_bsa['buried_surface_area']
            exp_val = exp_bsa['buried_surface_area']
            bsa_diff = pred_val - exp_val

            # Avoid division by zero
            if exp_val > 0:
                percent_error = 100 * bsa_diff / exp_val
            else:
                percent_error = float('inf') if pred_val > 0 else 0.0

            results['ors'][or_name] = {
                'predicted_pdb': str(pred_pdb),
                'experimental_pdb': str(exp_pdb),
                'predicted_bsa': pred_val,
                'experimental_bsa': exp_val,
                'predicted_contacts': pred_bsa['n_interface_contacts'],
                'experimental_contacts': exp_bsa['n_interface_contacts'],
                'bsa_difference': bsa_diff,
                'percent_error': percent_error,
                'alignment_rmsd': float(rmsd) if rmsd is not None else None,
                'aligned': do_alignment
            }

            if rmsd is not None:
                print(f"\n  ✓ RMSD: {rmsd:.2f} Å")
            print(f"  ✓ BSA: Predicted={pred_val:.1f}, Experimental={exp_val:.1f}")

    return results


def calculate_ligand_center_rmsd(exp_universe: mda.Universe, pred_universe: mda.Universe,
                                  ligand_resname: str) -> float:
    """
    Calculate distance between ligand centers (geometric mean)
    Uses heavy atoms only, following comparing_exp_pred.py methodology

    Args:
        exp_universe: Experimental structure universe
        pred_universe: Predicted structure universe
        ligand_resname: Experimental ligand residue name

    Returns:
        Distance between ligand centers in Angstroms
    """
    try:
        # Get heavy atoms only (no hydrogens) - same as comparing_exp_pred.py
        exp_lig = exp_universe.select_atoms(f'resname {ligand_resname} and not name H*')
        pred_lig = pred_universe.select_atoms(f'(resname {ligand_resname} or resname LIG) and not name H*')

        if len(exp_lig) == 0 or len(pred_lig) == 0:
            return None

        # Calculate geometric center (mean of positions) - NOT center of mass
        exp_center = exp_lig.positions.mean(axis=0)
        pred_center = pred_lig.positions.mean(axis=0)

        # Calculate distance between centers
        center_dist = np.linalg.norm(exp_center - pred_center)

        return center_dist
    except Exception as e:
        print(f"  Warning: Could not calculate ligand center distance: {e}")
        return None


def calculate_multi_or_ligand_bsa(dataset_root: Path, or_list: list, do_alignment: bool = True) -> dict:
    """Calculate ligand-receptor BSA for multiple ORs with optional alignment"""
    results = {'ors': {}}

    for or_name in or_list:
        print(f"\n{'='*70}")
        print(f"Processing: {or_name}")
        print(f"{'='*70}")

        pred_pdb, exp_pdb, or_config = find_or_structures(dataset_root, or_name)

        if not pred_pdb or not pred_pdb.exists():
            print(f"  ⚠️  Predicted structure not found")
            continue
        if not exp_pdb or not exp_pdb.exists():
            print(f"  ⚠️  Experimental structure not found")
            continue

        pred_gpcr_chain = or_config.get('pred_gpcr_chain', or_config.get('exp_gpcr_chain', 'A'))
        exp_gpcr_chain = or_config.get('exp_gpcr_chain', 'A')
        ligand_resname = or_config.get('ligand_resname', None)

        # Align structures if requested
        rmsd = None
        if do_alignment:
            try:
                print(f"\n  Aligning structures...")
                exp_u, pred_u, rmsd = align_structures(
                    str(exp_pdb), str(pred_pdb),
                    exp_gpcr_chain, pred_gpcr_chain
                )

                # Save aligned structures temporarily
                import tempfile
                import os
                with tempfile.NamedTemporaryFile(mode='w', suffix='_aligned_pred.pdb', delete=False) as tmp_pred:
                    pred_aligned_path = tmp_pred.name
                    pred_u.atoms.write(pred_aligned_path)

                with tempfile.NamedTemporaryFile(mode='w', suffix='_aligned_exp.pdb', delete=False) as tmp_exp:
                    exp_aligned_path = tmp_exp.name
                    exp_u.atoms.write(exp_aligned_path)

                # Calculate BSA on aligned structures
                print(f"\n--- PREDICTED STRUCTURE (ALIGNED) ---")
                print(f"  File: {pred_pdb.name}")
                print(f"  GPCR chain: {pred_gpcr_chain}")
                pred_bsa = calculate_ligand_receptor_bsa(Path(pred_aligned_path), pred_gpcr_chain,
                                                         ligand_resname=ligand_resname, is_predicted=True)

                print(f"\n--- EXPERIMENTAL STRUCTURE (ALIGNED) ---")
                print(f"  File: {exp_pdb.name}")
                print(f"  GPCR chain: {exp_gpcr_chain}")
                exp_bsa = calculate_ligand_receptor_bsa(Path(exp_aligned_path), exp_gpcr_chain,
                                                        ligand_resname=ligand_resname, is_predicted=False)

                # Calculate ligand center distance after alignment
                ligand_rmsd = None
                if ligand_resname:
                    try:
                        pred_u_reload = mda.Universe(pred_aligned_path)
                        exp_u_reload = mda.Universe(exp_aligned_path)
                        ligand_rmsd = calculate_ligand_center_rmsd(exp_u_reload, pred_u_reload, ligand_resname)
                        if ligand_rmsd is not None:
                            print(f"  Ligand center distance: {ligand_rmsd:.2f} Å")
                    except Exception as e:
                        print(f"  Warning: Could not calculate ligand center distance: {e}")
                else:
                    print(f"  Warning: No ligand_resname in config, skipping ligand center calculation")

                # Clean up temp files
                os.unlink(pred_aligned_path)
                os.unlink(exp_aligned_path)

            except Exception as e:
                print(f"  ⚠️  Alignment failed: {e}")
                print(f"  Falling back to unaligned BSA calculation")
                ligand_rmsd = None
                print(f"\n--- PREDICTED STRUCTURE ---")
                print(f"  File: {pred_pdb.name}")
                print(f"  GPCR chain: {pred_gpcr_chain}")
                pred_bsa = calculate_ligand_receptor_bsa(pred_pdb, pred_gpcr_chain,
                                                         ligand_resname=ligand_resname, is_predicted=True)

                print(f"\n--- EXPERIMENTAL STRUCTURE ---")
                print(f"  File: {exp_pdb.name}")
                print(f"  GPCR chain: {exp_gpcr_chain}")
                exp_bsa = calculate_ligand_receptor_bsa(exp_pdb, exp_gpcr_chain,
                                                        ligand_resname=ligand_resname, is_predicted=False)
        else:
            ligand_rmsd = None
            print(f"\n--- PREDICTED STRUCTURE ---")
            print(f"  File: {pred_pdb.name}")
            print(f"  GPCR chain: {pred_gpcr_chain}")
            pred_bsa = calculate_ligand_receptor_bsa(pred_pdb, pred_gpcr_chain,
                                                     ligand_resname=ligand_resname, is_predicted=True)

            print(f"\n--- EXPERIMENTAL STRUCTURE ---")
            print(f"  File: {exp_pdb.name}")
            print(f"  GPCR chain: {exp_gpcr_chain}")
            exp_bsa = calculate_ligand_receptor_bsa(exp_pdb, exp_gpcr_chain,
                                                    ligand_resname=ligand_resname, is_predicted=False)

        if pred_bsa and exp_bsa:
            pred_val = pred_bsa['buried_surface_area']
            exp_val = exp_bsa['buried_surface_area']
            bsa_diff = pred_val - exp_val

            if exp_val > 0:
                percent_error = 100 * bsa_diff / exp_val
            else:
                percent_error = float('inf') if pred_val > 0 else 0.0

            results['ors'][or_name] = {
                'predicted_pdb': str(pred_pdb),
                'experimental_pdb': str(exp_pdb),
                'predicted_ligand': pred_bsa['ligand_resname'],
                'experimental_ligand': exp_bsa['ligand_resname'],
                'predicted_bsa': pred_val,
                'experimental_bsa': exp_val,
                'predicted_contacts': pred_bsa['n_interface_contacts'],
                'experimental_contacts': exp_bsa['n_interface_contacts'],
                'predicted_contacting_residues': pred_bsa['n_contacting_residues'],
                'experimental_contacting_residues': exp_bsa['n_contacting_residues'],
                'bsa_difference': bsa_diff,
                'percent_error': percent_error,
                'alignment_rmsd': float(rmsd) if rmsd is not None else None,
                'ligand_center_rmsd': float(ligand_rmsd) if ligand_rmsd is not None else None,
                'aligned': do_alignment
            }
            print(f"\n  ✅ Summary:")
            if rmsd is not None:
                print(f"     Alignment RMSD:        {rmsd:.2f} Å")
            if ligand_rmsd is not None:
                print(f"     Ligand center distance: {ligand_rmsd:.2f} Å")
            print(f"     Predicted BSA:         {pred_val:.1f} Ų ({pred_bsa['ligand_resname']})")
            print(f"     Experimental BSA:      {exp_val:.1f} Ų ({exp_bsa['ligand_resname']})")
            print(f"     Difference:            {bsa_diff:.1f} Ų ({percent_error:+.1f}%)")

    return results


def plot_ligand_scatter_comparison(results: dict, output_path: Path):
    """Create scatter plot of Predicted vs Experimental Ligand-Receptor BSA"""
    or_names = list(results['ors'].keys())
    pred_bsa = [results['ors'][or_name]['predicted_bsa'] for or_name in or_names]
    exp_bsa = [results['ors'][or_name]['experimental_bsa'] for or_name in or_names]

    if len(or_names) == 0:
        print("  ⚠️  No data to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 10))

    # Scatter plot
    ax.scatter(exp_bsa, pred_bsa, s=200, alpha=0.7, c='#e74c3c',
               edgecolors='black', linewidth=2, zorder=3)

    # Add OR labels
    for i, or_name in enumerate(or_names):
        ax.annotate(or_name, (exp_bsa[i], pred_bsa[i]),
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7))

    # Perfect prediction line
    min_val = min(min(exp_bsa), min(pred_bsa)) * 0.9
    max_val = max(max(exp_bsa), max(pred_bsa)) * 1.1
    ax.plot([min_val, max_val], [min_val, max_val],
            'r--', linewidth=2, label='Perfect Prediction', zorder=1)

    # Calculate correlation
    if len(or_names) >= 2:
        correlation = np.corrcoef(exp_bsa, pred_bsa)[0, 1]
        r_squared = correlation ** 2
        stats_text = f'R² = {r_squared:.3f}\nN = {len(or_names)}'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
               fontsize=13, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'))

    ax.set_xlabel('Experimental BSA (Ų)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predicted BSA (Ų)', fontsize=14, fontweight='bold')
    ax.set_title('Ligand-Receptor Interface BSA\nPredicted vs Experimental',
                fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Scatter plot saved: {output_path}")


def plot_scatter_comparison(results: dict, output_path: Path):
    """Create scatter plot of Predicted vs Experimental BSA"""
    or_names = list(results['ors'].keys())
    pred_bsa = [results['ors'][or_name]['predicted_bsa'] for or_name in or_names]
    exp_bsa = [results['ors'][or_name]['experimental_bsa'] for or_name in or_names]

    if len(or_names) == 0:
        print("  ⚠️  No data to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 10))

    # Scatter plot
    ax.scatter(exp_bsa, pred_bsa, s=200, alpha=0.7, c='#3498db',
               edgecolors='black', linewidth=2, zorder=3)

    # Add OR labels
    for i, or_name in enumerate(or_names):
        ax.annotate(or_name, (exp_bsa[i], pred_bsa[i]),
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))

    # Perfect prediction line
    min_val = min(min(exp_bsa), min(pred_bsa)) * 0.9
    max_val = max(max(exp_bsa), max(pred_bsa)) * 1.1
    ax.plot([min_val, max_val], [min_val, max_val],
            'r--', linewidth=2, label='Perfect Prediction', zorder=1)

    # Calculate correlation
    if len(or_names) >= 2:
        correlation = np.corrcoef(exp_bsa, pred_bsa)[0, 1]
        r_squared = correlation ** 2
        stats_text = f'R² = {r_squared:.3f}\nN = {len(or_names)}'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
               fontsize=13, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'))

    ax.set_xlabel('Experimental BSA (Ų)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predicted BSA (Ų)', fontsize=14, fontweight='bold')
    ax.set_title('GPCR-G Protein Interface BSA\nPredicted vs Experimental',
                fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Scatter plot saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Calculate and compare interface BSA for GPCR complexes',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Analysis mode selection
    parser.add_argument('--mode', type=str, choices=['gprotein', 'ligand'], default='gprotein',
                       help='Analysis mode: gprotein (GPCR-G protein interface) or ligand (ligand-receptor interface)')

    # Alignment option
    parser.add_argument('--align', action='store_true', default=True,
                       help='Align structures before BSA calculation (default: True)')
    parser.add_argument('--no-align', dest='align', action='store_false',
                       help='Skip alignment, calculate BSA on raw structures')

    # Mode selection
    parser.add_argument('--multi-or', action='store_true',
                       help='Process multiple ORs for scatter plot')

    # Single structure mode arguments
    parser.add_argument('--predicted', type=Path,
                       help='Predicted structure PDB file (single mode)')
    parser.add_argument('--experimental', type=Path,
                       help='Experimental structure PDB file (single mode)')

    # Multi-OR mode arguments
    parser.add_argument('--dataset-root', type=Path, default='/workspace/datasets',
                       help='Root directory containing OR datasets (multi-OR mode)')
    parser.add_argument('--or-list', type=str, nargs='+',
                       help='List of OR names (e.g., OR51E2 OR52cs consOR1)')

    # Chain specifications
    parser.add_argument('--pred-gpcr-chain', type=str, default='A',
                       help='GPCR chain ID in predicted structure (default: A)')
    parser.add_argument('--pred-gprotein-chain', type=str, default='B',
                       help='G-protein chain ID in predicted structure (default: B)')
    parser.add_argument('--exp-gpcr-chain', type=str, default=None,
                       help='GPCR chain ID in experimental structure (default: same as predicted)')
    parser.add_argument('--exp-gprotein-chain', type=str, default=None,
                       help='G-protein chain ID in experimental structure (default: same as predicted)')

    # Output
    parser.add_argument('--output', type=Path, required=True,
                       help='Output directory or file path')
    parser.add_argument('--plot', action='store_true',
                       help='Generate comparison plots')

    args = parser.parse_args()

    # Set experimental chains to predicted chains if not specified
    exp_gpcr_chain = args.exp_gpcr_chain if args.exp_gpcr_chain else args.pred_gpcr_chain
    exp_gprotein_chain = args.exp_gprotein_chain if args.exp_gprotein_chain else args.pred_gprotein_chain

    if args.multi_or:
        # ===== MULTI-OR MODE =====
        if not args.or_list:
            print("ERROR: --or-list required for multi-OR mode")
            return

        if args.mode == 'ligand':
            # ===== LIGAND-RECEPTOR BSA MODE =====
            print("\n" + "="*70)
            print("MULTI-OR LIGAND-RECEPTOR BSA ANALYSIS")
            print("="*70)

            # Calculate BSA for all ORs
            results = calculate_multi_or_ligand_bsa(args.dataset_root, args.or_list, do_alignment=args.align)

            # Save results
            if args.output.suffix == '.json':
                output_file = args.output
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                output_file = args.output / "ligand_bsa_results.json"

            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)

            print(f"\n{'='*70}")
            print(f"SUMMARY")
            print(f"{'='*70}")
            print(f"Total ORs processed: {len(results['ors'])}")
            print(f"Results saved to: {output_file}")

            # Print comparison table
            if len(results['ors']) > 0:
                print(f"\n{'='*70}")
                print(f"LIGAND-RECEPTOR BSA COMPARISON TABLE")
                print(f"{'='*70}")
                print(f"{'OR':<12} {'Pred Lig':<10} {'Exp Lig':<10} {'Pred BSA':>10} {'Exp BSA':>10} {'Diff':>8} {'Error %':>8}")
                print(f"{'-'*70}")
                for or_name in sorted(results['ors'].keys()):
                    data = results['ors'][or_name]
                    print(f"{or_name:<12} {data['predicted_ligand']:<10} {data['experimental_ligand']:<10} "
                          f"{data['predicted_bsa']:>10.1f} {data['experimental_bsa']:>10.1f} "
                          f"{data['bsa_difference']:>8.1f} {data['percent_error']:>7.1f}%")
                print(f"{'='*70}")

            # Create scatter plot
            if args.plot and len(results['ors']) > 0:
                plot_path = output_file.parent / "ligand_bsa_scatter_plot.png"
                plot_ligand_scatter_comparison(results, plot_path)

        else:
            # ===== G-PROTEIN BSA MODE =====
            print("\n" + "="*70)
            print("MULTI-OR G-PROTEIN BSA ANALYSIS MODE")
            print("="*70)

            # Calculate BSA for all ORs
            results = calculate_multi_or_bsa(
                args.dataset_root,
                args.or_list,
                args.pred_gpcr_chain,
                args.pred_gprotein_chain,
                exp_gpcr_chain,
                exp_gprotein_chain,
                do_alignment=args.align
            )

            # Save results
            if args.output.suffix == '.json':
                output_file = args.output
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                output_file = args.output / "gprotein_bsa_results.json"

            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)

            print(f"\n{'='*70}")
            print(f"SUMMARY")
            print(f"{'='*70}")
            print(f"Total ORs processed: {len(results['ors'])}")
            print(f"Results saved to: {output_file}")

            # Print comparison table
            if len(results['ors']) > 0:
                print(f"\n{'='*70}")
                print(f"G-PROTEIN BSA COMPARISON TABLE")
                print(f"{'='*70}")
                print(f"{'OR':<12} {'Predicted':>12} {'Experimental':>12} {'Diff':>10} {'Error %':>10}")
                print(f"{'-'*70}")
                for or_name in sorted(results['ors'].keys()):
                    data = results['ors'][or_name]
                    print(f"{or_name:<12} {data['predicted_bsa']:>12.1f} {data['experimental_bsa']:>12.1f} "
                          f"{data['bsa_difference']:>10.1f} {data['percent_error']:>9.1f}%")
                print(f"{'='*70}")

            # Create scatter plot
            if args.plot and len(results['ors']) > 0:
                plot_path = output_file.parent / "gprotein_bsa_scatter_plot.png"
                plot_scatter_comparison(results, plot_path)

    else:
        # ===== SINGLE STRUCTURE MODE =====
        if not args.predicted or not args.experimental:
            print("ERROR: --predicted and --experimental required for single structure mode")
            return

        # Create output directory
        args.output.mkdir(parents=True, exist_ok=True)

        # Calculate BSA for predicted structure
        print("\n" + "="*70)
        print("PREDICTED STRUCTURE ANALYSIS")
        print("="*70)
        predicted_bsa = calculate_interface_bsa(
            args.predicted, args.pred_gpcr_chain, args.pred_gprotein_chain
        )

        # Calculate BSA for experimental structure
        print("\n" + "="*70)
        print("EXPERIMENTAL STRUCTURE ANALYSIS")
        print("="*70)
        experimental_bsa = calculate_interface_bsa(
            args.experimental, exp_gpcr_chain, exp_gprotein_chain
        )

        # Compare
        comparison = compare_structures(predicted_bsa, experimental_bsa)

        # Save results
        results = {
            'predicted': predicted_bsa,
            'experimental': experimental_bsa,
            'comparison': comparison
        }

        output_file = args.output / "interface_bsa_comparison.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n✓ Results saved to: {output_file}")

        # Plot
        if args.plot and comparison is not None:
            plot_path = args.output / "interface_bsa_comparison.png"
            plot_bsa_comparison(results, plot_path)


if __name__ == '__main__':
    main()
