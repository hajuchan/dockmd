#!/usr/bin/env python3
"""
Calculate 7×7 RMSD matrix for GPCR TM domains

Based on: Kufareva et al., Proteins 78:3 (2010)
Uses GPCRdb integration for TM domain definitions

python calculate_7x7_tm_rmsd.py \
  --structure1 /workspace/datasets/OR51E2/holo_output_bak/phase1_cofolding/boltz2/boltz2_best.pdb \
  --structure2 /workspace/datasets/OR51E2/8f76.pdb \
  --tm-json /workspace/datasets/OR51E2/OR51E2_tm_domains.json \
  --chain1 A \
  --chain2 A \
  --output /workspace/datasets/OR51E2/tm_rmsd_analysis \
  --plot
  
"""

import argparse
import json
import numpy as np
import sys
from pathlib import Path
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import MDAnalysis as mda
    from MDAnalysis.analysis import align
    from insilico.core.gpcrdb import fetch_gpcrdb_regions, build_regions_from_sequence
    from Bio import pairwise2
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install: pip install MDAnalysis biopython")
    exit(1)


def get_tm_domains_from_gpcrdb(uniprot_id: str = None,
                                fasta_file: Path = None) -> Dict[str, Tuple[int, int]]:
    """
    Get TM domain definitions using GPCRdb integration

    Args:
        uniprot_id: UniProt accession (e.g., 'Q8NH16')
        fasta_file: Path to FASTA file (for sequence-based inference)

    Returns:
        Dictionary {TM_name: (start, end)}
    """
    print("Fetching TM domains from GPCRdb...")

    # Try GPCRdb API first
    if uniprot_id:
        regions = fetch_gpcrdb_regions(uniprot_id)
        if regions:
            tm_domains = {}
            for region in regions:
                if region.region_type == 'TM':
                    tm_domains[region.name] = (region.start, region.end)
            if tm_domains:
                return tm_domains

    # Fallback: sequence-based inference
    if fasta_file and fasta_file.exists():
        from Bio import SeqIO
        record = next(SeqIO.parse(str(fasta_file), 'fasta'))
        sequence = str(record.seq)

        regions, _ = build_regions_from_sequence(sequence)
        if regions:
            tm_domains = {}
            for region in regions:
                if region.region_type == 'TM':
                    tm_domains[region.name] = (region.start, region.end)
            return tm_domains

    return None


def get_tm_domains_from_json(json_file: Path) -> Dict[str, Tuple[int, int]]:
    """Load TM domains from JSON file"""
    with open(json_file) as f:
        data = json.load(f)

    # Handle both formats
    if 'tm_domains' in data:
        return {k: tuple(v) for k, v in data['tm_domains'].items()}
    else:
        return {k: tuple(v) for k, v in data.items()}


def get_protein_sequence(pdb_file: Path, chain: str = 'A') -> Tuple[str, list]:
    """
    Extract protein sequence from PDB file

    Args:
        pdb_file: Path to PDB file
        chain: Chain ID

    Returns:
        sequence: Amino acid sequence (single letter code)
        resids: List of residue IDs
    """
    u = mda.Universe(str(pdb_file))

    # Try chainID first, then segid
    protein = u.select_atoms(f'protein and chainID {chain}')
    if len(protein) == 0:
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


def calculate_sequence_offset(structure1: Path, structure2: Path,
                               chain1: str = 'A', chain2: str = 'A') -> Tuple[int, float]:
    """
    Calculate residue offset between two structures using sequence alignment

    Args:
        structure1: Path to first structure
        structure2: Path to second structure
        chain1: Chain ID in structure 1
        chain2: Chain ID in structure 2

    Returns:
        offset: Residue ID offset (structure2_resid = structure1_resid + offset)
        identity: Sequence identity percentage
    """
    seq1, resids1 = get_protein_sequence(structure1, chain=chain1)
    seq2, resids2 = get_protein_sequence(structure2, chain=chain2)

    # Perform global alignment
    alignments = pairwise2.align.globalxx(seq1, seq2)

    if not alignments:
        return 0, 0.0

    best_alignment = alignments[0]
    aligned_seq1 = best_alignment.seqA
    aligned_seq2 = best_alignment.seqB

    # Calculate sequence identity
    matches = sum(1 for a, b in zip(aligned_seq1, aligned_seq2) if a == b and a != '-')
    identity = 100.0 * matches / len(aligned_seq1)

    # Calculate offset from all matching positions (use median for robustness)
    seq1_pos = 0
    seq2_pos = 0
    offsets = []

    for a, b in zip(aligned_seq1, aligned_seq2):
        if a != '-' and b != '-':
            if a == b:  # Matching residue
                offsets.append(resids2[seq2_pos] - resids1[seq1_pos])

        if a != '-':
            seq1_pos += 1
        if b != '-':
            seq2_pos += 1

    if len(offsets) == 0:
        offset = 0
    else:
        # Use median to be robust against outliers
        offset = int(np.median(offsets))

    return offset, identity


def calculate_tm_rmsd(u1: mda.Universe, u2: mda.Universe,
                      tm_name: str, tm_ranges: Dict[str, Tuple[int, int]],
                      chain1: str = 'A', chain2: str = 'A',
                      offset: int = 0) -> float:
    """
    Calculate RMSD between two TM helices after optimal alignment

    Args:
        u1: First structure (Universe)
        u2: Second structure (Universe)
        tm_name: TM domain name (e.g., 'TM1')
        tm_ranges: TM domain definitions
        chain1: Chain ID in structure 1
        chain2: Chain ID in structure 2
        offset: Residue ID offset (structure2_resid = structure1_resid + offset)

    Returns:
        RMSD value (Å)
    """
    start1, end1 = tm_ranges[tm_name]

    # Apply offset to structure 2 residue IDs
    start2 = start1 + offset
    end2 = end1 + offset

    # Select CA atoms with offset correction
    sel1 = u1.select_atoms(f"protein and name CA and resid {start1}:{end1} and chainID {chain1}")
    if len(sel1) == 0:
        sel1 = u1.select_atoms(f"protein and name CA and resid {start1}:{end1} and segid {chain1}")

    sel2 = u2.select_atoms(f"protein and name CA and resid {start2}:{end2} and chainID {chain2}")
    if len(sel2) == 0:
        sel2 = u2.select_atoms(f"protein and name CA and resid {start2}:{end2} and segid {chain2}")

    if len(sel1) == 0 or len(sel2) == 0:
        return np.nan

    # Handle length mismatch
    min_len = min(len(sel1), len(sel2))
    if len(sel1) != len(sel2):
        sel1 = sel1[:min_len]
        sel2 = sel2[:min_len]

    # Use align.alignto() - same alignment method as before
    rmsd = align.alignto(sel1, sel2, select='all', weights='mass')[1]
    return rmsd


def calculate_7x7_rmsd_matrix(structure1: Path, structure2: Path,
                               tm_domains: Dict[str, Tuple[int, int]],
                               chain1: str = 'A', chain2: str = 'A',
                               output_dir: Path = None) -> np.ndarray:
    """
    Calculate 7×7 RMSD matrix with automatic offset correction

    Method from Kufareva et al.:
    For each row i (reference TM):
      1. Align structure2 to structure1 using TM_i as reference
      2. Calculate RMSD for all 7 TMs in this aligned state
      3. Store these 7 values in row i

    Diagonal [i][i]: RMSD of TM_i when aligned by TM_i (conformational change)
    Off-diagonal [i][j]: RMSD of TM_j when aligned by TM_i (relative orientation)
    """
    print("\n" + "="*70)
    print("7×7 TM Domain RMSD Matrix Calculation")
    print("="*70)
    print(f"Structure 1: {structure1.name}")
    print(f"Structure 2: {structure2.name}")
    print(f"Chains: {chain1} vs {chain2}\n")

    # Calculate sequence offset
    print("Calculating sequence offset...")
    offset, identity = calculate_sequence_offset(structure1, structure2, chain1, chain2)
    print(f"  Sequence identity: {identity:.1f}%")
    print(f"  Residue offset: {offset:+d} (structure2_resid = structure1_resid + {offset})")
    if offset != 0:
        print(f"  ⚠️  Offset correction will be applied\n")
    else:
        print(f"  ✓ No offset correction needed\n")

    # Load structures
    u1 = mda.Universe(str(structure1))
    u2 = mda.Universe(str(structure2))

    tm_names = ['TM1', 'TM2', 'TM3', 'TM4', 'TM5', 'TM6', 'TM7']
    rmsd_matrix = np.zeros((7, 7))

    print("Calculating 7×7 RMSD matrix...")
    print("Method: For each TM_i, align by TM_i and measure all TM RMSDs\n")

    # For each reference TM (row i)
    for i, tm_ref in enumerate(tm_names):
        print(f"Row {i+1}: Aligning by {tm_ref}...")

        # Reload structure2 for each alignment (to reset positions)
        u2_temp = mda.Universe(str(structure2))

        # Get reference TM atoms for alignment
        start_ref, end_ref = tm_domains[tm_ref]
        start_ref_s2 = start_ref + offset
        end_ref_s2 = end_ref + offset

        # Select CA atoms of reference TM
        ref_s1 = u1.select_atoms(f"protein and name CA and resid {start_ref}:{end_ref} and chainID {chain1}")
        if len(ref_s1) == 0:
            ref_s1 = u1.select_atoms(f"protein and name CA and resid {start_ref}:{end_ref} and segid {chain1}")

        ref_s2 = u2_temp.select_atoms(f"protein and name CA and resid {start_ref_s2}:{end_ref_s2} and chainID {chain2}")
        if len(ref_s2) == 0:
            ref_s2 = u2_temp.select_atoms(f"protein and name CA and resid {start_ref_s2}:{end_ref_s2} and segid {chain2}")

        if len(ref_s1) == 0 or len(ref_s2) == 0:
            print(f"  ⚠️  {tm_ref}: Missing CA atoms, skipping row")
            rmsd_matrix[i, :] = np.nan
            continue

        # Align entire structure2 based on reference TM
        # Note: align.alignto modifies u2_temp in place
        min_len = min(len(ref_s1), len(ref_s2))
        try:
            align.alignto(u2_temp, u1, select=f"protein and name CA and resid {start_ref_s2}:{end_ref_s2}",
                         weights='mass')
        except:
            # Fallback: manual alignment using just the reference TM
            ref_s1_subset = ref_s1[:min_len]
            ref_s2_subset = ref_s2[:min_len]
            align.alignto(ref_s2_subset, ref_s1_subset, select='all', weights='mass')

        # Now measure RMSD for all 7 TMs in this aligned state
        for j, tm_measure in enumerate(tm_names):
            start_m, end_m = tm_domains[tm_measure]
            start_m_s2 = start_m + offset
            end_m_s2 = end_m + offset

            # Select CA atoms for this TM
            tm_s1 = u1.select_atoms(f"protein and name CA and resid {start_m}:{end_m} and chainID {chain1}")
            if len(tm_s1) == 0:
                tm_s1 = u1.select_atoms(f"protein and name CA and resid {start_m}:{end_m} and segid {chain1}")

            tm_s2 = u2_temp.select_atoms(f"protein and name CA and resid {start_m_s2}:{end_m_s2} and chainID {chain2}")
            if len(tm_s2) == 0:
                tm_s2 = u2_temp.select_atoms(f"protein and name CA and resid {start_m_s2}:{end_m_s2} and segid {chain2}")

            if len(tm_s1) == 0 or len(tm_s2) == 0:
                rmsd_matrix[i, j] = np.nan
                continue

            # Calculate RMSD without further alignment (structure already aligned by ref TM)
            min_len = min(len(tm_s1), len(tm_s2))
            pos1 = tm_s1.positions[:min_len]
            pos2 = tm_s2.positions[:min_len]

            rmsd = np.sqrt(np.mean(np.sum((pos1 - pos2)**2, axis=1)))
            rmsd_matrix[i, j] = rmsd

            print(f"  {tm_ref} → {tm_measure}: {rmsd:6.2f} Å")

    # Print matrix
    print("\n" + "="*70)
    print("RMSD Matrix (Å)")
    print("="*70)
    header = "       " + "".join([f"{tm:>8}" for tm in tm_names])
    print(header)
    print("-" * 70)
    for i, tm in enumerate(tm_names):
        row = f"{tm:>6} " + "".join([f"{rmsd_matrix[i,j]:>8.2f}" for j in range(7)])
        print(row)
    print("="*70)

    # Statistics
    diagonal = np.diag(rmsd_matrix)
    off_diagonal = rmsd_matrix[np.triu_indices(7, k=1)]
    print(f"\nDiagonal (same TM):  mean = {np.nanmean(diagonal):.2f} Å, std = {np.nanstd(diagonal):.2f} Å")
    print(f"Off-diagonal:        mean = {np.nanmean(off_diagonal):.2f} Å, std = {np.nanstd(off_diagonal):.2f} Å")

    # Save results
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "tm_rmsd_matrix.npy", rmsd_matrix)

        results = {
            'structure1': str(structure1),
            'structure2': str(structure2),
            'chain1': chain1,
            'chain2': chain2,
            'sequence_offset': offset,
            'sequence_identity': identity,
            'tm_names': tm_names,
            'rmsd_matrix': rmsd_matrix.tolist(),
            'tm_domains': {k: list(v) for k, v in tm_domains.items()},
            'statistics': {
                'diagonal_mean': float(np.nanmean(diagonal)),
                'diagonal_std': float(np.nanstd(diagonal)),
                'off_diagonal_mean': float(np.nanmean(off_diagonal)),
                'off_diagonal_std': float(np.nanstd(off_diagonal))
            }
        }

        with open(output_dir / "tm_rmsd_matrix.json", 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n✓ Results saved to: {output_dir}")

    return rmsd_matrix


def plot_heatmap(rmsd_matrix: np.ndarray, output_path: Path, title: str):
    """Plot RMSD matrix as heatmap"""
    tm_names = ['TM1', 'TM2', 'TM3', 'TM4', 'TM5', 'TM6', 'TM7']

    plt.figure(figsize=(10, 8))
    sns.heatmap(rmsd_matrix, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=tm_names, yticklabels=tm_names,
                cbar_kws={'label': 'RMSD (Å)'}, vmin=0, square=True)

    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('TM Domain', fontsize=12)
    plt.ylabel('TM Domain', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Heatmap: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Calculate 7×7 RMSD matrix for GPCR TM domains',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using JSON file with TM domains
  python calculate_7x7_tm_rmsd.py \\
      --structure1 boltz2_best.pdb \\
      --structure2 8f76.pdb \\
      --tm-json OR51E2_tm_domains.json \\
      --output results

  # Using GPCRdb (if available)
  python calculate_7x7_tm_rmsd.py \\
      --structure1 predicted.pdb \\
      --structure2 experimental.pdb \\
      --uniprot Q8NH16 \\
      --output results
        """
    )

    parser.add_argument('--structure1', type=Path, required=True,
                       help='First structure (e.g., predicted)')
    parser.add_argument('--structure2', type=Path, required=True,
                       help='Second structure (e.g., experimental)')
    parser.add_argument('--tm-json', type=Path,
                       help='JSON file with TM domain definitions')
    parser.add_argument('--uniprot', type=str,
                       help='UniProt ID for GPCRdb lookup')
    parser.add_argument('--fasta', type=Path,
                       help='FASTA file for sequence-based inference')
    parser.add_argument('--chain1', type=str, default='A',
                       help='Chain ID in structure 1')
    parser.add_argument('--chain2', type=str, default='A',
                       help='Chain ID in structure 2')
    parser.add_argument('--output', type=Path, required=True,
                       help='Output directory')
    parser.add_argument('--plot', action='store_true',
                       help='Generate heatmap')

    args = parser.parse_args()

    # Get TM domains
    if args.tm_json:
        tm_domains = get_tm_domains_from_json(args.tm_json)
        print(f"Loaded TM domains from: {args.tm_json}")
    elif args.uniprot or args.fasta:
        tm_domains = get_tm_domains_from_gpcrdb(args.uniprot, args.fasta)
        if not tm_domains:
            print("ERROR: Could not fetch TM domains from GPCRdb")
            print("Please provide --tm-json with TM domain definitions")
            exit(1)
    else:
        parser.error("Must provide --tm-json, --uniprot, or --fasta")

    if len(tm_domains) != 7:
        print(f"ERROR: Need 7 TM domains, found {len(tm_domains)}")
        exit(1)

    # Print TM domains
    print("\nTM Domain Definitions:")
    print("="*60)
    for tm_name in sorted(tm_domains.keys()):
        start, end = tm_domains[tm_name]
        print(f"  {tm_name}: {start:3d}-{end:3d} ({end-start+1:2d} residues)")
    print("="*60)

    # Calculate RMSD matrix
    rmsd_matrix = calculate_7x7_rmsd_matrix(
        args.structure1, args.structure2, tm_domains,
        args.chain1, args.chain2, args.output
    )

    # Plot
    if args.plot:
        title = f"TM RMSD: {args.structure1.stem} vs {args.structure2.stem}"
        plot_heatmap(rmsd_matrix, args.output / "tm_rmsd_heatmap.png", title)


if __name__ == '__main__':
    main()
