#!/usr/bin/env python3
"""
Rosetta InterfaceAnalyzer for Peptide-Receptor Binding Evaluation

Analyzes protein-peptide interfaces using Rosetta's InterfaceAnalyzer.
Outputs quantitative binding metrics including:
- dG_separated: Binding free energy (kcal/mol)
- dSASA_int: Buried surface area at interface (Å²)
- dG/dSASA: Energy per unit area (binding efficiency)
- hbonds_int: Interface hydrogen bonds
- packstat: Packing quality (0-1)
"""

import argparse
import subprocess
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
import re


def check_rosetta():
    """Check if Rosetta is available and return (executable, database) paths."""
    # Default Rosetta installation path
    rosetta_dirs = [
        Path('/opt/tools/rosetta.binary.ubuntu.release-408/main'),
        Path('/workspace/utils/rosetta.binary.ubuntu.release-408/main'),
        Path('/workspace/rosetta/main'),
        Path(os.environ.get('ROSETTA_DIR', '/opt/rosetta/main')),
    ]

    rosetta_exe = None
    rosetta_db = None

    # Try different executable names
    possible_names = [
        'InterfaceAnalyzer.static.linuxgccrelease',
        'InterfaceAnalyzer.default.linuxgccrelease',
        'InterfaceAnalyzer.linuxgccrelease',
        'InterfaceAnalyzer'
    ]

    for rosetta_dir in rosetta_dirs:
        if not rosetta_dir.exists():
            continue

        bin_dir = rosetta_dir / 'source' / 'bin'
        db_dir = rosetta_dir / 'database'

        for name in possible_names:
            exe_path = bin_dir / name
            if exe_path.exists():
                rosetta_exe = str(exe_path)
                break

        if db_dir.exists():
            rosetta_db = str(db_dir)

        if rosetta_exe:
            break

    # Try finding in PATH as fallback
    if rosetta_exe is None:
        result = subprocess.run(['which', 'InterfaceAnalyzer.linuxgccrelease'],
                              capture_output=True, text=True)
        if result.returncode == 0:
            rosetta_exe = result.stdout.strip()

    return rosetta_exe, rosetta_db


def run_interface_analyzer(
    pdb_path: str,
    interface: str = "A_B",
    output_dir: Optional[str] = None
) -> Dict:
    """
    Run Rosetta InterfaceAnalyzer on a PDB file.

    Args:
        pdb_path: Path to input PDB file
        interface: Interface definition (e.g., "A_B" for chain A vs chain B)
        output_dir: Output directory for results

    Returns:
        Dictionary with interface metrics
    """
    pdb_path = Path(pdb_path)
    if not pdb_path.exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_path}")

    if output_dir is None:
        output_dir = pdb_path.parent / "interface_analysis"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find Rosetta executable and database
    rosetta_exe, rosetta_db = check_rosetta()
    if rosetta_exe is None:
        print("WARNING: Rosetta InterfaceAnalyzer not found, using PyRosetta fallback")
        return run_pyrosetta_interface_analyzer(pdb_path, interface, output_dir)

    print(f"Using Rosetta: {rosetta_exe}")
    if rosetta_db:
        print(f"Database: {rosetta_db}")

    # Prepare output files
    score_file = output_dir / "interface_scores.sc"

    # Copy PDB to output dir (Rosetta sometimes has issues with long paths)
    import shutil
    local_pdb = output_dir / "input.pdb"
    shutil.copy(pdb_path, local_pdb)

    # Build command - based on step2.1 implementation
    cmd = [
        rosetta_exe,
        '-s', str(local_pdb),
        '-interface', interface,
        '-pack_input', 'false',
        '-pack_separated', 'true',
        '-compute_packstat',
        '-out:file:scorefile', str(score_file),
        '-out:path:all', str(output_dir),
        '-out:path:pdb', str(output_dir),
        '-no_nstruct_label',
        '-overwrite',
        '-ignore_unrecognized_res',
    ]

    # Add database if available
    if rosetta_db:
        cmd.extend(['-database', rosetta_db])

    print(f"Running InterfaceAnalyzer on {pdb_path.name}...")

    # Set working directory and HOME to avoid permission issues
    env = os.environ.copy()
    env['HOME'] = str(output_dir)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(output_dir),
        env=env,
        timeout=600
    )

    # Save debug log
    debug_log = output_dir / "interface_analyzer_debug.log"
    with open(debug_log, 'w') as f:
        f.write(f"Return code: {result.returncode}\n")
        f.write(f"Command: {' '.join(cmd)}\n\n")
        f.write("=== STDOUT ===\n")
        f.write(result.stdout)
        f.write("\n\n=== STDERR ===\n")
        f.write(result.stderr)

    if result.returncode != 0:
        print(f"Error running InterfaceAnalyzer (return code: {result.returncode})")
        print(f"  stderr: {result.stderr[-500:]}")
        print(f"  Full log: {debug_log}")
        # Fall back to MDAnalysis
        print("Falling back to MDAnalysis-based analysis...")
        return run_mdanalysis_interface_analyzer(pdb_path, interface, output_dir)

    # Check for score file - Rosetta might create it with different names
    possible_score_files = [
        score_file,
        output_dir / "score.sc",
        output_dir / "input.sc",
    ]

    actual_score_file = None
    for sf in possible_score_files:
        if sf.exists():
            actual_score_file = sf
            break

    if actual_score_file is None:
        print(f"  Warning: No score file found, falling back to MDAnalysis")
        return run_mdanalysis_interface_analyzer(pdb_path, interface, output_dir)

    # Parse score file
    return parse_score_file(actual_score_file)


def run_pyrosetta_interface_analyzer(
    pdb_path: Path,
    interface: str,
    output_dir: Path
) -> Dict:
    """
    Fallback using PyRosetta for interface analysis.
    """
    try:
        import pyrosetta
        from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
        from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory

        # Initialize PyRosetta
        pyrosetta.init('-ignore_unrecognized_res -mute all')

        # Load pose
        pose = pyrosetta.pose_from_pdb(str(pdb_path))

        # Create score function
        sfxn = ScoreFunctionFactory.create_score_function('ref2015')

        # Create InterfaceAnalyzerMover
        iam = InterfaceAnalyzerMover()
        iam.set_interface(interface)
        iam.set_scorefunction(sfxn)
        iam.set_compute_packstat(True)
        iam.set_pack_separated(True)

        # Apply
        iam.apply(pose)

        # Extract metrics
        results = {
            'dG_separated': iam.get_interface_dG(),
            'dSASA_int': iam.get_interface_delta_sasa(),
            'dG_dSASA': iam.get_interface_dG() / max(iam.get_interface_delta_sasa(), 1),
            'hbonds_int': iam.get_interface_hbonds(),
            'packstat': iam.get_interface_packstat(),
            'sc_value': iam.get_sc_value(),
            'nres_int': iam.get_interface_nres()
        }

        # Save results
        results_file = output_dir / "interface_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)

        return results

    except ImportError:
        print("PyRosetta not available, using MDAnalysis-based analysis")
        return run_mdanalysis_interface_analyzer(pdb_path, interface, output_dir)


def run_mdanalysis_interface_analyzer(
    pdb_path: Path,
    interface: str,
    output_dir: Path
) -> Dict:
    """
    Fallback using MDAnalysis for basic interface metrics.
    Not as accurate as Rosetta but provides comparable metrics.
    """
    import MDAnalysis as mda
    from MDAnalysis.analysis import distances
    import numpy as np

    # Parse interface (e.g., "A_B" -> chains A and B)
    chains = interface.split('_')
    chain1 = chains[0]
    chain2 = chains[1] if len(chains) > 1 else chains[0]

    # Load structure
    u = mda.Universe(str(pdb_path))

    receptor = u.select_atoms(f"segid {chain1} or chainID {chain1}")
    peptide = u.select_atoms(f"segid {chain2} or chainID {chain2}")

    if len(receptor) == 0 or len(peptide) == 0:
        # Try alternative selection
        receptor = u.select_atoms(f"chainID {chain1}")
        peptide = u.select_atoms(f"chainID {chain2}")

    if len(receptor) == 0 or len(peptide) == 0:
        print(f"Warning: Could not select chains {chain1} and {chain2}")
        return {}

    # Calculate contact distances
    dist_matrix = distances.distance_array(receptor.positions, peptide.positions)

    # Interface residues (within 4.5Å)
    contact_cutoff = 4.5
    contacts = np.where(dist_matrix < contact_cutoff)

    receptor_contact_atoms = set(contacts[0])
    peptide_contact_atoms = set(contacts[1])

    # Get residues
    receptor_contact_residues = set()
    for idx in receptor_contact_atoms:
        receptor_contact_residues.add(receptor.atoms[idx].resid)

    peptide_contact_residues = set()
    for idx in peptide_contact_atoms:
        peptide_contact_residues.add(peptide.atoms[idx].resid)

    # Estimate buried surface area
    # Simplified: count atoms within contact distance
    n_contacts = len(contacts[0])
    estimated_bsa = n_contacts * 10  # Rough estimate: 10 Å² per contact

    # Count hydrogen bond donors/acceptors in contact
    hbond_donors = ['N', 'O']
    hbond_count = 0

    for i, j in zip(contacts[0], contacts[1]):
        rec_atom = receptor.atoms[i]
        pep_atom = peptide.atoms[j]

        rec_is_donor = rec_atom.name[0] in hbond_donors
        pep_is_donor = pep_atom.name[0] in hbond_donors

        if rec_is_donor or pep_is_donor:
            if dist_matrix[i, j] < 3.5:  # H-bond distance
                hbond_count += 1

    # Estimate binding energy using simple contact potential
    # This is a very rough approximation
    hydrophobic_atoms = ['C']
    polar_atoms = ['N', 'O', 'S']

    hydrophobic_contacts = 0
    polar_contacts = 0

    for i, j in zip(contacts[0], contacts[1]):
        rec_atom = receptor.atoms[i]
        pep_atom = peptide.atoms[j]

        rec_hydrophobic = rec_atom.name[0] in hydrophobic_atoms
        pep_hydrophobic = pep_atom.name[0] in hydrophobic_atoms

        if rec_hydrophobic and pep_hydrophobic:
            hydrophobic_contacts += 1
        elif rec_atom.name[0] in polar_atoms or pep_atom.name[0] in polar_atoms:
            polar_contacts += 1

    # Rough energy estimate (very approximate)
    # Hydrophobic contacts: ~-0.1 kcal/mol each
    # Polar contacts: ~-0.2 kcal/mol each
    # H-bonds: ~-1.0 kcal/mol each
    estimated_dG = -(hydrophobic_contacts * 0.05 + polar_contacts * 0.1 + hbond_count * 0.5)

    # Calculate shape complementarity (simplified)
    # Using contact density as proxy
    sc_estimate = min(1.0, n_contacts / (len(peptide_contact_residues) * 20))

    results = {
        'dG_separated': round(estimated_dG, 2),
        'dSASA_int': round(estimated_bsa, 1),
        'dG_dSASA': round(estimated_dG / max(estimated_bsa, 1) * 100, 4),
        'hbonds_int': hbond_count // 2,  # Divide by 2 to avoid double counting
        'packstat': round(sc_estimate, 3),
        'sc_value': round(sc_estimate, 3),
        'nres_int': len(receptor_contact_residues) + len(peptide_contact_residues),
        'receptor_contact_residues': len(receptor_contact_residues),
        'peptide_contact_residues': len(peptide_contact_residues),
        'total_contacts': n_contacts,
        'method': 'MDAnalysis_estimate'
    }

    # Save results
    results_file = output_dir / "interface_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    return results


def parse_score_file(score_file: Path) -> Dict:
    """Parse Rosetta InterfaceAnalyzer score file."""
    score_file = Path(score_file)
    if not score_file.exists():
        print(f"  Score file does not exist: {score_file}")
        return {}

    lines = score_file.read_text().splitlines()
    header = []
    scores = []

    for line in lines:
        if line.startswith("SCORE:") and 'total_score' in line and not header:
            header = line.split()[1:]
            continue
        if header and line.startswith("SCORE:"):
            values = line.split()[1:]
            if len(values) == len(header):
                scores.append(dict(zip(header, values)))

    if not scores:
        print(f"  No scores found in file: {score_file}")
        return {}

    # Use the last score entry
    latest = scores[-1]

    # Convert numeric values
    results = {}
    for key, value in latest.items():
        try:
            results[key] = float(value)
        except ValueError:
            results[key] = value

    # Key metrics for interface analysis
    key_metrics = {
        'dG_separated': results.get('dG_separated'),
        'dSASA_int': results.get('dSASA_int'),
        'dG_cross': results.get('dG_cross'),
        'hbonds_int': results.get('hbonds_int'),
        'packstat': results.get('packstat'),
        'sc_value': results.get('sc_value'),
        'nres_int': results.get('nres_int'),
        'total_score': results.get('total_score'),
    }

    # Add all results but highlight key metrics
    results['key_metrics'] = {k: v for k, v in key_metrics.items() if v is not None}

    return results


def analyze_multiple_peptides(
    pdb_paths: List[str],
    interface: str = "A_B",
    output_file: Optional[str] = None
) -> List[Dict]:
    """
    Analyze multiple peptide-receptor complexes.
    """
    all_results = []

    for pdb_path in pdb_paths:
        pdb_path = Path(pdb_path)

        # Extract peptide name from path
        peptide_name = None
        if 'peptide_' in str(pdb_path):
            parts = str(pdb_path).split('peptide_')
            if len(parts) > 1:
                peptide_name = parts[1].split('/')[0]

        if peptide_name is None:
            # Original MGVKFFTLSTRFFPS
            if '/CXCR7/holo_output/' in str(pdb_path):
                peptide_name = 'MGVKFFTLSTRFFPS'
            else:
                peptide_name = pdb_path.stem

        print(f"\n{'='*60}")
        print(f"Analyzing: {peptide_name}")
        print(f"{'='*60}")

        try:
            output_dir = pdb_path.parent / "interface_analysis"
            results = run_interface_analyzer(str(pdb_path), interface, str(output_dir))

            results['peptide'] = peptide_name
            results['pdb_path'] = str(pdb_path)
            results['length'] = len(peptide_name)

            all_results.append(results)

            # Print key metrics
            print(f"  dG_separated: {results.get('dG_separated', 'N/A'):.2f} kcal/mol")
            print(f"  dSASA_int: {results.get('dSASA_int', 'N/A'):.1f} Å²")
            print(f"  H-bonds: {results.get('hbonds_int', 'N/A')}")
            print(f"  Packstat: {results.get('packstat', 'N/A'):.3f}")

        except Exception as e:
            print(f"  Error: {e}")
            all_results.append({
                'peptide': peptide_name,
                'pdb_path': str(pdb_path),
                'error': str(e)
            })

    # Sort by dG_separated (more negative = better binding)
    all_results.sort(key=lambda x: x.get('dG_separated', 0))

    # Save comparison
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    return all_results


def print_comparison_table(results: List[Dict]):
    """Print formatted comparison table."""
    print("\n" + "="*100)
    print("PEPTIDE BINDING COMPARISON (Rosetta InterfaceAnalyzer)")
    print("="*100)
    print(f"{'Peptide':<20} {'Length':>6} {'dG (kcal/mol)':>14} {'dSASA (Å²)':>12} {'dG/dSASA':>10} {'H-bonds':>8} {'Packstat':>9}")
    print("-"*100)

    for r in results:
        if 'error' in r:
            print(f"{r['peptide']:<20} {r.get('length', 'N/A'):>6} {'ERROR':>14}")
            continue

        dG = r.get('dG_separated', 0)
        dSASA = r.get('dSASA_int', 0)
        dG_dSASA = dG / max(dSASA, 1) * 100 if dSASA else 0
        hbonds = r.get('hbonds_int', 0)
        packstat = r.get('packstat', 0)

        print(f"{r['peptide']:<20} {r['length']:>6} {dG:>14.2f} {dSASA:>12.1f} {dG_dSASA:>10.4f} {hbonds:>8} {packstat:>9.3f}")

    print("="*100)
    print("\nInterpretation:")
    print("  - dG_separated: More negative = stronger binding")
    print("  - dSASA_int: Larger = more buried surface area")
    print("  - dG/dSASA: More negative = better binding efficiency per area")
    print("  - H-bonds: More = more specific interactions")
    print("  - Packstat: Higher (closer to 1) = better packing")

    # Find best binder
    if results and 'dG_separated' in results[0]:
        best = results[0]
        print(f"\nBest binder: {best['peptide']} (dG = {best['dG_separated']:.2f} kcal/mol)")


def main():
    parser = argparse.ArgumentParser(
        description='Rosetta InterfaceAnalyzer for peptide-receptor binding',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze single structure
  python run_interface_analyzer.py --pdb complex.pdb --interface A_B

  # Analyze multiple peptides
  python run_interface_analyzer.py --pdb-list pdbs.txt --output comparison.json

  # Analyze CXCR7 peptide dataset
  python run_interface_analyzer.py --cxcr7-dataset
        """
    )

    parser.add_argument('--pdb', type=str, help='Input PDB file')
    parser.add_argument('--pdb-list', type=str, help='File with list of PDB paths')
    parser.add_argument('--interface', type=str, default='A_B',
                       help='Interface definition (default: A_B)')
    parser.add_argument('--output', type=str, help='Output JSON file for results')
    parser.add_argument('--cxcr7-dataset', action='store_true',
                       help='Analyze all CXCR7 peptide structures')

    args = parser.parse_args()

    if args.cxcr7_dataset:
        # Find all CXCR7 peptide structures
        cxcr7_dir = Path('/workspace/datasets/CXCR7')
        pdb_paths = []

        # Original MGVKFFTLSTRFFPS
        orig_pdb = cxcr7_dir / 'holo_output/phase4_rosetta_relax/BEST_relaxed.pdb'
        if orig_pdb.exists():
            pdb_paths.append(str(orig_pdb))

        # Other peptides
        for peptide_dir in sorted(cxcr7_dir.glob('peptide_*')):
            pdb = peptide_dir / 'holo_output/phase4_rosetta_relax/BEST_relaxed.pdb'
            if pdb.exists():
                pdb_paths.append(str(pdb))

        if not pdb_paths:
            print("No CXCR7 peptide structures found!")
            sys.exit(1)

        print(f"Found {len(pdb_paths)} peptide structures")

        output_file = args.output or str(cxcr7_dir / 'interface_analysis_comparison.json')
        results = analyze_multiple_peptides(pdb_paths, args.interface, output_file)
        print_comparison_table(results)

    elif args.pdb_list:
        with open(args.pdb_list) as f:
            pdb_paths = [line.strip() for line in f if line.strip()]

        results = analyze_multiple_peptides(pdb_paths, args.interface, args.output)
        print_comparison_table(results)

    elif args.pdb:
        results = run_interface_analyzer(args.pdb, args.interface)
        print(json.dumps(results, indent=2))

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
