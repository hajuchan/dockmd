#!/usr/bin/env python3
"""
Batch RMSD Calculation across 20 runs for all ORs

Calculates backbone, ligand center, ligand, and binding site RMSD
for each OR × holo_output pair using comparing_exp_pred.py functions.

Output: /workspace/datasets/results/batch_rmsd_results.json
"""

import json
import sys
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import functions from comparing_exp_pred.py
sys.path.insert(0, str(Path(__file__).parent))
from insilico.analysis.exp_vs_pred import (
    calculate_sequence_offset,
    align_structures,
    calculate_ligand_rmsd,
    calculate_binding_site_rmsd
)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path('/workspace/datasets')

RECEPTORS = {
    'OR51E2': {
        'exp_pdb': str(BASE_DIR / 'OR51E2' / '8f76.pdb'),
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'PPI',
        'or_class': 'I',
    },
    'OR52cs': {
        'exp_pdb': str(BASE_DIR / 'OR52cs' / '8hti.pdb'),
        'exp_chain': 'R',
        'pred_chain': 'A',
        'ligand_resname': 'OCA',
        'or_class': 'I',
    },
    'consOR1': {
        'exp_pdb': str(BASE_DIR / 'consOR1' / '8UXY.pdb'),
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'XUQ',
        'or_class': 'II',
    },
    'consOR2': {
        'exp_pdb': str(BASE_DIR / 'consOR2' / '8UY0.pdb'),
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': '0WU',
        'or_class': 'II',
    },
    'consOR4': {
        'exp_pdb': str(BASE_DIR / 'consOR4' / '8UYQ.pdb'),
        'exp_chain': 'A',
        'pred_chain': 'A',
        'ligand_resname': 'XVT',
        'or_class': 'II',
    },
}


def find_holo_output_dirs(or_name: str) -> list:
    """Find all holo_output directories for a given OR, sorted."""
    or_dir = BASE_DIR / or_name
    dirs = []

    # holo_output (base, run 0)
    base = or_dir / 'holo_output'
    if base.exists():
        dirs.append(('run_0', base))

    # holo_output_1 through holo_output_19
    for i in range(1, 20):
        d = or_dir / f'holo_output_{i}'
        if d.exists():
            dirs.append((f'run_{i}', d))

    # holo_output_bak
    bak = or_dir / 'holo_output_bak'
    if bak.exists():
        dirs.append(('run_bak', bak))

    return dirs


def calculate_rmsd_for_pair(or_name: str, config: dict, pred_pdb: str) -> dict:
    """Calculate all RMSD metrics for a single Exp-Pred pair."""
    exp_pdb = config['exp_pdb']
    exp_chain = config['exp_chain']
    pred_chain = config['pred_chain']
    ligand = config['ligand_resname']

    result = {}

    try:
        # 1. Sequence offset
        offset, identity, _ = calculate_sequence_offset(
            exp_pdb, pred_pdb, exp_chain, pred_chain
        )
        result['sequence_offset'] = int(offset)
        result['sequence_identity'] = float(identity)

        # 2. Backbone RMSD (CA alignment)
        exp, pred, backbone_rmsd = align_structures(
            exp_pdb, pred_pdb, exp_chain, pred_chain
        )
        result['backbone_rmsd'] = float(backbone_rmsd)

        # 3. Ligand metrics (center distance + heavy atom RMSD)
        ligand_metrics = calculate_ligand_rmsd(exp, pred, ligand)
        result['ligand_center_distance'] = (
            float(ligand_metrics['center_distance'])
            if ligand_metrics.get('center_distance') is not None else None
        )
        result['ligand_rmsd'] = (
            float(ligand_metrics['rmsd_heavy'])
            if ligand_metrics.get('rmsd_heavy') is not None else None
        )
        result['ligand_n_exp_atoms'] = ligand_metrics.get('n_exp_atoms', 0)
        result['ligand_n_pred_atoms'] = ligand_metrics.get('n_pred_atoms', 0)

        # 4. Binding site RMSD
        bs_metrics = calculate_binding_site_rmsd(
            exp, pred, ligand, offset, exp_chain, pred_chain, cutoff=5.0
        )
        result['binding_site_rmsd_ca'] = (
            float(bs_metrics['binding_site_rmsd_ca'])
            if bs_metrics.get('binding_site_rmsd_ca') is not None else None
        )
        result['binding_site_rmsd_heavy'] = (
            float(bs_metrics['binding_site_rmsd_heavy'])
            if bs_metrics.get('binding_site_rmsd_heavy') is not None else None
        )
        result['binding_site_n_residues'] = bs_metrics.get('n_binding_site_residues', 0)

        result['success'] = True

    except Exception as e:
        result['success'] = False
        result['error'] = str(e)

    return result


def main():
    print("=" * 80)
    print("BATCH RMSD CALCULATION: 5 ORs × 20 runs")
    print("=" * 80)

    all_results = {}

    for or_name, config in RECEPTORS.items():
        print(f"\n{'='*60}")
        print(f"  {or_name} (Class {config['or_class']})")
        print(f"{'='*60}")

        holo_dirs = find_holo_output_dirs(or_name)
        print(f"  Found {len(holo_dirs)} holo_output directories")

        or_results = []

        for run_id, holo_dir in holo_dirs:
            pred_pdb = holo_dir / 'phase3_structure_fix' / 'BEST_fixed.pdb'

            if not pred_pdb.exists():
                print(f"  {run_id}: BEST_fixed.pdb not found, skipping")
                or_results.append({
                    'run_id': run_id,
                    'holo_dir': str(holo_dir),
                    'success': False,
                    'error': 'BEST_fixed.pdb not found'
                })
                continue

            print(f"  {run_id}: ", end='', flush=True)

            result = calculate_rmsd_for_pair(or_name, config, str(pred_pdb))
            result['run_id'] = run_id
            result['holo_dir'] = str(holo_dir)
            result['pred_pdb'] = str(pred_pdb)

            if result['success']:
                bb = result.get('backbone_rmsd', 0)
                lc = result.get('ligand_center_distance', 0) or 0
                lr = result.get('ligand_rmsd')
                bs = result.get('binding_site_rmsd_ca', 0) or 0
                lr_str = f"{lr:.2f}" if lr is not None else "N/A"
                print(f"BB={bb:.2f}Å  LigCenter={lc:.2f}Å  LigRMSD={lr_str}Å  BS={bs:.2f}Å")
            else:
                print(f"ERROR: {result.get('error', 'Unknown')}")

            or_results.append(result)

        all_results[or_name] = or_results

        # Print summary statistics for this OR
        successful = [r for r in or_results if r['success']]
        if successful:
            bb_vals = [r['backbone_rmsd'] for r in successful]
            lc_vals = [r['ligand_center_distance'] for r in successful if r.get('ligand_center_distance') is not None]
            lr_vals = [r['ligand_rmsd'] for r in successful if r.get('ligand_rmsd') is not None]
            bs_vals = [r['binding_site_rmsd_ca'] for r in successful if r.get('binding_site_rmsd_ca') is not None]

            print(f"\n  Summary ({len(successful)} successful runs):")
            print(f"    Backbone RMSD:        {np.mean(bb_vals):.2f} ± {np.std(bb_vals):.2f} Å  (range: {np.min(bb_vals):.2f} - {np.max(bb_vals):.2f})")
            if lc_vals:
                print(f"    Ligand Center Dist:   {np.mean(lc_vals):.2f} ± {np.std(lc_vals):.2f} Å  (range: {np.min(lc_vals):.2f} - {np.max(lc_vals):.2f})")
            if lr_vals:
                print(f"    Ligand RMSD:          {np.mean(lr_vals):.2f} ± {np.std(lr_vals):.2f} Å  (range: {np.min(lr_vals):.2f} - {np.max(lr_vals):.2f})")
            if bs_vals:
                print(f"    Binding Site RMSD:    {np.mean(bs_vals):.2f} ± {np.std(bs_vals):.2f} Å  (range: {np.min(bs_vals):.2f} - {np.max(bs_vals):.2f})")

    # Save results
    output_file = BASE_DIR / 'results' / 'batch_rmsd_results.json'
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*80}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*80}")

    # Print final summary table
    print(f"\n{'='*100}")
    print("FINAL SUMMARY (mean ± std)")
    print(f"{'='*100}")
    print(f"{'Receptor':<12} {'N':>4} {'Backbone RMSD':>18} {'Lig Center':>18} {'Ligand RMSD':>18} {'BS RMSD (CA)':>18}")
    print("-" * 100)

    for or_name, or_results in all_results.items():
        successful = [r for r in or_results if r['success']]
        n = len(successful)

        bb = [r['backbone_rmsd'] for r in successful]
        lc = [r['ligand_center_distance'] for r in successful if r.get('ligand_center_distance') is not None]
        lr = [r['ligand_rmsd'] for r in successful if r.get('ligand_rmsd') is not None]
        bs = [r['binding_site_rmsd_ca'] for r in successful if r.get('binding_site_rmsd_ca') is not None]

        bb_str = f"{np.mean(bb):.2f} ± {np.std(bb):.2f}" if bb else "N/A"
        lc_str = f"{np.mean(lc):.2f} ± {np.std(lc):.2f}" if lc else "N/A"
        lr_str = f"{np.mean(lr):.2f} ± {np.std(lr):.2f}" if lr else "N/A"
        bs_str = f"{np.mean(bs):.2f} ± {np.std(bs):.2f}" if bs else "N/A"

        print(f"{or_name:<12} {n:>4} {bb_str:>18} {lc_str:>18} {lr_str:>18} {bs_str:>18}")

    print(f"{'='*100}")


if __name__ == '__main__':
    main()
