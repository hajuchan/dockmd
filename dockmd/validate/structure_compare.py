#!/usr/bin/env python3
"""실험 구조와 예측 구조를 비교한다 — 타깃 무관한 부분만.

``analysis/exp_vs_pred.py`` 에서 **일반적인 비교 함수 5개를 그대로 옮겨 온 것**이다.
원본은 907줄 중 다음이 섞여 있어 다른 타깃에 쓸 수 없었고, 그래서 2026-12-16 삭제했다.
아래 목록은 같은 실수를 되풀이하지 않기 위한 기록이다.

    RECEPTORS_CONFIG      OR51E2 / OR52cs / consOR1 / consOR2 / consOR4 의
                          ``/workspace/...`` 절대 경로
    GPCRDB_TM_REFS        같은 5개 수용체의 TM 기준 resid 표.
    GPCRDB_ECL2_REFS      모르는 수용체면 KeyError 로 멈춘다(조용히 틀리지는 않는다).
    analyze_key_residues  de March 2024 의 OR51E2/propionate 핵심 잔기(R6x59).
    compare_structures    위 둘을 **무조건** 호출한다.
    main                  하드코딩 경로로 5개 수용체를 순회.

여기 옮긴 5개는 그 어떤 상수도 참조하지 않고 서로만 호출한다. 구현은 손대지 않았다 —
특히 ``calculate_ligand_rmsd`` 의 Hungarian 원자 매칭은 다시 쓰면 값이 달라진다.

    get_protein_sequence         PDB 체인에서 서열과 resid 목록
    calculate_sequence_offset    서열 정렬로 실험↔예측 잔기 오프셋과 동일성
    align_structures             C-alpha 정렬 후 골격 RMSD
    calculate_ligand_rmsd        리간드 중심 거리와 RMSD (Hungarian 매칭)
    calculate_binding_site_rmsd  리간드 5 Å 이내 잔기의 RMSD

뒤의 둘은 리간드가 양쪽 구조에 있어야 의미가 있다. 리간드 없이 골격만 접은
1단계에서는 앞의 셋만 쓴다.
"""
from __future__ import annotations

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align, rms
from Bio import pairwise2
from Bio.Seq import Seq
from typing import Dict, List, Tuple, Optional

__all__ = ["get_protein_sequence", "calculate_sequence_offset", "align_structures",
           "calculate_ligand_rmsd", "calculate_binding_site_rmsd"]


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

