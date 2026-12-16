#!/usr/bin/env python3
"""
GPCRdb API Integration Module for GPCR Structure Prediction Pipeline

이 모듈은 GPCRdb API를 통해 GPCR residue의 generic numbering (Ballesteros-Weinstein)을
가져오고, 이를 기반으로 TM, ECL, ICL 등의 region을 동적으로 구분합니다.

BW Numbering 할당 우선순위:
    1. GPCRdb API (PDB ID가 있는 경우) - GOLD STANDARD
    2. Motif-based anchor detection (GPCRdb 없는 경우) - 95.9% 정확도
    3. Alignment-based transfer from OR51E2 (최후 fallback)

Usage:
    from insilico.core.gpcrdb import (
        assign_bw_numbering_to_sequence,
        fetch_gpcrdb_numbering_by_pdb,
        build_regions_from_sequence,
    )

    # PDB ID가 있는 경우 (권장)
    bw_mapping = assign_bw_numbering_to_sequence(sequence, pdb_id='8f76')

    # PDB ID가 없는 경우 (motif + alignment fallback)
    bw_mapping = assign_bw_numbering_to_sequence(sequence, or_class='I')

Based on: Billesbølle et al. 2023, de March et al. 2015, Isberg et al. 2015, GPCRdb
"""

import re
import logging
import requests
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# =============================================================================
# GPCRdb API Cache
# =============================================================================
GPCRDB_CACHE = {}


# =============================================================================
# Data Classes
# =============================================================================
@dataclass
class RegionInfo:
    """GPCR region information"""
    name: str           # Region name (e.g., 'TM1', 'ECL2')
    start: int          # Start residue number (1-indexed)
    end: int            # End residue number (1-indexed, inclusive)
    region_type: str    # Category: 'TM', 'ECL', 'ICL', 'N-term', 'C-term'
    gpcrdb_positions: List[str] = field(default_factory=list)


# =============================================================================
# Reference Sequences and BW Numbering
# =============================================================================

# OR51E2 reference sequence (UniProt Q9H255, 320 aa)
# Verified against PDB 8F76 and UniProt database
OR51E2_SEQUENCE = """
MSSCNFTHATFVLIGIPGLEKAHFWVGFPLLSMYVVAMFGNCIVVFIVRTERSLHAPMYLFLCMLA
AIDLALSTSTMPKILALFWFDSREISFEACLTQMFFIHALSAIESTILLAMAFDRYVAICHPLRHA
AVLNNTVTAQIGIVAVVRGSLFFFPLPLLIKRLAFCHSNVLSHSYCVHQDVMKLAYADTLPNVVY
GLTAILLVMGVDVMFISLSYFLIIRTVLQLPSKSERAKAFGTCVSHIGVVLAFYVPLIGLSVVHR
FGNSLHPIVRVVMGDIYLLLPPVINPIIYGAKTKQIRTRVLAMFKISCDKDLQAVGGK
""".replace('\n', '').replace(' ', '')


def _generate_or51e2_bw_numbering():
    """
    Generate OR51E2 BW numbering from anchor positions

    Based on: UniProt Q9H255 (320 aa), Billesbølle et al. 2023 Nature

    Verified conserved positions:
    - 1.50: N (position 41) - GN motif
    - 2.50: D (position 69) - LxxxD motif
    - 3.50: R (position 121) - DRY motif
    - 6.50: P (position 253) - KAFGT motif
    - 7.50: P (position 288) - NPIIY motif
    """
    numbering = {}

    # TM boundaries (approximate, based on structure)
    tm_regions = {
        'TM1': (20, 50, 41),    # Anchor: N41 (1.50)
        'TM2': (54, 86, 69),    # Anchor: D69 (2.50)
        'TM3': (91, 129, 121),  # Anchor: R121 (3.50)
        'TM4': (135, 162, 148), # No conserved x.50
        'TM5': (187, 227, 207), # No conserved x.50
        'TM6': (233, 272, 253), # Anchor: P253 (6.50)
        'TM7': (275, 305, 288), # Anchor: P288 (7.50)
    }

    # Loop regions
    loop_regions = {
        'ICL1': (52, 56, '12'),
        'ECL1': (91, 96, '23'),
        'ICL2': (143, 147, '34'),
        'ECL2': (176, 199, '45'),
        'ICL3': (241, 245, '56'),
        'ECL3': (286, 287, '67'),
    }

    # Generate TM numbering
    for tm_name, (start, end, anchor) in tm_regions.items():
        tm_num = tm_name[-1]
        for pos in range(start, end + 1):
            bw_minor = 50 + (pos - anchor)
            if 20 <= bw_minor <= 70:
                numbering[pos] = f'{tm_num}.{bw_minor}'

    # Generate loop numbering
    for loop_name, (start, end, prefix) in loop_regions.items():
        mid = (start + end) // 2
        for pos in range(start, end + 1):
            bw_minor = 50 + (pos - mid)
            numbering[pos] = f'{prefix}.{bw_minor}'

    return numbering

OR51E2_BW_NUMBERING = _generate_or51e2_bw_numbering()


# =============================================================================
# GPCRdb API Functions
# =============================================================================

def fetch_gpcrdb_numbering_by_pdb(pdb_id: str, timeout: int = 30) -> Optional[Dict[int, str]]:
    """
    Fetch GPCRdb generic numbering from GPCRdb API using PDB ID

    This is the GOLD STANDARD method for BW numbering.

    Args:
        pdb_id: PDB ID (e.g., '8f76')
        timeout: Request timeout in seconds

    Returns:
        Dictionary mapping residue number to BW number, or None if failed
    """
    cache_key = f"pdb_{pdb_id.lower()}"
    if cache_key in GPCRDB_CACHE:
        return GPCRDB_CACHE[cache_key]

    try:
        url = f"https://gpcrdb.org/services/residues/{pdb_id.lower()}/"
        response = requests.get(url, timeout=timeout)

        if response.status_code == 200:
            data = response.json()
            mapping = {}

            for item in data:
                seq_num = item.get('sequence_number')
                gpcrdb_num = item.get('display_generic_number')

                if seq_num is not None and gpcrdb_num:
                    mapping[int(seq_num)] = gpcrdb_num

            GPCRDB_CACHE[cache_key] = mapping
            logger.info(f"  GPCRdb: Retrieved {len(mapping)} residues for PDB {pdb_id}")
            return mapping
        else:
            logger.warning(f"  GPCRdb API returned status {response.status_code}")
            return None

    except Exception as e:
        logger.warning(f"  GPCRdb API error: {e}")
        return None


# =============================================================================
# BW Number Parsing Utilities
# =============================================================================

def normalize_bw(gpcrdb_num: str) -> str:
    """Normalize GPCRdb number to X.XX format (removes 'x' suffix)"""
    if not gpcrdb_num:
        return ''
    if 'x' in gpcrdb_num:
        return gpcrdb_num.split('x')[0]
    return gpcrdb_num


def parse_bw_number(bw_str: str) -> Tuple[int, int]:
    """
    Parse BW number string to (major, minor) integers.

    Handles both formats:
    - Simple: "1.50" -> (1, 50)
    - GPCRdb: "1.50x50" -> (1, 50)
    """
    normalized = normalize_bw(bw_str)
    if not normalized or '.' not in normalized:
        raise ValueError(f"Invalid BW number: {bw_str}")

    parts = normalized.split('.')
    return int(parts[0]), int(parts[1])


def parse_gpcrdb_to_region_type(gpcrdb_num: str) -> str:
    """Parse GPCRdb number to determine region type"""
    if not gpcrdb_num:
        return 'unknown'

    normalized = normalize_bw(gpcrdb_num)

    try:
        prefix = int(normalized.split('.')[0])

        if 1 <= prefix <= 7:
            return f'TM{prefix}'
        if prefix == 8:
            return 'H8'
        region_map = {12: 'ICL1', 23: 'ECL1', 34: 'ICL2', 45: 'ECL2', 56: 'ICL3', 67: 'ECL3'}
        return region_map.get(prefix, 'unknown')

    except (ValueError, IndexError):
        return 'unknown'


# =============================================================================
# OR-Specific Conserved Motif Patterns for BW Anchor Detection
# Based on: de March et al. 2015, Billesbølle et al. 2023, Isberg et al. 2015
# Tested on 7 OR structures: 95.9% accuracy (47/49 anchors)
# =============================================================================

OR_ANCHOR_MOTIFS = {
    # 1.50: N from GN motif (100% accuracy in tests)
    '1.50': {
        'patterns': [r'[FVML]GN[ILVFMC]', r'GN[ILVFMC]', r'GN'],
        'find_residue': 'N',
        'range': (30, 60),
        'conservation': '98%',
    },
    # 2.50: D from LxxxD motif (100% accuracy in tests)
    '2.50': {
        'patterns': [r'L[A-Z]{3}D'],
        'find_residue': 'D',
        'range': (60, 100),
        'conservation': '90%',
    },
    # 3.50: R from DRY motif (100% accuracy in tests)
    '3.50': {
        'patterns': [r'MAYDR[YF]', r'[DE]R[YF][A-Z]{2}', r'DR[YF]'],
        'find_residue': 'R',
        'range': (110, 140),
        'conservation': '95%',
    },
    # 4.50: V or W (86% accuracy - some ORs have L)
    '4.50': {
        'patterns': [r'[GAVS][VWL][VL][A-Z]{3}L'],
        'offset': 1,  # x.50 is at position 1 (second char)
        'range': (140, 170),
        'conservation': '58% (OR)',
    },
    # 5.50: D, P, C (Class I/canonical) or S, A, T, V (some OR Class II e.g., consOR6, bmOR6A2)
    # SY motif (5.57-5.58) is highly conserved across OR family — anchor via that
    '5.50': {
        'patterns': [
            r'L[A-Z]{4}[DPC][A-Z]{4,6}SY',     # Original: Class I D/P/C anchor
            r'L[A-Z]{4}[DPCSATV][A-Z]{4,6}SY', # Extended: include S/A/T/V (some Class II ORs)
            r'L[A-Z]{4}[A-Z][A-Z]{4,6}SY',     # Fallback: any residue at 5.50 (SY-anchored)
        ],
        'offset': 5,  # x.50 is at position 5 (after L....)
        'range': (195, 230),  # widened range slightly
        'conservation': '78% (Class I D/P/C) + SY-conserved family-wide',
    },
    # 6.50: P, T, S, or A from [AL]F[YF][VTGL]x pattern
    # OR-specific: uses KAFSTC context, not CWxP
    # consOR6/OR6A2 have S at 6.50 (FYGS motif), Olfr110 has YYG variant
    '6.50': {
        'patterns': [
            r'[SLGIV][AL]F[YF][VTGL][PTACS]',
            r'[AL]F[YF][VTGL][PTAVCS]',
            r'F[YF][VTGLA][PTAVCS]',
            r'[VIL][YF][YF]G[SA]',  # YYG/FYG variant (e.g., Olfr110: VLYYGSA)
        ],
        'offset': -1,  # x.50 is LAST character
        'range': (230, 275),
        'conservation': '99% (Class A), varies in OR',
    },
    # 7.50: P from NPxxY motif (100% accuracy in tests)
    '7.50': {
        'patterns': [r'NP[ILVFM]{2}Y', r'NP[A-Z]{2}Y'],
        'find_residue': 'P',
        'range': (275, 310),
        'conservation': '88%',
    },
}


def find_motif_anchors(sequence: str, resids: List[int], verbose: bool = False) -> Dict[int, str]:
    """
    Find x.50 anchor positions using conserved OR motifs.

    This method works WITHOUT GPCRdb API and achieves ~96% accuracy on tested ORs.

    Args:
        sequence: Amino acid sequence
        resids: List of PDB residue IDs corresponding to sequence positions
        verbose: Print detailed information

    Returns:
        Dictionary mapping residue ID to BW number for anchor positions
    """
    anchors = {}

    for bw_pos, info in OR_ANCHOR_MOTIFS.items():
        min_resid, max_resid = info['range']

        for pattern in info['patterns']:
            matches = list(re.finditer(pattern, sequence))

            for match in matches:
                matched_str = match.group()

                # Determine position of x.50 within match
                if 'find_residue' in info:
                    target = info['find_residue']
                    offset = next((i for i, c in enumerate(matched_str) if c in target), None)
                    if offset is None:
                        continue
                elif 'offset' in info:
                    offset = info['offset']
                    if offset < 0:  # Negative = from end
                        offset = len(matched_str) + offset
                else:
                    continue

                seq_pos = match.start() + offset
                if seq_pos >= len(resids):
                    continue

                pdb_resid = resids[seq_pos]
                residue = sequence[seq_pos]

                # Check if within expected range
                if min_resid <= pdb_resid <= max_resid:
                    anchors[pdb_resid] = bw_pos
                    if verbose:
                        logger.info(f"    {bw_pos}: resid {pdb_resid} = {residue} (motif: {matched_str})")
                    break

            if bw_pos in [anchors.get(r) for r in anchors]:
                break

    return anchors


def assign_bw_from_anchors(anchors: Dict[int, str], resids: List[int], verbose: bool = False) -> Dict[int, str]:
    """
    Assign BW numbers to all residues based on detected anchor positions.

    For each TM helix, uses the anchor (x.50) to assign relative BW numbers.

    Args:
        anchors: Dictionary mapping residue ID to BW anchor (e.g., {121: '3.50'})
        resids: List of all PDB residue IDs
        verbose: Print detailed information

    Returns:
        Dictionary mapping residue ID to BW number
    """
    bw_mapping = {}

    # Sort anchors by residue ID
    sorted_anchors = sorted(anchors.items(), key=lambda x: x[0])

    if not sorted_anchors:
        return bw_mapping

    # Assign BW numbers around each anchor
    for i, (anchor_resid, bw_anchor) in enumerate(sorted_anchors):
        tm_num = bw_anchor.split('.')[0]

        # Determine region boundaries
        if i == 0:
            region_start = resids[0]
        else:
            prev_anchor = sorted_anchors[i - 1][0]
            region_start = prev_anchor + 15  # Approximate TM boundary

        if i == len(sorted_anchors) - 1:
            region_end = resids[-1]
        else:
            next_anchor = sorted_anchors[i + 1][0]
            region_end = next_anchor - 15  # Approximate TM boundary

        # Assign BW numbers in this region
        for resid in resids:
            if region_start <= resid <= region_end:
                offset = resid - anchor_resid
                bw_minor = 50 + offset
                if 20 <= bw_minor <= 70:  # Valid BW range
                    bw_mapping[resid] = f'{tm_num}.{bw_minor}'

    if verbose:
        logger.info(f"    Assigned {len(bw_mapping)} positions from {len(anchors)} anchors")

    return bw_mapping


# =============================================================================
# Sequence Alignment
# =============================================================================

def pairwise_align(seq1: str, seq2: str) -> Tuple[str, str, float]:
    """Perform pairwise sequence alignment"""
    try:
        from Bio import pairwise2
        alignments = pairwise2.align.globalms(seq1, seq2, 2, -1, -10, -0.5)
        if alignments:
            best = alignments[0]
            return best.seqA, best.seqB, best.score
    except ImportError:
        pass

    return _simple_nw_align(seq1, seq2)


def _simple_nw_align(seq1: str, seq2: str, match: int = 2, mismatch: int = -1, gap: int = -2) -> Tuple[str, str, float]:
    """Simple Needleman-Wunsch alignment (fallback if Biopython not available)"""
    n, m = len(seq1), len(seq2)
    score = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        score[i][0] = i * gap
    for j in range(m + 1):
        score[0][j] = j * gap

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match_score = match if seq1[i-1] == seq2[j-1] else mismatch
            score[i][j] = max(
                score[i-1][j-1] + match_score,
                score[i-1][j] + gap,
                score[i][j-1] + gap
            )

    aligned1, aligned2 = [], []
    i, j = n, m

    while i > 0 or j > 0:
        if i > 0 and j > 0:
            match_score = match if seq1[i-1] == seq2[j-1] else mismatch
            if score[i][j] == score[i-1][j-1] + match_score:
                aligned1.append(seq1[i-1])
                aligned2.append(seq2[j-1])
                i -= 1
                j -= 1
                continue

        if i > 0 and score[i][j] == score[i-1][j] + gap:
            aligned1.append(seq1[i-1])
            aligned2.append('-')
            i -= 1
        else:
            aligned1.append('-')
            aligned2.append(seq2[j-1])
            j -= 1

    return ''.join(reversed(aligned1)), ''.join(reversed(aligned2)), float(score[n][m])


def transfer_bw_numbering_from_alignment(
    query_seq: str,
    reference_seq: str = None,
    reference_bw: Dict[int, str] = None,
    verbose: bool = False
) -> Dict[int, str]:
    """Transfer BW numbering from reference to query via alignment"""
    if reference_seq is None:
        reference_seq = OR51E2_SEQUENCE
    if reference_bw is None:
        reference_bw = OR51E2_BW_NUMBERING

    aligned_ref, aligned_query, score = pairwise_align(reference_seq, query_seq)

    if verbose:
        identity = sum(1 for a, b in zip(aligned_ref, aligned_query) if a == b and a != '-')
        identity_pct = identity / min(len(reference_seq), len(query_seq)) * 100
        logger.info(f"  Alignment: score={score:.1f}, identity={identity_pct:.1f}%")

    query_bw = {}
    ref_pos = 0
    query_pos = 0

    for aln_pos in range(len(aligned_ref)):
        ref_char = aligned_ref[aln_pos]
        query_char = aligned_query[aln_pos]

        if ref_char != '-' and query_char != '-':
            ref_resnum = ref_pos + 1
            query_resnum = query_pos + 1

            if ref_resnum in reference_bw:
                query_bw[query_resnum] = reference_bw[ref_resnum]

        if ref_char != '-':
            ref_pos += 1
        if query_char != '-':
            query_pos += 1

    if verbose:
        logger.info(f"  Transferred {len(query_bw)} BW positions")

    return query_bw


# =============================================================================
# Gap Interpolation
# =============================================================================

def interpolate_bw_gaps(bw_mapping: Dict[int, str], sequence_length: int, verbose: bool = False) -> Dict[int, str]:
    """
    Fill gaps in BW numbering by interpolating between assigned regions

    This ensures complete coverage by:
    1. Interpolating BW numbers within the same region
    2. Assigning loop BW numbers for gaps between TM regions
    """
    if not bw_mapping:
        return {}

    filled_mapping = dict(bw_mapping)
    assigned_positions = sorted(bw_mapping.keys())

    # Fill gaps between assigned positions
    for i in range(len(assigned_positions) - 1):
        pos1 = assigned_positions[i]
        pos2 = assigned_positions[i + 1]
        bw1 = bw_mapping[pos1]
        bw2 = bw_mapping[pos2]

        try:
            major1, minor1 = parse_bw_number(bw1)
            major2, minor2 = parse_bw_number(bw2)
        except ValueError:
            continue

        if pos2 - pos1 > 1:
            if major1 == major2:
                # Same TM helix - interpolate
                gap_size = pos2 - pos1 - 1
                bw_diff = minor2 - minor1 - 1

                for j in range(1, gap_size + 1):
                    gap_pos = pos1 + j
                    if bw_diff >= gap_size:
                        gap_bw_minor = minor1 + j
                    else:
                        gap_bw_minor = minor1 + int(j * bw_diff / (gap_size + 1)) + 1
                    filled_mapping[gap_pos] = f'{major1}.{gap_bw_minor}'

            elif major2 == major1 + 1:
                # Adjacent regions - assign loop BW numbers
                loop_prefix = f'{major1}{major2}'
                gap_size = pos2 - pos1 - 1
                mid_point = (pos1 + pos2) // 2

                for j in range(1, gap_size + 1):
                    gap_pos = pos1 + j
                    gap_bw_minor = 50 + (gap_pos - mid_point)
                    filled_mapping[gap_pos] = f'{loop_prefix}.{gap_bw_minor}'

    # Fill N-terminal region
    if assigned_positions and assigned_positions[0] > 1:
        for pos in range(1, assigned_positions[0]):
            filled_mapping[pos] = f'0.{pos}'

    # Fill C-terminal region
    if assigned_positions and assigned_positions[-1] < sequence_length:
        offset = 1
        for pos in range(assigned_positions[-1] + 1, sequence_length + 1):
            filled_mapping[pos] = f'8.{offset}'
            offset += 1

    if verbose:
        added = len(filled_mapping) - len(bw_mapping)
        logger.info(f"  Filled {added} gaps via interpolation")
        logger.info(f"  Final coverage: {len(filled_mapping)}/{sequence_length} ({100*len(filled_mapping)/sequence_length:.1f}%)")

    return filled_mapping


# =============================================================================
# Main BW Numbering Assignment Function
# =============================================================================

# Conserved residues at core BW positions — used to catch wrong-chain input
# (e.g. a Gα/Gβ chain of a complex like 8HTI) and register drift before returning.
_CORE_ANCHOR_EXPECT = {'2.50': 'D', '3.50': 'R', '7.53': 'Y', '5.58': 'YF'}  # 5.58 = OR SY-motif Tyr (Phe in a few)


def _validate_core_anchors(bw_mapping: Dict[int, str], resids: List[int], sequence: str) -> Tuple[int, int, str]:
    """Check that assigned core BW anchors carry their conserved residue identities.

    Catches the OR52cs-class failure: a mapping computed from the wrong chain (a Gα that
    also passes a length filter) or a register-drifted alignment silently returns plausible-
    looking BW numbers on the wrong residues. Returns (n_pass, n_checked, details).
    """
    idx = {rid: i for i, rid in enumerate(resids)}
    n_pass = n_checked = 0
    details = []
    for bw, expected in _CORE_ANCHOR_EXPECT.items():
        hits = [rid for rid, b in bw_mapping.items() if normalize_bw(b) == bw]
        if not hits:
            details.append(f'{bw}:missing'); continue
        rid = hits[0]; i = idx.get(rid)
        if i is None:
            details.append(f'{bw}:no-seq'); continue
        aa = sequence[i]; n_checked += 1
        ok = aa in expected
        n_pass += int(ok)
        details.append(f'{bw}={aa}{rid}' + ('' if ok else f'(!{expected})'))
    return n_pass, n_checked, '; '.join(details)


def assign_bw_numbering_to_sequence(
    sequence: str,
    or_class: str = 'I',
    pdb_id: str = None,
    resids: List[int] = None,
    use_motifs: bool = True,
    fill_gaps: bool = True,
    verbose: bool = False
) -> Dict[int, str]:
    """
    Assign BW numbering to an OR sequence

    Priority order:
        1. GPCRdb API (if pdb_id provided) - GOLD STANDARD
        2. Motif-based anchor detection (95.9% accuracy)
        3. Alignment-based transfer from OR51E2 (fallback)

    Args:
        sequence: Amino acid sequence
        or_class: OR class ('I' or 'II') - for reference only
        pdb_id: PDB ID for GPCRdb API lookup (RECOMMENDED)
        resids: List of PDB residue IDs (required for motif-based method)
        use_motifs: If True, try motif-based detection before alignment
        fill_gaps: If True, fill gaps via interpolation for complete coverage
        verbose: Print detailed information

    Returns:
        Dictionary mapping residue number (1-indexed) to BW number
    """
    if verbose:
        logger.info(f"  Assigning BW numbering (OR Class {or_class}, {len(sequence)} residues)...")

    bw_mapping = None

    # Method 1: GPCRdb API (GOLD STANDARD)
    if pdb_id:
        if verbose:
            logger.info(f"  Attempting GPCRdb API (PDB: {pdb_id})...")
        try:
            bw_mapping = fetch_gpcrdb_numbering_by_pdb(pdb_id, timeout=30)
            if bw_mapping:
                if verbose:
                    logger.info(f"  ✅ GPCRdb API: {len(bw_mapping)} positions retrieved")
                if fill_gaps:
                    bw_mapping = interpolate_bw_gaps(bw_mapping, len(sequence), verbose=False)
                if verbose:
                    coverage = len(bw_mapping) / len(sequence) * 100
                    logger.info(f"  Final coverage: {len(bw_mapping)}/{len(sequence)} ({coverage:.1f}%)")
                return bw_mapping
            else:
                if verbose:
                    logger.warning(f"  GPCRdb API returned no data, using fallback...")
        except Exception as e:
            if verbose:
                logger.warning(f"  GPCRdb API error: {e}, using fallback...")

    # Method 2: Motif-based anchor detection (if resids provided)
    if use_motifs and resids is not None and len(resids) == len(sequence):
        if verbose:
            logger.info(f"  Using motif-based anchor detection...")

        # Find conserved anchors
        anchors = find_motif_anchors(sequence, resids, verbose=verbose)

        if len(anchors) >= 4:  # Need at least 4 anchors for good coverage
            if verbose:
                logger.info(f"  Found {len(anchors)} anchors via motifs")

            # Assign BW numbers from anchors
            bw_mapping = assign_bw_from_anchors(anchors, resids, verbose=verbose)

            # Fill gaps with alignment-based transfer for better coverage
            if fill_gaps:
                # Get alignment-based mapping for gap filling
                align_mapping = transfer_bw_numbering_from_alignment(
                    sequence, OR51E2_SEQUENCE, OR51E2_BW_NUMBERING, verbose=False
                )

                # Merge: motif-based takes priority
                for resid in resids:
                    if resid not in bw_mapping:
                        # Convert 1-indexed sequence position to resid
                        seq_pos = resids.index(resid) + 1
                        if seq_pos in align_mapping:
                            bw_mapping[resid] = align_mapping[seq_pos]

                # Final interpolation
                bw_mapping = interpolate_bw_gaps(bw_mapping, len(sequence), verbose=False)

            # Validate core anchors BEFORE trusting the motif mapping. This catches the
            # OR52cs-class failure (wrong chain passed, or register drift) instead of
            # silently returning plausible-but-wrong BW numbers.
            npass, nchk, det = _validate_core_anchors(bw_mapping, resids, sequence)
            if npass >= 3:
                if verbose:
                    coverage = len(bw_mapping) / len(sequence) * 100
                    logger.info(f"  ✅ core-anchor validation {npass}/{nchk} ({det})")
                    logger.info(f"  Final coverage (motif+alignment): {len(bw_mapping)}/{len(sequence)} ({coverage:.1f}%)")
                return bw_mapping
            logger.warning(
                f"  ⚠ Motif BW mapping FAILED core-anchor validation ({npass}/{nchk}: {det}). "
                f"Likely a non-receptor chain or register drift — falling back to alignment.")
        else:
            if verbose:
                logger.warning(f"  Only found {len(anchors)} anchors, falling back to alignment...")

    # Method 3: Alignment-based transfer from OR51E2 (fallback).
    # NOTE transfer_bw_numbering_from_alignment returns SEQUENCE-position keys; convert to
    # PDB-resid keys when resids are available so the return convention matches Methods 1/2.
    if verbose:
        logger.info(f"  Using alignment-based transfer from OR51E2...")
    align_seqpos = transfer_bw_numbering_from_alignment(
        sequence, OR51E2_SEQUENCE, OR51E2_BW_NUMBERING, verbose=verbose
    )
    if resids is not None and len(resids) == len(sequence):
        bw_mapping = {resids[sp - 1]: bw for sp, bw in align_seqpos.items() if 1 <= sp <= len(resids)}
    else:
        bw_mapping = align_seqpos  # legacy: no resids -> sequence-position keys

    if fill_gaps and bw_mapping:
        bw_mapping = interpolate_bw_gaps(bw_mapping, len(sequence), verbose=verbose)

    # Validate the fallback too — warn LOUDLY rather than return silently-wrong BW numbers.
    if resids is not None and len(resids) == len(sequence):
        npass, nchk, det = _validate_core_anchors(bw_mapping, resids, sequence)
        if nchk >= 3 and npass < 3:
            logger.warning(
                f"  ⚠⚠ Alignment BW mapping ALSO failed core-anchor validation ({npass}/{nchk}: {det}). "
                f"BW numbering is UNRELIABLE for this input — verify it is the RECEPTOR chain "
                f"(not Gα/Gβ) and check register by superposing to 8F76.")
        elif verbose and nchk >= 3:
            logger.info(f"  ✅ fallback core-anchor validation {npass}/{nchk} ({det})")

    if verbose:
        logger.info(f"  Final assignment: {len(bw_mapping)} BW positions")

    return bw_mapping


# =============================================================================
# Region Building
# =============================================================================

def build_regions_from_gpcrdb(gpcrdb_mapping: Dict[int, str], n_residues: int, fill_gaps: bool = True) -> List[RegionInfo]:
    """Build region information from GPCRdb mapping"""
    if not gpcrdb_mapping:
        return _get_default_regions(n_residues)

    region_positions = {}

    for resid, bw_num in sorted(gpcrdb_mapping.items()):
        region = parse_gpcrdb_to_region_type(bw_num)
        if region not in region_positions:
            region_positions[region] = {'start': resid, 'end': resid, 'bw_list': []}
        region_positions[region]['end'] = max(region_positions[region]['end'], resid)
        region_positions[region]['start'] = min(region_positions[region]['start'], resid)
        region_positions[region]['bw_list'].append(bw_num)

    regions = []
    for region_name, data in sorted(region_positions.items(), key=lambda x: x[1]['start']):
        if region_name == 'unknown':
            continue

        if region_name.startswith('TM'):
            rtype = 'TM'
        elif region_name.startswith('ECL'):
            rtype = 'ECL'
        elif region_name.startswith('ICL'):
            rtype = 'ICL'
        elif region_name == 'H8':
            rtype = 'H8'
        else:
            rtype = 'unknown'

        regions.append(RegionInfo(
            name=region_name,
            start=data['start'],
            end=data['end'],
            region_type=rtype,
            gpcrdb_positions=data['bw_list']
        ))

    regions.sort(key=lambda r: r.start)

    if fill_gaps:
        regions = _fill_region_gaps(regions, n_residues)

    return regions


def _fill_region_gaps(regions: List[RegionInfo], n_residues: int) -> List[RegionInfo]:
    """Fill gaps between regions with N-term, C-term, and loop regions"""
    if not regions:
        return _get_default_regions(n_residues)

    filled_regions = []

    # N-terminal
    if regions[0].start > 1:
        filled_regions.append(RegionInfo(
            name='N-term', start=1, end=regions[0].start - 1, region_type='N-term'
        ))

    # Add regions and fill gaps
    for i, region in enumerate(regions):
        filled_regions.append(region)

        if i < len(regions) - 1:
            next_region = regions[i + 1]
            gap_start = region.end + 1
            gap_end = next_region.start - 1

            if gap_end >= gap_start:
                # Determine loop type
                if region.region_type == 'TM' and next_region.region_type == 'TM':
                    tm1 = int(region.name[-1])
                    tm2 = int(next_region.name[-1])
                    if tm2 - tm1 == 1:
                        loop_type = 'ICL' if tm1 in [1, 3, 5] else 'ECL'
                        loop_num = (tm1 + tm2) // 2 if loop_type == 'ICL' else (tm1 + tm2) // 2
                        loop_name = f"{loop_type}{loop_num}"
                    else:
                        loop_name = f"Loop{tm1}-{tm2}"
                        loop_type = 'Loop'
                else:
                    loop_name = 'Loop'
                    loop_type = 'Loop'

                filled_regions.append(RegionInfo(
                    name=loop_name, start=gap_start, end=gap_end, region_type=loop_type
                ))

    # C-terminal
    if regions[-1].end < n_residues:
        filled_regions.append(RegionInfo(
            name='C-term', start=regions[-1].end + 1, end=n_residues, region_type='C-term'
        ))

    return filled_regions


def _get_default_regions(n_residues: int) -> List[RegionInfo]:
    """Get default GPCR regions when no mapping available"""
    return [
        RegionInfo(name='N-term', start=1, end=30, region_type='N-term'),
        RegionInfo(name='TM1', start=31, end=60, region_type='TM'),
        RegionInfo(name='ICL1', start=61, end=68, region_type='ICL'),
        RegionInfo(name='TM2', start=69, end=100, region_type='TM'),
        RegionInfo(name='ECL1', start=101, end=108, region_type='ECL'),
        RegionInfo(name='TM3', start=109, end=145, region_type='TM'),
        RegionInfo(name='ICL2', start=146, end=160, region_type='ICL'),
        RegionInfo(name='TM4', start=161, end=185, region_type='TM'),
        RegionInfo(name='ECL2', start=186, end=210, region_type='ECL'),
        RegionInfo(name='TM5', start=211, end=245, region_type='TM'),
        RegionInfo(name='ICL3', start=246, end=280, region_type='ICL'),
        RegionInfo(name='TM6', start=281, end=310, region_type='TM'),
        RegionInfo(name='ECL3', start=311, end=318, region_type='ECL'),
        RegionInfo(name='TM7', start=319, end=min(345, n_residues), region_type='TM'),
        RegionInfo(name='C-term', start=min(346, n_residues), end=n_residues, region_type='C-term'),
    ]


def build_regions_from_sequence(
    sequence: str,
    or_class: str = 'I',
    pdb_id: Optional[str] = None,
    resids: Optional[List[int]] = None,
    verbose: bool = False
) -> Tuple[List[RegionInfo], Dict[int, str]]:
    """
    Build GPCR regions from sequence

    Args:
        sequence: Amino acid sequence
        or_class: OR class ('I' or 'II')
        pdb_id: PDB ID for GPCRdb API lookup
        resids: List of residue IDs (enables motif-based detection if provided)
        verbose: Print detailed information

    Returns:
        Tuple of (regions list, BW mapping dict)
    """
    # If resids not provided, generate sequential 1-indexed list
    if resids is None:
        resids = list(range(1, len(sequence) + 1))

    bw_mapping = assign_bw_numbering_to_sequence(
        sequence,
        or_class=or_class,
        pdb_id=pdb_id,
        resids=resids,
        use_motifs=True,  # Enable motif-based detection
        fill_gaps=True,   # Fill gaps for complete coverage
        verbose=verbose
    )
    regions = build_regions_from_gpcrdb(bw_mapping, len(sequence))
    return regions, bw_mapping


def fetch_gpcrdb_regions(
    sequence: str,
    pdb_id: Optional[str] = None,
    or_class: str = 'I',
    resids: Optional[List[int]] = None,
    verbose: bool = False
) -> List[RegionInfo]:
    """
    Fetch GPCR regions for a sequence

    Args:
        sequence: Amino acid sequence
        pdb_id: PDB ID for GPCRdb API lookup
        or_class: OR class ('I' or 'II')
        resids: List of residue IDs (enables motif-based detection if provided)
        verbose: Print detailed information

    Returns:
        List of RegionInfo objects
    """
    regions, _ = build_regions_from_sequence(sequence, or_class, pdb_id, resids, verbose)
    return regions
