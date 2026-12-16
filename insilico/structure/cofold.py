#!/usr/bin/env python3
"""
Phase 1: Multi-model Holo Prediction with Heterotrimeric G-protein and Nb35 (Multimer)

핵심 기능:
- AlphaFold3, Boltz-2, Chai-1, RoseTTAFold-AA 구조 예측
- Receptor + Gαβγ heterotrimer + Nb35 + Ligand multimer 예측
  - Gα: mini-Gs or miniGs399 (engineered Gαs)
  - Gβ: Gb1/GNB1 (G protein beta subunit)
  - Gγ: Gg2/GNG2 (G protein gamma subunit)
  - Nb35: Nanobody stabilizing Gα-Gβ interface
- 영역별 pLDDT 비교 (Receptor, G-protein subunits, Nanobody 각각)
- 각 영역에서 가장 좋은 모델의 좌표 선택
- 키메라(chimera) PDB 생성

Usage:
    python phase1_cofolding.py \
        --sequence protein.fasta \
        --ligand "CC(C)CCO" \
        --g-alpha mini_gs.fasta \
        --g-beta gb1.fasta \
        --g-gamma gg2.fasta \
        --nb35 nb35.fasta \
        --output-dir ./phase1_cofolding

    # Legacy mode (mini-gas only, no Gβγ)
    python phase1_cofolding.py \
        --sequence protein.fasta \
        --ligand "CC(C)CCO" \
        --mini-gas mini_gas.fasta \
        --nb35 nb35.fasta \
        --output-dir ./phase1_cofolding
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import copy
import shutil
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

# GPCRdb integration for automatic region detection
try:
    from insilico.core.gpcrdb import (
        fetch_gpcrdb_regions,
        build_regions_from_sequence,
        RegionInfo as GPCRdbRegionInfo
    )
    GPCRDB_AVAILABLE = True
except ImportError:
    logger.warning("GPCRdb integration not available - using default regions")
    GPCRDB_AVAILABLE = False
    GPCRdbRegionInfo = None

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# CIF to PDB conversion utilities
# =============================================================================

def convert_cif_to_pdb_standard(cif_file: Path, pdb_file: Path) -> bool:
    """
    Convert mmCIF file to standard PDB format with proper formatting.

    This function reads mmCIF directly and writes PDB with strict adherence
    to PDB format specifications, avoiding BioPython PDBIO formatting issues.

    Standard PDB format:
    - Columns 1-6:   Record type (ATOM/HETATM)
    - Columns 7-11:  Atom serial number (right-justified)
    - Column 13-16:  Atom name (left-justified, but special rules)
    - Column 17:     Alternate location indicator
    - Columns 18-20: Residue name (right-justified)
    - Column 22:     Chain identifier
    - Columns 23-26: Residue sequence number (right-justified)
    - Column 27:     Insertion code
    - Columns 31-38: X coordinate (8.3f)
    - Columns 39-46: Y coordinate (8.3f)
    - Columns 47-54: Z coordinate (8.3f)
    - Columns 55-60: Occupancy (6.2f)
    - Columns 61-66: Temperature factor (6.2f)
    - Columns 77-78: Element symbol (right-justified)
    - Columns 79-80: Charge

    Args:
        cif_file: Path to input mmCIF file
        pdb_file: Path to output PDB file

    Returns:
        True if conversion succeeded, False otherwise
    """
    try:
        from Bio.PDB import MMCIFParser

        # Parse CIF structure
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure('structure', str(cif_file))

        # Write PDB with strict formatting
        with open(pdb_file, 'w') as f:
            f.write("REMARK   Converted from mmCIF using standard PDB format\n")
            f.write(f"REMARK   Source: {cif_file.name}\n")

            atom_number = 1

            for model in structure:
                for chain in model:
                    chain_id = chain.id
                    if len(chain_id) > 1:
                        chain_id = chain_id[0]  # PDB allows only 1 character

                    for residue in chain:
                        resname = residue.resname
                        hetflag, resseq, icode = residue.id

                        # Determine if ATOM or HETATM
                        if hetflag == ' ':
                            record_type = 'ATOM  '
                        else:
                            record_type = 'HETATM'

                        # Handle insertion code
                        if icode == ' ':
                            icode = ''

                        # Truncate residue name to 3 characters max (PDB standard)
                        # Some CIF files have names like "LIG_E", "LIG3" which should be "LIG"
                        if len(resname) > 3:
                            # Try to extract meaningful part
                            if '_' in resname:
                                resname = resname.split('_')[0][:3]
                            else:
                                # Remove trailing digits or just truncate to 3 chars
                                import re
                                # Try to remove trailing digits: "LIG3" -> "LIG"
                                resname_no_digit = re.sub(r'\d+$', '', resname)
                                if len(resname_no_digit) >= 2:  # Keep at least 2 chars
                                    resname = resname_no_digit[:3]
                                else:
                                    resname = resname[:3]

                        for atom in residue:
                            atom_name = atom.name
                            altloc = atom.altloc if atom.altloc else ' '
                            x, y, z = atom.coord
                            occupancy = atom.occupancy if hasattr(atom, 'occupancy') else 1.00
                            bfactor = atom.bfactor if hasattr(atom, 'bfactor') else 0.00
                            element = atom.element if hasattr(atom, 'element') else '  '

                            # Format atom name (special rules for alignment)
                            # PDB format: atom name is max 4 characters in columns 13-16
                            # Truncate if longer than 4 characters
                            if len(atom_name) > 4:
                                atom_name = atom_name[:4]

                            # If 4 characters, left-justified in columns 13-16
                            # If 3 characters or less, column 13 is blank, name in 14-16
                            if len(atom_name) == 4:
                                formatted_atom_name = f"{atom_name:<4}"
                            else:
                                formatted_atom_name = f" {atom_name:<3}"

                            # Ensure element is right-justified in 2 characters
                            formatted_element = f"{element:>2}"

                            # Build PDB line with exact column specifications
                            pdb_line = (
                                f"{record_type:<6}"              # 1-6: Record type
                                f"{atom_number:>5} "             # 7-11: Atom serial, 12: space
                                f"{formatted_atom_name}"         # 13-16: Atom name
                                f"{altloc}"                      # 17: Alternate location
                                f"{resname:>3} "                 # 18-20: Residue name, 21: space
                                f"{chain_id}"                    # 22: Chain ID
                                f"{resseq:>4}{icode:<1}   "      # 23-26: Residue seq, 27: icode, 28-30: spaces
                                f"{x:>8.3f}"                     # 31-38: X coordinate
                                f"{y:>8.3f}"                     # 39-46: Y coordinate
                                f"{z:>8.3f}"                     # 47-54: Z coordinate
                                f"{occupancy:>6.2f}"             # 55-60: Occupancy
                                f"{bfactor:>6.2f}"               # 61-66: Temperature factor
                                f"          "                    # 67-76: spaces (old segment identifier)
                                f"{formatted_element}"           # 77-78: Element symbol
                                f"  "                            # 79-80: Charge (blank)
                                "\n"
                            )

                            f.write(pdb_line)
                            atom_number += 1

            f.write("END\n")
            # Ensure all data is written to disk
            f.flush()
            os.fsync(f.fileno())

        logger.info(f"  ✓ Converted CIF → PDB (standard format): {pdb_file.name}")
        return True

    except Exception as e:
        logger.error(f"  ✗ CIF to PDB conversion failed: {e}")
        return False


# =============================================================================
# GPCR 영역 정의
# =============================================================================
@dataclass
class RegionInfo:
    """영역 정보 (GPCRdb integration compatible)"""
    name: str
    start: int  # 1-indexed
    end: int    # 1-indexed (inclusive)
    region_type: str  # 'TM', 'ECL', 'ICL', 'N-term', 'C-term', 'G-protein', 'Nanobody'
    gpcrdb_positions: List[str] = None  # BW positions in this region (optional)

    def __post_init__(self):
        """Initialize gpcrdb_positions as empty list if None"""
        if self.gpcrdb_positions is None:
            self.gpcrdb_positions = []


# GPCR 표준 영역 정의 (BW 번호 기반)
GPCR_REGIONS_DEFAULT = [
    RegionInfo('N-term', 1, 30, 'N-term'),
    RegionInfo('TM1', 31, 60, 'TM'),
    RegionInfo('ICL1', 61, 70, 'ICL'),
    RegionInfo('TM2', 71, 100, 'TM'),
    RegionInfo('ECL1', 101, 115, 'ECL'),
    RegionInfo('TM3', 116, 150, 'TM'),
    RegionInfo('ICL2', 151, 165, 'ICL'),
    RegionInfo('TM4', 166, 195, 'TM'),
    RegionInfo('ECL2', 196, 230, 'ECL'),  # ECL2는 보통 길고 가변적
    RegionInfo('TM5', 231, 265, 'TM'),
    RegionInfo('ICL3', 266, 280, 'ICL'),
    RegionInfo('TM6', 281, 310, 'TM'),
    RegionInfo('ECL3', 311, 320, 'ECL'),
    RegionInfo('TM7', 321, 350, 'TM'),
    RegionInfo('C-term', 351, 400, 'C-term'),
]


def adjust_regions_to_sequence(n_residues: int, chain_offsets: Dict[str, int] = None,
                                chain_lengths: Dict[str, int] = None,
                                receptor_sequence: str = None,
                                pdb_id: str = None,
                                use_gpcrdb: bool = True) -> List[RegionInfo]:
    """서열 길이에 맞게 영역 조정 (multi-chain 지원, Gαβγ heterotrimer, GPCRdb integration)

    Args:
        n_residues: Total number of residues in receptor
        chain_offsets: {'receptor': 0, 'g_alpha': 323, 'g_beta': 562, 'g_gamma': 902, 'nb35': 973}
        chain_lengths: {'g_alpha': 239, 'g_beta': 340, 'g_gamma': 71, 'nb35': 118}
        receptor_sequence: Receptor amino acid sequence (for GPCRdb analysis)
        pdb_id: Optional PDB ID for GPCRdb API
        use_gpcrdb: Whether to use GPCRdb for region detection (default: True)
    """
    adjusted = []

    # Try GPCRdb-based region detection for receptor
    if use_gpcrdb and GPCRDB_AVAILABLE and receptor_sequence:
        try:
            logger.info("  Using GPCRdb for automatic region detection...")

            # Generate residue IDs (1-indexed) for motif-based detection
            receptor_length = len(receptor_sequence)
            resids = list(range(1, receptor_length + 1))

            gpcrdb_regions, bw_mapping = build_regions_from_sequence(
                receptor_sequence,
                or_class='I',  # Assume Class I OR (can be made configurable)
                pdb_id=pdb_id,
                resids=resids,  # Enable motif-based detection (95.9% accuracy)
                verbose=True
            )

            # Convert GPCRdb RegionInfo to our RegionInfo format
            for gr in gpcrdb_regions:
                adjusted.append(RegionInfo(
                    name=gr.name,
                    start=gr.start,
                    end=gr.end,
                    region_type=gr.region_type,
                    gpcrdb_positions=gr.gpcrdb_positions
                ))

            logger.info(f"  ✓ GPCRdb: Detected {len(adjusted)} receptor regions")
            logger.info(f"  ✓ BW mapping: {len(bw_mapping)} positions assigned")

        except Exception as e:
            logger.warning(f"  GPCRdb region detection failed: {e}")
            logger.info("  Falling back to default regions...")
            use_gpcrdb = False

    # Fallback to default regions if GPCRdb not available or failed
    if not use_gpcrdb or not GPCRDB_AVAILABLE or not receptor_sequence:
        for r in GPCR_REGIONS_DEFAULT:
            if r.start <= n_residues:
                end = min(r.end, n_residues)
                if end >= r.start:
                    adjusted.append(RegionInfo(r.name, r.start, end, r.region_type))

    # Add G-protein subunits and Nb35 regions if provided
    if chain_offsets and chain_lengths:
        # Gα (mini-Gs / miniGs399)
        if 'g_alpha' in chain_offsets and 'g_alpha' in chain_lengths:
            offset = chain_offsets['g_alpha']
            length = chain_lengths['g_alpha']
            adjusted.append(RegionInfo('G-alpha', offset, offset + length - 1, 'G-protein'))

        # Gβ (Gb1/GNB1)
        if 'g_beta' in chain_offsets and 'g_beta' in chain_lengths:
            offset = chain_offsets['g_beta']
            length = chain_lengths['g_beta']
            adjusted.append(RegionInfo('G-beta', offset, offset + length - 1, 'G-protein'))

        # Gγ (Gg2/GNG2)
        if 'g_gamma' in chain_offsets and 'g_gamma' in chain_lengths:
            offset = chain_offsets['g_gamma']
            length = chain_lengths['g_gamma']
            adjusted.append(RegionInfo('G-gamma', offset, offset + length - 1, 'G-protein'))

        # Nb35
        if 'nb35' in chain_offsets and 'nb35' in chain_lengths:
            offset = chain_offsets['nb35']
            length = chain_lengths['nb35']
            adjusted.append(RegionInfo('Nb35', offset, offset + length - 1, 'Nanobody'))

    # Legacy: mini-gas only (no Gβγ)
    elif chain_offsets:
        gas_offset = chain_offsets.get('mini_gas', 0)
        nb35_offset = chain_offsets.get('nb35', 0)

        if gas_offset > 0:
            adjusted.append(RegionInfo('mini-Gas', gas_offset, gas_offset + 379, 'G-protein'))

        if nb35_offset > 0:
            adjusted.append(RegionInfo('Nb35', nb35_offset, nb35_offset + 119, 'Nanobody'))

    return adjusted


def load_plddt_from_pdb(pdb_file: str, protein_only: bool = True,
                        chain_offsets: Dict[str, int] = None) -> Dict[int, float]:
    """PDB B-factor에서 pLDDT 로드 (multi-chain 지원)

    Args:
        pdb_file: PDB file path
        protein_only: If True, only parse ATOM records (skip HETATM ligands)
        chain_offsets: Chain ID to residue offset mapping (e.g., {'A': 0, 'B': 323, 'C': 703})
                      If None, uses cumulative numbering across chains
    """
    plddt_dict = {}

    try:
        # First, try direct parsing of ATOM records to avoid BioPython issues with ligands
        # Track cumulative residue index across chains
        chain_residue_counts = {}

        with open(pdb_file, 'r') as f:
            for line in f:
                if protein_only and not line.startswith('ATOM'):
                    continue
                if line.startswith('ATOM') or (not protein_only and line.startswith('HETATM')):
                    try:
                        # Standard PDB format columns:
                        # Chain: column 22 (0-indexed: 21)
                        # Residue number: columns 23-26 (0-indexed: 22:26)
                        # B-factor: columns 61-66 (0-indexed: 60:66)
                        # Atom name: columns 13-16 (0-indexed: 12:16)
                        atom_name = line[12:16].strip()
                        chain_id = line[21].strip()
                        resnum_str = line[22:26].strip()
                        bfactor_str = line[60:66].strip()

                        # Only use CA atoms for pLDDT (most reliable)
                        if atom_name == 'CA' and resnum_str.isdigit():
                            resnum = int(resnum_str)
                            bfactor = float(bfactor_str)

                            # Apply chain offset if provided
                            if chain_offsets:
                                # Skip chains not in chain_offsets
                                if chain_id not in chain_offsets:
                                    continue
                                global_resnum = resnum + chain_offsets[chain_id]
                            else:
                                # Default: cumulative numbering
                                global_resnum = resnum

                            plddt_dict[global_resnum] = bfactor
                    except (ValueError, IndexError):
                        continue

        if plddt_dict:
            return plddt_dict

        # Fallback: try BioPython parser (may fail with malformed ligand records)
        from Bio.PDB import PDBParser
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', pdb_file)

        cumulative_offset = 0
        for model in structure:
            for chain in model:
                # Skip chains not in chain_offsets if chain_offsets is provided
                if chain_offsets and chain.id not in chain_offsets:
                    continue

                for residue in chain:
                    if residue.id[0] == ' ':  # Standard residue
                        resnum = residue.id[1]

                        # Apply offset
                        if chain_offsets and chain.id in chain_offsets:
                            global_resnum = resnum + chain_offsets[chain.id]
                        else:
                            global_resnum = resnum + cumulative_offset

                        if 'CA' in residue:
                            plddt_dict[global_resnum] = residue['CA'].bfactor
                        else:
                            for atom in residue:
                                plddt_dict[global_resnum] = atom.bfactor
                                break
            break
        return plddt_dict

    except Exception as e:
        logger.warning(f"  Could not load pLDDT from PDB: {e}")
        return plddt_dict


def calculate_region_plddt(plddt_dict: Dict[int, float],
                           regions: List[RegionInfo]) -> Dict[str, float]:
    """영역별 평균 pLDDT 계산"""
    region_plddts = {}
    for region in regions:
        plddts = []
        for resnum in range(region.start, region.end + 1):
            if resnum in plddt_dict:
                plddts.append(plddt_dict[resnum])
        region_plddts[region.name] = np.mean(plddts) if plddts else 0.0
    return region_plddts


def extract_chimera_details(chimera_pdb: str, selection_info: Dict, valid_models: Dict) -> Dict:
    """
    Extract detailed information from chimera PDB for comprehensive JSON output

    Args:
        chimera_pdb: Path to chimera PDB file
        selection_info: Region/residue selection information
        valid_models: Dictionary of model names to PDB paths

    Returns:
        Dictionary with detailed chimera information
    """
    from datetime import datetime

    details = {
        'created_at': datetime.now().isoformat(),
        'chimera_statistics': {},
        'region_statistics': {},
        'residue_plddts': {},
        'junction_analysis': [],
        'model_usage': {}
    }

    # Extract actual pLDDT values from chimera PDB
    try:
        plddt_dict = load_plddt_from_pdb(chimera_pdb, protein_only=True)

        if plddt_dict:
            # Overall statistics
            plddts = list(plddt_dict.values())
            details['chimera_statistics'] = {
                'mean': float(np.mean(plddts)),
                'median': float(np.median(plddts)),
                'min': float(np.min(plddts)),
                'max': float(np.max(plddts)),
                'std': float(np.std(plddts)),
                'n_residues': len(plddts)
            }

            # Store actual per-residue pLDDT values
            details['residue_plddts'] = {int(k): float(v) for k, v in plddt_dict.items()}

            # Region-wise statistics
            for region_name, region_info in selection_info.items():
                if region_name in ['smart_residue_selection', 'residue_level_selection']:
                    continue

                start = region_info.get('start', 0)
                end = region_info.get('end', 0)

                region_plddts = [plddt_dict[i] for i in range(start, end + 1) if i in plddt_dict]

                if region_plddts:
                    details['region_statistics'][region_name] = {
                        'mean': float(np.mean(region_plddts)),
                        'min': float(np.min(region_plddts)),
                        'max': float(np.max(region_plddts)),
                        'n_residues': len(region_plddts),
                        'model': region_info.get('model', 'Unknown')
                    }
    except Exception as e:
        logger.warning(f"  Failed to extract detailed pLDDT: {e}")

    # Analyze junctions
    try:
        import MDAnalysis as mda
        u = mda.Universe(chimera_pdb)
        protein_ca = u.select_atoms("protein and name CA")

        # Get region boundaries for junction analysis
        regions_list = []
        for region_name, region_info in selection_info.items():
            if region_name not in ['smart_residue_selection', 'residue_level_selection']:
                regions_list.append((region_info['start'], region_info['end'], region_name))

        regions_list.sort(key=lambda x: x[0])

        # Analyze junctions between consecutive regions
        for i in range(len(regions_list) - 1):
            end_curr = regions_list[i][1]
            start_next = regions_list[i + 1][0]

            try:
                ca1 = protein_ca.select_atoms(f"resid {end_curr}").positions[0]
                ca2 = protein_ca.select_atoms(f"resid {start_next}").positions[0]
                ca_dist = float(np.linalg.norm(ca2 - ca1))

                quality = "OK" if 3.5 <= ca_dist <= 4.5 else ("GAP" if ca_dist > 4.5 else "CLASH")

                details['junction_analysis'].append({
                    'junction': f"{regions_list[i][2]}-{regions_list[i+1][2]}",
                    'residues': f"{end_curr}-{start_next}",
                    'ca_distance': round(ca_dist, 3),
                    'quality': quality
                })
            except:
                pass

    except Exception as e:
        logger.warning(f"  Failed to analyze junctions: {e}")

    # Model usage statistics
    model_counts = {}
    for region_name, region_info in selection_info.items():
        if region_name not in ['smart_residue_selection', 'residue_level_selection']:
            model = region_info.get('model', 'Unknown')
            model_counts[model] = model_counts.get(model, 0) + 1

    # Add residue-level selections
    if 'residue_level_selection' in selection_info:
        res_selections = selection_info['residue_level_selection']
        for model in res_selections.values():
            model_counts[model] = model_counts.get(model, 0) + 1

    details['model_usage'] = {
        'by_count': model_counts,
        'by_percentage': {
            model: round(count / sum(model_counts.values()) * 100, 1)
            for model, count in model_counts.items()
        }
    }

    return details


def align_structures(reference_pdb: str, mobile_pdb: str) -> bool:
    """구조 정렬 (reference에 mobile 정렬)"""
    try:
        from Bio.PDB import PDBParser, Superimposer, PDBIO

        parser = PDBParser(QUIET=True)
        ref_structure = parser.get_structure('ref', reference_pdb)
        mob_structure = parser.get_structure('mob', mobile_pdb)

        ref_atoms = []
        mob_atoms = []

        ref_residues = list(ref_structure[0].get_residues())
        mob_residues = list(mob_structure[0].get_residues())

        for ref_res, mob_res in zip(ref_residues, mob_residues):
            if ref_res.id[0] == ' ' and mob_res.id[0] == ' ':
                if 'CA' in ref_res and 'CA' in mob_res:
                    ref_atoms.append(ref_res['CA'])
                    mob_atoms.append(mob_res['CA'])

        if len(ref_atoms) < 10:
            return False

        sup = Superimposer()
        sup.set_atoms(ref_atoms, mob_atoms)

        for atom in mob_structure.get_atoms():
            atom.transform(sup.rotran[0], sup.rotran[1])

        io = PDBIO()
        io.set_structure(mob_structure)
        io.save(mobile_pdb)

        return True
    except Exception as e:
        logger.warning(f"  Alignment failed: {e}")
        return False


def load_pdb_protein_only(pdb_path: str, temp_dir: Path = None) -> str:
    """Load PDB and extract only ATOM records (skip HETATM ligands)

    This avoids BioPython parsing errors with malformed ligand records.
    """
    if temp_dir is None:
        temp_dir = Path(pdb_path).parent

    temp_pdb = temp_dir / f"{Path(pdb_path).stem}_protein_only.pdb"

    with open(pdb_path, 'r') as f_in, open(temp_pdb, 'w') as f_out:
        for line in f_in:
            if line.startswith('ATOM') or line.startswith('TER') or line.startswith('END'):
                f_out.write(line)

    return str(temp_pdb)


def detect_binding_pocket(pdb_path: str, radius: float = 8.0) -> Set[int]:
    """
    Detect binding pocket residues based on ligand proximity
    Uses MDAnalysis for robust parsing

    Args:
        pdb_path: Path to PDB file with ligand
        radius: Distance threshold in Angstroms

    Returns:
        Set of residue numbers in binding pocket
    """
    try:
        import MDAnalysis as mda
        from scipy.spatial.distance import cdist
    except ImportError:
        logger.warning("  MDAnalysis not available, using basic detection")
        return _detect_pocket_basic(pdb_path, radius)

    try:
        # Suppress MDAnalysis warnings about PDB format issues
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = mda.Universe(pdb_path)

        # Extract ligand coordinates (exclude water, ions)
        ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL and not name H*")

        if len(ligand) == 0:
            logger.warning("  No ligand found in structure")
            return set()

        ligand_coords = ligand.positions

        # Get protein CA atoms
        protein_ca = u.select_atoms("protein and name CA")

        # Calculate distances
        dists = cdist(protein_ca.positions, ligand_coords)
        min_dists = dists.min(axis=1)

        # Find residues within cutoff
        pocket_resids = protein_ca.resids[min_dists < radius]
        pocket_residues = set(pocket_resids)

        logger.info(f"  Detected {len(pocket_residues)} pocket residues within {radius} Å")
        return pocket_residues

    except Exception as e:
        logger.warning(f"  Pocket detection failed: {e}, using fallback")
        return _detect_pocket_basic(pdb_path, radius)


def _detect_pocket_basic(pdb_path: str, radius: float) -> Set[int]:
    """Basic fallback pocket detection using BioPython"""
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('temp', pdb_path)

    # Extract ligand coordinates
    ligand_coords = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0].strip() and residue.id[0] != 'W':
                    for atom in residue:
                        ligand_coords.append(atom.coord)

    if not ligand_coords:
        return set()

    ligand_coords = np.array(ligand_coords)
    ligand_center = ligand_coords.mean(axis=0)

    pocket_residues = set()
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] == ' ' and 'CA' in residue:
                    ca_coord = residue['CA'].coord
                    dist = np.linalg.norm(ca_coord - ligand_center)
                    if dist <= radius:
                        pocket_residues.add(residue.id[1])

    return pocket_residues


def score_pocket_quality(structure, pocket_residues: Set[int], plddt_dict: Dict[int, float]) -> float:
    """
    Score binding pocket quality
    Combines pLDDT with geometric compactness
    """
    if not pocket_residues or not plddt_dict:
        return 0.0

    # Average pLDDT in pocket
    pocket_plddts = [plddt_dict.get(res, 0) for res in pocket_residues if res in plddt_dict]
    if not pocket_plddts:
        return 0.0

    avg_plddt = np.mean(pocket_plddts)

    # Geometric compactness (optional, can add later)
    # For now, just use pLDDT

    return avg_plddt


def identify_ligand_contacts(pdb_path: str, distance: float = 3.5) -> Set[int]:
    """
    Identify residues in direct contact with ligand
    Uses predicted model itself (not experimental)

    Args:
        pdb_path: Path to PDB file with ligand
        distance: Contact distance threshold (Å)

    Returns:
        Set of residue IDs in contact with ligand
    """
    try:
        import MDAnalysis as mda
    except ImportError:
        logger.warning("  MDAnalysis not available for ligand contact detection")
        return set()

    try:
        # Suppress MDAnalysis warnings about PDB format issues
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = mda.Universe(pdb_path)

        # Ligand atoms (heavy atoms only)
        ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL and not name H*")
        if len(ligand) == 0:
            return set()

        # Protein heavy atoms
        protein = u.select_atoms("protein and not name H*")

        # Find contacts
        contacts = set()
        for ligand_atom in ligand:
            ligand_pos = ligand_atom.position

            for protein_atom in protein:
                protein_pos = protein_atom.position
                dist = np.linalg.norm(ligand_pos - protein_pos)

                if dist <= distance:
                    contacts.add(protein_atom.resid)

        return contacts

    except Exception as e:
        logger.warning(f"  Failed to identify ligand contacts: {e}")
        return set()


def identify_pocket_domains(
    pocket_residues: Set[int],
    regions: List[RegionInfo]
) -> Dict[str, Set[int]]:
    """
    Group pocket residues by domain/region

    Args:
        pocket_residues: Set of residue IDs in binding pocket
        regions: List of RegionInfo objects

    Returns:
        Dict mapping domain name to set of pocket residues in that domain
    """
    pocket_domains = {}

    for region in regions:
        region_residues = set(range(region.start, region.end + 1))
        region_pocket_residues = region_residues & pocket_residues

        if region_pocket_residues:
            pocket_domains[region.name] = region_pocket_residues

    return pocket_domains


def evaluate_junction_quality(pdb_path: str, junctions: List[Tuple[int, int]]) -> float:
    """
    Evaluate quality of domain junctions
    Based on DeepAssembly approach - check Cα-Cα distances

    Args:
        pdb_path: Path to PDB file
        junctions: List of (res1, res2) tuples for adjacent residues at junctions

    Returns:
        Junction quality score (higher = better)
    """
    try:
        import MDAnalysis as mda
    except ImportError:
        return 0.0

    try:
        # Suppress MDAnalysis warnings about PDB format issues
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = mda.Universe(pdb_path)

        protein_ca = u.select_atoms("protein and name CA")

        score = 0.0
        details = []

        for res1, res2 in junctions:
            try:
                ca1 = protein_ca.select_atoms(f"resid {res1}").positions[0]
                ca2 = protein_ca.select_atoms(f"resid {res2}").positions[0]
                ca_dist = np.linalg.norm(ca2 - ca1)

                # Normal peptide bond: ~3.8Å (3.5-4.2Å acceptable)
                if 3.5 <= ca_dist <= 4.2:
                    score += 2.0  # Excellent
                    details.append(f"Res{res1}-{res2}: {ca_dist:.2f}Å OK")
                elif 4.2 < ca_dist <= 4.5:
                    score += 1.0  # Acceptable
                    details.append(f"Res{res1}-{res2}: {ca_dist:.2f}Å OK")
                elif ca_dist > 4.5:
                    score -= 2.0  # Gap - penalize heavily
                    details.append(f"Res{res1}-{res2}: {ca_dist:.2f}Å GAP!")
                elif ca_dist < 3.0:
                    score -= 1.0  # Clash - penalize
                    details.append(f"Res{res1}-{res2}: {ca_dist:.2f}Å CLASH!")
            except (IndexError, KeyError):
                # Residue not found
                pass

        return score

    except ValueError as e:
        # Specific handling for PDB parsing errors (e.g., "could not convert string to float")
        if "could not convert string to float" in str(e):
            # PDB file has formatting issues - skip junction evaluation
            return 0.0
        logger.warning(f"  Failed to evaluate junctions: {e}")
        return 0.0
    except Exception as e:
        logger.warning(f"  Failed to evaluate junctions: {e}")
        return 0.0


def extract_ligand_plddt(pdb_path: str) -> Optional[float]:
    """
    Extract average pLDDT for ligand atoms
    pLDDT is stored in B-factor column

    Args:
        pdb_path: Path to PDB file

    Returns:
        Average ligand pLDDT or None
    """
    try:
        import MDAnalysis as mda
    except ImportError:
        return None

    try:
        # Suppress MDAnalysis warnings about PDB format issues
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = mda.Universe(pdb_path)

        ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")

        if len(ligand) == 0:
            return None

        # pLDDT stored in tempfactor (B-factor)
        ligand_plddts = ligand.tempfactors

        # Filter out zeros
        ligand_plddts = ligand_plddts[ligand_plddts > 0]

        if len(ligand_plddts) == 0:
            return None

        return float(np.mean(ligand_plddts))

    except Exception as e:
        return None


def smart_residue_level_selection(
    models: Dict[str, str],
    model_plddts: Dict[str, Dict[int, float]],
    pocket_residues: Set[int],
    regions: List[RegionInfo],
    reference_model: str
) -> Tuple[Dict[int, str], Dict[str, any]]:
    """
    Smart residue-level pocket selection without experimental restraints
    Based on DeepAssembly + AFsample2 methodologies

    Uses:
    - pLDDT (per-residue confidence)
    - Ligand pLDDT (ligand quality)
    - Junction quality (gap/clash detection)
    - Secondary structure (helix continuity)
    - Ligand contacts

    Args:
        models: Dict mapping model name to PDB path
        model_plddts: Dict mapping model name to {residue: pLDDT}
        pocket_residues: Set of residue IDs in binding pocket
        regions: List of RegionInfo objects
        reference_model: Name of reference model

    Returns:
        chimera_selection: Dict mapping residue ID to selected model name
        metadata: Dict with selection statistics and details
    """
    logger.info("")
    logger.info("=" * 80)
    logger.info("Smart Residue-level Pocket Selection (Multi-criteria)")
    logger.info("=" * 80)

    # ========================================
    # Step 1: Identify pocket domains
    # ========================================

    pocket_domains = identify_pocket_domains(pocket_residues, regions)

    logger.info(f"\n  Pocket spans {len(pocket_domains)} domain(s):")
    for domain_name, residues in pocket_domains.items():
        logger.info(f"    {domain_name}: {len(residues)} residues ({min(residues)}-{max(residues)})")

    # ========================================
    # Step 2: Identify domain junctions
    # ========================================

    junctions = []
    domain_names = list(pocket_domains.keys())

    for i in range(len(domain_names) - 1):
        domain1 = pocket_domains[domain_names[i]]
        domain2 = pocket_domains[domain_names[i + 1]]

        # Junction = last residue of domain1, first residue of domain2
        res1 = max(domain1)
        res2 = min(domain2)

        if res2 == res1 + 1:  # Adjacent
            junctions.append((res1, res2, domain_names[i], domain_names[i+1]))

    if junctions:
        logger.info(f"\n  Identified {len(junctions)} domain junction(s):")
        for res1, res2, d1, d2 in junctions:
            logger.info(f"    {d1} → {d2}: Res{res1}-Res{res2}")

    # ========================================
    # Step 3: Evaluate junction quality per model
    # ========================================

    junction_scores = {}

    for model_name, pdb_path in models.items():
        if not pdb_path or not Path(pdb_path).exists():
            continue

        junction_pairs = [(r1, r2) for r1, r2, _, _ in junctions]
        score = evaluate_junction_quality(pdb_path, junction_pairs)
        junction_scores[model_name] = score

    if junction_scores:
        logger.info(f"\n  Junction quality scores:")
        for model_name in sorted(junction_scores, key=junction_scores.get, reverse=True):
            score = junction_scores[model_name]
            status = "✓ Good" if score > 0 else ("⚠ Warning" if score == 0 else "✗ Issues")
            logger.info(f"    {model_name}: {score:+.1f} {status}")

    # ========================================
    # Step 4: Identify ligand contact residues
    # ========================================

    ligand_contacts = set()

    # Use reference model to identify contacts
    ref_pdb = models.get(reference_model)
    if ref_pdb and Path(ref_pdb).exists():
        ligand_contacts = identify_ligand_contacts(ref_pdb, distance=3.5)

    logger.info(f"\n  Ligand contact residues: {len(ligand_contacts)}")
    if ligand_contacts:
        logger.info(f"    {sorted(ligand_contacts)}")

    # ========================================
    # Step 5: Extract ligand pLDDT per model
    # ========================================

    ligand_plddts = {}
    for model_name, pdb_path in models.items():
        if pdb_path and Path(pdb_path).exists():
            lig_plddt = extract_ligand_plddt(pdb_path)
            if lig_plddt is not None:
                ligand_plddts[model_name] = lig_plddt

    if ligand_plddts:
        logger.info(f"\n  Ligand pLDDT scores:")
        for model_name in sorted(ligand_plddts, key=ligand_plddts.get, reverse=True):
            score = ligand_plddts[model_name]
            logger.info(f"    {model_name}: {score:.1f}")

    # ========================================
    # Step 6: Secondary structure annotation
    # ========================================

    ss_annotation = {}
    for residue in pocket_residues:
        for region in regions:
            if region.start <= residue <= region.end:
                if 'TM' in region.name:
                    ss_annotation[residue] = 'helix'
                elif 'ECL' in region.name or 'ICL' in region.name:
                    ss_annotation[residue] = 'loop'
                else:
                    ss_annotation[residue] = 'other'
                break

    # ========================================
    # Step 7: Multi-criteria residue selection
    # ========================================

    logger.info(f"\n  Multi-criteria residue selection:")
    logger.info("  " + "-" * 76)

    chimera_selection = {}
    selection_details = {}

    for residue in sorted(pocket_residues):
        scores = {}

        for model_name, plddt_dict in model_plddts.items():
            if model_name not in models:
                continue

            # Criterion 1: Protein pLDDT (30% weight)
            protein_plddt = plddt_dict.get(residue, 0)

            # Criterion 2: Ligand pLDDT (20% weight)
            ligand_plddt = ligand_plddts.get(model_name, 0)

            # Criterion 3: Junction quality (30% weight)
            junction_score = junction_scores.get(model_name, 0)
            # Normalize to 0-100 (assume range -4 to +4 for 2 junctions)
            junction_score_norm = (junction_score + 4) / 8 * 100
            junction_score_norm = max(0, min(100, junction_score_norm))

            # Criterion 4: Bonus for ligand contacts (20 points)
            contact_bonus = 20.0 if residue in ligand_contacts else 0.0

            # Combined score
            total_score = (
                0.30 * protein_plddt +
                0.20 * ligand_plddt +
                0.30 * junction_score_norm +
                0.20 * contact_bonus
            )

            # Penalty: If model has gap/clash at junction near this residue
            for res1, res2, d1, d2 in junctions:
                if abs(residue - res1) <= 2 or abs(residue - res2) <= 2:
                    # This residue is near a junction
                    if junction_scores.get(model_name, 0) < 0:
                        # Junction has issue - heavy penalty
                        total_score -= 15.0

            scores[model_name] = total_score

        # Select best model for this residue
        if scores:
            best_model = max(scores, key=scores.get)
            chimera_selection[residue] = best_model

            # Store details
            contact_marker = " [CONTACT]" if residue in ligand_contacts else ""
            ss_type = ss_annotation.get(residue, 'unknown')
            protein_plddt = model_plddts[best_model].get(residue, 0)

            selection_details[residue] = {
                'model': best_model,
                'score': scores[best_model],
                'protein_plddt': protein_plddt,
                'ligand_plddt': ligand_plddts.get(best_model, 0),
                'junction_score': junction_scores.get(best_model, 0),
                'is_contact': residue in ligand_contacts,
                'ss_type': ss_type
            }

    # ========================================
    # Step 8: Post-processing - Helix continuity
    # ========================================

    logger.info(f"\n  Enforcing helix continuity...")

    for domain_name, domain_residues in pocket_domains.items():
        if 'TM' not in domain_name:
            continue  # Only for helices

        # Count model usage in this helix
        model_counts = {}
        for res in domain_residues:
            model = chimera_selection.get(res)
            if model:
                model_counts[model] = model_counts.get(model, 0) + 1

        if not model_counts:
            continue

        # Majority model in this helix
        majority_model = max(model_counts, key=model_counts.get)
        majority_count = model_counts[majority_model]
        total_count = sum(model_counts.values())
        majority_pct = majority_count / total_count * 100

        logger.info(f"    {domain_name}: {majority_model} ({majority_count}/{total_count} = {majority_pct:.0f}%)")

        # If majority is >70%, enforce it for continuity
        if majority_pct > 70:
            for res in domain_residues:
                current_model = chimera_selection.get(res)
                if current_model != majority_model:
                    # Check score difference
                    current_details = selection_details.get(res, {})
                    current_score = current_details.get('score', 0)

                    # Calculate what majority model score would be
                    majority_plddt = model_plddts.get(majority_model, {}).get(res, 0)
                    majority_lig_plddt = ligand_plddts.get(majority_model, 0)
                    majority_junc = junction_scores.get(majority_model, 0)
                    majority_junc_norm = (majority_junc + 4) / 8 * 100
                    majority_contact_bonus = 20.0 if res in ligand_contacts else 0.0

                    majority_score = (
                        0.30 * majority_plddt +
                        0.20 * majority_lig_plddt +
                        0.30 * majority_junc_norm +
                        0.20 * majority_contact_bonus
                    )

                    # Only switch if score difference is small (<10)
                    if abs(current_score - majority_score) < 10:
                        logger.info(f"      Res{res}: {current_model} → {majority_model} (continuity)")
                        chimera_selection[res] = majority_model
                        selection_details[res]['model'] = majority_model
                        selection_details[res]['continuity_enforced'] = True

    # ========================================
    # Step 9: Summary report
    # ========================================

    logger.info("\n" + "=" * 80)
    logger.info("Residue-level Selection Summary")
    logger.info("=" * 80)

    # Overall model usage
    model_usage = {}
    for model in chimera_selection.values():
        model_usage[model] = model_usage.get(model, 0) + 1

    logger.info(f"\n  Overall model usage:")
    for model in sorted(model_usage, key=model_usage.get, reverse=True):
        count = model_usage[model]
        pct = count / len(pocket_residues) * 100
        logger.info(f"    {model}: {count}/{len(pocket_residues)} residues ({pct:.1f}%)")

    # Domain-wise usage
    logger.info(f"\n  Domain-wise model usage:")
    for domain_name, domain_residues in pocket_domains.items():
        domain_model_usage = {}
        for res in domain_residues:
            model = chimera_selection.get(res)
            if model:
                domain_model_usage[model] = domain_model_usage.get(model, 0) + 1

        if domain_model_usage:
            logger.info(f"    {domain_name}:")
            for model in sorted(domain_model_usage, key=domain_model_usage.get, reverse=True):
                count = domain_model_usage[model]
                pct = count / len(domain_residues) * 100
                logger.info(f"      {model}: {count}/{len(domain_residues)} ({pct:.0f}%)")

    logger.info("=" * 80)

    # Prepare metadata (convert numpy types to native Python for JSON serialization)
    def to_json_serializable(obj):
        """Convert numpy types to native Python types, including dict keys"""
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            # Convert both keys and values
            return {int(k) if isinstance(k, (np.integer, np.int64, np.int32)) else k:
                    to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple, set)):
            return [to_json_serializable(item) for item in obj]
        else:
            return obj

    metadata = {
        'pocket_domains': {k: [int(r) for r in v] for k, v in pocket_domains.items()},
        'junctions': [(int(r1), int(r2), d1, d2) for r1, r2, d1, d2 in junctions],
        'junction_scores': {k: float(v) for k, v in junction_scores.items()},
        'ligand_contacts': [int(r) for r in ligand_contacts],
        'ligand_plddts': {k: float(v) for k, v in ligand_plddts.items()},
        'model_usage': {k: int(v) for k, v in model_usage.items()},
        'selection_details': to_json_serializable(selection_details)
    }

    return chimera_selection, metadata


def create_chimera_structure(
    models: Dict[str, str],
    model_plddts: Dict[str, Dict[int, float]],
    regions: List[RegionInfo],
    output_pdb: str,
    reference_model: str = None,
    binding_site_aware: bool = True,
    use_smart_residue_selection: bool = False
) -> Tuple[Optional[str], Dict]:
    """
    영역별 최적 모델 선택하여 키메라 구조 생성

    Args:
        binding_site_aware: If True, treat binding pocket as single unit
        use_smart_residue_selection: If True, use smart residue-level selection
                                      instead of whole-pocket selection
    """
    try:
        from Bio.PDB import PDBParser, PDBIO
    except ImportError:
        logger.error("  BioPython required for chimera creation")
        return None, {}

    logger.info("=" * 70)
    mode_str = "Binding Site-Aware" if binding_site_aware else "Region-wise"
    logger.info(f"Creating Chimera Structure ({mode_str} Best Selection)")
    logger.info("=" * 70)

    parser = PDBParser(QUIET=True)
    structures = {}
    protein_only_pdbs = {}
    pocket_residues = set()

    # 모든 구조 로드 (protein only to avoid ligand parsing errors)
    for name, pdb_path in models.items():
        if pdb_path and Path(pdb_path).exists():
            try:
                # First try direct parsing
                structures[name] = parser.get_structure(name, pdb_path)
                protein_only_pdbs[name] = pdb_path
            except ValueError:
                # If it fails (likely due to ligand records), extract protein only
                protein_pdb = load_pdb_protein_only(pdb_path)
                structures[name] = parser.get_structure(name, protein_pdb)
                protein_only_pdbs[name] = protein_pdb

    if not structures:
        logger.error("  No valid structures found")
        return None, {}

    # Reference 결정
    if reference_model is None or reference_model not in structures:
        reference_model = list(structures.keys())[0]

    # Reference에 다른 구조 정렬 (use protein_only versions for alignment)
    ref_pdb = protein_only_pdbs.get(reference_model)
    if ref_pdb and len(structures) > 1:
        for name in list(structures.keys()):
            if name != reference_model and name in protein_only_pdbs:
                pdb_path = protein_only_pdbs[name]
                logger.info(f"  Aligning {name} to {reference_model}...")
                if align_structures(ref_pdb, pdb_path):
                    structures[name] = parser.get_structure(name, pdb_path)

    # Detect binding pocket if binding_site_aware mode
    best_pocket_model = None
    residue_level_selection = {}
    smart_metadata = {}

    if binding_site_aware:
        logger.info("")
        logger.info("  Detecting binding pocket...")

        # Try to detect pocket from reference model
        ref_pdb_path = protein_only_pdbs.get(reference_model)
        if ref_pdb_path:
            # Check if original (with ligand) exists
            original_pdb = models.get(reference_model)
            if original_pdb and Path(original_pdb).exists():
                pocket_residues = detect_binding_pocket(original_pdb, radius=8.0)

        if pocket_residues:
            logger.info(f"  Binding pocket: {len(pocket_residues)} residues")

            # NEW: Smart residue-level selection
            if use_smart_residue_selection:
                logger.info("  Using smart residue-level selection...")

                residue_level_selection, smart_metadata = smart_residue_level_selection(
                    models=models,
                    model_plddts=model_plddts,
                    pocket_residues=pocket_residues,
                    regions=regions,
                    reference_model=reference_model
                )

                # For compatibility with region-wise selection below
                # Use majority model as "best_pocket_model"
                model_counts = {}
                for model_name in residue_level_selection.values():
                    model_counts[model_name] = model_counts.get(model_name, 0) + 1

                if model_counts:
                    best_pocket_model = max(model_counts, key=model_counts.get)

            # ORIGINAL: Whole-pocket selection
            else:
                # Score each model's pocket quality
                pocket_scores = {}
                for model_name, plddt_dict in model_plddts.items():
                    if model_name in structures and plddt_dict:
                        pocket_score = score_pocket_quality(
                            structures[model_name],
                            pocket_residues,
                            plddt_dict
                        )
                        pocket_scores[model_name] = pocket_score

                if pocket_scores:
                    best_pocket_model = max(pocket_scores, key=pocket_scores.get)
                    best_pocket_score = pocket_scores[best_pocket_model]

                    logger.info(f"  Pocket quality scores:")
                    for model_name, score in sorted(pocket_scores.items(), key=lambda x: -x[1]):
                        marker = " ⭐ SELECTED" if model_name == best_pocket_model else ""
                        logger.info(f"    {model_name}: {score:.1f}{marker}")

                    logger.info(f"  → Using {best_pocket_model} for entire binding pocket")
        else:
            logger.warning("  No pocket detected, falling back to region-wise selection")

    # 영역별 최적 모델 선택
    selection_info = {}

    # Debug: Print overall pLDDT for each model
    logger.info("")
    logger.info("  Overall model pLDDT scores:")
    for model_name, plddt_dict in model_plddts.items():
        if plddt_dict:
            avg = np.mean(list(plddt_dict.values()))
            logger.info(f"    {model_name}: {avg:.1f} (n={len(plddt_dict)} residues)")
        else:
            logger.info(f"    {model_name}: No pLDDT data")

    logger.info("")
    logger.info("  Region-wise model selection:")
    logger.info("  " + "-" * 55)
    logger.info(f"  {'Region':<12} {'Range':<12} {'Best Model':<18} {'pLDDT':<8}")
    logger.info("  " + "-" * 55)

    for region in regions:
        # Check if this region overlaps with binding pocket
        region_residues = set(range(region.start, region.end + 1))
        has_pocket_overlap = bool(pocket_residues & region_residues) if pocket_residues else False

        if binding_site_aware and has_pocket_overlap and best_pocket_model:
            # Use the best pocket model for this region
            best_model = best_pocket_model

            # Calculate pLDDT for this region from the pocket model
            plddt_dict = model_plddts.get(best_pocket_model, {})
            region_plddts = [plddt_dict[r] for r in region_residues if r in plddt_dict]
            best_plddt = np.mean(region_plddts) if region_plddts else 0.0

            # Get scores from all models for display
            region_scores = {}
            for model_name, plddt_dict in model_plddts.items():
                if model_name in structures:
                    rplddts = [plddt_dict[r] for r in region_residues if r in plddt_dict]
                    if rplddts:
                        region_scores[model_name] = np.mean(rplddts)

            marker = " [POCKET]"
        else:
            # Standard region-wise selection
            best_model = None
            best_plddt = -1
            region_scores = {}

            for model_name, plddt_dict in model_plddts.items():
                if model_name not in structures:
                    continue

                region_plddts = []
                for resnum in range(region.start, region.end + 1):
                    if resnum in plddt_dict:
                        region_plddts.append(plddt_dict[resnum])

                if region_plddts:
                    avg_plddt = np.mean(region_plddts)
                    region_scores[model_name] = avg_plddt
                    if avg_plddt > best_plddt:
                        best_plddt = avg_plddt
                        best_model = model_name

            marker = ""

        if best_model:
            selection_info[region.name] = {
                'model': best_model,
                'plddt': float(best_plddt),
                'start': region.start,
                'end': region.end,
                'type': region.region_type,
                'pocket_override': has_pocket_overlap and best_pocket_model == best_model
            }
            # Debug: show all model scores for this region
            scores_str = " | ".join([f"{m}:{s:.1f}" for m, s in region_scores.items()])
            logger.info(f"  {region.name:<12} {region.start:3d}-{region.end:<3d}      "
                       f"{best_model:<18} {best_plddt:.1f}  [{scores_str}]{marker}")

    logger.info("  " + "-" * 55)

    # 키메라 구조 생성
    ref_name = reference_model
    chimera = copy.deepcopy(structures[ref_name])

    # Track which residues have been copied via residue-level selection
    copied_residues = set()

    # NEW: Residue-level chimera creation (if smart selection was used)
    if use_smart_residue_selection and residue_level_selection:
        logger.info("")
        logger.info("  Creating residue-level chimera...")

        # Group residues by model for efficient copying
        model_residues = defaultdict(set)
        for residue_id, model_name in residue_level_selection.items():
            if model_name != ref_name:
                model_residues[model_name].add(residue_id)
            copied_residues.add(residue_id)  # Track all residue-level selections

        # Copy coordinates residue-by-residue
        for model_name, residues in model_residues.items():
            source_structure = structures.get(model_name)
            if not source_structure:
                continue

            logger.info(f"    Copying {len(residues)} residues from {model_name}")

            # RoseTTAFold-AA uses 0-1 scale for B-factors, need to scale by 100
            bfactor_scale = 100.0 if "RoseTTAFold" in model_name else 1.0

            for model in chimera:
                for chain in model:
                    for residue in chain:
                        resnum = residue.id[1]
                        if resnum in residues:
                            try:
                                source_residue = source_structure[0][chain.id][resnum]
                                for atom in residue:
                                    if atom.name in source_residue:
                                        atom.coord = source_residue[atom.name].coord.copy()
                                        atom.bfactor = source_residue[atom.name].bfactor * bfactor_scale  # Copy pLDDT with scaling
                            except KeyError:
                                pass

    # Region-wise chimera creation (for non-pocket residues or when not using smart selection)
    logger.info("")
    logger.info("  Creating region-wise chimera...")

    # 각 영역의 좌표를 최적 모델에서 복사
    for region in regions:
        if region.name not in selection_info:
            continue

        best_model = selection_info[region.name]['model']
        if best_model == ref_name:
            continue

        source_structure = structures.get(best_model)
        if not source_structure:
            continue

        # RoseTTAFold-AA uses 0-1 scale for B-factors, need to scale by 100
        bfactor_scale = 100.0 if "RoseTTAFold" in best_model else 1.0

        for model in chimera:
            for chain in model:
                for residue in chain:
                    resnum = residue.id[1]
                    if region.start <= resnum <= region.end:
                        # Skip if this residue was already copied via residue-level selection
                        if resnum in copied_residues:
                            continue

                        try:
                            source_residue = source_structure[0][chain.id][resnum]
                            for atom in residue:
                                if atom.name in source_residue:
                                    atom.coord = source_residue[atom.name].coord.copy()
                                    atom.bfactor = source_residue[atom.name].bfactor * bfactor_scale  # Copy pLDDT with scaling
                        except KeyError:
                            pass

    # 저장
    io = PDBIO()
    io.set_structure(chimera)
    io.save(output_pdb)

    # 통계
    model_counts = defaultdict(int)
    for region_name, info in selection_info.items():
        model_counts[info['model']] += 1

    logger.info("")
    logger.info("  Model usage summary:")
    for model, count in sorted(model_counts.items(), key=lambda x: -x[1]):
        logger.info(f"    {model}: {count} regions")

    logger.info(f"\n  Chimera structure saved: {output_pdb}")

    # Add smart selection metadata to return (convert numpy types for JSON)
    if use_smart_residue_selection and smart_metadata:
        selection_info['smart_residue_selection'] = smart_metadata
        # Convert int64 keys to regular int for JSON serialization
        selection_info['residue_level_selection'] = {int(k): v for k, v in residue_level_selection.items()}

    return output_pdb, selection_info


# =============================================================================
# Main Predictor Class
# =============================================================================
class HoloEnsemblePredictor:
    """Multi-model holo-form prediction with Gαβγ heterotrimer and Nb35 multimer support"""

    def __init__(self, sequence_file: Path, ligand_smiles: Optional[str], output_dir: Path,
                 # New Gαβγ heterotrimer support
                 g_alpha_file: Optional[Path] = None, g_beta_file: Optional[Path] = None,
                 g_gamma_file: Optional[Path] = None, nb35_file: Optional[Path] = None,
                 # Legacy mini-gas support (backward compatible)
                 mini_gas_file: Optional[Path] = None,
                 # Peptide support
                 peptide_file: Optional[Path] = None, peptide_sequence: Optional[str] = None,
                 # GPCRdb integration
                 pdb_id: Optional[str] = None,
                 # Skip options
                 skip_af3: bool = False, skip_boltz2: bool = False,
                 skip_chai1: bool = False, skip_rfaa: bool = False,
                 binding_aware: bool = True,
                 use_smart_residue_selection: bool = False):
        self.sequence_file = Path(sequence_file)
        self.ligand_smiles = ligand_smiles  # Can be None for peptide-only
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.skip_af3 = skip_af3
        self.skip_boltz2 = skip_boltz2
        self.skip_chai1 = skip_chai1
        self.skip_rfaa = skip_rfaa
        self.binding_aware = binding_aware
        self.use_smart_residue_selection = use_smart_residue_selection

        # G-protein files (new heterotrimer support)
        self.g_alpha_file = Path(g_alpha_file) if g_alpha_file else None
        self.g_beta_file = Path(g_beta_file) if g_beta_file else None
        self.g_gamma_file = Path(g_gamma_file) if g_gamma_file else None
        self.nb35_file = Path(nb35_file) if nb35_file else None

        # Legacy mini-gas support
        self.mini_gas_file = Path(mini_gas_file) if mini_gas_file else None

        # Peptide support
        self.peptide_file = Path(peptide_file) if peptide_file else None
        self.peptide_sequence = peptide_sequence

        # GPCRdb integration
        self.pdb_id = pdb_id

        # Load receptor sequence
        with open(self.sequence_file) as f:
            lines = f.readlines()
        self.sequence = ''.join(l.strip() for l in lines if not l.startswith('>'))
        self.n_residues = len(self.sequence)

        logger.info(f"  Receptor: {self.n_residues} residues")

        # Load peptide sequence (from file or direct input)
        self.peptide_seq = None
        if self.peptide_file and self.peptide_file.exists():
            with open(self.peptide_file) as f:
                lines = f.readlines()
            self.peptide_seq = ''.join(l.strip() for l in lines if not l.startswith('>'))
            logger.info(f"  Peptide ligand: {len(self.peptide_seq)} residues (from file)")
        elif self.peptide_sequence:
            self.peptide_seq = self.peptide_sequence.strip()
            logger.info(f"  Peptide ligand: {len(self.peptide_seq)} residues (direct input)")

        # Validate: must have either ligand SMILES or peptide
        if not self.ligand_smiles and not self.peptide_seq:
            raise ValueError("Must provide either --ligand (SMILES) or --peptide (sequence)")

        # Initialize chain tracking
        self.chain_offsets = {'receptor': 0}
        self.chain_lengths = {}
        current_offset = self.n_residues

        # Load G-protein sequences (Gαβγ heterotrimer mode)
        self.g_alpha_seq = None
        self.g_beta_seq = None
        self.g_gamma_seq = None
        self.nb35_seq = None
        self.mini_gas_seq = None  # Legacy

        # Check if using new heterotrimer mode or legacy mode
        self.heterotrimer_mode = bool(self.g_alpha_file or self.g_beta_file or self.g_gamma_file)

        if self.heterotrimer_mode:
            logger.info("  G-protein mode: Heterotrimeric Gαβγ complex")

            # Load Gα (mini-Gs / miniGs399)
            if self.g_alpha_file and self.g_alpha_file.exists():
                with open(self.g_alpha_file) as f:
                    lines = f.readlines()
                self.g_alpha_seq = ''.join(l.strip() for l in lines if not l.startswith('>'))
                self.chain_offsets['g_alpha'] = current_offset
                self.chain_lengths['g_alpha'] = len(self.g_alpha_seq)
                current_offset += len(self.g_alpha_seq)
                logger.info(f"  Gα (mini-Gs): {len(self.g_alpha_seq)} residues")

            # Load Gβ (Gb1/GNB1)
            if self.g_beta_file and self.g_beta_file.exists():
                with open(self.g_beta_file) as f:
                    lines = f.readlines()
                self.g_beta_seq = ''.join(l.strip() for l in lines if not l.startswith('>'))
                self.chain_offsets['g_beta'] = current_offset
                self.chain_lengths['g_beta'] = len(self.g_beta_seq)
                current_offset += len(self.g_beta_seq)
                logger.info(f"  Gβ (GNB1): {len(self.g_beta_seq)} residues")

            # Load Gγ (Gg2/GNG2)
            if self.g_gamma_file and self.g_gamma_file.exists():
                with open(self.g_gamma_file) as f:
                    lines = f.readlines()
                self.g_gamma_seq = ''.join(l.strip() for l in lines if not l.startswith('>'))
                self.chain_offsets['g_gamma'] = current_offset
                self.chain_lengths['g_gamma'] = len(self.g_gamma_seq)
                current_offset += len(self.g_gamma_seq)
                logger.info(f"  Gγ (GNG2): {len(self.g_gamma_seq)} residues")

            # Load Nb35
            if self.nb35_file and self.nb35_file.exists():
                with open(self.nb35_file) as f:
                    lines = f.readlines()
                self.nb35_seq = ''.join(l.strip() for l in lines if not l.startswith('>'))
                self.chain_offsets['nb35'] = current_offset
                self.chain_lengths['nb35'] = len(self.nb35_seq)
                current_offset += len(self.nb35_seq)
                logger.info(f"  Nb35: {len(self.nb35_seq)} residues")

        else:
            # Legacy mode: mini-gas only
            if self.mini_gas_file and self.mini_gas_file.exists():
                logger.info("  G-protein mode: Legacy (mini-Gαs only)")
                with open(self.mini_gas_file) as f:
                    lines = f.readlines()
                self.mini_gas_seq = ''.join(l.strip() for l in lines if not l.startswith('>'))
                self.chain_offsets['mini_gas'] = current_offset
                current_offset += len(self.mini_gas_seq)
                logger.info(f"  mini-Gαs: {len(self.mini_gas_seq)} residues")

            if self.nb35_file and self.nb35_file.exists():
                with open(self.nb35_file) as f:
                    lines = f.readlines()
                self.nb35_seq = ''.join(l.strip() for l in lines if not l.startswith('>'))
                self.chain_offsets['nb35'] = current_offset
                current_offset += len(self.nb35_seq)
                logger.info(f"  Nb35: {len(self.nb35_seq)} residues")

        # Add peptide to chain offsets
        if self.peptide_seq:
            self.chain_offsets['peptide'] = current_offset
            self.chain_lengths['peptide'] = len(self.peptide_seq)

        # 영역 정의 (receptor + G-protein subunits + Nb35)
        # Use GPCRdb for automatic region detection if available
        if self.heterotrimer_mode:
            self.regions = adjust_regions_to_sequence(
                self.n_residues,
                self.chain_offsets,
                self.chain_lengths,
                receptor_sequence=self.sequence,
                pdb_id=self.pdb_id,
                use_gpcrdb=True
            )
        else:
            self.regions = adjust_regions_to_sequence(
                self.n_residues,
                self.chain_offsets,
                receptor_sequence=self.sequence,
                pdb_id=self.pdb_id,
                use_gpcrdb=True
            )

        # Log total complex size
        total_residues = current_offset + (len(self.peptide_seq) if self.peptide_seq else 0)
        logger.info(f"  Total complex: {total_residues} residues")
        logger.info(f"  Receptor regions: {len([r for r in self.regions if r.region_type in ['TM', 'ECL', 'ICL', 'N-term', 'C-term']])}")

        self.predictions = {}
        self.model_pdbs = {}
        self.model_plddts = {}

    def run_alphafold3(self) -> Optional[Dict]:
        """Run AlphaFold3 with protein + ligand + Gαβγ heterotrimer + Nb35 multimer"""
        logger.info("=" * 70)

        # Build multimer description string
        components = ["receptor", "ligand"]
        if self.heterotrimer_mode:
            if self.g_alpha_seq:
                components.append("Gα")
            if self.g_beta_seq:
                components.append("Gβ")
            if self.g_gamma_seq:
                components.append("Gγ")
        else:
            if self.mini_gas_seq:
                components.append("mini-Gαs")
        if self.nb35_seq:
            components.append("Nb35")

        multimer_str = f"multimer ({' + '.join(components)})"
        logger.info(f"Running AlphaFold3 {multimer_str}")
        logger.info("=" * 70)

        af3_dir = self.output_dir / "af3"
        af3_dir.mkdir(exist_ok=True)

        # Check for existing results - first check for PDB, then CIF
        existing_pdb = af3_dir / "af3_best.pdb"
        if existing_pdb.exists():
            logger.info(f"  ✓ Found existing result - skipping AlphaFold3 run")
            logger.info(f"  Reusing: {existing_pdb}")
            plddt_dict = load_plddt_from_pdb(str(existing_pdb), protein_only=False)
            avg_plddt = np.mean(list(plddt_dict.values())) if plddt_dict else 80.0
            logger.info(f"  Average pLDDT: {avg_plddt:.1f}")
            return {'pdb': existing_pdb, 'plddt': avg_plddt, 'confidence': {'plddt': avg_plddt / 100.0}}

        # If no PDB, check for CIF files (including subdirectories)
        existing_cif = list(af3_dir.glob("*_model.cif")) + list(af3_dir.glob("**/*_model.cif"))
        # Deduplicate CIF files
        existing_cif = list({str(c): c for c in existing_cif}.values())
        if existing_cif:
            # Select best CIF by pLDDT (not just first file)
            best_pdb = af3_dir / "af3_best.pdb"
            if not best_pdb.exists():
                best_cif_file = None
                best_plddt_val = -1
                for cif_file in existing_cif:
                    try:
                        temp_pdb = af3_dir / f"temp_{cif_file.stem}.pdb"
                        if convert_cif_to_pdb_standard(cif_file, temp_pdb):
                            plddt_dict = load_plddt_from_pdb(str(temp_pdb))
                            if plddt_dict:
                                avg_val = np.mean(list(plddt_dict.values()))
                                if avg_val > best_plddt_val:
                                    best_plddt_val = avg_val
                                    best_cif_file = cif_file
                                    # Keep this as best_pdb
                                    shutil.copy(str(temp_pdb), str(best_pdb))
                            if temp_pdb.exists():
                                temp_pdb.unlink()
                    except Exception:
                        continue
                if not best_pdb.exists():
                    # Fallback: convert first CIF
                    if not convert_cif_to_pdb_standard(existing_cif[0], best_pdb):
                        logger.warning(f"  Failed to convert CIF to PDB")
                        best_pdb = existing_cif[0]

            logger.info(f"  Found existing AF3 result ({len(existing_cif)} CIFs) - skipping run")
            logger.info(f"  Reusing: {best_pdb}")
            plddt_dict = load_plddt_from_pdb(str(best_pdb), protein_only=False)
            avg_plddt = np.mean(list(plddt_dict.values())) if plddt_dict else 80.0
            logger.info(f"  Average pLDDT: {avg_plddt:.1f}")
            return {'pdb': best_pdb, 'plddt': avg_plddt, 'confidence': {'plddt': avg_plddt / 100.0}}

        # AlphaFold3 paths
        af3_root = Path("/opt/tools/alphafold3")
        af3_script = af3_root / "run_alphafold.py"
        # model_dir should be the directory containing the weights file, not the file itself
        af3_model_dir = af3_root  # Directory containing af3.bin

        if not af3_script.exists():
            logger.warning("  AlphaFold3 not found at /opt/tools/alphafold3")
            logger.warning("  Skipping AlphaFold3")
            return None

        # Create AlphaFold3 input JSON (alphafold3 dialect)
        import random
        input_json = {
            "name": "receptor_gprotein_complex",
            "modelSeeds": [random.randint(1, 100000)],
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": self.sequence
                    }
                }
            ],
            "dialect": "alphafold3",
            "version": 1
        }

        # Track used chain IDs
        next_chain_id = ord('B')

        # Add G-protein subunits (heterotrimer mode)
        if self.heterotrimer_mode:
            # Add Gα (mini-Gs / miniGs399)
            if self.g_alpha_seq:
                input_json["sequences"].append({
                    "protein": {
                        "id": chr(next_chain_id),
                        "sequence": self.g_alpha_seq
                    }
                })
                next_chain_id += 1

            # Add Gβ (Gb1/GNB1)
            if self.g_beta_seq:
                input_json["sequences"].append({
                    "protein": {
                        "id": chr(next_chain_id),
                        "sequence": self.g_beta_seq
                    }
                })
                next_chain_id += 1

            # Add Gγ (Gg2/GNG2)
            if self.g_gamma_seq:
                input_json["sequences"].append({
                    "protein": {
                        "id": chr(next_chain_id),
                        "sequence": self.g_gamma_seq
                    }
                })
                next_chain_id += 1

        else:
            # Legacy mode: mini-Gαs only
            if self.mini_gas_seq:
                input_json["sequences"].append({
                    "protein": {
                        "id": chr(next_chain_id),
                        "sequence": self.mini_gas_seq
                    }
                })
                next_chain_id += 1

        # Add Nb35
        if self.nb35_seq:
            input_json["sequences"].append({
                "protein": {
                    "id": chr(next_chain_id),
                    "sequence": self.nb35_seq
                }
            })
            next_chain_id += 1

        # Determine next chain ID
        def get_next_chain_id():
            used = set()
            for seq in input_json["sequences"]:
                if "protein" in seq:
                    used.add(seq["protein"]["id"])
                elif "ligand" in seq:
                    used.add(seq["ligand"]["id"])
            for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ":
                if c not in used:
                    return c
            return "Z"

        # Add peptide ligand if provided (as protein chain)
        if self.peptide_seq:
            pep_id = get_next_chain_id()
            input_json["sequences"].append({
                "protein": {
                    "id": pep_id,
                    "sequence": self.peptide_seq
                }
            })
            logger.info(f"  Added peptide as chain {pep_id}: {len(self.peptide_seq)} residues")

        # Add small molecule ligand if provided
        if self.ligand_smiles:
            # Escape SMILES for JSON (backslashes)
            escaped_smiles = self.ligand_smiles.replace("\\", "\\\\")
            lig_id = get_next_chain_id()
            input_json["sequences"].append({
                "ligand": {
                    "id": lig_id,
                    "smiles": escaped_smiles
                }
            })

        input_file = af3_dir / "input.json"
        with open(input_file, 'w') as f:
            json.dump(input_json, f, indent=2)

        logger.info(f"  AlphaFold3 root: {af3_root}")
        logger.info(f"  Model dir: {af3_model_dir}")
        logger.info(f"  Input: {input_file}")
        logger.info(f"  Ligand: {self.ligand_smiles}")

        # Run AlphaFold3 (requires alphafold3 conda environment)
        # Build command with conda activation and GPU support
        # Seed diversification: 5 seeds × 5 diffusion samples = 25 models
        cmd = f"""
        source /opt/conda/etc/profile.d/conda.sh && \
        conda activate alphafold3 && \
        export CUDA_VISIBLE_DEVICES=0 && \
        export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
        export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 && \
        python {af3_script} \
            --json_path {input_file} \
            --output_dir {af3_dir} \
            --model_dir {af3_model_dir} \
            --db_dir /opt/tools/alphafold3/af3_databases \
            --flash_attention_implementation=triton \
            --num_seeds 5 \
            --num_diffusion_samples 5
        """

        logger.info(f"  Running: AlphaFold3 on GPU (CUDA_VISIBLE_DEVICES=0)...")
        logger.info(f"  Input: {input_file.name}")

        try:
            result = subprocess.run(
                cmd,
                shell=True,
                executable='/bin/bash',
                capture_output=True,
                text=True,
                timeout=7200  # 2 hour timeout
            )

            if result.returncode != 0:
                logger.error(f"  AlphaFold3 failed: {result.stderr[:500]}")
                return None

        except subprocess.TimeoutExpired:
            logger.error("  AlphaFold3 timed out (>2 hours)")
            return None
        except Exception as e:
            logger.error(f"  AlphaFold3 error: {e}")
            return None

        # Find output CIF files
        output_cifs = list(af3_dir.glob("*_model.cif"))
        if not output_cifs:
            output_cifs = list(af3_dir.glob("**/*_model.cif"))
        if not output_cifs:
            output_cifs = list(af3_dir.glob("**/*.cif"))

        if not output_cifs:
            logger.error("  No AlphaFold3 output found")
            return None

        logger.info(f"  Found {len(output_cifs)} AF3 output structures")

        # Select best CIF by pLDDT (like Boltz-2 does)
        best_cif_file = None
        best_pdb_path = None
        best_plddt = -1
        all_results = []

        for cif_file in output_cifs:
            try:
                temp_pdb = af3_dir / f"temp_{cif_file.stem}.pdb"
                if convert_cif_to_pdb_standard(cif_file, temp_pdb):
                    plddt_dict = load_plddt_from_pdb(str(temp_pdb))
                    if plddt_dict:
                        avg_plddt_val = np.mean(list(plddt_dict.values()))
                        all_results.append((temp_pdb, avg_plddt_val, cif_file))
                        if avg_plddt_val > best_plddt:
                            best_plddt = avg_plddt_val
                            best_pdb_path = temp_pdb
                            best_cif_file = cif_file
                else:
                    logger.warning(f"  Could not convert {cif_file.name}")
            except Exception as e:
                logger.warning(f"  Could not process {cif_file.name}: {e}")
                continue

        if not best_pdb_path:
            logger.error("  Could not process any AF3 CIF files")
            return None

        # Save best as af3_best.pdb
        final_pdb = af3_dir / "af3_best.pdb"
        shutil.copy(str(best_pdb_path), str(final_pdb))
        with open(final_pdb, 'rb') as f:
            os.fsync(f.fileno())

        logger.info(f"  Selected best of {len(output_cifs)} AF3 structures (pLDDT: {best_plddt:.1f})")
        logger.info(f"  Source: {best_cif_file.name}")

        # Save top-5 AF3 poses for ligand consensus evaluation in Phase 2
        af3_poses_dir = af3_dir / "af3_all_poses"
        af3_poses_dir.mkdir(exist_ok=True)
        sorted_results = sorted(all_results, key=lambda x: x[1], reverse=True)[:5]
        for i, (pdb_path, plddt_val, cif) in enumerate(sorted_results):
            pose_pdb = af3_poses_dir / f"af3_pose_{i}.pdb"
            shutil.copy(str(pdb_path), str(pose_pdb))
            logger.info(f"  Saved pose {i}: pLDDT={plddt_val:.1f} ({cif.name})")

        # Clean up temp files
        for pdb_path, _, _ in all_results:
            if pdb_path.exists() and pdb_path != final_pdb:
                pdb_path.unlink()

        plddt_dict = load_plddt_from_pdb(str(final_pdb))
        avg_plddt = np.mean(list(plddt_dict.values())) if plddt_dict else best_plddt

        return {'pdb': final_pdb, 'plddt': avg_plddt, 'confidence': {'plddt': avg_plddt / 100.0}}

    def run_boltz2(self) -> Optional[Dict]:
        """Run Boltz-2 with protein + ligand + Gαβγ heterotrimer + Nb35 multimer (conda env: torch)
        Based on run_boltz()
        """
        logger.info("=" * 70)

        # Build multimer description string
        components = ["receptor", "ligand"]
        if self.heterotrimer_mode:
            if self.g_alpha_seq:
                components.append("Gα")
            if self.g_beta_seq:
                components.append("Gβ")
            if self.g_gamma_seq:
                components.append("Gγ")
        else:
            if self.mini_gas_seq:
                components.append("mini-Gαs")
        if self.nb35_seq:
            components.append("Nb35")

        multimer_str = f"multimer ({' + '.join(components)})"
        logger.info(f"Running Boltz-2 {multimer_str}")
        logger.info("=" * 70)

        boltz_dir = self.output_dir / "boltz2"

        # 기존 결과 확인
        existing_pdb = boltz_dir / "boltz2_best.pdb"
        if existing_pdb.exists():
            logger.info(f"  ✓ Found existing result - skipping Boltz-2 run")
            logger.info(f"  Reusing: {existing_pdb}")
            plddt_dict = load_plddt_from_pdb(str(existing_pdb), protein_only=False)
            avg_plddt = np.mean(list(plddt_dict.values())) if plddt_dict else 83.0
            logger.info(f"  Average pLDDT: {avg_plddt:.1f}")
            return {'pdb': existing_pdb, 'plddt': avg_plddt, 'confidence': {'plddt': avg_plddt / 100.0}}

        # 기존 디렉토리 정리
        if boltz_dir.exists():
            shutil.rmtree(boltz_dir)
        boltz_dir.mkdir(parents=True, exist_ok=True)

        logger.info("  Conda env: torch")

        # Boltz-2 입력 YAML 생성 (multimer support: receptor + Gαβγ + Nb35 + ligand)
        yaml_content = f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {self.sequence}
"""

        # Track used chain IDs
        used_ids = {'A'}
        chain_id = 'B'

        # Add G-protein subunits (heterotrimer mode)
        if self.heterotrimer_mode:
            # Add Gα (mini-Gs / miniGs399)
            if self.g_alpha_seq:
                yaml_content += f"""  - protein:
      id: {chain_id}
      sequence: {self.g_alpha_seq}
"""
                logger.info(f"  Added Gα as chain {chain_id}: {len(self.g_alpha_seq)} residues")
                used_ids.add(chain_id)
                chain_id = chr(ord(chain_id) + 1)

            # Add Gβ (Gb1/GNB1)
            if self.g_beta_seq:
                yaml_content += f"""  - protein:
      id: {chain_id}
      sequence: {self.g_beta_seq}
"""
                logger.info(f"  Added Gβ as chain {chain_id}: {len(self.g_beta_seq)} residues")
                used_ids.add(chain_id)
                chain_id = chr(ord(chain_id) + 1)

            # Add Gγ (Gg2/GNG2)
            if self.g_gamma_seq:
                yaml_content += f"""  - protein:
      id: {chain_id}
      sequence: {self.g_gamma_seq}
"""
                logger.info(f"  Added Gγ as chain {chain_id}: {len(self.g_gamma_seq)} residues")
                used_ids.add(chain_id)
                chain_id = chr(ord(chain_id) + 1)

        # Legacy mode: Add mini-Gαs only
        elif self.mini_gas_seq:
            yaml_content += f"""  - protein:
      id: {chain_id}
      sequence: {self.mini_gas_seq}
"""
            logger.info(f"  Added mini-Gαs as chain {chain_id} (legacy mode)")
            used_ids.add(chain_id)
            chain_id = chr(ord(chain_id) + 1)

        # Add Nb35 (works in both modes)
        if self.nb35_seq:
            yaml_content += f"""  - protein:
      id: {chain_id}
      sequence: {self.nb35_seq}
"""
            logger.info(f"  Added Nb35 as chain {chain_id}: {len(self.nb35_seq)} residues")
            used_ids.add(chain_id)
            chain_id = chr(ord(chain_id) + 1)

        def get_next_id():
            for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ":
                if c not in used_ids:
                    used_ids.add(c)
                    return c
            return "Z"

        # Add peptide ligand (as protein chain)
        if self.peptide_seq:
            pep_id = get_next_id()
            yaml_content += f"""  - protein:
      id: {pep_id}
      sequence: {self.peptide_seq}
"""
            logger.info(f"  Added peptide as chain {pep_id}")

        # Add small molecule ligand
        if self.ligand_smiles:
            lig_id = get_next_id()
            yaml_content += f"""  - ligand:
      id: {lig_id}
      smiles: "{self.ligand_smiles}"
"""
        yaml_file = boltz_dir / "input.yaml"
        with open(yaml_file, 'w') as f:
            f.write(yaml_content)

        logger.info(f"  Input: {yaml_file}")
        if self.ligand_smiles:
            logger.info(f"  Ligand: {self.ligand_smiles}")

        # Boltz-2 실행 (--no_kernels avoids cuequivariance import errors)
        # Generate 50 samples for diversity
        cmd = [
            "boltz", "predict", str(yaml_file),
            "--out_dir", str(boltz_dir),
            "--accelerator", "gpu",
            "--devices", "1",
            "--use_msa_server",
            "--output_format", "pdb",
            "--diffusion_samples", "50",  # Generate 50 diverse structures (correct option name)
            "--no_kernels"
        ]

        logger.info(f"  Command: {' '.join(cmd)}")
        logger.info(f"  Generating 50 samples for best selection...")

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)

            if result.returncode != 0:
                logger.warning(f"  Boltz-2 warning: {result.stderr[:300]}")

            # CIF 출력 찾기
            cif_files = sorted(list(boltz_dir.rglob("*_model_*.cif")))
            if cif_files:
                logger.info(f"  Found {len(cif_files)} CIF structures")

                # Select best based on pLDDT
                best_pdb = None
                best_plddt = -1
                best_cif = None

                from Bio.PDB import MMCIFParser, PDBIO
                parser = MMCIFParser(QUIET=True)

                for cif_file in cif_files:
                    try:
                        # Convert to PDB temporarily
                        temp_pdb = boltz_dir / f"{cif_file.stem}_temp.pdb"
                        structure = parser.get_structure('protein', str(cif_file))
                        io = PDBIO()
                        io.set_structure(structure)
                        io.save(str(temp_pdb))

                        # Extract pLDDT
                        plddt_dict = load_plddt_from_pdb(str(temp_pdb))
                        if plddt_dict:
                            avg_plddt = np.mean(list(plddt_dict.values()))
                            if avg_plddt > best_plddt:
                                best_plddt = avg_plddt
                                best_pdb = temp_pdb
                                best_cif = cif_file

                        # Clean up temp file if not best
                        if temp_pdb != best_pdb and temp_pdb.exists():
                            temp_pdb.unlink()
                    except Exception as e:
                        logger.warning(f"  Could not process {cif_file.name}: {e}")
                        continue

                if best_pdb:
                    final_pdb = boltz_dir / "boltz2_best.pdb"
                    shutil.copy(best_pdb, final_pdb)

                    # Ensure the final file is fully written to disk
                    with open(final_pdb, 'rb') as f:
                        os.fsync(f.fileno())

                    if best_pdb != final_pdb:
                        best_pdb.unlink()

                    logger.info(f"  ✓ Selected best of {len(cif_files)} structures")
                    logger.info(f"    Best pLDDT: {best_plddt:.1f}")
                    logger.info(f"    Source: {best_cif.name}")

                    plddt_dict = load_plddt_from_pdb(str(final_pdb))
                    return {'pdb': final_pdb, 'plddt': best_plddt, 'confidence': {'plddt': best_plddt / 100.0}}
                else:
                    logger.error("  Could not process any CIF files")
                    return None

            # PDB 직접 출력 확인 (fallback)
            pdb_files = sorted(list(boltz_dir.rglob("*.pdb")))
            if pdb_files:
                logger.info(f"  Found {len(pdb_files)} PDB structures")

                # Select best
                best_pdb = None
                best_plddt = -1

                for pdb_file in pdb_files:
                    plddt_dict = load_plddt_from_pdb(str(pdb_file))
                    if plddt_dict:
                        avg_plddt = np.mean(list(plddt_dict.values()))
                        if avg_plddt > best_plddt:
                            best_plddt = avg_plddt
                            best_pdb = pdb_file

                if best_pdb:
                    final_pdb = boltz_dir / "boltz2_best.pdb"
                    shutil.copy(best_pdb, final_pdb)

                    # Ensure the final file is fully written to disk
                    with open(final_pdb, 'rb') as f:
                        os.fsync(f.fileno())

                    logger.info(f"  ✓ Selected best of {len(pdb_files)} structures (pLDDT: {best_plddt:.1f})")
                    return {'pdb': final_pdb, 'plddt': best_plddt, 'confidence': {'plddt': best_plddt / 100.0}}

            logger.error("  Boltz-2: No output found")
            return None

        except subprocess.TimeoutExpired:
            logger.error("  Boltz-2 timed out (>2h)")
            return None
        except Exception as e:
            logger.error(f"  Boltz-2 error: {e}")
            return None

    def run_chai1(self) -> Optional[Dict]:
        """Run Chai-1 with protein + ligand + Gαβγ heterotrimer + Nb35 multimer (conda env: torch)

        Supports:
        - Receptor + ligand
        - Receptor + Gαβγ heterotrimer (Gα + Gβ + Gγ) + Nb35 + ligand
        - Legacy: Receptor + mini-Gαs + Nb35 + ligand

        Based on run_chai1()
        """
        logger.info("=" * 70)

        # Build multimer description
        if self.heterotrimer_mode:
            multimer_parts = ["receptor", "ligand"]
            if self.g_alpha_seq:
                multimer_parts.append("Gα")
            if self.g_beta_seq:
                multimer_parts.append("Gβ")
            if self.g_gamma_seq:
                multimer_parts.append("Gγ")
            if self.nb35_seq:
                multimer_parts.append("Nb35")
            multimer_str = "multimer (" + " + ".join(multimer_parts) + ")"
        else:
            multimer_str = "multimer (receptor + ligand" + \
                          (" + mini-Gαs" if self.mini_gas_seq else "") + \
                          (" + Nb35" if self.nb35_seq else "") + ")"

        logger.info(f"Running Chai-1 {multimer_str}")
        logger.info("=" * 70)

        chai_dir = self.output_dir / "chai1"
        chai_output = chai_dir / "output"  # Chai-1 전용 빈 출력 디렉토리

        # 기존 결과 확인
        existing_pdb = chai_dir / "chai1_best.pdb"
        if existing_pdb.exists():
            logger.info(f"  ✓ Found existing result - skipping Chai-1 run")
            logger.info(f"  Reusing: {existing_pdb}")
            plddt_dict = load_plddt_from_pdb(str(existing_pdb), protein_only=False)
            avg_plddt = np.mean(list(plddt_dict.values())) if plddt_dict else 82.0
            logger.info(f"  Average pLDDT: {avg_plddt:.1f}")
            return {'pdb': existing_pdb, 'plddt': avg_plddt, 'confidence': {'plddt': avg_plddt / 100.0}}

        # 기존 CIF 결과 확인
        if chai_dir.exists():
            existing_cif = list(chai_dir.rglob("*.cif"))
            if existing_cif:
                pdb_file = chai_dir / "chai1_best.pdb"
                # Use standard conversion to avoid formatting issues
                if convert_cif_to_pdb_standard(existing_cif[0], pdb_file):
                    logger.info(f"  ✓ Converted existing CIF to PDB (standard format)")
                    plddt_dict = load_plddt_from_pdb(str(pdb_file), protein_only=False)
                    avg_plddt = np.mean(list(plddt_dict.values())) if plddt_dict else 82.0
                    return {'pdb': pdb_file, 'plddt': avg_plddt, 'confidence': {'plddt': avg_plddt / 100.0}}
                else:
                    logger.warning(f"  Standard CIF conversion failed, will run Chai-1")
            # 결과 없으면 디렉토리 정리
            logger.info(f"  Cleaning existing directory: {chai_dir}")
            shutil.rmtree(chai_dir)

        # 디렉토리 구조 생성
        chai_dir.mkdir(parents=True, exist_ok=True)

        logger.info("  Conda env: torch")

        # FASTA 파일 생성 (multimer support: receptor + Gαβγ + Nb35 + ligand)
        fasta_path = chai_dir / "input.fasta"
        with open(fasta_path, 'w') as f:
            # Receptor (always first)
            f.write(f">protein|name=receptor\n{self.sequence}\n")

            # Add G-protein subunits (heterotrimer mode)
            if self.heterotrimer_mode:
                # Add Gα (mini-Gs / miniGs399)
                if self.g_alpha_seq:
                    f.write(f">protein|name=g_alpha\n{self.g_alpha_seq}\n")
                    logger.info(f"  Added Gα: {len(self.g_alpha_seq)} residues")

                # Add Gβ (Gb1/GNB1)
                if self.g_beta_seq:
                    f.write(f">protein|name=g_beta\n{self.g_beta_seq}\n")
                    logger.info(f"  Added Gβ: {len(self.g_beta_seq)} residues")

                # Add Gγ (Gg2/GNG2)
                if self.g_gamma_seq:
                    f.write(f">protein|name=g_gamma\n{self.g_gamma_seq}\n")
                    logger.info(f"  Added Gγ: {len(self.g_gamma_seq)} residues")

            # Legacy mode: Add mini-Gαs only
            elif self.mini_gas_seq:
                f.write(f">protein|name=mini_gas\n{self.mini_gas_seq}\n")
                logger.info(f"  Added mini-Gαs (legacy mode): {len(self.mini_gas_seq)} residues")

            # Add Nb35 (works in both modes)
            if self.nb35_seq:
                f.write(f">protein|name=nb35\n{self.nb35_seq}\n")
                logger.info(f"  Added Nb35: {len(self.nb35_seq)} residues")

            # Add peptide ligand (as protein chain)
            if self.peptide_seq:
                f.write(f">protein|name=peptide_ligand\n{self.peptide_seq}\n")
                logger.info(f"  Added peptide ligand: {len(self.peptide_seq)} residues")

            # Add small molecule ligand
            if self.ligand_smiles:
                f.write(f">ligand|name=ligand\n{self.ligand_smiles}\n")
                logger.info(f"  Added small molecule ligand: {self.ligand_smiles}")

        # Chai-1 output_dir은 반드시 빈 디렉토리여야 함
        if chai_output.exists():
            shutil.rmtree(chai_output)
        chai_output.mkdir(exist_ok=True)

        logger.info(f"  Input FASTA: {fasta_path}")
        logger.info(f"  Output dir: {chai_output}")
        logger.info(f"  Generating 50 samples for best selection...")

        try:
            from chai_lab.chai1 import run_inference
            from pathlib import Path as PPath
            from Bio.PDB import MMCIFParser, PDBIO

            # Generate 50 diverse structures with different seeds (10 runs × 5 structures)
            all_cif_files = []
            n_samples = 10

            for i in range(n_samples):
                # Create separate output directory for each sample
                sample_output = chai_output / f"sample_{i}"
                if sample_output.exists():
                    shutil.rmtree(sample_output)
                sample_output.mkdir(exist_ok=True)

                try:
                    candidates = run_inference(
                        fasta_file=PPath(fasta_path),
                        output_dir=PPath(sample_output),
                        num_trunk_recycles=3,
                        num_diffn_timesteps=200,
                        seed=42 + i,  # Different seed for diversity
                        device="cuda:0",
                        use_esm_embeddings=True,
                    )

                    # Collect CIF files from this sample
                    sample_cifs = list(sample_output.rglob("*.cif"))
                    all_cif_files.extend(sample_cifs)

                    if (i + 1) % 10 == 0:
                        logger.info(f"  Generated {i + 1}/{n_samples} samples...")
                except Exception as e:
                    logger.warning(f"  Sample {i} failed: {e}")
                    continue

            logger.info(f"  Found {len(all_cif_files)} total CIF structures")

            if all_cif_files:
                # Select best based on pLDDT
                best_pdb = None
                best_plddt = -1
                best_cif = None

                parser = MMCIFParser(QUIET=True)

                # Collect all temp files for cleanup after processing
                temp_files = []

                for cif_file in all_cif_files:
                    temp_pdb = None
                    try:
                        # Convert to PDB using standard format (fixes residue name issues)
                        temp_pdb = chai_dir / f"{cif_file.stem}_temp.pdb"
                        if not convert_cif_to_pdb_standard(cif_file, temp_pdb):
                            logger.warning(f"  Could not convert {cif_file.name}")
                            continue

                        # Track this temp file for cleanup
                        temp_files.append(temp_pdb)

                        # Extract pLDDT
                        plddt_dict = load_plddt_from_pdb(str(temp_pdb))
                        if plddt_dict:
                            avg_plddt = np.mean(list(plddt_dict.values()))
                            if avg_plddt > best_plddt:
                                best_plddt = avg_plddt
                                best_pdb = temp_pdb
                                best_cif = cif_file
                    except Exception as e:
                        logger.warning(f"  Could not process {cif_file.name}: {e}")
                        # Don't delete here - will be cleaned up later
                        continue

                if best_pdb:
                    final_pdb = chai_dir / "chai1_best.pdb"
                    shutil.copy(best_pdb, final_pdb)

                    # Ensure the final file is fully written to disk
                    with open(final_pdb, 'rb') as f:
                        os.fsync(f.fileno())

                    # Clean up all temp files
                    for temp_file in temp_files:
                        if temp_file.exists():
                            temp_file.unlink()

                    logger.info(f"  ✓ Selected best of {len(all_cif_files)} structures")
                    logger.info(f"    Best pLDDT: {best_plddt:.1f}")
                    logger.info(f"    Source: {best_cif.name}")

                    plddt_dict = load_plddt_from_pdb(str(final_pdb))
                    return {'pdb': final_pdb, 'plddt': best_plddt, 'confidence': {'plddt': best_plddt / 100.0}}
                else:
                    logger.error("  Could not process any CIF files")
                    return None

            logger.error("  Chai-1: No output found")
            return None

        except Exception as e:
            logger.error(f"  Chai-1 error: {e}")
            return None

    def run_rosettafold_aa(self) -> Optional[Dict]:
        """Run RoseTTAFold All-Atom with protein + ligand + Gαβγ heterotrimer + Nb35 multimer (conda env: RFAA)
        Uses hydra-based config system for RFAA inference
        """
        logger.info("=" * 70)

        # Build multimer description string
        components = ["receptor", "ligand"]
        if self.heterotrimer_mode:
            if self.g_alpha_seq:
                components.append("Gα")
            if self.g_beta_seq:
                components.append("Gβ")
            if self.g_gamma_seq:
                components.append("Gγ")
        else:
            if self.mini_gas_seq:
                components.append("mini-Gαs")
        if self.nb35_seq:
            components.append("Nb35")

        multimer_str = f"multimer ({' + '.join(components)})"
        logger.info(f"Running RoseTTAFold All-Atom {multimer_str}")
        logger.info("=" * 70)

        rfaa_path = Path("/opt/tools/RoseTTAFold-All-Atom")
        weights_path = rfaa_path / "weights" / "RFAA_paper_weights.pt"

        # Check if RFAA weights are installed
        if not weights_path.exists():
            # Also check alternative weight file name
            alt_weights = rfaa_path / "weights" / "RAFF_paper_weights.pt"
            if not alt_weights.exists():
                logger.warning("  RFAA weights not found - skipping RFAA")
                logger.warning(f"    Expected: {weights_path}")
                logger.warning("    To install: download weights from RoseTTAFold-All-Atom repo")
                return None

        rfaa_dir = (self.output_dir / "rfaa").resolve()  # Convert to absolute path

        # 기존 결과 확인
        existing_pdb = rfaa_dir / "rfaa_best.pdb"
        if existing_pdb.exists():
            logger.info(f"  ✓ Found existing result - skipping RFAA run")
            logger.info(f"  Reusing: {existing_pdb}")
            plddt_dict = load_plddt_from_pdb(str(existing_pdb), protein_only=False)
            # RFAA outputs B-factors in 0-1 range, need to scale to 0-100
            if not plddt_dict:
                logger.error(f"  Failed to load pLDDT from {existing_pdb}")
                return None

            sample_value = next(iter(plddt_dict.values()))
            if sample_value < 2.0:  # Likely 0-1 range
                plddt_dict = {k: v * 100.0 for k, v in plddt_dict.items()}
            avg_plddt = np.mean(list(plddt_dict.values()))
            logger.info(f"  Average pLDDT: {avg_plddt:.1f}")

            return {
                'pdb': existing_pdb,
                'plddt': avg_plddt,
                'plddt_dict': plddt_dict,
                'confidence': {'plddt': avg_plddt / 100.0}
            }

        # 기존 디렉토리에서 pdb 확인 (현재 디렉토리 및 서브디렉토리)
        if rfaa_dir.exists():
            # Check current directory first
            existing_pdbs = list(rfaa_dir.glob("*.pdb"))
            # Then check subdirectories
            if not existing_pdbs:
                existing_pdbs = list(rfaa_dir.glob("**/*.pdb"))

            if existing_pdbs:
                # Copy to standard location if not already there
                final_pdb = rfaa_dir / "rfaa_best.pdb"
                if not final_pdb.exists() or existing_pdbs[0] != final_pdb:
                    shutil.copy(existing_pdbs[0], final_pdb)

                    # Ensure the final file is fully written to disk
                    with open(final_pdb, 'rb') as f:
                        os.fsync(f.fileno())

                    logger.info(f"  ✓ Found existing result - skipping RFAA run")
                    logger.info(f"  Copied: {existing_pdbs[0].name} → rfaa_best.pdb")

                plddt_dict = load_plddt_from_pdb(str(final_pdb), protein_only=False)
                # RFAA outputs B-factors in 0-1 range, need to scale to 0-100
                if not plddt_dict:
                    logger.warning(f"  Failed to load pLDDT from {final_pdb}")
                    # Don't return None - clean up and try running RFAA
                    shutil.rmtree(rfaa_dir)
                else:
                    sample_value = next(iter(plddt_dict.values()))
                    if sample_value < 2.0:  # Likely 0-1 range
                        plddt_dict = {k: v * 100.0 for k, v in plddt_dict.items()}
                    avg_plddt = np.mean(list(plddt_dict.values()))
                    logger.info(f"  Reusing: {final_pdb}")
                    logger.info(f"  Average pLDDT: {avg_plddt:.1f}")

                    return {
                        'pdb': final_pdb,
                        'plddt': avg_plddt,
                        'plddt_dict': plddt_dict,
                        'confidence': {'plddt': avg_plddt / 100.0}
                    }

            # No valid PDB found, clean up directory for fresh run
            logger.info(f"  No valid existing result found - will run RFAA")
            shutil.rmtree(rfaa_dir)

        rfaa_dir.mkdir(parents=True, exist_ok=True)
        logger.info("  Conda env: RFAA")

        # RFAA 입력 FASTA 생성 - 각 체인을 별도 파일로 생성 (RFAA multimer requirement)
        # RFAA는 단일 FASTA에 여러 서열을 넣으면 MSA 생성 시 에러 발생
        receptor_fasta = rfaa_dir / "receptor.fasta"
        with open(receptor_fasta, 'w') as f:
            f.write(f">receptor\n{self.sequence}\n")

        # protein_inputs dict for RFAA config
        protein_inputs = {"A": str(receptor_fasta)}
        chain_id = "B"

        # Add G-protein subunits (heterotrimer mode)
        if self.heterotrimer_mode:
            # Add Gα (mini-Gs / miniGs399)
            if self.g_alpha_seq:
                g_alpha_fasta = rfaa_dir / "g_alpha.fasta"
                with open(g_alpha_fasta, 'w') as f:
                    f.write(f">g_alpha\n{self.g_alpha_seq}\n")
                protein_inputs[chain_id] = str(g_alpha_fasta)
                logger.info(f"  Added Gα as chain {chain_id}: {len(self.g_alpha_seq)} residues")
                chain_id = chr(ord(chain_id) + 1)

            # Add Gβ (Gb1/GNB1)
            if self.g_beta_seq:
                g_beta_fasta = rfaa_dir / "g_beta.fasta"
                with open(g_beta_fasta, 'w') as f:
                    f.write(f">g_beta\n{self.g_beta_seq}\n")
                protein_inputs[chain_id] = str(g_beta_fasta)
                logger.info(f"  Added Gβ as chain {chain_id}: {len(self.g_beta_seq)} residues")
                chain_id = chr(ord(chain_id) + 1)

            # Add Gγ (Gg2/GNG2)
            if self.g_gamma_seq:
                g_gamma_fasta = rfaa_dir / "g_gamma.fasta"
                with open(g_gamma_fasta, 'w') as f:
                    f.write(f">g_gamma\n{self.g_gamma_seq}\n")
                protein_inputs[chain_id] = str(g_gamma_fasta)
                logger.info(f"  Added Gγ as chain {chain_id}: {len(self.g_gamma_seq)} residues")
                chain_id = chr(ord(chain_id) + 1)

        else:
            # Legacy mode: mini-Gαs only
            if self.mini_gas_seq:
                minigas_fasta = rfaa_dir / "mini_gas.fasta"
                with open(minigas_fasta, 'w') as f:
                    f.write(f">mini_gas\n{self.mini_gas_seq}\n")
                protein_inputs[chain_id] = str(minigas_fasta)
                logger.info(f"  Added mini-Gαs as chain {chain_id}: {len(self.mini_gas_seq)} residues")
                chain_id = chr(ord(chain_id) + 1)

        # Add Nb35 as separate file
        if self.nb35_seq:
            nb35_fasta = rfaa_dir / "nb35.fasta"
            with open(nb35_fasta, 'w') as f:
                f.write(f">nb35\n{self.nb35_seq}\n")
            protein_inputs[chain_id] = str(nb35_fasta)
            logger.info(f"  Added Nb35 as chain {chain_id}: {len(self.nb35_seq)} residues")
            chain_id = chr(ord(chain_id) + 1)

        # Add peptide ligand as separate protein chain
        peptide_chain_id = None
        if self.peptide_seq:
            peptide_fasta = rfaa_dir / "peptide.fasta"
            with open(peptide_fasta, 'w') as f:
                f.write(f">peptide_ligand\n{self.peptide_seq}\n")
            protein_inputs[chain_id] = str(peptide_fasta)
            peptide_chain_id = chain_id
            logger.info(f"  Added peptide ligand as chain {chain_id}: {len(self.peptide_seq)} residues")
            chain_id = chr(ord(chain_id) + 1)

        # Keep single fasta for backwards compatibility logging
        input_fasta = receptor_fasta

        # 리간드 SDF 파일 생성 (RDKit 사용)
        ligand_sdf = rfaa_dir / "ligand.sdf"
        has_ligand = False

        if self.ligand_smiles:
            try:
                from rdkit import Chem
                from rdkit.Chem import AllChem

                mol = Chem.MolFromSmiles(self.ligand_smiles)
                if mol is not None:
                    mol = Chem.AddHs(mol)
                    AllChem.EmbedMolecule(mol, randomSeed=42)
                    AllChem.MMFFOptimizeMolecule(mol)
                    writer = Chem.SDWriter(str(ligand_sdf))
                    writer.write(mol)
                    writer.close()
                    has_ligand = True
                    logger.info(f"  Ligand SDF: {ligand_sdf}")
            except Exception as e:
                logger.warning(f"  Could not generate ligand SDF: {e}")

        logger.info(f"  Receptor FASTA: {receptor_fasta}")
        logger.info(f"  Protein chains: {list(protein_inputs.keys())}")
        logger.info(f"  Generating structure...")

        # Check csbuild executable permissions before running
        csbuild_path = rfaa_path / "csblast-2.2.3" / "bin" / "csbuild"
        if csbuild_path.exists():
            import stat
            st = os.stat(csbuild_path)
            # Check if executable by user or group
            if not (st.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)):
                logger.warning(f"  Warning: csbuild may not be executable: {csbuild_path}")
                logger.warning(f"  File permissions: {oct(st.st_mode)}")
            # Try to access it
            if not os.access(csbuild_path, os.X_OK):
                logger.warning(f"  Warning: Current user cannot execute csbuild")
                logger.warning(f"  This may cause RFAA MSA generation to fail")
        else:
            logger.warning(f"  Warning: csbuild not found at {csbuild_path}")

        # RFAA 실행 (hydra config override 방식)
        # Determine config based on number of protein chains and ligand presence
        n_protein_chains = len(protein_inputs)
        if has_ligand:
            # Multiple protein chains with ligand
            config_name = "protein_complex_sm" if n_protein_chains > 1 else "protein_sm"
        else:
            # No ligand
            config_name = "protein" if n_protein_chains == 1 else "protein_complex"

        logger.info(f"  Using RFAA config: {config_name} ({n_protein_chains} protein chains)")
        n_samples = 50
        all_pdb_files = []

        try:
            # RFAA has limitations with Hydra config overrides
            # Simplified approach: run once and take the generated structures
            logger.info("  Note: RFAA sample generation limited by Hydra config constraints")
            logger.info("  Running RFAA inference...")

            # Build the Python command with separate FASTA files for each chain
            python_cmd = f"python {rfaa_path}/rf2aa/run_inference.py --config-name={config_name}"

            # Set job name and output path to control where files are written
            # CRITICAL: Use relative path for job_name to avoid writing to RFAA install directory
            python_cmd += f" job_name=rfaa_output"
            python_cmd += f" output_path=."  # Relative to current directory (will be rfaa_dir)

            # Override Hydra output directory to use rfaa_dir
            python_cmd += f" hydra.run.dir=."
            python_cmd += f" hydra.output_subdir=null"

            # Override database paths to use correct location
            python_cmd += f" database_params.sequencedb={rfaa_path}/pdb100_2021Mar03/pdb100_2021Mar03"
            python_cmd += f" database_params.hhdb={rfaa_path}/pdb100_2021Mar03/pdb100_2021Mar03"
            python_cmd += f" checkpoint_path={rfaa_path}/weights/RFAA_paper_weights.pt"

            # Add each protein chain as separate input
            # For protein_complex_sm: A, B are already in config
            # For protein_sm: only A is in config, B needs +
            # For protein: only A is in config
            for chain, fasta_path in protein_inputs.items():
                if config_name == "protein_complex_sm" and chain in ['A', 'B']:
                    # protein_complex_sm already defines A and B
                    python_cmd += f" protein_inputs.{chain}.fasta_file={fasta_path}"
                elif chain == "A":
                    # All configs have A
                    python_cmd += f" protein_inputs.{chain}.fasta_file={fasta_path}"
                else:
                    # Add new chains with + prefix
                    python_cmd += f" +protein_inputs.{chain}.fasta_file={fasta_path}"

            # Add small molecule ligand if present
            if has_ligand:
                # Ligand chain ID is after all protein chains
                # For protein_complex_sm config, ligand should be next available chain
                # protein_inputs contains all protein chains (A, B, ...)
                # Next chain after proteins is for ligand
                ligand_chain = chr(ord('A') + len(protein_inputs))

                # Check if config expects specific chain (e.g., protein_complex_sm expects C)
                if config_name == "protein_complex_sm":
                    # protein_complex_sm has A, B for proteins, C for ligand
                    # Override to use C if we have exactly 2 protein chains
                    if len(protein_inputs) == 2:
                        python_cmd += f" sm_inputs.C.input={ligand_sdf}"
                        python_cmd += f" sm_inputs.C.input_type=sdf"
                    else:
                        # Add with + prefix for non-default chains
                        python_cmd += f" +sm_inputs.{ligand_chain}.input={ligand_sdf}"
                        python_cmd += f" +sm_inputs.{ligand_chain}.input_type=sdf"
                else:
                    # protein_sm config expects B for ligand
                    if config_name == "protein_sm":
                        python_cmd += f" sm_inputs.B.input={ligand_sdf}"
                        python_cmd += f" sm_inputs.B.input_type=sdf"
                    else:
                        python_cmd += f" +sm_inputs.{ligand_chain}.input={ligand_sdf}"
                        python_cmd += f" +sm_inputs.{ligand_chain}.input_type=sdf"

            # Run from rfaa_dir (writable) instead of rfaa_path (read-only)
            # Create wrapper for make_msa.sh in rfaa_dir (current working directory)
            # Can't use symlink because make_msa.sh uses `realpath -s $0` which doesn't follow symlinks
            # This causes PIPE_DIR to be set incorrectly to the symlink location
            make_msa_src = rfaa_path / "make_msa.sh"
            make_msa_wrapper = rfaa_dir / "make_msa.sh"

            # Create wrapper that calls original make_msa.sh with correct path
            wrapper_content = f"""#!/bin/bash
# Wrapper for make_msa.sh to ensure correct PIPE_DIR
# Call the original make_msa.sh with all arguments
exec {make_msa_src} "$@"
"""
            make_msa_wrapper.write_text(wrapper_content)
            make_msa_wrapper.chmod(0o755)

            # Set environment - add rfaa_path root to PATH so scripts can be found
            hydra_env = f"export PATH={rfaa_path}:{rfaa_path}/input_prep:{rfaa_path}/bin:$PATH"
            hydra_env += f" && export PYTHONPATH={rfaa_path}:$PYTHONPATH"
            hydra_env += f" && export HYDRA_FULL_ERROR=1"
            hydra_env += f" && export TMPDIR={rfaa_dir}"
            hydra_env += f" && export TEMP={rfaa_dir}"
            hydra_env += f" && export TMP={rfaa_dir}"
            # Set database paths for make_msa.sh
            hydra_env += f" && export DB_UR30={rfaa_path}/UniRef30_2020_06/UniRef30_2020_06"
            hydra_env += f" && export DB_BFD={rfaa_path}/bfd/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt"
            # Set PIPE_DIR to RFAA installation path (make_msa.sh looks for $PIPE_DIR/input_prep/make_ss.sh)
            hydra_env += f" && export PIPE_DIR={rfaa_path}"
            hydra_env += f" && export BLASTMAT={rfaa_path}/blast-2.2.26/data/"

            # Change to writable rfaa_dir so make_ss.sh can write temp files
            cmd = [
                "bash", "-c",
                f"{hydra_env} && cd {rfaa_dir} && conda run -n RFAA {python_cmd}"
            ]

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=7200,  # 2 hours timeout
                )

                if result.returncode == 0:
                    # Collect all output PDB files from rfaa_dir (not rfaa_path)
                    # Look in rfaa_output subdirectory (from job_name)
                    all_pdb_files = list(rfaa_dir.glob("rfaa_output/*.pdb"))
                    if not all_pdb_files:
                        # Fallback: search entire directory
                        all_pdb_files = list(rfaa_dir.rglob("*.pdb"))

                    logger.info(f"  Found {len(all_pdb_files)} PDB structures from RFAA")
                else:
                    logger.warning(f"  RFAA inference failed (returncode: {result.returncode})")
                    if result.stderr:
                        # Look for common error patterns
                        stderr_lower = result.stderr.lower()
                        if "permission denied" in stderr_lower:
                            logger.warning("    Error type: Permission denied")
                            if "csbuild" in stderr_lower:
                                logger.warning("    Problem: csbuild executable lacks permissions")
                                logger.warning("    Solution: Run 'chmod +x /opt/tools/RoseTTAFold-All-Atom/csblast-2.2.3/bin/csbuild' as root")
                        elif "read-only file system" in stderr_lower:
                            logger.warning("    Error type: Read-only file system")
                            logger.warning("    Problem: RFAA trying to write to read-only location")
                        else:
                            logger.warning(f"    Error output (first 1500 chars):")
                            logger.warning(f"    {result.stderr[:1500]}")
                    if result.stdout:
                        logger.info(f"    RFAA stdout (last 500 chars):")
                        logger.info(f"    {result.stdout[-500:]}")

            except subprocess.TimeoutExpired:
                logger.error("  RFAA timed out (>2h)")
            except Exception as e:
                logger.warning(f"  RFAA error: {e}")

            # Files should already be in rfaa_dir or its subdirectories
            # Move them to root of rfaa_dir for consistency
            root_pdbs = []
            for pdb_file in all_pdb_files:
                if pdb_file.parent != rfaa_dir:
                    dest = rfaa_dir / pdb_file.name
                    if not dest.exists():
                        shutil.copy(pdb_file, dest)
                    root_pdbs.append(dest)
                else:
                    root_pdbs.append(pdb_file)

            all_pdb_files = root_pdbs

        except Exception as outer_e:
            logger.error(f"  RFAA execution error: {outer_e}")
            all_pdb_files = []

        # Simplified: just use what RFAA generated
        logger.info(f"  Found {len(all_pdb_files)} total PDB structures")

        if not all_pdb_files:
            logger.error("  RFAA: No output PDB found")
            return None

        # Select best based on pLDDT
        best_pdb = None
        best_plddt = -1
        best_plddt_dict = None

        for pdb_file in all_pdb_files:
            plddt_dict = load_plddt_from_pdb(str(pdb_file))
            if plddt_dict:
                # RFAA outputs B-factors in 0-1 range, need to scale to 0-100
                sample_value = next(iter(plddt_dict.values()))
                if sample_value < 2.0:  # Likely 0-1 range
                    plddt_dict = {k: v * 100.0 for k, v in plddt_dict.items()}

                avg_plddt = np.mean(list(plddt_dict.values()))
                if avg_plddt > best_plddt:
                    best_plddt = avg_plddt
                    best_pdb = pdb_file
                    best_plddt_dict = plddt_dict

        if not best_pdb:
            logger.error("  Could not process any PDB files")
            return None

        # Copy best to standard location
        final_pdb = rfaa_dir / "rfaa_best.pdb"
        shutil.copy(best_pdb, final_pdb)

        # Ensure the final file is fully written to disk
        with open(final_pdb, 'rb') as f:
            os.fsync(f.fileno())

        logger.info(f"  ✓ Selected best structure")
        logger.info(f"    Best pLDDT: {best_plddt:.1f}")

        return {
            'pdb': final_pdb,
            'plddt': best_plddt,
            'plddt_dict': best_plddt_dict,
            'confidence': {'plddt': best_plddt / 100.0}
        }

    # ---- 체인 식별 ---------------------------------------------------
    # 체인 이름을 'A' 로 못박으면, 모델마다 체인 라벨이 달라질 때 조용히
    # 엉뚱한 사슬을 비교한다. 실제로 파트너가 파일에 먼저 쓰인 모델과
    # 비교하면 동일 구조가 13.5 Å 으로 나왔다. 그러므로 길이로 찾는다.
    @staticmethod
    def _ca_by_chain(pdb_path: str) -> Dict[str, Dict[int, "np.ndarray"]]:
        """{체인: {잔기번호: CA 좌표}}. 잔기 번호를 키로 두어야 짝이 밀리지 않는다."""
        from Bio.PDB import PDBParser
        out: Dict[str, Dict[int, Any]] = {}
        struct = PDBParser(QUIET=True).get_structure('m', pdb_path)
        for model in struct:
            for chain in model:
                per = {}
                for res in chain:
                    if 'CA' in res:
                        per[res.id[1]] = np.asarray(res['CA'].get_coord(), dtype=float)
                if per:
                    out[chain.id] = per
            break  # 첫 모델만
        return out

    @staticmethod
    def _pick_chain(chains: Dict[str, Dict[int, Any]], n_expected: Optional[int],
                    exclude: Tuple[str, ...] = ()) -> Tuple[Optional[str], str]:
        """잔기 수로 체인을 고른다. 돌려주는 둘째 값은 무엇을 근거로 골랐는지."""
        avail = {c: v for c, v in chains.items() if c not in exclude}
        if not avail:
            return None, 'no_chain'
        if n_expected:
            exact = [c for c, v in avail.items() if len(v) == n_expected]
            if len(exact) == 1:
                return exact[0], 'exact_length'
            if len(exact) > 1:
                return None, f'ambiguous_length ({len(exact)} chains of {n_expected})'
            tol = max(2, int(round(n_expected * 0.02)))
            near = [c for c, v in avail.items() if abs(len(v) - n_expected) <= tol]
            if len(near) == 1:
                return near[0], f'near_length (+/-{tol})'
        if 'A' in avail and not exclude:
            return 'A', 'fallback_chain_A'
        return None, 'undetermined'

    def _consensus_model_selection(self, valid_models: Dict[str, str]) -> Tuple[str, Dict]:
        """모델 간 구조 합의로 대표 골격을 고른다 (CASP16 방식의 medoid).

        골격은 수용체 CA 를 공통 잔기 번호로 짝지어 겹친 RMSD 로 비교한다.
        펩타이드 경로에서는 수용체로 겹친 뒤 펩타이드의 제자리 RMSD 도 함께
        재어 선택에 쓴다. 펩타이드 배치야말로 이 단계가 예측하는 것이므로,
        수용체 골격만 보면 20 Å 떨어진 배치도 '완전 일치' 로 집계된다.
        """
        import MDAnalysis as mda
        from .superpose import superpose_rmsd, inplace_rmsd, NotComparable

        logger.info("=" * 70)
        logger.info("Consensus Model Selection (Inter-model Structural Agreement)")
        logger.info("=" * 70)

        n_rec = getattr(self, 'n_residues', None)
        pep_seq = getattr(self, 'peptide_seq', None)
        n_pep = len(pep_seq) if pep_seq else None

        # ---- 깨진 리간드 걸러내기 (소분자를 함께 접은 경우에만 발화) ----
        ligand_atom_counts = {}
        for name, pdb_path in valid_models.items():
            try:
                import warnings as _w
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    u = mda.Universe(pdb_path)
                lig = u.select_atoms('not protein and not resname HOH SOL TIP3 NA CL')
                ligand_atom_counts[name] = len(lig)
            except Exception:
                ligand_atom_counts[name] = 0

        nonzero_counts = [c for c in ligand_atom_counts.values() if c > 0]
        expected_lig_atoms = int(np.median(nonzero_counts)) if nonzero_counts else 0

        excluded_models = set()
        if expected_lig_atoms > 0:
            min_lig_atoms = max(3, expected_lig_atoms // 2)
            for name, count in ligand_atom_counts.items():
                if count < min_lig_atoms:
                    logger.warning(f"  {name}: EXCLUDED - only {count} ligand atoms "
                                   f"(expected ~{expected_lig_atoms}, min={min_lig_atoms})")
                    excluded_models.add(name)
                else:
                    logger.info(f"  {name}: {count} ligand atoms (OK)")

        filtered_models = {k: v for k, v in valid_models.items() if k not in excluded_models}
        if not filtered_models:
            logger.warning("  All models excluded by ligand filter, using all models")
            filtered_models = valid_models

        # ---- 모델마다 수용체 체인과 (있으면) 펩타이드 체인을 찾는다 ----
        rec_ca: Dict[str, Dict[int, Any]] = {}
        pep_ca: Dict[str, Dict[int, Any]] = {}
        chain_report: Dict[str, Dict[str, Any]] = {}
        for name, pdb_path in filtered_models.items():
            try:
                chains = self._ca_by_chain(pdb_path)
            except Exception as e:
                logger.warning(f"  Failed to parse {name}: {e}")
                continue
            inv = {c: len(v) for c, v in chains.items()}
            rc, rc_why = self._pick_chain(chains, n_rec)
            if rc is None:
                logger.warning(f"  {name}: EXCLUDED - 수용체 체인을 정할 수 없음 "
                               f"({rc_why}; 체인별 잔기 수 {inv}, 기대 {n_rec})")
                chain_report[name] = {'chains': inv, 'receptor': None, 'why': rc_why}
                continue
            if rc_why != 'exact_length':
                logger.warning(f"  {name}: 수용체 체인 '{rc}' 을 {rc_why} 로 추정 "
                               f"(체인별 잔기 수 {inv}, 기대 {n_rec})")
            rec_ca[name] = chains[rc]
            entry = {'chains': inv, 'receptor': rc, 'why': rc_why}
            if n_pep:
                pc, pc_why = self._pick_chain(chains, n_pep, exclude=(rc,))
                if pc is None:
                    logger.warning(f"  {name}: 펩타이드 체인을 정할 수 없음 ({pc_why}) "
                                   f"- 이 모델은 펩타이드 비교에서 빠짐")
                else:
                    pep_ca[name] = chains[pc]
                entry['peptide'] = pc
                entry['peptide_why'] = pc_why
            chain_report[name] = entry
            logger.info(f"  {name}: 수용체 체인 {rc} ({len(chains[rc])} CA, {rc_why})"
                        + (f", 펩타이드 체인 {entry.get('peptide')}" if n_pep else ""))

        model_names = list(rec_ca.keys())
        if not model_names:
            raise ValueError(
                "어느 모델에서도 수용체 체인을 정하지 못했습니다. "
                "체인별 잔기 수와 기대 길이를 확인하세요: "
                f"{ {k: v.get('chains') for k, v in chain_report.items()} }")
        if len(model_names) == 1:
            name = model_names[0]
            return name, {'avg_rmsds': {name: 0.0}, 'pairwise_rmsd': {},
                          'chain_assignment': chain_report, 'warnings': []}

        # ---- 쌍별 비교 ---------------------------------------------------
        pairwise_rmsd: Dict[Tuple[str, str], float] = {}
        pairwise_pep: Dict[Tuple[str, str], float] = {}
        not_comparable = []
        for i, a in enumerate(model_names):
            for b in model_names[i + 1:]:
                try:
                    r, n = superpose_rmsd(rec_ca[a], rec_ca[b])
                except NotComparable as e:
                    logger.warning(f"  {a} vs {b}: 비교 불가 ({e})")
                    not_comparable.append(f"{a}_vs_{b}: {e}")
                    continue          # inf 를 넣지 않는다. 평균에서 빠질 뿐
                pairwise_rmsd[(a, b)] = pairwise_rmsd[(b, a)] = r
                line = f"  {a} vs {b}: backbone {r:.3f} A ({n} CA)"
                if a in pep_ca and b in pep_ca:
                    try:
                        res = inplace_rmsd(rec_ca[a], rec_ca[b], pep_ca[a], pep_ca[b])
                        pairwise_pep[(a, b)] = pairwise_pep[(b, a)] = res.rmsd
                        line += f", peptide in-place {res.rmsd:.3f} A"
                        if res.warning:
                            logger.warning(f"    {res.warning}")
                    except NotComparable as e:
                        line += f", peptide 비교 불가 ({e})"
                logger.info(line)

        if not pairwise_rmsd:
            name = model_names[0]
            logger.warning("  비교 가능한 모델 쌍이 없어 첫 모델을 사용합니다")
            return name, {'avg_rmsds': {n_: 0.0 for n_ in model_names}, 'pairwise_rmsd': {},
                          'chain_assignment': chain_report,
                          'warnings': ['no_comparable_pair'] + not_comparable}

        def _avg(mat):
            out = {}
            for nm in model_names:
                vals = [mat[(nm, o)] for o in model_names if o != nm and (nm, o) in mat]
                out[nm] = float(np.mean(vals)) if vals else float('inf')
            return out

        avg_rmsds = _avg(pairwise_rmsd)
        avg_pep = _avg(pairwise_pep) if pairwise_pep else {}

        # 펩타이드 경로에서는 펩타이드 제자리 RMSD 를 선택 기준으로 쓴다
        rank_key, rank_label = avg_rmsds, 'backbone'
        if n_pep and len([v for v in avg_pep.values() if np.isfinite(v)]) >= 2:
            rank_key, rank_label = avg_pep, 'peptide in-place'

        logger.info("")
        for nm in sorted(avg_rmsds, key=avg_rmsds.get):
            extra = f", peptide {avg_pep[nm]:.3f} A" if nm in avg_pep else ""
            logger.info(f"  {nm}: avg backbone RMSD to others = {avg_rmsds[nm]:.3f} A{extra}")

        # ---- 이봉분포와 박빙 판정 ----------------------------------------
        warnings_out = list(not_comparable)
        split = self._detect_split(model_names, pairwise_rmsd)
        if split:
            msg = ("모델이 두 입체구조로 갈렸습니다: "
                   f"{'/'.join(sorted(split['group_a']))} vs {'/'.join(sorted(split['group_b']))} "
                   f"(무리 사이 최소 {split['between']:.2f} A, 무리 안 최대 {split['within']:.2f} A). "
                   "medoid 하나를 고르면 두 구조 중 하나를 버리는 것이므로, "
                   "실험 구조와 비교하거나 두 갈래를 모두 다음 단계로 넘기는 편이 낫습니다")
            logger.warning("  [분기] " + msg)
            warnings_out.append(msg)

        # 분기 판정은 모델이 4개 이상이어야 돌아간다. 모델이 3개이거나 한
        # 모델만 동떨어진 경우에도 불일치 자체는 알려야 하므로, 순위 지표의
        # 최악 쌍을 그대로 보고한다.
        rank_pairs = (pairwise_pep if rank_label == 'peptide in-place' else pairwise_rmsd)
        worst = max(((v, a, b) for (a, b), v in rank_pairs.items() if a < b),
                    default=None)
        if worst and worst[0] >= 2.0:
            msg = (f"모델 간 {rank_label} RMSD 가 최대 {worst[0]:.2f} A 까지 벌어집니다 "
                   f"({worst[1]} vs {worst[2]}). 앙상블이 한 구조로 모이지 않았습니다")
            logger.warning("  [불일치] " + msg)
            warnings_out.append(msg)

        ordered = sorted((v, k) for k, v in rank_key.items() if np.isfinite(v))
        # 모델이 2개면 둘의 평균이 같은 한 쌍의 값으로 정해져 margin 이 항상 0 이다.
        # 그때 경고를 내면 매 실행마다 떠서 경고를 무시하도록 길들인다. 두 모델의
        # 불일치는 위의 [불일치] 가 이미 다룬다.
        if len(ordered) >= 3:
            margin = ordered[1][0] - ordered[0][0]
            if margin < 0.10:
                msg = (f"1위와 2위의 평균 {rank_label} RMSD 차이가 {margin:.3f} A 로 "
                       f"구분이 되지 않습니다 ({ordered[0][1]} vs {ordered[1][1]}). "
                       "대표 모델 선택은 사실상 임의입니다")
                logger.warning("  [박빙] " + msg)
                warnings_out.append(msg)

        consensus_model = ordered[0][1] if ordered else model_names[0]
        logger.info(f"\n  Consensus model: {consensus_model} "
                    f"(avg {rank_label} RMSD = {rank_key[consensus_model]:.3f} A)")

        return consensus_model, {
            'avg_rmsds': {k: float(v) for k, v in avg_rmsds.items()},
            'pairwise_rmsd': pairwise_rmsd,
            'avg_peptide_inplace_rmsd': {k: float(v) for k, v in avg_pep.items()},
            'pairwise_peptide_inplace': pairwise_pep,
            'ranking_metric': rank_label,
            'chain_assignment': chain_report,
            'conformational_split': split,
            'warnings': warnings_out,
        }

    @staticmethod
    def _detect_split(names, mat, *, min_between: float = 2.0,
                      ratio: float = 2.0) -> Optional[Dict]:
        """모델이 두 무리로 갈렸는지 본다.

        모델 수가 적으므로 가능한 2분할을 모두 세어 가장 잘 갈라지는 것을 고른다.
        평균 RMSD 만 보면 두 무리가 서로를 상쇄해 모든 모델이 비슷한 값을 갖는다.
        (실측: 두 무리가 2.1 A 떨어졌는데 평균의 전체 폭은 0.017 A 였다.)
        """
        n = len(names)
        if n < 4 or n > 8:
            return None
        best = None
        for bits in range(1, 2 ** (n - 1)):
            ga = [names[i] for i in range(n) if bits >> i & 1]
            gb = [names[i] for i in range(n) if not bits >> i & 1]
            if len(ga) < 2 or len(gb) < 2:
                continue
            within = [mat[(x, y)] for g in (ga, gb) for i, x in enumerate(g)
                      for y in g[i + 1:] if (x, y) in mat]
            between = [mat[(x, y)] for x in ga for y in gb if (x, y) in mat]
            if not within or not between:
                continue
            w, b = max(within), min(between)
            if b >= min_between and b >= ratio * max(w, 1e-6):
                if best is None or b / max(w, 1e-6) > best['ratio']:
                    best = {'group_a': ga, 'group_b': gb, 'within': float(w),
                            'between': float(b), 'ratio': float(b / max(w, 1e-6))}
        return best

    def select_best_ensemble(self) -> Optional[Path]:
        """Consensus-based model selection (replaces chimera creation).

        Strategy: AF3-centered + consensus fallback.
        - Calculate pairwise CA RMSD between all models
        - Select consensus model (lowest avg RMSD to others)
        - AF3-priority: if AF3 agrees with consensus (RMSD < 2.5A), use AF3
        """

        # Collect valid model PDBs
        valid_models = {}
        for name, pred in self.predictions.items():
            if pred and pred.get('pdb'):
                pdb_path = pred['pdb']
                if isinstance(pdb_path, Path):
                    pdb_path = str(pdb_path)
                if Path(pdb_path).exists():
                    valid_models[name] = pdb_path

        if not valid_models:
            logger.error("  No valid models available")
            return None

        if len(valid_models) == 1:
            # Only one model - use it directly
            model_name = list(valid_models.keys())[0]
            final_pdb = self.output_dir / "BEST_ensemble.pdb"
            shutil.copy(valid_models[model_name], str(final_pdb))
            with open(final_pdb, 'rb') as f:
                os.fsync(f.fileno())

            logger.info(f"  Only one model available: {model_name}")

            consensus_info = {
                'selection_method': 'single_model',
                'final_model': model_name,
                'models': [model_name],
            }
            with open(self.output_dir / "consensus_info.json", 'w') as f:
                json.dump(consensus_info, f, indent=2)
                f.flush()
                os.fsync(f.fileno())

            return final_pdb

        # === Consensus Model Selection ===
        consensus_model, consensus_info = self._consensus_model_selection(valid_models)

        # AF3-priority: if AF3 agrees with consensus, use AF3.
        # 비교는 순위를 매긴 것과 같은 지표로 해야 한다. 펩타이드 경로에서
        # 골격만 보고 AF3 를 올리면, 골격은 일치하되 펩타이드 배치가 유독
        # 어긋난 모델을 고를 수 있다.
        metric = consensus_info.get('ranking_metric', 'backbone')
        pair_src = (consensus_info.get('pairwise_peptide_inplace')
                    if metric == 'peptide in-place' else None) or \
                   consensus_info['pairwise_rmsd']
        final_model = consensus_model
        if 'AlphaFold3' in valid_models and consensus_model != 'AlphaFold3':
            af3_rmsd = pair_src.get(('AlphaFold3', consensus_model), float('inf'))
            if af3_rmsd < 2.5:
                logger.info(f"  AF3 agrees with consensus "
                           f"({metric} RMSD={af3_rmsd:.2f}A < 2.5A)")
                logger.info(f"  Using AF3 (primary model)")
                final_model = 'AlphaFold3'
            else:
                logger.info(f"  AF3 diverges from consensus "
                           f"({metric} RMSD={af3_rmsd:.2f}A >= 2.5A)")
                logger.info(f"  Using consensus model: {consensus_model}")

        # 분기가 감지됐다면 어느 쪽을 골라도 다른 쪽을 버리는 것이므로 알린다
        if consensus_info.get('conformational_split'):
            sp = consensus_info['conformational_split']
            side = ('group_a' if final_model in sp['group_a']
                    else 'group_b' if final_model in sp['group_b'] else None)
            logger.warning(f"  [분기] 선택된 {final_model} 은 두 입체구조 중 "
                           f"{'/'.join(sorted(sp[side])) if side else '어느 쪽도 아닌'} "
                           f"쪽입니다. 나머지 구조는 버려집니다")

        # Save selected model as BEST_ensemble.pdb
        final_pdb = self.output_dir / "BEST_ensemble.pdb"
        shutil.copy(valid_models[final_model], str(final_pdb))
        with open(final_pdb, 'rb') as f:
            os.fsync(f.fileno())

        logger.info(f"\n  Final selection: {final_model}")
        logger.info(f"  Saved: {final_pdb}")

        # Save consensus info
        consensus_info_file = {
            'selection_method': 'consensus_af3_priority',
            'consensus_model': consensus_model,
            'final_model': final_model,
            'models': list(valid_models.keys()),
            'model_pdbs': valid_models,
            'avg_rmsd_to_others': consensus_info['avg_rmsds'],
            'ranking_metric': consensus_info.get('ranking_metric', 'backbone'),
            'pairwise_rmsd': {
                f"{a}_vs_{b}": float(v)
                for (a, b), v in consensus_info['pairwise_rmsd'].items()
                if a < b  # Avoid duplicates
            },
            # 아래 세 항목은 조용히 넘어가면 안 되는 것들이라 파일에 남긴다
            'avg_peptide_inplace_rmsd': consensus_info.get('avg_peptide_inplace_rmsd', {}),
            'pairwise_peptide_inplace': {
                f"{a}_vs_{b}": float(v)
                for (a, b), v in consensus_info.get('pairwise_peptide_inplace', {}).items()
                if a < b
            },
            'chain_assignment': consensus_info.get('chain_assignment', {}),
            'conformational_split': consensus_info.get('conformational_split'),
            'warnings': consensus_info.get('warnings', []),
        }
        with open(self.output_dir / "consensus_info.json", 'w') as f:
            json.dump(consensus_info_file, f, indent=2,
                     default=lambda x: float(x) if hasattr(x, 'item') else x)
            f.flush()
            os.fsync(f.fileno())

        return final_pdb

    def run(self) -> Optional[Path]:
        """Run full pipeline"""
        logger.info("Multi-model Holo Prediction with Multimer (Region-wise Ensemble)")
        logger.info(f"  Receptor: {self.sequence_file} ({self.n_residues} residues)")
        if self.mini_gas_seq:
            logger.info(f"  mini-Gαs: {self.mini_gas_file} ({len(self.mini_gas_seq)} residues)")
        if self.nb35_seq:
            logger.info(f"  Nb35: {self.nb35_file} ({len(self.nb35_seq)} residues)")
        logger.info(f"  Ligand: {self.ligand_smiles}")
        logger.info(f"  Regions defined: {len(self.regions)}")

        # Log skip options
        skip_models = []
        if self.skip_af3:
            skip_models.append("AlphaFold3")
        if self.skip_boltz2:
            skip_models.append("Boltz-2")
        if self.skip_chai1:
            skip_models.append("Chai-1")
        if self.skip_rfaa:
            skip_models.append("RoseTTAFold-AA")

        if skip_models:
            logger.info(f"  Skipping models: {', '.join(skip_models)}")
        logger.info("")

        # Run predictions based on skip flags
        if not self.skip_af3:
            self.predictions['AlphaFold3'] = self.run_alphafold3()

        if not self.skip_boltz2:
            self.predictions['Boltz-2'] = self.run_boltz2()

        if not self.skip_chai1:
            self.predictions['Chai-1'] = self.run_chai1()

        if not self.skip_rfaa:
            self.predictions['RoseTTAFold-AA'] = self.run_rosettafold_aa()

        return self.select_best_ensemble()


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Multi-model Holo Prediction with Heterotrimeric G-protein",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Heterotrimeric G-protein mode (Gαβγ + Nb35)
  python phase1_cofolding.py \\
      --sequence receptor.fasta \\
      --ligand "CC(C)CCO" \\
      --g-alpha miniGs399.fasta \\
      --g-beta Gb1_GNB1.fasta \\
      --g-gamma Gg2_GNG2.fasta \\
      --nb35 Nb35.fasta \\
      --output-dir ./output

  # Legacy mode (mini-Gαs only)
  python phase1_cofolding.py \\
      --sequence receptor.fasta \\
      --ligand "CC(C)CCO" \\
      --mini-gas mini_gas.fasta \\
      --nb35 nb35.fasta \\
      --output-dir ./output
        """
    )
    parser.add_argument('--sequence', type=Path, required=True, help="Receptor sequence (FASTA)")
    parser.add_argument('--ligand', type=str, default=None, help="Small molecule ligand SMILES (optional if --peptide provided)")
    parser.add_argument('--peptide', type=str, default=None, help="Peptide ligand sequence or FASTA file path")
    parser.add_argument('--pdb-id', type=str, default=None, help="PDB ID for GPCRdb API region detection (e.g., 8f76 for OR51E2)")

    # Heterotrimeric G-protein (new mode)
    g_group = parser.add_argument_group('G-protein heterotrimer (Gαβγ)')
    g_group.add_argument('--g-alpha', type=Path, help="Gα subunit sequence (mini-Gs/miniGs399) FASTA")
    g_group.add_argument('--g-beta', type=Path, help="Gβ subunit sequence (Gb1/GNB1) FASTA")
    g_group.add_argument('--g-gamma', type=Path, help="Gγ subunit sequence (Gg2/GNG2) FASTA")

    # Legacy mode (backward compatible)
    legacy_group = parser.add_argument_group('Legacy mode (mini-Gαs only)')
    legacy_group.add_argument('--mini-gas', type=Path, help="mini-Gαs sequence (FASTA, legacy)")

    # Common options
    parser.add_argument('--nb35', type=Path, help="Nb35 nanobody sequence (FASTA, optional)")
    parser.add_argument('--output-dir', type=Path, default=Path("phase1_cofolding"), help="Output directory")

    # Skip options
    skip_group = parser.add_argument_group('Skip prediction models')
    skip_group.add_argument('--skip-af3', action='store_true',
                        help="Skip AlphaFold3 (large model, API required)")
    skip_group.add_argument('--skip-boltz2', action='store_true',
                        help="Skip Boltz-2 prediction")
    skip_group.add_argument('--skip-chai1', action='store_true',
                        help="Skip Chai-1 prediction")
    skip_group.add_argument('--skip-rfaa', action='store_true',
                        help="Skip RoseTTAFold-AA prediction")

    parser.add_argument('--binding-aware', action='store_true',
                        help="Use binding site-aware ensemble selection (recommended for holo structures)")
    parser.add_argument('--use-smart-residue-selection', action='store_true',
                        help="Use smart residue-level pocket selection (DeepAssembly-inspired, experimental)")

    args = parser.parse_args()

    if not args.sequence.exists():
        logger.error(f"Receptor sequence not found: {args.sequence}")
        sys.exit(1)

    # Must provide either ligand or peptide
    if not args.ligand and not args.peptide:
        logger.error("Must provide either --ligand (SMILES) or --peptide (sequence/file)")
        sys.exit(1)

    # Validate G-protein files
    if args.g_alpha and not args.g_alpha.exists():
        logger.error(f"Gα sequence not found: {args.g_alpha}")
        sys.exit(1)

    if args.g_beta and not args.g_beta.exists():
        logger.error(f"Gβ sequence not found: {args.g_beta}")
        sys.exit(1)

    if args.g_gamma and not args.g_gamma.exists():
        logger.error(f"Gγ sequence not found: {args.g_gamma}")
        sys.exit(1)

    # Legacy mode validation
    if args.mini_gas and not args.mini_gas.exists():
        logger.error(f"mini-Gαs sequence not found: {args.mini_gas}")
        sys.exit(1)

    if args.nb35 and not args.nb35.exists():
        logger.error(f"Nb35 sequence not found: {args.nb35}")
        sys.exit(1)

    # Warn if mixing modes
    if args.mini_gas and (args.g_alpha or args.g_beta or args.g_gamma):
        logger.warning("Both --mini-gas and --g-alpha/beta/gamma provided. Using heterotrimer mode.")

    # Handle peptide input (can be sequence or file path)
    peptide_file = None
    peptide_sequence = None
    if args.peptide:
        peptide_path = Path(args.peptide)
        if peptide_path.exists():
            peptide_file = peptide_path
            logger.info(f"Peptide from file: {peptide_file}")
        else:
            # Assume it's a direct sequence
            peptide_sequence = args.peptide
            logger.info(f"Peptide sequence: {peptide_sequence[:20]}...")

    predictor = HoloEnsemblePredictor(
        args.sequence, args.ligand, args.output_dir,
        # Heterotrimer mode
        g_alpha_file=args.g_alpha,
        g_beta_file=args.g_beta,
        g_gamma_file=args.g_gamma,
        # Legacy mode
        mini_gas_file=args.mini_gas,
        # Common
        nb35_file=args.nb35,
        peptide_file=peptide_file,
        peptide_sequence=peptide_sequence,
        # GPCRdb integration
        pdb_id=getattr(args, 'pdb_id', None),
        # Skip options
        skip_af3=args.skip_af3,
        skip_boltz2=args.skip_boltz2,
        skip_chai1=args.skip_chai1,
        skip_rfaa=args.skip_rfaa,
        binding_aware=args.binding_aware,
        use_smart_residue_selection=args.use_smart_residue_selection
    )
    best_pdb = predictor.run()

    if best_pdb and best_pdb.exists():
        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 1 Complete!")
        logger.info(f"  Best: {best_pdb}")
        sys.exit(0)
    else:
        logger.error("Phase 1 failed")
        sys.exit(1)


if __name__ == '__main__':
    main()
