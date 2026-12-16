#!/usr/bin/env python3
"""
Phase 5: Membrane Equilibration and Production MD
Complete GROMACS MD pipeline for CHARMM-GUI membrane systems

Stages:
1. Energy Minimization (EM)
2. NVT Equilibration (100 ps)
3. NPT Equilibration (500 ps, with restraints)
4. NPT Equilibration (1 ns, no restraints)
5. Production MD (configurable duration)

Based on CHARMM-GUI workflow with:
- Production time control
- Ligand position restraints (gradual release) to prevent ligand escape
- Reference: step3_MD_stabilization.py protocol

Ligand Restraint Protocol (from step3_MD_stabilization.py):
- Strong: 1000 kJ/mol/nm² (equilibration step6.0-6.4)
- Medium: 300 kJ/mol/nm² (equilibration step6.5-6.6)
- Light: 50 kJ/mol/nm² (production initial phase)
- None: Free dynamics (production final phase)

Example usage:
python3 /workspace/code/holo_alternative/phase5_membrane_md.py \
    --structure charmm-gui-6942363347/gromacs/step5_input.gro \
    --topology charmm-gui-6942363347/gromacs/topol.top \
    --charmm_dir charmm-gui-6942363347/gromacs \
    --output holo_output/phase5_membrane_md \
    --system_name CXCR7_M5_mouse \
    --production_ns 5 \
    --gpu_id 0 \
    --gmx_cmd /usr/local/gromacs-2024.3-plumed-mpi/bin/gmx_mpi \
    --resume
"""

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class Stage:
    """Represents a single GROMACS MD stage"""
    name: str
    mdp_path: Path
    safe_name: str = field(init=False)
    local_mdp: Optional[Path] = None
    is_production: bool = False

    def __post_init__(self):
        self.safe_name = self.name.replace(".", "_").replace(" ", "_")


# ============================================================================
# Ligand Position Restraint Functions (from step3_MD_stabilization.py)
# ============================================================================

def count_ligand_atoms(topology: Path, ligand_names: List[str] = None) -> Tuple[int, str]:
    """
    Count ligand atoms from topology file

    Args:
        topology: GROMACS topology file
        ligand_names: List of ligand residue names to search for

    Returns:
        Tuple of (atom_count, ligand_name)
    """
    if ligand_names is None:
        ligand_names = ["LIG", "PPI", "UNL", "MOL", "DRG"]

    # First check if ligand ITP is included
    try:
        top_content = topology.read_text()
    except Exception as e:
        logging.warning(f"Could not read topology: {e}")
        return 0, ""

    # Look for ligand molecule in [ molecules ] section
    in_molecules = False
    ligand_name = ""
    ligand_count = 0

    for line in top_content.splitlines():
        line_clean = line.split(';')[0].strip()

        if line_clean.startswith("[ molecules ]"):
            in_molecules = True
            continue
        elif line_clean.startswith("[") and in_molecules:
            break

        if in_molecules and line_clean:
            parts = line_clean.split()
            if len(parts) >= 2:
                mol_name = parts[0]
                if mol_name in ligand_names or mol_name.upper() in [ln.upper() for ln in ligand_names]:
                    ligand_name = mol_name
                    ligand_count = int(parts[1])
                    break

    if not ligand_name:
        logging.info("No ligand found in topology [ molecules ] section")
        return 0, ""

    # Now find the ligand ITP and count atoms
    # Check multiple possible locations (CHARMM-GUI puts them in toppar/)
    possible_paths = [
        topology.parent / f"{ligand_name.lower()}.itp",
        topology.parent / f"{ligand_name}.itp",
        topology.parent / "toppar" / f"{ligand_name.lower()}.itp",
        topology.parent / "toppar" / f"{ligand_name}.itp",
    ]

    ligand_itp = None
    for path in possible_paths:
        if path.exists():
            ligand_itp = path
            break

    if ligand_itp is None:
        # Try to count from topology directly
        logging.warning(f"Ligand ITP not found in: {[str(p) for p in possible_paths]}")
        return 0, ligand_name

    # Count atoms in [ atoms ] section of ligand ITP
    try:
        itp_content = ligand_itp.read_text()
    except Exception as e:
        logging.warning(f"Could not read ligand ITP: {e}")
        return 0, ligand_name

    in_atoms = False
    atom_count = 0

    for line in itp_content.splitlines():
        line_clean = line.split(';')[0].strip()

        if line_clean.startswith("[ atoms ]"):
            in_atoms = True
            continue
        elif line_clean.startswith("[") and in_atoms:
            break

        if in_atoms and line_clean and not line_clean.startswith(";"):
            parts = line_clean.split()
            if len(parts) >= 2 and parts[0].isdigit():
                atom_count += 1

    logging.info(f"Found ligand '{ligand_name}' with {atom_count} atoms")
    return atom_count, ligand_name


def generate_ligand_posre(posre_path: Path, atom_count: int,
                          force_strong: float = 1000.0,
                          force_medium: float = 300.0,
                          force_light: float = 50.0) -> bool:
    """
    Generate ligand position restraints file with adaptive force constants

    Based on step3_MD_stabilization.py protocol:
    - Strong: 1000 kJ/mol/nm² (default) - step6.0-6.4
    - Medium: 300 kJ/mol/nm² - step6.5-6.6
    - Light: 50 kJ/mol/nm² - production initial

    Args:
        posre_path: Output path for posre_ligand.itp
        atom_count: Number of ligand atoms
        force_strong: Strong restraint force constant (kJ/mol/nm²)
        force_medium: Medium restraint force constant
        force_light: Light restraint force constant

    Returns:
        True if file was created successfully
    """
    if atom_count <= 0:
        logging.warning("Cannot create ligand restraints: no atoms")
        return False

    lines = [
        "; Position restraints for ligand (local atom indices)",
        "; Force constants adapt based on define flags:",
        ";   Default (POSRES_LIGAND): Strong restraints",
        ";   POSRES_LIGAND_MEDIUM: Medium restraints (30% of strong)",
        ";   POSRES_LIGAND_LIGHT: Light restraints (5% of strong)",
        "; Reference: step3_MD_stabilization.py protocol",
        "",
        "; Default force constants (strong)",
        "#ifndef POSRES_LIGAND_FCX",
        f"#define POSRES_LIGAND_FCX {force_strong:8.1f}",
        "#endif",
        "#ifndef POSRES_LIGAND_FCY",
        f"#define POSRES_LIGAND_FCY {force_strong:8.1f}",
        "#endif",
        "#ifndef POSRES_LIGAND_FCZ",
        f"#define POSRES_LIGAND_FCZ {force_strong:8.1f}",
        "#endif",
        "",
        "; Medium restraints (redefine if POSRES_LIGAND_MEDIUM is set)",
        "#ifdef POSRES_LIGAND_MEDIUM",
        "  #ifdef POSRES_LIGAND_FCX",
        "    #undef POSRES_LIGAND_FCX",
        "  #endif",
        "  #ifdef POSRES_LIGAND_FCY",
        "    #undef POSRES_LIGAND_FCY",
        "  #endif",
        "  #ifdef POSRES_LIGAND_FCZ",
        "    #undef POSRES_LIGAND_FCZ",
        "  #endif",
        f"  #define POSRES_LIGAND_FCX {force_medium:8.1f}",
        f"  #define POSRES_LIGAND_FCY {force_medium:8.1f}",
        f"  #define POSRES_LIGAND_FCZ {force_medium:8.1f}",
        "#endif",
        "",
        "; Light restraints (redefine if POSRES_LIGAND_LIGHT is set)",
        "#ifdef POSRES_LIGAND_LIGHT",
        "  #ifdef POSRES_LIGAND_FCX",
        "    #undef POSRES_LIGAND_FCX",
        "  #endif",
        "  #ifdef POSRES_LIGAND_FCY",
        "    #undef POSRES_LIGAND_FCY",
        "  #endif",
        "  #ifdef POSRES_LIGAND_FCZ",
        "    #undef POSRES_LIGAND_FCZ",
        "  #endif",
        f"  #define POSRES_LIGAND_FCX {force_light:8.1f}",
        f"  #define POSRES_LIGAND_FCY {force_light:8.1f}",
        f"  #define POSRES_LIGAND_FCZ {force_light:8.1f}",
        "#endif",
        "",
        "[ position_restraints ]",
        ";  i funct       fcx           fcy           fcz",
    ]

    # Add position restraints for each atom (local indices starting from 1)
    for idx in range(1, atom_count + 1):
        lines.append(f"{idx:5d}    1  POSRES_LIGAND_FCX  POSRES_LIGAND_FCY  POSRES_LIGAND_FCZ")

    try:
        posre_path.write_text("\n".join(lines) + "\n")
        logging.info(f"Created ligand position restraints: {posre_path}")
        logging.info(f"  Strong: {force_strong} kJ/mol/nm²")
        logging.info(f"  Medium: {force_medium} kJ/mol/nm²")
        logging.info(f"  Light: {force_light} kJ/mol/nm²")
        return True
    except Exception as e:
        logging.error(f"Failed to create ligand posre: {e}")
        return False


def ensure_ligand_posre_include(ligand_itp: Path, include_name: str = "posre_ligand.itp") -> bool:
    """
    Add position restraint include to ligand ITP file

    Args:
        ligand_itp: Path to ligand ITP file
        include_name: Name of posre file to include

    Returns:
        True if include was added or already exists
    """
    if not ligand_itp.is_file():
        logging.warning(f"Ligand ITP not found: {ligand_itp}")
        return False

    try:
        content = ligand_itp.read_text()
    except Exception as e:
        logging.error(f"Could not read ligand ITP: {e}")
        return False

    marker_start = "; >>> POSRES_LIGAND_INCLUDE_START"
    marker_end = "; <<< POSRES_LIGAND_INCLUDE_END"

    # Check if already added
    if marker_start in content:
        logging.debug("Ligand posre include already present")
        return True

    # Create include snippet
    snippet = [
        "",
        marker_start,
        "#ifdef POSRES_LIGAND",
        f'#include "{include_name}"',
        "#else",
        "  #ifdef POSRES_LIGAND_MEDIUM",
        f'  #include "{include_name}"',
        "  #else",
        "    #ifdef POSRES_LIGAND_LIGHT",
        f'    #include "{include_name}"',
        "    #endif",
        "  #endif",
        "#endif",
        marker_end,
        ""
    ]

    # Append to file
    try:
        with open(ligand_itp, 'a') as f:
            f.write("\n".join(snippet))
        logging.info(f"Added posre include to: {ligand_itp}")
        return True
    except Exception as e:
        logging.error(f"Failed to add posre include: {e}")
        return False


def setup_ligand_restraints(charmm_dir: Path, topology: Path,
                            ligand_names: List[str] = None,
                            force_strong: float = 1000.0) -> bool:
    """
    Set up ligand position restraints for MD simulation

    This prevents ligand escape during initial equilibration by:
    1. Creating posre_ligand.itp with adaptive force constants
    2. Adding include to ligand ITP file

    Args:
        charmm_dir: CHARMM-GUI gromacs directory
        topology: Main topology file
        ligand_names: List of ligand residue names
        force_strong: Strong restraint force constant

    Returns:
        True if restraints were set up successfully
    """
    logging.info("Setting up ligand position restraints...")

    # Count ligand atoms
    atom_count, ligand_name = count_ligand_atoms(topology, ligand_names)

    if atom_count <= 0:
        logging.warning("No ligand found - skipping restraint setup")
        return False

    # Find ligand ITP file (check multiple locations including toppar/)
    possible_paths = [
        charmm_dir / f"{ligand_name.lower()}.itp",
        charmm_dir / f"{ligand_name}.itp",
        charmm_dir / "toppar" / f"{ligand_name.lower()}.itp",
        charmm_dir / "toppar" / f"{ligand_name}.itp",
    ]

    # Also try common names
    for name in ["lig.itp", "ppi.itp", "unl.itp", "mol.itp", "drg.itp", "LIG.itp", "PPI.itp"]:
        possible_paths.append(charmm_dir / name)
        possible_paths.append(charmm_dir / "toppar" / name)

    ligand_itp = None
    for path in possible_paths:
        if path.exists():
            ligand_itp = path
            logging.info(f"Found ligand ITP: {ligand_itp}")
            break

    if ligand_itp is None:
        logging.warning(f"Ligand ITP not found in {charmm_dir}")
        return False

    # Generate posre_ligand.itp in the same directory as ligand ITP
    posre_path = ligand_itp.parent / "posre_ligand.itp"
    force_medium = max(force_strong * 0.3, 50.0)
    force_light = max(force_strong * 0.05, 5.0)

    if not generate_ligand_posre(posre_path, atom_count,
                                  force_strong, force_medium, force_light):
        return False

    # Add include to ligand ITP
    if not ensure_ligand_posre_include(ligand_itp, "posre_ligand.itp"):
        return False

    logging.info(f"✓ Ligand restraints configured for {ligand_name} ({atom_count} atoms)")
    return True


def get_restraint_define_for_stage(stage_name: str, production_phase: str = "early") -> str:
    """
    Get appropriate restraint define for each MD stage

    Uses CHARMM-GUI style defines: -DPOSRES -DPOSRES_FC_BB=value -DPOSRES_FC_SC=value

    Based on CHARMM-GUI and step3_MD_stabilization.py protocols:
    - step6.0-6.4: Strong restraints (equilibration)
    - step6.5-6.6: Medium restraints (release)
    - step7 (production): Light (early) → None (late)

    Args:
        stage_name: Name of the stage (e.g., "step6_3_equilibration")
        production_phase: For production stage - "early" (with restraints) or "late" (no restraints)

    Returns:
        Define string for MDP using CHARMM-GUI style macros
    """
    # Extract step number
    match = re.search(r'step6[_\.](\d)', stage_name)
    if match:
        step_num = int(match.group(1))

        if step_num <= 4:
            # Strong restraints for early equilibration (CHARMM-GUI style)
            # Also add POSRES_LIGAND for our ligand restraints
            return "-DPOSRES -DPOSRES_FC_BB=400.0 -DPOSRES_FC_SC=40.0 -DPOSRES_FC_LIPID=200.0 -DPOSRES_LIGAND"
        else:
            # Medium restraints for late equilibration (gradual release)
            return "-DPOSRES -DPOSRES_FC_BB=200.0 -DPOSRES_FC_SC=50.0 -DPOSRES_FC_LIPID=40.0 -DPOSRES_LIGAND"

    elif "step7" in stage_name or "production" in stage_name.lower():
        if production_phase == "early":
            # Light restraints for early production (prevent ligand escape)
            # Only ligand restraints, protein and lipid are free
            return "-DPOSRES_LIGAND"
        else:
            # No restraints for late production (free dynamics)
            return ""

    # Default: strong restraints
    return "-DPOSRES -DPOSRES_FC_BB=400.0 -DPOSRES_FC_SC=40.0 -DPOSRES_LIGAND"


# ============================================================================
# Trajectory Analysis Functions
# ============================================================================

def analyze_ligand_escape(trajectory_xtc: Path, topology_tpr: Path,
                          output_dir: Path, gmx_cmd: str = "gmx",
                          ligand_names: List[str] = None,
                          escape_threshold: float = 15.0) -> Dict:
    """
    Analyze trajectory for ligand escape from binding pocket

    Args:
        trajectory_xtc: Trajectory file (.xtc)
        topology_tpr: Topology file (.tpr)
        output_dir: Output directory for analysis files
        gmx_cmd: GROMACS command
        ligand_names: Ligand residue names
        escape_threshold: Distance threshold for escape detection (Å)

    Returns:
        Dictionary with analysis results
    """
    if ligand_names is None:
        ligand_names = ["LIG", "PPI", "UNL", "MOL", "DRG"]

    analysis_dir = output_dir / "trajectory_analysis"
    analysis_dir.mkdir(exist_ok=True)

    results = {
        'escape_detected': False,
        'escape_time_ns': None,
        'max_distance': 0.0,
        'mean_distance': 0.0,
        'analysis_dir': str(analysis_dir)
    }

    try:
        import MDAnalysis as mda
        from scipy.spatial.distance import cdist
    except ImportError:
        logging.warning("MDAnalysis not available for trajectory analysis")
        return results

    # Load trajectory
    try:
        # Try loading with TPR and XTC
        if trajectory_xtc.exists() and topology_tpr.exists():
            u = mda.Universe(str(topology_tpr), str(trajectory_xtc))
        else:
            logging.warning(f"Trajectory files not found: {trajectory_xtc}, {topology_tpr}")
            return results
    except Exception as e:
        logging.warning(f"Could not load trajectory: {e}")
        return results

    # Find ligand and protein
    ligand_sel = " or ".join([f"resname {name}" for name in ligand_names])
    ligand = u.select_atoms(f"({ligand_sel}) and not name H*")
    protein_ca = u.select_atoms("protein and name CA")

    if len(ligand) == 0:
        logging.warning("No ligand found in trajectory")
        return results

    if len(protein_ca) == 0:
        logging.warning("No protein CA atoms found in trajectory")
        return results

    # Analyze each frame
    distances = []
    times = []
    escape_frame = None

    for ts in u.trajectory:
        time_ns = ts.time / 1000.0  # ps to ns

        # Calculate minimum distance between ligand and protein
        dists = cdist(ligand.positions, protein_ca.positions)
        min_dist = dists.min()

        distances.append(min_dist)
        times.append(time_ns)

        # Check for escape
        if min_dist > escape_threshold and escape_frame is None:
            escape_frame = len(distances) - 1
            results['escape_detected'] = True
            results['escape_time_ns'] = time_ns
            logging.warning(f"  ⚠ Ligand escape detected at {time_ns:.2f} ns (distance: {min_dist:.2f} Å)")

    distances = np.array(distances)
    times = np.array(times)

    results['max_distance'] = float(distances.max())
    results['mean_distance'] = float(distances.mean())
    results['final_distance'] = float(distances[-1]) if len(distances) > 0 else 0.0

    # Save distance data
    distance_file = analysis_dir / "ligand_protein_distance.dat"
    np.savetxt(distance_file, np.column_stack([times, distances]),
               header="Time(ns) Min_Distance(A)", fmt="%.4f")

    logging.info(f"  Ligand-protein distance analysis:")
    logging.info(f"    Mean distance: {results['mean_distance']:.2f} Å")
    logging.info(f"    Max distance: {results['max_distance']:.2f} Å")
    logging.info(f"    Final distance: {results['final_distance']:.2f} Å")
    if results['escape_detected']:
        logging.warning(f"    ⚠ ESCAPE detected at {results['escape_time_ns']:.2f} ns")
    else:
        logging.info(f"    ✓ No escape detected (threshold: {escape_threshold} Å)")

    return results


def calculate_rmsd_rmsf(trajectory_xtc: Path, topology_tpr: Path,
                        reference_gro: Path, output_dir: Path,
                        gmx_cmd: str = "gmx") -> Dict:
    """
    Calculate RMSD and RMSF for trajectory using GROMACS

    Args:
        trajectory_xtc: Trajectory file
        topology_tpr: Topology file
        reference_gro: Reference structure
        output_dir: Output directory
        gmx_cmd: GROMACS command

    Returns:
        Dictionary with RMSD/RMSF file paths and statistics
    """
    analysis_dir = output_dir / "trajectory_analysis"
    analysis_dir.mkdir(exist_ok=True)

    results = {
        'rmsd_file': None,
        'rmsf_file': None,
        'mean_rmsd': None,
        'max_rmsd': None,
        'converged': None
    }

    # Calculate RMSD (backbone)
    rmsd_xvg = analysis_dir / "rmsd_backbone.xvg"
    rmsd_cmd = [
        gmx_cmd, "rms",
        "-f", str(trajectory_xtc),
        "-s", str(topology_tpr),
        "-o", str(rmsd_xvg),
        "-tu", "ns"
    ]

    try:
        # Select backbone for RMSD
        proc = subprocess.run(
            rmsd_cmd,
            input="Backbone\nBackbone\n",
            capture_output=True,
            text=True,
            timeout=300
        )
        if proc.returncode == 0 and rmsd_xvg.exists():
            results['rmsd_file'] = str(rmsd_xvg)
            logging.info(f"  RMSD calculated: {rmsd_xvg.name}")

            # Parse RMSD values
            rmsd_values = parse_xvg_file(rmsd_xvg)
            if rmsd_values is not None and len(rmsd_values) > 0:
                results['mean_rmsd'] = float(np.mean(rmsd_values[:, 1]))
                results['max_rmsd'] = float(np.max(rmsd_values[:, 1]))

                # Check convergence (RMSD stabilization in last 20%)
                last_20_pct = rmsd_values[int(len(rmsd_values) * 0.8):, 1]
                if len(last_20_pct) > 10:
                    std_last = np.std(last_20_pct)
                    results['converged'] = std_last < 0.1  # 0.1 nm = 1 Å threshold
                    logging.info(f"    Mean RMSD: {results['mean_rmsd']:.3f} nm")
                    logging.info(f"    Converged: {results['converged']} (std={std_last:.3f})")

    except Exception as e:
        logging.warning(f"  RMSD calculation failed: {e}")

    # Calculate RMSF (C-alpha)
    rmsf_xvg = analysis_dir / "rmsf_ca.xvg"
    rmsf_cmd = [
        gmx_cmd, "rmsf",
        "-f", str(trajectory_xtc),
        "-s", str(topology_tpr),
        "-o", str(rmsf_xvg),
        "-res"  # Per-residue
    ]

    try:
        proc = subprocess.run(
            rmsf_cmd,
            input="C-alpha\n",
            capture_output=True,
            text=True,
            timeout=300
        )
        if proc.returncode == 0 and rmsf_xvg.exists():
            results['rmsf_file'] = str(rmsf_xvg)
            logging.info(f"  RMSF calculated: {rmsf_xvg.name}")

    except Exception as e:
        logging.warning(f"  RMSF calculation failed: {e}")

    return results


def parse_xvg_file(xvg_path: Path) -> Optional[np.ndarray]:
    """Parse GROMACS .xvg file and return data as numpy array"""
    try:
        data = []
        with open(xvg_path) as f:
            for line in f:
                if line.startswith('#') or line.startswith('@'):
                    continue
                parts = line.strip().split()
                if len(parts) >= 2:
                    data.append([float(x) for x in parts[:2]])
        return np.array(data) if data else None
    except Exception:
        return None


def run_trajectory_analysis(stage_dir: Path, gmx_cmd: str = "gmx",
                           ligand_names: List[str] = None) -> Dict:
    """
    Run comprehensive trajectory analysis after MD completion

    Args:
        stage_dir: Directory containing MD output files
        gmx_cmd: GROMACS command
        ligand_names: Ligand residue names

    Returns:
        Dictionary with all analysis results
    """
    logging.info("")
    logging.info("=" * 70)
    logging.info("Trajectory Analysis")
    logging.info("=" * 70)

    # Find trajectory files
    xtc_files = list(stage_dir.glob("*.xtc"))
    tpr_files = list(stage_dir.glob("*.tpr"))
    gro_files = list(stage_dir.glob("*.gro"))

    if not xtc_files or not tpr_files:
        logging.warning("  No trajectory files found for analysis")
        return {}

    trajectory_xtc = xtc_files[0]
    topology_tpr = tpr_files[0]
    reference_gro = gro_files[0] if gro_files else None

    results = {
        'trajectory': str(trajectory_xtc),
        'topology': str(topology_tpr)
    }

    # Ligand escape analysis
    escape_results = analyze_ligand_escape(
        trajectory_xtc, topology_tpr, stage_dir, gmx_cmd, ligand_names
    )
    results['escape_analysis'] = escape_results

    # RMSD/RMSF analysis
    if reference_gro:
        rmsd_results = calculate_rmsd_rmsf(
            trajectory_xtc, topology_tpr, reference_gro, stage_dir, gmx_cmd
        )
        results['rmsd_rmsf'] = rmsd_results

    # Save analysis summary
    analysis_summary = stage_dir / "trajectory_analysis" / "analysis_summary.json"
    analysis_summary.parent.mkdir(exist_ok=True)
    with open(analysis_summary, 'w') as f:
        json.dump(results, f, indent=2)

    logging.info(f"  Analysis summary: {analysis_summary}")

    return results


def split_production_for_gradual_release(mdp_path: Path, output_dir: Path,
                                          total_ns: float, restraint_ns: float = 5.0,
                                          dt: float = 0.002) -> Tuple[Path, Path]:
    """
    Split production MDP into two phases for gradual restraint release

    Phase 1: Light restraints (0 to restraint_ns)
    Phase 2: No restraints (restraint_ns to total_ns)

    Args:
        mdp_path: Original production MDP
        output_dir: Output directory for split MDPs
        total_ns: Total production time in ns
        restraint_ns: Time to keep light restraints (ns)
        dt: Timestep in ps

    Returns:
        Tuple of (early_mdp_path, late_mdp_path)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read original MDP
    with open(mdp_path) as f:
        lines = f.readlines()

    # Calculate steps
    early_steps = int(restraint_ns * 1000 / dt)  # ns -> ps -> steps
    late_ns = total_ns - restraint_ns
    late_steps = int(late_ns * 1000 / dt)

    # Create early production MDP (with light restraints)
    early_mdp = output_dir / "step7_production_early.mdp"
    early_lines = []
    define_added = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("nsteps"):
            early_lines.append(f"nsteps                  = {early_steps}\n")
        elif stripped.startswith("define"):
            early_lines.append("define                  = -DPOSRES_LIGHT -DPOSRES_LIGAND_LIGHT\n")
            define_added = True
        else:
            early_lines.append(line)

    if not define_added:
        early_lines.insert(0, "define                  = -DPOSRES_LIGHT -DPOSRES_LIGAND_LIGHT\n")

    with open(early_mdp, 'w') as f:
        f.writelines(early_lines)

    # Create late production MDP (no restraints)
    late_mdp = output_dir / "step7_production_late.mdp"
    late_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("nsteps"):
            late_lines.append(f"nsteps                  = {late_steps}\n")
        elif stripped.startswith("define"):
            # Skip define line (no restraints)
            late_lines.append("; define removed for free dynamics\n")
        else:
            late_lines.append(line)

    with open(late_mdp, 'w') as f:
        f.writelines(late_lines)

    logging.info(f"Split production into two phases:")
    logging.info(f"  Early: {restraint_ns} ns with light restraints ({early_steps} steps)")
    logging.info(f"  Late: {late_ns} ns without restraints ({late_steps} steps)")

    return early_mdp, late_mdp


def modify_mdp_with_restraints(mdp_path: Path, output_path: Path,
                                stage_name: str,
                                production_ns: float = None) -> None:
    """
    Modify MDP file to include ligand restraints (CHARMM-GUI compatible)

    Args:
        mdp_path: Input MDP file
        output_path: Output MDP file
        stage_name: Stage name for determining restraint level
        production_ns: Production time in ns (for production stage)
    """
    with open(mdp_path) as f:
        lines = f.readlines()

    restraint_define = get_restraint_define_for_stage(stage_name)
    modified_lines = []
    define_added = False
    refcoord_added = False
    has_restraints = bool(restraint_define)  # True if any restraints

    for line in lines:
        stripped = line.strip()

        # Modify or add define line
        if stripped.startswith("define"):
            if restraint_define:
                # Use our computed restraint define (CHARMM-GUI compatible)
                modified_lines.append(f"define                  = {restraint_define}\n")
            else:
                # No restraints needed, comment out existing define
                modified_lines.append("; define removed for free dynamics\n")
            define_added = True
            continue

        # Modify nsteps for production
        if stripped.startswith("nsteps") and production_ns is not None:
            dt = 0.002
            time_ps = production_ns * 1000
            nsteps = int(time_ps / dt)
            modified_lines.append(f"nsteps                  = {nsteps}\n")
            continue

        # Check if refcoord_scaling already exists
        if stripped.startswith("refcoord_scaling"):
            refcoord_added = True

        modified_lines.append(line)

    # Add define line if not present and we have restraints
    if not define_added and restraint_define:
        # Insert after title/comments at the beginning
        insert_idx = 0
        for i, line in enumerate(modified_lines):
            if line.strip() and not line.strip().startswith(";"):
                insert_idx = i
                break
        modified_lines.insert(insert_idx, f"define                  = {restraint_define}\n")

    # Add refcoord_scaling = com if using restraints and not already present
    if has_restraints and not refcoord_added:
        # Find ref_p line and add refcoord_scaling after it
        for i, line in enumerate(modified_lines):
            if line.strip().startswith("ref_p"):
                modified_lines.insert(i + 1, "refcoord_scaling        = com\n")
                refcoord_added = True
                break
        # If ref_p not found, add before constraints section
        if not refcoord_added:
            for i, line in enumerate(modified_lines):
                if line.strip().startswith("constraints"):
                    modified_lines.insert(i, "refcoord_scaling        = com\n")
                    break

    with open(output_path, 'w') as f:
        f.writelines(modified_lines)

    logging.debug(f"Modified MDP with restraints: {restraint_define}")


# ============================================================================
# Original Functions
# ============================================================================

def setup_logging(output_dir: Path, verbose: bool = False) -> None:
    """Configure logging to file and console"""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "phase3_5_membrane_md.log"

    level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode='w'),
            logging.StreamHandler()
        ]
    )


def run_command(cmd: List[str], log_file: Path, check: bool = True) -> subprocess.CompletedProcess:
    """Execute a shell command and log output"""
    logging.debug("Running: %s", " ".join(str(c) for c in cmd))

    with open(log_file, 'w') as f:
        result = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=check,
            text=True
        )

    if result.returncode != 0:
        logging.error("Command failed (exit %d): %s", result.returncode, " ".join(str(c) for c in cmd))
        logging.error("See log: %s", log_file)

    return result


def discover_stages(charmm_dir: Path, include_production: bool = True,
                    gradual_release: bool = False, production_ns: float = None,
                    restraint_release_ns: float = 5.0) -> List[Stage]:
    """
    Discover CHARMM-GUI MD stage files

    CHARMM-GUI provides:
    - step6.0_minimization.mdp (EM)
    - step6.1_equilibration.mdp (NVT, 100 ps)
    - step6.2_equilibration.mdp (NPT, 500 ps, restraints)
    - step6.3-6.6_equilibration.mdp (NPT, various restraints)
    - step7_production.mdp (Production MD)

    With gradual_release=True, production is split into:
    - step7_production_early (with light restraints)
    - step7_production_late (no restraints)
    """
    stages = []

    # Equilibration stages (step6.X)
    for i in range(7):  # 0-6
        pattern = f"step6.{i}_*.mdp"
        matches = list(charmm_dir.glob(pattern))

        if matches:
            mdp_file = matches[0]
            stage_name = mdp_file.stem
            stages.append(Stage(name=stage_name, mdp_path=mdp_file, is_production=False))
            logging.info("Found equilibration stage: %s", stage_name)

    # Production stage (step7)
    if include_production:
        prod_mdp = charmm_dir / "step7_production.mdp"
        if prod_mdp.exists():
            if gradual_release and production_ns and production_ns > restraint_release_ns:
                # Split into early (with restraints) and late (no restraints)
                stages.append(Stage(name="step7_production_early", mdp_path=prod_mdp, is_production=True))
                stages.append(Stage(name="step7_production_late", mdp_path=prod_mdp, is_production=True))
                logging.info("Production split: step7_production_early (%.1f ns) + step7_production_late (%.1f ns)",
                           restraint_release_ns, production_ns - restraint_release_ns)
            else:
                stages.append(Stage(name="step7_production", mdp_path=prod_mdp, is_production=True))
                logging.info("Found production stage: step7_production.mdp")

    if not stages:
        raise FileNotFoundError(f"No step6.X.mdp or step7_production.mdp files found in {charmm_dir}")

    n_prod = sum(1 for s in stages if s.is_production)
    logging.info("Discovered %d stages (%d equilibration + %d production)",
                 len(stages),
                 sum(1 for s in stages if not s.is_production),
                 n_prod)

    return stages


def modify_production_mdp(mdp_path: Path, output_path: Path, production_ns: float) -> None:
    """
    Modify production MDP file to set simulation time

    Args:
        mdp_path: Original MDP file
        output_path: Modified MDP file output
        production_ns: Production time in nanoseconds
    """
    # Read original MDP
    with open(mdp_path) as f:
        lines = f.readlines()

    # Calculate nsteps (dt is typically 0.002 ps = 2 fs)
    # production_ns (ns) -> ps: multiply by 1000
    # nsteps = time_in_ps / dt
    # For 100 ns: 100 * 1000 ps / 0.002 ps = 50,000,000 steps
    dt = 0.002  # Default CHARMM-GUI timestep (ps)
    time_ps = production_ns * 1000  # Convert ns to ps (1 ns = 1000 ps)
    nsteps = int(time_ps / dt)  # Divide by timestep

    logging.info("Setting production time: %.1f ns (%d steps, dt=%.3f ps)",
                 production_ns, nsteps, dt)

    # Modify nsteps line
    modified_lines = []
    for line in lines:
        if line.strip().startswith("nsteps"):
            modified_lines.append(f"nsteps                  = {nsteps}\n")
            logging.debug("Modified: nsteps = %d (%.1f ns)", nsteps, production_ns)
        else:
            modified_lines.append(line)

    # Write modified MDP
    with open(output_path, 'w') as f:
        f.writelines(modified_lines)


def prepare_stage_files(stages: List[Stage], output_dir: Path, charmm_dir: Path,
                       production_ns: Optional[float] = None,
                       enable_ligand_restraints: bool = True,
                       gradual_release: bool = False,
                       restraint_release_ns: float = 5.0) -> None:
    """
    Copy MDP files to output directory, modifying for:
    - Production time (if specified)
    - Ligand position restraints (gradual release protocol)
    - Split production for gradual restraint release

    Args:
        stages: List of MD stages
        output_dir: Output directory
        charmm_dir: CHARMM-GUI directory
        production_ns: Production time in ns (if None, use default from MDP)
        enable_ligand_restraints: Enable ligand position restraints
        gradual_release: Split production into early (with restraints) and late (no restraints)
        restraint_release_ns: Time to keep light restraints in early production (ns)
    """
    mdp_dir = output_dir / "mdp"
    mdp_dir.mkdir(exist_ok=True)

    for stage in stages:
        # Determine output MDP name
        if "early" in stage.name or "late" in stage.name:
            local_mdp = mdp_dir / f"{stage.name}.mdp"
        else:
            local_mdp = mdp_dir / stage.mdp_path.name

        if enable_ligand_restraints:
            # Handle split production stages
            if stage.name == "step7_production_early":
                # Early production: light restraints
                early_steps = int(restraint_release_ns * 1000 / 0.002)
                modify_mdp_with_restraints(stage.mdp_path, local_mdp, stage.name, restraint_release_ns)
                logging.info("Modified early production MDP: %.1f ns with light restraints", restraint_release_ns)

            elif stage.name == "step7_production_late":
                # Late production: no restraints
                late_ns = production_ns - restraint_release_ns
                # Create MDP with no restraints
                with open(stage.mdp_path) as f:
                    lines = f.readlines()

                late_steps = int(late_ns * 1000 / 0.002)
                modified_lines = []
                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith("nsteps"):
                        modified_lines.append(f"nsteps                  = {late_steps}\n")
                    elif stripped.startswith("define"):
                        modified_lines.append("; define removed for free dynamics\n")
                    else:
                        modified_lines.append(line)

                with open(local_mdp, 'w') as f:
                    f.writelines(modified_lines)
                logging.info("Modified late production MDP: %.1f ns without restraints", late_ns)

            elif stage.is_production:
                # Single production phase (no gradual release)
                prod_time = production_ns if production_ns else None
                modify_mdp_with_restraints(stage.mdp_path, local_mdp, stage.name, prod_time)
                if production_ns is not None:
                    logging.info("Modified production MDP: %.1f ns with ligand restraints", production_ns)

            else:
                # Equilibration stages
                modify_mdp_with_restraints(stage.mdp_path, local_mdp, stage.name, None)
                restraint_level = get_restraint_define_for_stage(stage.name)
                logging.debug("Modified MDP %s: %s", stage.mdp_path.name, restraint_level)
        else:
            # Original behavior: just copy/modify production time
            if stage.is_production and production_ns is not None:
                modify_production_mdp(stage.mdp_path, local_mdp, production_ns)
                logging.info("Modified production MDP: %.1f ns", production_ns)
            else:
                shutil.copy(stage.mdp_path, local_mdp)
                logging.debug("Copied MDP: %s", stage.mdp_path.name)

        stage.local_mdp = local_mdp


def validate_inputs(structure: Path, topology: Path, charmm_dir: Path) -> None:
    """Validate required input files exist"""
    if not structure.exists():
        raise FileNotFoundError(f"Structure file not found: {structure}")
    if not topology.exists():
        raise FileNotFoundError(f"Topology file not found: {topology}")
    if not charmm_dir.is_dir():
        raise FileNotFoundError(f"CHARMM-GUI directory not found: {charmm_dir}")

    logging.info("Input validation passed")


def stage_summary_entry(stage: Stage, stage_dir: Path, duration: float) -> dict:
    """Create summary dictionary for a completed stage"""
    return {
        "name": stage.name,
        "directory": str(stage_dir),
        "duration_seconds": round(duration, 2),
        "is_production": stage.is_production,
        "output_structure": str(stage_dir / f"{stage.safe_name}.gro"),
        "output_trajectory": str(stage_dir / f"{stage.safe_name}.trr"),
        "output_compressed_traj": str(stage_dir / f"{stage.safe_name}.xtc"),
        "energy_file": str(stage_dir / f"{stage.safe_name}.edr"),
    }


def estimate_runtime(production_ns: float, system_size: int = 100000, has_gpu: bool = True) -> str:
    """
    Estimate MD runtime

    Args:
        production_ns: Production time in nanoseconds
        system_size: Number of atoms (default: 100k for typical GPCR-membrane)
        has_gpu: Whether GPU is available

    Returns:
        Estimated runtime as human-readable string
    """
    # Rough estimates (ns/day):
    # GPU: ~50-100 ns/day for 100k atoms
    # CPU: ~1-5 ns/day for 100k atoms

    if has_gpu:
        ns_per_day = 75  # Conservative estimate
    else:
        ns_per_day = 3   # CPU is much slower

    # Scale by system size (roughly linear)
    ns_per_day *= (100000 / system_size)

    days = production_ns / ns_per_day
    hours = days * 24

    if hours < 1:
        return f"~{int(hours * 60)} minutes"
    elif hours < 24:
        return f"~{hours:.1f} hours"
    else:
        return f"~{days:.1f} days"


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3.5: Membrane Equilibration and Production MD",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  # Equilibration only (no production)
  python phase3_5_membrane_md.py \\
    --structure step5_input.gro \\
    --topology topol.top \\
    --charmm_dir /path/to/charmm-gui/gromacs \\
    --output membrane_md \\
    --system_name OR51E2_membrane \\
    --no_production

  # With 100 ns production
  python phase3_5_membrane_md.py \\
    --structure step5_input.gro \\
    --topology topol.top \\
    --charmm_dir /path/to/charmm-gui/gromacs \\
    --output membrane_md \\
    --system_name OR51E2_membrane \\
    --production_ns 100 \\
    --gpu_id 0

Recommended production times:
  - Quick test: 1-10 ns (fast, check for crashes)
  - Standard: 50-100 ns (binding stability, local dynamics)
  - Thorough: 200-500 ns (conformational sampling)
  - Publication: 1-5 μs (rare events, free energy)
        """
    )

    # Required arguments
    parser.add_argument("--structure", type=Path, required=True,
                        help="Input structure (GRO format, from CHARMM-GUI step5_input.gro)")
    parser.add_argument("--topology", type=Path, required=True,
                        help="GROMACS topology file (topol.top)")
    parser.add_argument("--charmm_dir", type=Path, required=True,
                        help="CHARMM-GUI gromacs directory with step6.X.mdp and step7_production.mdp")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory for MD simulation")
    parser.add_argument("--system_name", type=str, required=True,
                        help="System name for output files")

    # Production control
    parser.add_argument("--production_ns", type=float, default=None,
                        help="Production MD time in nanoseconds (default: use MDP default, ~1 ns)")
    parser.add_argument("--no_production", action="store_true",
                        help="Skip production MD (equilibration only)")

    # Ligand restraint options
    parser.add_argument("--enable_ligand_restraints", action="store_true", default=True,
                        help="Enable ligand position restraints to prevent escape (default: True)")
    parser.add_argument("--no_ligand_restraints", action="store_true",
                        help="Disable ligand position restraints")
    parser.add_argument("--ligand_force", type=float, default=1000.0,
                        help="Strong ligand restraint force constant in kJ/mol/nm² (default: 1000)")
    parser.add_argument("--ligand_names", nargs="+", default=None,
                        help="Ligand residue names to search for (default: LIG, PPI, UNL, MOL, DRG)")
    parser.add_argument("--gradual_release", action="store_true", default=True,
                        help="Use gradual restraint release in production (default: True)")
    parser.add_argument("--no_gradual_release", action="store_true",
                        help="Disable gradual release (single production phase)")
    parser.add_argument("--restraint_release_ns", type=float, default=5.0,
                        help="Time to keep light restraints in production (ns, default: 5.0)")

    # Optional arguments
    parser.add_argument("--index", type=Path, default=None,
                        help="GROMACS index file (index.ndx from CHARMM-GUI)")
    parser.add_argument("--gmx_cmd", type=str, default="gmx",
                        help="GROMACS command (default: gmx)")
    parser.add_argument("--gpu_id", type=str, default=None,
                        help="GPU ID for mdrun (e.g., '0' or '0,1')")
    parser.add_argument("--maxwarn", type=int, default=1,
                        help="Maximum warnings for grompp (default: 1)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last completed stage")
    parser.add_argument("--write_pdb", action="store_true",
                        help="Write final structure as PDB")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose logging")
    parser.add_argument("--grompp_extra", nargs="+", default=None,
                        help="Extra arguments for grompp")
    parser.add_argument("--mdrun_extra", nargs="+", default=None,
                        help="Extra arguments for mdrun")

    args = parser.parse_args()

    # Setup
    args.output.mkdir(parents=True, exist_ok=True)
    setup_logging(args.output, args.verbose)

    logging.info("=" * 70)
    logging.info("Phase 3.5: Membrane Equilibration and Production MD")
    logging.info("=" * 70)
    logging.info("System: %s", args.system_name)
    logging.info("Structure: %s", args.structure)
    logging.info("Topology: %s", args.topology)
    logging.info("CHARMM-GUI dir: %s", args.charmm_dir)
    logging.info("Output: %s", args.output)

    if args.no_production:
        logging.info("Mode: Equilibration only (no production)")
    elif args.production_ns:
        logging.info("Production time: %.1f ns", args.production_ns)
        est_time = estimate_runtime(args.production_ns, has_gpu=(args.gpu_id is not None))
        logging.info("Estimated runtime: %s", est_time)
    else:
        logging.info("Production time: Default from MDP (~1 ns)")

    logging.info("")

    # Validate inputs
    validate_inputs(args.structure, args.topology, args.charmm_dir)

    # Determine if ligand restraints should be enabled
    enable_restraints = args.enable_ligand_restraints and not args.no_ligand_restraints

    # Set up ligand position restraints if enabled
    if enable_restraints:
        logging.info("=" * 70)
        logging.info("Setting Up Ligand Position Restraints")
        logging.info("=" * 70)
        logging.info("Protocol: Gradual release to prevent ligand escape")
        logging.info("  - Strong (1000 kJ/mol/nm²): step6.0-6.4 equilibration")
        logging.info("  - Medium (300 kJ/mol/nm²): step6.5-6.6 equilibration")
        logging.info("  - Light (50 kJ/mol/nm²): initial production")
        logging.info("")

        restraint_ok = setup_ligand_restraints(
            args.charmm_dir,
            args.topology,
            args.ligand_names,
            args.ligand_force
        )

        if restraint_ok:
            logging.info("✓ Ligand restraints configured successfully")
        else:
            logging.warning("⚠ Could not set up ligand restraints (ligand not found)")
            logging.warning("  Continuing without ligand restraints")
            enable_restraints = False

        logging.info("")

    # Determine if gradual release should be used
    use_gradual_release = (args.gradual_release and not args.no_gradual_release
                           and enable_restraints
                           and args.production_ns is not None
                           and args.production_ns > args.restraint_release_ns)

    if use_gradual_release:
        logging.info("Gradual restraint release enabled:")
        logging.info("  - Early production: %.1f ns with light restraints", args.restraint_release_ns)
        logging.info("  - Late production: %.1f ns without restraints", args.production_ns - args.restraint_release_ns)
        logging.info("")

    # Discover stages
    stages = discover_stages(
        args.charmm_dir,
        include_production=not args.no_production,
        gradual_release=use_gradual_release,
        production_ns=args.production_ns,
        restraint_release_ns=args.restraint_release_ns
    )
    prepare_stage_files(
        stages, args.output, args.charmm_dir, args.production_ns,
        enable_restraints,
        gradual_release=use_gradual_release,
        restraint_release_ns=args.restraint_release_ns
    )

    # Initialize summary
    summary = {
        "system_name": args.system_name,
        "input_structure": str(args.structure),
        "topology": str(args.topology),
        "charmm_dir": str(args.charmm_dir),
        "output_dir": str(args.output),
        "production_ns": args.production_ns,
        "no_production": args.no_production,
        "stages": [],
        "total_time_seconds": 0,
    }

    total_start = time.time()

    # Run MD stages
    logging.info("=" * 70)
    logging.info("Running MD Stages")
    logging.info("=" * 70)

    current_structure = args.structure
    index_path = args.index

    # Auto-detect index file if not provided
    if not index_path:
        auto_index = args.charmm_dir / "index.ndx"
        if auto_index.exists():
            index_path = auto_index
            logging.info("Auto-detected index file: %s", index_path)

    for idx, stage in enumerate(stages, 1):
        stage_dir = args.output / f"{idx:02d}_{stage.safe_name}"
        stage_dir.mkdir(exist_ok=True)

        done_flag = stage_dir / ".done"
        final_gro = stage_dir / f"{stage.safe_name}.gro"

        # Resume logic
        if args.resume and done_flag.exists() and final_gro.exists():
            logging.info("✓ Skipping %s (already completed)", stage.name)
            current_structure = final_gro
            continue

        logging.info("")
        stage_type = "PRODUCTION" if stage.is_production else "EQUILIBRATION"
        logging.info("Stage %d/%d: %s [%s]", idx, len(stages), stage.name, stage_type)
        logging.info("-" * 70)

        stage_start = time.time()

        # Step 1: grompp (preprocess)
        tpr = stage_dir / f"{stage.safe_name}.tpr"
        checkpoint_file = stage_dir / f"{stage.safe_name}.cpt"

        # Skip grompp if checkpoint exists (already preprocessed)
        if not checkpoint_file.exists() or not tpr.exists():
            grompp_cmd = [
                args.gmx_cmd,
                "grompp",
                "-f", str(stage.local_mdp),
                "-c", str(current_structure),
                "-r", str(current_structure),  # Reference for restraints
                "-p", str(args.topology),
                "-o", str(tpr),
                "-po", str(stage_dir / f"{stage.safe_name}_processed.mdp"),
                "-maxwarn", str(args.maxwarn),
            ]

            if index_path:
                grompp_cmd.extend(["-n", str(index_path)])

            if args.grompp_extra:
                grompp_cmd.extend(args.grompp_extra)

            logging.info("Running grompp...")
            run_command(grompp_cmd, stage_dir / "grompp.log")
        else:
            logging.info("Skipping grompp (checkpoint exists, will resume MD)")

        # Step 2: mdrun (simulate)
        checkpoint_file = stage_dir / f"{stage.safe_name}.cpt"

        mdrun_cmd = [
            args.gmx_cmd,
            "mdrun",
            "-deffnm", str(stage_dir / stage.safe_name),
            "-v"  # Verbose progress
        ]

        # Add checkpoint resume if checkpoint exists
        if checkpoint_file.exists():
            mdrun_cmd.extend(["-cpi", str(checkpoint_file)])
            logging.info("Resuming from checkpoint: %s", checkpoint_file.name)

        if args.gpu_id:
            mdrun_cmd.extend(["-gpu_id", args.gpu_id])

        if args.mdrun_extra:
            mdrun_cmd.extend(args.mdrun_extra)

        logging.info("Running mdrun...")
        if stage.is_production:
            logging.info("NOTE: Production MD may take hours to days depending on duration")
            logging.info("      Use Ctrl+C to interrupt; will resume from checkpoint next time")

        run_command(mdrun_cmd, stage_dir / "mdrun.log")

        # Mark as done
        duration = time.time() - stage_start
        summary["stages"].append(stage_summary_entry(stage, stage_dir, duration))

        current_structure = final_gro
        done_flag.write_text("ok", encoding="utf-8")

        logging.info("✓ %s complete (%.1f s / %.1f min)", stage.name, duration, duration / 60)

        # Run trajectory analysis for production stages
        if stage.is_production and not args.no_production:
            try:
                analysis_results = run_trajectory_analysis(
                    stage_dir, args.gmx_cmd, args.ligand_names
                )
                if analysis_results:
                    summary["trajectory_analysis"] = analysis_results

                    # Warn if ligand escaped
                    if analysis_results.get('escape_analysis', {}).get('escape_detected'):
                        logging.warning("")
                        logging.warning("⚠" * 35)
                        logging.warning("  WARNING: Ligand escape detected!")
                        logging.warning("  Consider increasing restraint time or force constant")
                        logging.warning("⚠" * 35)
            except Exception as e:
                logging.warning(f"Trajectory analysis failed: {e}")

    # Finalize
    total_time = time.time() - total_start
    summary["total_time_seconds"] = round(total_time, 2)
    summary["final_structure"] = str(current_structure)

    logging.info("")
    logging.info("=" * 70)
    logging.info("MD Simulation Complete")
    logging.info("=" * 70)
    logging.info("Total time: %.1f s (%.1f min / %.2f hours)",
                 total_time, total_time / 60, total_time / 3600)
    logging.info("Final structure: %s", current_structure)

    # Optional: Write PDB
    if args.write_pdb:
        final_pdb = args.output / f"{args.system_name}_final.pdb"
        editconf_cmd = [
            args.gmx_cmd,
            "editconf",
            "-f", str(current_structure),
            "-o", str(final_pdb)
        ]
        run_command(editconf_cmd, args.output / "logs" / "editconf.log")
        summary["final_pdb"] = str(final_pdb)
        logging.info("Final PDB: %s", final_pdb)

    # Write summary JSON
    summary_path = args.output / "membrane_md_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, indent=2, fp=f)

    logging.info("Summary: %s", summary_path)
    logging.info("")

    # Next steps
    logging.info("=" * 70)
    logging.info("Next Steps")
    logging.info("=" * 70)

    if args.no_production:
        logging.info("1. Check equilibration quality:")
        logging.info("   python check_equilibration_quality.py --equilibration_dir %s", args.output)
        logging.info("")
        logging.info("2. If converged, run production MD:")
        logging.info("   python phase3_5_membrane_md.py --production_ns 100 --resume ...")
    else:
        logging.info("1. Analyze trajectory:")
        logging.info("   vmd %s", current_structure)
        logging.info("")
        logging.info("2. Extract frames for analysis:")
        logging.info("   gmx trjconv -f trajectory.xtc -s topol.tpr -o frames.pdb")
        logging.info("")
        logging.info("3. Calculate RMSD:")
        logging.info("   gmx rms -f trajectory.xtc -s topol.tpr -o rmsd.xvg")

    logging.info("")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.error("Membrane MD failed: %s", exc, exc_info=True)
        sys.exit(1)
