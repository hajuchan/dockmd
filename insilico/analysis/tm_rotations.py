#!/usr/bin/env python3
"""
Calculate TM Helix Rotational Angles for GPCR Comparison

Based on: Kufareva et al. methodology for Figure 3
Method:
  1. Align reference structure's principal axes to X, Y, Z
  2. Superpose target structure onto reference using all TMs
  3. Calculate rotation angles for each TM helix

python calculate_tm_rotations.py \
  --structure1 /workspace/datasets/OR51E2/holo_output_bak/phase1_cofolding/boltz2/boltz2_best.pdb \
  --structure2 /workspace/datasets/OR51E2/8f76.pdb \
  --tm-json /workspace/datasets/OR51E2/OR51E2_tm_domains.json \
  --chain1 A \
  --chain2 A \
  --output /workspace/datasets/OR51E2/tm_rotation_analysis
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
    from scipy.spatial.transform import Rotation as R
except ImportError as e:
    print(f"ERROR: {e}")
    print("Install: pip install MDAnalysis scipy")
    exit(1)

# Import from calculate_7x7_tm_rmsd.py
sys.path.insert(0, str(Path(__file__).parent))
from insilico.analysis.tm_rmsd import (
    get_tm_domains_from_json,
    get_protein_sequence,
    calculate_sequence_offset
)


def calculate_principal_axes(universe: mda.Universe, chain: str = 'A') -> np.ndarray:
    """
    Calculate principal axes of the structure

    Returns:
        3x3 rotation matrix where columns are principal axes
    """
    # Select all protein CA atoms
    ca_atoms = universe.select_atoms(f"protein and name CA and chainID {chain}")
    if len(ca_atoms) == 0:
        ca_atoms = universe.select_atoms(f"protein and name CA and segid {chain}")

    # Get positions
    positions = ca_atoms.positions

    # Center positions
    center = positions.mean(axis=0)
    centered = positions - center

    # Calculate covariance matrix
    cov = np.cov(centered.T)

    # Calculate eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # Sort by eigenvalues (descending)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Ensure right-handed coordinate system
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1

    return eigenvectors


def align_to_principal_axes(universe: mda.Universe, principal_axes: np.ndarray,
                            chain: str = 'A') -> mda.Universe:
    """
    Align structure to principal axes (X, Y, Z)

    Args:
        universe: MDAnalysis Universe
        principal_axes: 3x3 rotation matrix
        chain: Chain ID

    Returns:
        Aligned Universe (modified in place)
    """
    # Select all atoms
    all_atoms = universe.select_atoms('all')

    # Get protein center for this chain
    ca_atoms = universe.select_atoms(f"protein and name CA and chainID {chain}")
    if len(ca_atoms) == 0:
        ca_atoms = universe.select_atoms(f"protein and name CA and segid {chain}")

    center = ca_atoms.positions.mean(axis=0)

    # Center structure
    all_atoms.positions -= center

    # Rotate to align principal axes with X, Y, Z
    # principal_axes columns are the principal directions
    # We want to rotate FROM principal axes TO standard axes
    rotation_matrix = principal_axes.T

    # Apply rotation
    all_atoms.positions = all_atoms.positions @ rotation_matrix.T

    return universe


def calculate_helix_axis(positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate helix axis using PCA on CA positions

    Args:
        positions: Nx3 array of CA positions

    Returns:
        axis_direction: Unit vector along helix axis
        axis_center: Center point of helix
    """
    # Center positions
    center = positions.mean(axis=0)
    centered = positions - center

    # PCA to find principal direction (helix axis)
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # Largest eigenvalue corresponds to helix axis
    idx = eigenvalues.argsort()[::-1]
    axis_direction = eigenvectors[:, idx[0]].real

    # Normalize
    axis_direction = axis_direction / np.linalg.norm(axis_direction)

    return axis_direction, center


def rotation_matrix_to_euler(R_matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert rotation matrix to Euler angles (ZYX convention)

    Returns:
        (rotation_z, rotation_y, rotation_x) in degrees
    """
    rot = R.from_matrix(R_matrix)
    euler = rot.as_euler('zyx', degrees=True)
    return euler[0], euler[1], euler[2]


def calculate_residue_rotation_xyz(pos1: np.ndarray, pos2: np.ndarray) -> Tuple[float, float, float]:
    """
    Calculate rotation angles for a single residue around X, Y, Z axes

    Since structures are already aligned to principal axes (X, Y, Z),
    we calculate the rotation needed to transform pos1 to pos2

    Args:
        pos1: Position of residue in structure 1 (3D vector)
        pos2: Position of residue in structure 2 (already aligned, 3D vector)

    Returns:
        (rot_x, rot_y, rot_z): Rotation angles in degrees around X, Y, Z axes
    """
    # Calculate displacement vector
    displacement = pos2 - pos1

    # Calculate rotation angles based on displacement components
    # These represent how much the residue moved in each direction

    # For each axis, calculate the angular displacement
    # Using the displacement vector as a proxy for rotation

    # Distance from origin for normalization
    r1 = np.linalg.norm(pos1)
    r2 = np.linalg.norm(pos2)

    if r1 < 1e-6 or r2 < 1e-6:
        return 0.0, 0.0, 0.0

    # Normalize positions
    p1_norm = pos1 / r1
    p2_norm = pos2 / r2

    # Calculate rotation matrix from p1 to p2
    # Using Rodrigues formula
    v = np.cross(p1_norm, p2_norm)
    s = np.linalg.norm(v)
    c = np.dot(p1_norm, p2_norm)

    if s < 1e-6:  # Vectors are parallel
        if c > 0:
            rot_matrix = np.eye(3)
        else:
            rot_matrix = -np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]],
                      [v[2], 0, -v[0]],
                      [-v[1], v[0], 0]])
        rot_matrix = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))

    # Convert rotation matrix to Euler angles (ZYX convention)
    rot_z, rot_y, rot_x = rotation_matrix_to_euler(rot_matrix)

    return rot_x, rot_y, rot_z


def calculate_residue_rotation(pos1: np.ndarray, pos2: np.ndarray,
                               helix_axis: np.ndarray, helix_center: np.ndarray) -> float:
    """
    Calculate rotation angle for a single residue around helix axis

    Args:
        pos1: Position of residue in structure 1
        pos2: Position of residue in structure 2 (already aligned)
        helix_axis: Unit vector of helix axis
        helix_center: Center point of helix

    Returns:
        Rotation angle in degrees
    """
    # Project positions onto plane perpendicular to helix axis
    # Get vector from helix center to residue
    v1 = pos1 - helix_center
    v2 = pos2 - helix_center

    # Remove component along helix axis (project onto perpendicular plane)
    v1_perp = v1 - np.dot(v1, helix_axis) * helix_axis
    v2_perp = v2 - np.dot(v2, helix_axis) * helix_axis

    # Normalize
    v1_perp_norm = np.linalg.norm(v1_perp)
    v2_perp_norm = np.linalg.norm(v2_perp)

    if v1_perp_norm < 1e-6 or v2_perp_norm < 1e-6:
        return 0.0

    v1_perp = v1_perp / v1_perp_norm
    v2_perp = v2_perp / v2_perp_norm

    # Calculate angle
    cos_angle = np.dot(v1_perp, v2_perp)
    cos_angle = np.clip(cos_angle, -1, 1)
    angle = np.arccos(cos_angle) * 180 / np.pi

    # Determine sign using cross product
    cross = np.cross(v1_perp, v2_perp)
    if np.dot(cross, helix_axis) < 0:
        angle = -angle

    return angle


def calculate_tm_rotations(structure1: Path, structure2: Path,
                           tm_domains: Dict[str, Tuple[int, int]],
                           chain1: str = 'A', chain2: str = 'A',
                           offset: int = 0,
                           icl_domains: Dict[str, Tuple[int, int]] = None,
                           ecl_domains: Dict[str, Tuple[int, int]] = None) -> Dict:
    """
    Calculate rotational angles for each residue in each TM helix and loops

    Method:
      1. Align structure1 (reference) to its principal axes
      2. Superpose structure2 onto aligned structure1 using all TMs
      3. For each residue in each region, calculate rotation around helix/loop axis

    Returns:
        Dictionary with rotation data for each region (per-residue)
    """
    # Combine all domains
    all_domains = {}
    region_types = {}  # Track region type for each domain

    for name, ranges in tm_domains.items():
        all_domains[name] = ranges
        region_types[name] = 'TM'

    if icl_domains:
        for name, ranges in icl_domains.items():
            all_domains[name] = ranges
            region_types[name] = 'ICL'

    if ecl_domains:
        for name, ranges in ecl_domains.items():
            all_domains[name] = ranges
            region_types[name] = 'ECL'

    print("\n" + "="*70)
    print("Rotational Angle Calculation (TM + ICL + ECL)")
    print("="*70)
    print(f"Structure 1 (reference): {structure1.name}")
    print(f"Structure 2 (target):    {structure2.name}")
    print(f"Chains: {chain1} vs {chain2}")
    print(f"Regions: {len(tm_domains)} TMs, {len(icl_domains or {})} ICLs, {len(ecl_domains or {})} ECLs\n")

    # Load structures
    u1 = mda.Universe(str(structure1))
    u2 = mda.Universe(str(structure2))

    # Step 1: Align reference structure to principal axes
    print("Step 1: Aligning reference structure to principal axes...")
    principal_axes = calculate_principal_axes(u1, chain1)
    u1 = align_to_principal_axes(u1, principal_axes, chain1)
    print("  ✓ Reference aligned to X, Y, Z axes\n")

    # Step 2: Superpose target structure onto reference using all TMs
    print("Step 2: Superposing target structure onto reference (all TMs)...")

    # Collect all TM CA atoms for alignment
    sel1_list = []
    sel2_list = []

    for tm_name, (start, end) in tm_domains.items():
        # Structure 1
        tm_sel1 = u1.select_atoms(f"protein and name CA and resid {start}:{end} and chainID {chain1}")
        if len(tm_sel1) == 0:
            tm_sel1 = u1.select_atoms(f"protein and name CA and resid {start}:{end} and segid {chain1}")

        # Structure 2 (with offset)
        start_s2 = start + offset
        end_s2 = end + offset
        tm_sel2 = u2.select_atoms(f"protein and name CA and resid {start_s2}:{end_s2} and chainID {chain2}")
        if len(tm_sel2) == 0:
            tm_sel2 = u2.select_atoms(f"protein and name CA and resid {start_s2}:{end_s2} and segid {chain2}")

        if len(tm_sel1) > 0 and len(tm_sel2) > 0:
            sel1_list.append(tm_sel1)
            sel2_list.append(tm_sel2)

    # Merge all TM selections
    sel1 = sel1_list[0]
    sel2 = sel2_list[0]
    for i in range(1, len(sel1_list)):
        sel1 = sel1 + sel1_list[i]
        sel2 = sel2 + sel2_list[i]

    # Align structure2 to structure1 using the selected atoms
    # Use minimum length to handle any mismatches
    min_len = min(len(sel1), len(sel2))
    align.alignto(sel2[:min_len], sel1[:min_len], select='all', weights='mass')

    print(f"  ✓ Target superposed (using {len(sel1)} CA atoms)\n")

    # Step 3: Calculate rotation angles for each residue in each region
    print("Step 3: Calculating rotation angles for each residue...\n")

    rotation_data = {}

    # Process regions in order: TM1, ICL1, TM2, ECL1, TM3, ICL2, etc.
    region_order = ['TM1', 'ICL1', 'TM2', 'ECL1', 'TM3', 'ICL2', 'TM4', 'ECL2',
                    'TM5', 'ICL3', 'TM6', 'ECL3', 'TM7']

    for region_name in region_order:
        if region_name not in all_domains:
            continue

        tm_name = region_name  # Keep variable name for compatibility
        start, end = all_domains[tm_name]
        start_s2 = start + offset
        end_s2 = end + offset

        # Get CA atoms for this TM
        tm_s1 = u1.select_atoms(f"protein and name CA and resid {start}:{end} and chainID {chain1}")
        if len(tm_s1) == 0:
            tm_s1 = u1.select_atoms(f"protein and name CA and resid {start}:{end} and segid {chain1}")

        tm_s2 = u2.select_atoms(f"protein and name CA and resid {start_s2}:{end_s2} and chainID {chain2}")
        if len(tm_s2) == 0:
            tm_s2 = u2.select_atoms(f"protein and name CA and resid {start_s2}:{end_s2} and segid {chain2}")

        if len(tm_s1) == 0 or len(tm_s2) == 0:
            print(f"  ⚠️  {tm_name}: Missing CA atoms")
            rotation_data[tm_name] = None
            continue

        # Calculate helix axis and center (using structure 1)
        helix_axis, helix_center = calculate_helix_axis(tm_s1.positions)

        # Calculate per-residue rotation angles
        residue_rotations = []
        min_len = min(len(tm_s1), len(tm_s2))

        for i in range(min_len):
            res1 = tm_s1[i]
            res2 = tm_s2[i]

            pos1 = res1.position
            pos2 = res2.position

            # Calculate rotation angle around helix axis
            rotation_angle = calculate_residue_rotation(pos1, pos2, helix_axis, helix_center)

            # Calculate rotation angles around X, Y, Z axes
            rot_x, rot_y, rot_z = calculate_residue_rotation_xyz(pos1, pos2)

            # Calculate radial displacement
            v1 = pos1 - helix_center
            v2 = pos2 - helix_center
            v1_perp = v1 - np.dot(v1, helix_axis) * helix_axis
            v2_perp = v2 - np.dot(v2, helix_axis) * helix_axis
            radial_displacement = np.linalg.norm(v2_perp) - np.linalg.norm(v1_perp)

            # Axial displacement (along helix axis)
            axial_displacement = np.dot(v2 - v1, helix_axis)

            residue_rotations.append({
                'resid_s1': int(res1.resid),
                'resid_s2': int(res2.resid),
                'resname': res1.resname,
                'rotation_angle': float(rotation_angle),
                'rotation_x': float(rot_x),
                'rotation_y': float(rot_y),
                'rotation_z': float(rot_z),
                'radial_displacement': float(radial_displacement),
                'axial_displacement': float(axial_displacement),
                'position_s1': pos1.tolist(),
                'position_s2': pos2.tolist()
            })

        # Calculate statistics
        angles = [r['rotation_angle'] for r in residue_rotations]
        rot_x_vals = [r['rotation_x'] for r in residue_rotations]
        rot_y_vals = [r['rotation_y'] for r in residue_rotations]
        rot_z_vals = [r['rotation_z'] for r in residue_rotations]
        radial_disps = [r['radial_displacement'] for r in residue_rotations]

        rotation_data[tm_name] = {
            'region_type': region_types[tm_name],
            'n_residues': len(residue_rotations),
            'residues': residue_rotations,
            'helix_axis': [float(x) for x in helix_axis],
            'helix_center': [float(x) for x in helix_center],
            'statistics': {
                'mean_rotation': float(np.mean(angles)),
                'std_rotation': float(np.std(angles)),
                'min_rotation': float(np.min(angles)),
                'max_rotation': float(np.max(angles)),
                'mean_rotation_x': float(np.mean(rot_x_vals)),
                'std_rotation_x': float(np.std(rot_x_vals)),
                'mean_rotation_y': float(np.mean(rot_y_vals)),
                'std_rotation_y': float(np.std(rot_y_vals)),
                'mean_rotation_z': float(np.mean(rot_z_vals)),
                'std_rotation_z': float(np.std(rot_z_vals)),
                'mean_radial_displacement': float(np.mean(radial_disps)),
                'std_radial_displacement': float(np.std(radial_disps))
            }
        }

        print(f"  {tm_name} ({len(residue_rotations)} residues):")
        print(f"    Mean rotation (helix): {np.mean(angles):6.2f}° ± {np.std(angles):5.2f}°")
        print(f"    Mean rotation X:       {np.mean(rot_x_vals):6.2f}° ± {np.std(rot_x_vals):5.2f}°")
        print(f"    Mean rotation Y:       {np.mean(rot_y_vals):6.2f}° ± {np.std(rot_y_vals):5.2f}°")
        print(f"    Mean rotation Z:       {np.mean(rot_z_vals):6.2f}° ± {np.std(rot_z_vals):5.2f}°")
        print(f"    Mean radial disp:      {np.mean(radial_disps):6.2f} Å ± {np.std(radial_disps):5.2f} Å")

    return rotation_data


def plot_xyz_rotations(rotation_data: Dict, output_path: Path):
    """Plot per-residue rotation angles around X, Y, Z axes (like Figure 3)"""

    # Get all regions in order
    region_order = ['TM1', 'ICL1', 'TM2', 'ECL1', 'TM3', 'ICL2', 'TM4', 'ECL2',
                    'TM5', 'ICL3', 'TM6', 'ECL3', 'TM7']

    # Filter to only regions present in data
    region_names = [r for r in region_order if r in rotation_data and rotation_data[r] is not None]

    # Create figure with 3 subplots (X, Y, Z rotations)
    fig, axes = plt.subplots(3, 1, figsize=(22, 14))

    # Color map based on region type
    color_map = {
        'TM': plt.cm.Blues(np.linspace(0.5, 0.9, 7)),
        'ICL': plt.cm.Greens(np.linspace(0.5, 0.9, 3)),
        'ECL': plt.cm.Oranges(np.linspace(0.5, 0.9, 3))
    }

    region_colors = {}
    tm_idx, icl_idx, ecl_idx = 0, 0, 0
    for region in region_names:
        if region.startswith('TM'):
            region_colors[region] = color_map['TM'][tm_idx]
            tm_idx += 1
        elif region.startswith('ICL'):
            region_colors[region] = color_map['ICL'][icl_idx]
            icl_idx += 1
        elif region.startswith('ECL'):
            region_colors[region] = color_map['ECL'][ecl_idx]
            ecl_idx += 1

    rotation_types = [
        ('rotation_x', 'Rotation around X-axis', axes[0]),
        ('rotation_y', 'Rotation around Y-axis', axes[1]),
        ('rotation_z', 'Rotation around Z-axis', axes[2])
    ]

    for rotation_key, title, ax in rotation_types:
        x_offset = 0

        for region in region_names:
            if rotation_data[region] is not None:
                residues = rotation_data[region]['residues']
                rotations = [r[rotation_key] for r in residues]
                resids = [r['resid_s1'] for r in residues]
                x_vals = np.arange(len(rotations)) + x_offset

                # Use different line styles for different region types
                region_type = rotation_data[region].get('region_type', 'TM')
                linestyle = '-' if region_type == 'TM' else '--'
                markersize = 5 if region_type == 'TM' else 3
                linewidth = 2 if region_type == 'TM' else 1.5

                ax.plot(x_vals, rotations, 'o-', color=region_colors[region], label=region,
                       linewidth=linewidth, markersize=markersize, alpha=0.8, linestyle=linestyle)

                # Add region label on x-axis
                region_center = x_offset + len(rotations) / 2
                ax.text(region_center, ax.get_ylim()[0] - 5, region,
                       ha='center', va='top', fontsize=9, fontweight='bold')

                x_offset += len(rotations) + 2

        ax.set_ylabel('Rotation Angle (degrees)', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
        ax.grid(axis='y', alpha=0.4, linestyle='--')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.0, alpha=0.5)
        ax.legend(loc='upper right', fontsize=8, ncol=13)
        ax.set_xlim(-5, x_offset)

    axes[2].set_xlabel('Residue Position by TM Domain', fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ XYZ rotation plot saved: {output_path}")


def plot_rotation_angles(rotation_data: Dict, output_path: Path):
    """Plot per-residue rotation angles"""

    tm_names = ['TM1', 'TM2', 'TM3', 'TM4', 'TM5', 'TM6', 'TM7']

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # Plot 1: Per-residue rotation angles (line plot)
    ax = axes[0, 0]
    x_offset = 0
    colors = plt.cm.Set2(np.linspace(0, 1, 7))

    for i, tm in enumerate(tm_names):
        if rotation_data[tm] is not None:
            residues = rotation_data[tm]['residues']
            angles = [r['rotation_angle'] for r in residues]
            x_vals = np.arange(len(angles)) + x_offset

            ax.plot(x_vals, angles, 'o-', color=colors[i], label=tm, linewidth=2, markersize=4)
            x_offset += len(angles) + 2

    ax.set_ylabel('Rotation Angle (degrees)', fontsize=12)
    ax.set_title('Per-Residue Rotation Angles', fontsize=13, fontweight='bold')
    ax.set_xlabel('Residue Index', fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)

    # Plot 2: Mean rotation per TM (bar chart)
    ax = axes[0, 1]
    mean_rotations = []
    std_rotations = []

    for tm in tm_names:
        if rotation_data[tm] is not None:
            mean_rotations.append(rotation_data[tm]['statistics']['mean_rotation'])
            std_rotations.append(rotation_data[tm]['statistics']['std_rotation'])
        else:
            mean_rotations.append(0)
            std_rotations.append(0)

    x = np.arange(len(tm_names))
    ax.bar(x, mean_rotations, yerr=std_rotations, width=0.6,
           color='steelblue', edgecolor='black', capsize=5)
    ax.set_ylabel('Mean Rotation Angle (degrees)', fontsize=12)
    ax.set_title('Mean Rotation per TM Helix', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(tm_names)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)

    # Plot 3: Rotation range (min/max)
    ax = axes[1, 0]
    min_rotations = []
    max_rotations = []

    for tm in tm_names:
        if rotation_data[tm] is not None:
            min_rotations.append(rotation_data[tm]['statistics']['min_rotation'])
            max_rotations.append(rotation_data[tm]['statistics']['max_rotation'])
        else:
            min_rotations.append(0)
            max_rotations.append(0)

    x = np.arange(len(tm_names))
    width = 0.35
    ax.bar(x - width/2, min_rotations, width, label='Min', color='lightcoral', edgecolor='black')
    ax.bar(x + width/2, max_rotations, width, label='Max', color='lightgreen', edgecolor='black')
    ax.set_ylabel('Rotation Angle (degrees)', fontsize=12)
    ax.set_title('Rotation Range (Min/Max per TM)', fontsize=13, fontweight='bold')
    ax.set_xlabel('TM Helix', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(tm_names)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)

    # Plot 4: Radial displacement
    ax = axes[1, 1]
    mean_radial = []
    std_radial = []

    for tm in tm_names:
        if rotation_data[tm] is not None:
            mean_radial.append(rotation_data[tm]['statistics']['mean_radial_displacement'])
            std_radial.append(rotation_data[tm]['statistics']['std_radial_displacement'])
        else:
            mean_radial.append(0)
            std_radial.append(0)

    x = np.arange(len(tm_names))
    ax.bar(x, mean_radial, yerr=std_radial, width=0.6,
           color='plum', edgecolor='black', capsize=5)
    ax.set_ylabel('Radial Displacement (Å)', fontsize=12)
    ax.set_title('Mean Radial Displacement per TM', fontsize=13, fontweight='bold')
    ax.set_xlabel('TM Helix', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(tm_names)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Rotation plot saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Calculate TM helix rotational angles for GPCR comparison',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python calculate_tm_rotations.py \\
      --structure1 predicted.pdb \\
      --structure2 experimental.pdb \\
      --tm-json tm_domains.json \\
      --output results
        """
    )

    parser.add_argument('--structure1', type=Path, required=True,
                       help='Reference structure (e.g., predicted)')
    parser.add_argument('--structure2', type=Path, required=True,
                       help='Target structure (e.g., experimental)')
    parser.add_argument('--tm-json', type=Path, required=True,
                       help='JSON file with TM domain definitions')
    parser.add_argument('--chain1', type=str, default='A',
                       help='Chain ID in structure 1')
    parser.add_argument('--chain2', type=str, default='A',
                       help='Chain ID in structure 2')
    parser.add_argument('--output', type=Path, required=True,
                       help='Output directory')
    parser.add_argument('--plot', action='store_true',
                       help='Generate rotation angle plots')

    args = parser.parse_args()

    # Load TM domains and loops
    with open(args.tm_json) as f:
        json_data = json.load(f)

    # Extract domains
    if 'tm_domains' in json_data:
        tm_domains = {k: tuple(v) for k, v in json_data['tm_domains'].items()}
        icl_domains = {k: tuple(v) for k, v in json_data.get('icl_domains', {}).items()}
        ecl_domains = {k: tuple(v) for k, v in json_data.get('ecl_domains', {}).items()}
    else:
        tm_domains = {k: tuple(v) for k, v in json_data.items()}
        icl_domains = {}
        ecl_domains = {}

    print(f"Loaded from: {args.tm_json}")
    print(f"  TM domains: {len(tm_domains)}")
    print(f"  ICL domains: {len(icl_domains)}")
    print(f"  ECL domains: {len(ecl_domains)}")

    # Calculate sequence offset
    offset, identity = calculate_sequence_offset(args.structure1, args.structure2,
                                                 args.chain1, args.chain2)
    print(f"Sequence identity: {identity:.1f}%")
    print(f"Residue offset: {offset:+d}")

    # Calculate rotations
    rotation_data = calculate_tm_rotations(
        args.structure1, args.structure2, tm_domains,
        args.chain1, args.chain2, offset,
        icl_domains=icl_domains,
        ecl_domains=ecl_domains
    )

    # Save results
    args.output.mkdir(parents=True, exist_ok=True)

    results = {
        'structure1': str(args.structure1),
        'structure2': str(args.structure2),
        'chain1': args.chain1,
        'chain2': args.chain2,
        'sequence_offset': offset,
        'sequence_identity': identity,
        'tm_domains': {k: list(v) for k, v in tm_domains.items()},
        'icl_domains': {k: list(v) for k, v in icl_domains.items()} if icl_domains else {},
        'ecl_domains': {k: list(v) for k, v in ecl_domains.items()} if ecl_domains else {},
        'rotation_data': rotation_data
    }

    output_file = args.output / "tm_rotations.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")

    # Plot
    if args.plot:
        # Plot helix rotation angles
        plot_path = args.output / "tm_rotation_angles.png"
        plot_rotation_angles(rotation_data, plot_path)

        # Plot XYZ rotation angles (Figure 3 style)
        xyz_plot_path = args.output / "tm_rotation_xyz.png"
        plot_xyz_rotations(rotation_data, xyz_plot_path)


if __name__ == '__main__':
    main()
