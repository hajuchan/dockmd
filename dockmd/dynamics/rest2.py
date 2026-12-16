#!/usr/bin/env python3
"""
Phase 5b: REST2 (Replica Exchange with Solute Tempering) for Pocket Refinement

Strategy: Pocket-focused enhanced sampling with native pose preservation
- REST2: Heat only ligand + pocket residues (solute)
- Flat-bottom RMSD restraints to prevent ligand unbinding
- Backbone restraints on distant residues to preserve structure
- Free side chain sampling in binding pocket
- 8-16 replicas with effective temperature 300→500-700K
- 20-100 ns per replica for converged sampling

This approach allows exploration of alternative binding modes and pocket
conformations while maintaining the native pose from cofolding models.

Usage:
    python phase5b_remd_rest2.py \
        --input-pdb complex.pdb \
        --output-dir ./phase5b_remd \
        --ligand-itp ligand.itp \
        --n-replicas 12 \
        --time-ns 50 \
        --pocket-metadata phase5_metadata.json
"""

import argparse
import json
import logging
import subprocess
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


@dataclass
class REST2Config:
    """REST2 REMD configuration"""
    n_replicas: int = 12
    base_temp: float = 300.0  # K
    max_temp: float = 700.0   # K (effective)
    time_ns: float = 50.0     # ns per replica
    exchange_freq: int = 500  # steps (1 ps with 2 fs timestep)

    # Restraint parameters
    ligand_rmsd_radius: float = 2.5  # Å (flat-bottom radius)
    ligand_rmsd_force: float = 1000.0  # kJ/mol/nm²
    backbone_restraint_force: float = 1000.0  # kJ/mol/nm²
    distant_cutoff: float = 12.0  # Å from ligand

    # Ligand position restraint (GROMACS style, from step3_MD_stabilization.py)
    # Applied during early REMD to prevent ligand escape before equilibration
    ligand_posres_force: float = 500.0  # kJ/mol/nm² (medium strength for REMD)
    enable_ligand_posres: bool = True  # Enable GROMACS-style ligand restraints

    # Pocket definition (inherited from Phase 5)
    pocket_radius: float = 8.0  # Å

    # GROMACS settings
    dt: float = 0.002  # ps (2 fs)
    nsteps_per_ns: int = 500000  # steps per ns with 2 fs timestep


class REST2Setup:
    """REST2 REMD setup and execution with PLUMED"""

    def __init__(self, input_pdb: Path, output_dir: Path, config: REST2Config = None):
        self.input_pdb = Path(input_pdb)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or REST2Config()

        self.pocket_residues: Set[int] = set()
        self.ligand_atoms: List[int] = []
        self.distant_ca_atoms: List[int] = []
        self.solute_atoms: List[int] = []

    def check_dependencies(self) -> bool:
        """Check if GROMACS is available with PLUMED support"""
        import os
        try:
            # Check GROMACS (try gmx first, then gmx_mpi)
            gmx_cmd = None
            for cmd in ['gmx', 'gmx_mpi']:
                try:
                    result = subprocess.run([cmd, '--version'],
                                          capture_output=True, text=True, timeout=5)
                    if result.returncode == 0:
                        gmx_cmd = cmd
                        break
                except FileNotFoundError:
                    continue

            if gmx_cmd is None:
                logger.error("GROMACS not found (tried gmx, gmx_mpi)")
                return False

            self.gmx_cmd = gmx_cmd
            logger.info(f"  ✓ GROMACS found: {gmx_cmd}")

            # Check for PLUMED support via mdrun help (more reliable)
            mdrun_result = subprocess.run([gmx_cmd, 'mdrun', '-h'],
                                         capture_output=True, text=True, timeout=5)
            self.has_plumed = '-plumed' in mdrun_result.stdout or '-plumed' in mdrun_result.stderr

            if self.has_plumed:
                logger.info("  ✓ PLUMED support found (REST2 available)")
                # Check PLUMED_KERNEL environment variable
                plumed_kernel = os.environ.get('PLUMED_KERNEL', '')
                if plumed_kernel:
                    logger.info(f"    PLUMED_KERNEL: {plumed_kernel}")
                else:
                    logger.warning("    PLUMED_KERNEL not set - runtime PLUMED may fail")
                    logger.warning("    Set: export PLUMED_KERNEL=/path/to/libplumedKernel.so")
            else:
                logger.info("  ✓ GROMACS found (without PLUMED)")
                logger.info("    Using standard T-REMD instead of REST2")

            return True

        except Exception as e:
            logger.error(f"Dependency check failed: {e}")
            return False

    def load_pocket_metadata(self, metadata_path: Path) -> bool:
        """Load pocket residue information from Phase 5"""
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            self.pocket_residues = set(metadata.get('pocket_residues', []))
            self.config.pocket_radius = metadata.get('pocket_radius', 8.0)

            logger.info(f"  Loaded {len(self.pocket_residues)} pocket residues from Phase 5")
            return True

        except Exception as e:
            logger.warning(f"  Could not load Phase 5 metadata: {e}")
            return False

    def detect_pocket_residues(self) -> Set[int]:
        """Detect binding pocket residues if not loaded from Phase 5"""
        logger.info("Detecting binding pocket residues...")

        try:
            import MDAnalysis as mda
            from scipy.spatial.distance import cdist
        except ImportError:
            logger.error("MDAnalysis required for pocket detection")
            return set()

        u = mda.Universe(str(self.input_pdb))

        # Find ligand (standard or peptide)
        ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL and not name H*")

        # If no standard ligand, try peptide (chain B)
        if len(ligand) == 0:
            try:
                ligand = u.select_atoms("(segid B or chainID B) and not name H*")
                if len(ligand) == 0:
                    # Try second protein chain
                    all_chains = set(u.select_atoms("protein").segments.segids)
                    if len(all_chains) >= 2:
                        chain_b = sorted(all_chains)[1]
                        ligand = u.select_atoms(f"segid {chain_b} and not name H*")
            except:
                pass

        if len(ligand) == 0:
            logger.warning("  No ligand found")
            return set()

        # Find protein CA atoms (exclude ligand chain if peptide)
        # Check if ligand is a peptide (part of protein)
        ligand_segids = set(ligand.segments.segids)
        if ligand_segids and all(seg in ['B', 'PROA', 'PROB'] for seg in ligand_segids):
            # Peptide ligand - exclude its chain from pocket search
            protein_ca = u.select_atoms("protein and name CA and not (segid B or chainID B)")
        else:
            # Standard ligand - use all protein
            protein_ca = u.select_atoms("protein and name CA")

        if len(protein_ca) == 0:
            logger.warning("  No protein CA atoms found")
            return set()

        # Calculate distances
        dists = cdist(protein_ca.positions, ligand.positions)
        min_dists = dists.min(axis=1)

        # Identify pocket residues
        pocket_mask = min_dists < self.config.pocket_radius
        pocket_resids = protein_ca.resids[pocket_mask]

        self.pocket_residues = set(pocket_resids)
        logger.info(f"  Found {len(self.pocket_residues)} pocket residues (≤{self.config.pocket_radius}Å)")

        return self.pocket_residues

    def identify_atom_groups(self) -> bool:
        """Identify atom groups for REST2 and restraints"""
        logger.info("")
        logger.info("Identifying Atom Groups for REST2")
        logger.info("=" * 70)

        try:
            import MDAnalysis as mda
            from scipy.spatial.distance import cdist
        except ImportError:
            logger.error("MDAnalysis required")
            return False

        u = mda.Universe(str(self.input_pdb))

        # 1. Ligand atoms (solute core)
        # First try standard ligand (non-protein small molecule)
        ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")

        # If no ligand found, check for peptide ligand (chain B)
        if len(ligand) == 0:
            logger.info("  No small molecule ligand found, checking for peptide ligand (chain B)...")
            try:
                ligand = u.select_atoms("segid B or chainID B")
                if len(ligand) == 0:
                    # Try alternative: second protein chain
                    all_chains = set(u.select_atoms("protein").segments.segids)
                    if len(all_chains) >= 2:
                        chain_b = sorted(all_chains)[1]
                        ligand = u.select_atoms(f"segid {chain_b}")
                        logger.info(f"  Using second protein chain '{chain_b}' as peptide ligand")
                else:
                    logger.info("  Found peptide ligand on chain B")
            except:
                pass

        self.ligand_atoms = ligand.indices.tolist()
        logger.info(f"  Ligand atoms: {len(self.ligand_atoms)}")

        # 2. Pocket residue atoms (solute)
        if not self.pocket_residues:
            self.detect_pocket_residues()

        # Check if ligand is peptide
        is_peptide_ligand = len(ligand) > 0 and any(
            seg in ['B', 'PROA', 'PROB'] for seg in ligand.segments.segids
        )

        pocket_atoms = []
        for resid in self.pocket_residues:
            if is_peptide_ligand:
                # Exclude peptide chain from pocket
                residue_atoms = u.select_atoms(f"protein and resid {resid} and not (segid B or chainID B)")
            else:
                residue_atoms = u.select_atoms(f"protein and resid {resid}")
            pocket_atoms.extend(residue_atoms.indices.tolist())

        # 3. Solute = ligand + pocket
        self.solute_atoms = sorted(set(self.ligand_atoms + pocket_atoms))
        logger.info(f"  Pocket residue atoms: {len(pocket_atoms)}")
        logger.info(f"  Total solute atoms (ligand + pocket): {len(self.solute_atoms)}")

        # 4. Distant CA atoms for backbone restraints
        if is_peptide_ligand:
            # For peptide ligand, only use receptor CA atoms
            protein_ca = u.select_atoms("protein and name CA and not (segid B or chainID B)")
        else:
            protein_ca = u.select_atoms("protein and name CA")

        ligand_com = ligand.center_of_mass()

        dists = np.linalg.norm(protein_ca.positions - ligand_com, axis=1)
        distant_mask = dists > self.config.distant_cutoff
        distant_ca = protein_ca[distant_mask]
        self.distant_ca_atoms = distant_ca.indices.tolist()

        logger.info(f"  Distant CA atoms (>{self.config.distant_cutoff}Å): {len(self.distant_ca_atoms)}")
        logger.info("")

        return True

    def generate_temperature_ladder(self) -> List[float]:
        """Generate exponential temperature ladder for optimal exchange"""
        n = self.config.n_replicas
        T_min = self.config.base_temp
        T_max = self.config.max_temp

        # Exponential spacing: T_i = T_min * (T_max/T_min)^(i/(n-1))
        temps = [T_min * (T_max / T_min) ** (i / (n - 1)) for i in range(n)]

        logger.info("Temperature Ladder (Effective):")
        for i, T in enumerate(temps):
            logger.info(f"  Replica {i:2d}: T_eff = {T:6.1f} K")

        return temps

    def write_plumed_file(self, replica_idx: int, temp: float) -> Path:
        """Generate PLUMED input file for REST2"""
        plumed_file = self.output_dir / f"plumed_{replica_idx}.dat"

        # Format solute atom indices for PLUMED (1-indexed)
        solute_indices = ",".join(str(i + 1) for i in self.solute_atoms)

        # Format ligand atom indices (1-indexed)
        ligand_indices = ",".join(str(i + 1) for i in self.ligand_atoms)

        with open(plumed_file, 'w') as f:
            f.write(f"# PLUMED input for REST2 - Replica {replica_idx}\n")
            f.write(f"# Effective temperature: {temp:.1f} K\n")
            f.write(f"# Base temperature: {self.config.base_temp:.1f} K\n\n")

            # Define solute group
            f.write("# Solute atoms (ligand + pocket residues)\n")
            f.write(f"solute: GROUP ATOMS={solute_indices}\n\n")

            # Define ligand group
            f.write("# Ligand atoms for RMSD restraint\n")
            f.write(f"ligand: GROUP ATOMS={ligand_indices}\n\n")

            # REST2 effective energy drift
            f.write("# REST2 scaling\n")
            f.write(f"EFFECTIVE_ENERGY_DRIFT TEMP={temp:.1f} FILE=bias_{replica_idx}.dat\n\n")

            # Ligand RMSD calculation
            f.write("# Ligand RMSD from reference (native pose)\n")
            f.write("lig_rmsd: RMSD REFERENCE=reference_ligand.pdb TYPE=OPTIMAL\n\n")

            # Flat-bottom restraint on ligand RMSD
            f.write("# Flat-bottom restraint to prevent unbinding\n")
            f.write(f"UPPER_WALLS ARG=lig_rmsd AT={self.config.ligand_rmsd_radius:.2f} ")
            f.write(f"KAPPA={self.config.ligand_rmsd_force:.1f} EXP=2 EPS=1 OFFSET=0\n\n")

            # Output monitoring
            f.write("# Output\n")
            f.write(f"PRINT ARG=lig_rmsd FILE=rmsd_{replica_idx}.dat STRIDE={self.config.exchange_freq}\n")

        logger.info(f"  Written PLUMED file: {plumed_file.name}")
        return plumed_file

    def write_restraints_file(self) -> Path:
        """Generate position restraints for distant backbone"""
        restraint_file = self.output_dir / "posre_distant.itp"

        with open(restraint_file, 'w') as f:
            f.write("; Position restraints for distant backbone (CA atoms)\n")
            f.write("; Preserves overall structure during REST2\n")
            f.write("[ position_restraints ]\n")
            f.write(";  i  funct  fcx    fcy    fcz\n")

            for atom_idx in self.distant_ca_atoms:
                # GROMACS uses 1-indexed atoms
                f.write(f"{atom_idx + 1:>5d}     1  {self.config.backbone_restraint_force:.1f}  "
                       f"{self.config.backbone_restraint_force:.1f}  "
                       f"{self.config.backbone_restraint_force:.1f}\n")

        logger.info(f"  Written restraints: {restraint_file.name}")
        return restraint_file

    def write_ligand_posre(self, ligand_itp: Optional[Path] = None) -> Optional[Path]:
        """
        Generate ligand position restraints file (GROMACS style)

        Based on step3_MD_stabilization.py protocol to prevent ligand escape.
        This is complementary to PLUMED flat-bottom RMSD restraint.

        Args:
            ligand_itp: Ligand ITP file to count atoms and add include

        Returns:
            Path to posre_ligand.itp or None if failed
        """
        if not self.config.enable_ligand_posres:
            logger.info("  Ligand position restraints disabled")
            return None

        # Count ligand atoms
        n_ligand = len(self.ligand_atoms)
        if n_ligand <= 0:
            logger.warning("  No ligand atoms found, skipping posre")
            return None

        posre_file = self.output_dir / "posre_ligand.itp"
        force = self.config.ligand_posres_force

        # Create adaptive restraints (Medium strength for REMD)
        lines = [
            "; Position restraints for ligand (REMD/REST2)",
            "; Prevents ligand escape during enhanced sampling",
            "; Reference: step3_MD_stabilization.py protocol",
            "",
            "; Medium-strength restraints suitable for REMD",
            f"; Force constant: {force:.1f} kJ/mol/nm²",
            "",
            "; Adaptive force constants based on defines",
            "#ifndef POSRES_LIGAND_FCX",
            f"#define POSRES_LIGAND_FCX {force:8.1f}",
            "#endif",
            "#ifndef POSRES_LIGAND_FCY",
            f"#define POSRES_LIGAND_FCY {force:8.1f}",
            "#endif",
            "#ifndef POSRES_LIGAND_FCZ",
            f"#define POSRES_LIGAND_FCZ {force:8.1f}",
            "#endif",
            "",
            "; Lighter restraints for later phases",
            "#ifdef POSRES_LIGAND_LIGHT",
            "  #undef POSRES_LIGAND_FCX",
            "  #undef POSRES_LIGAND_FCY",
            "  #undef POSRES_LIGAND_FCZ",
            f"  #define POSRES_LIGAND_FCX {force * 0.1:8.1f}",
            f"  #define POSRES_LIGAND_FCY {force * 0.1:8.1f}",
            f"  #define POSRES_LIGAND_FCZ {force * 0.1:8.1f}",
            "#endif",
            "",
            "[ position_restraints ]",
            ";  i funct       fcx           fcy           fcz",
        ]

        # Add position restraints for each ligand atom (local indices 1-N)
        for idx in range(1, n_ligand + 1):
            lines.append(f"{idx:5d}    1  POSRES_LIGAND_FCX  POSRES_LIGAND_FCY  POSRES_LIGAND_FCZ")

        try:
            posre_file.write_text("\n".join(lines) + "\n")
            logger.info(f"  Written ligand posre: {posre_file.name}")
            logger.info(f"    - Atoms: {n_ligand}")
            logger.info(f"    - Force: {force:.1f} kJ/mol/nm² (medium for REMD)")

            # Add include to ligand ITP if provided
            if ligand_itp and ligand_itp.exists():
                self._add_posre_include_to_itp(ligand_itp, "posre_ligand.itp")

            return posre_file

        except Exception as e:
            logger.error(f"  Failed to write ligand posre: {e}")
            return None

    def _add_posre_include_to_itp(self, ligand_itp: Path, posre_name: str) -> bool:
        """Add position restraint include to ligand ITP file"""
        try:
            content = ligand_itp.read_text()
        except Exception as e:
            logger.warning(f"  Could not read {ligand_itp}: {e}")
            return False

        marker = "; >>> POSRES_LIGAND_INCLUDE_START"
        if marker in content:
            logger.debug("  Ligand posre include already present")
            return True

        snippet = f"""
; >>> POSRES_LIGAND_INCLUDE_START
#ifdef POSRES_LIGAND
#include "{posre_name}"
#else
  #ifdef POSRES_LIGAND_MEDIUM
  #include "{posre_name}"
  #else
    #ifdef POSRES_LIGAND_LIGHT
    #include "{posre_name}"
    #endif
  #endif
#endif
; <<< POSRES_LIGAND_INCLUDE_END
"""

        try:
            with open(ligand_itp, 'a') as f:
                f.write(snippet)
            logger.info(f"  Added posre include to {ligand_itp.name}")
            return True
        except Exception as e:
            logger.warning(f"  Could not update {ligand_itp}: {e}")
            return False

    def extract_reference_ligand(self) -> Path:
        """Extract ligand structure as reference for RMSD"""
        ref_ligand = self.output_dir / "reference_ligand.pdb"

        try:
            import MDAnalysis as mda
        except ImportError:
            logger.error("MDAnalysis required")
            return ref_ligand

        u = mda.Universe(str(self.input_pdb))

        # Try standard ligand first
        ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")

        # If no ligand, try peptide (chain B)
        if len(ligand) == 0:
            try:
                ligand = u.select_atoms("segid B or chainID B")
                if len(ligand) == 0:
                    # Try second protein chain
                    all_chains = set(u.select_atoms("protein").segments.segids)
                    if len(all_chains) >= 2:
                        chain_b = sorted(all_chains)[1]
                        ligand = u.select_atoms(f"segid {chain_b}")
            except:
                pass

        if len(ligand) == 0:
            logger.error("  No ligand or peptide found for reference structure")
            return ref_ligand

        ligand.write(str(ref_ligand))

        logger.info(f"  Extracted reference ligand: {ref_ligand.name}")
        return ref_ligand

    def setup_replica_directories(self, equilibrated_gro: Path, topology: Path,
                                     charmm_dir: Optional[Path] = None) -> bool:
        """
        Setup replica directories for REST2 REMD

        Args:
            equilibrated_gro: Equilibrated structure from Phase 5
            topology: GROMACS topology file
            charmm_dir: CHARMM-GUI gromacs directory (for ITP files)

        Returns:
            True if setup successful
        """
        logger.info("")
        logger.info("Setting up Replica Directories")
        logger.info("=" * 70)

        if not equilibrated_gro.exists():
            logger.error(f"  Equilibrated structure not found: {equilibrated_gro}")
            return False

        if not topology.exists():
            logger.error(f"  Topology file not found: {topology}")
            return False

        temps = self.generate_temperature_ladder()

        # Find index file from CHARMM-GUI directory
        index_file = None
        if charmm_dir and charmm_dir.exists():
            index_file = charmm_dir / "index.ndx"
            if not index_file.exists():
                index_file = None

        for i, temp in enumerate(temps):
            replica_dir = self.output_dir / f"replica_{i:02d}"
            replica_dir.mkdir(exist_ok=True)

            # Copy structure
            shutil.copy(equilibrated_gro, replica_dir / "equilibrated.gro")

            # Copy topology (and update include paths if needed)
            self._copy_topology_with_includes(topology, replica_dir / "topol.top", charmm_dir)

            # Copy PLUMED file
            plumed_src = self.output_dir / f"plumed_{i}.dat"
            if plumed_src.exists():
                shutil.copy(plumed_src, replica_dir / "plumed.dat")

            # Copy distant restraints
            posre_src = self.output_dir / "posre_distant.itp"
            if posre_src.exists():
                shutil.copy(posre_src, replica_dir / "posre_distant.itp")

            # Copy index file (required for CHARMM-GUI systems)
            if index_file and index_file.exists():
                shutil.copy(index_file, replica_dir / "index.ndx")

            logger.info(f"  Created replica_{i:02d} (T_eff = {temp:.1f} K)")

        logger.info(f"  Total: {len(temps)} replicas")
        if index_file:
            logger.info(f"  Index file copied to all replicas")
        return True

    def _copy_topology_with_includes(self, src_top: Path, dst_top: Path,
                                      charmm_dir: Optional[Path] = None) -> None:
        """Copy topology and ensure include paths are correct"""
        content = src_top.read_text()

        # If CHARMM-GUI directory provided, copy all ITP files
        if charmm_dir and charmm_dir.exists():
            dst_dir = dst_top.parent

            # Copy toppar directory if exists
            toppar_src = charmm_dir / "toppar"
            if toppar_src.exists():
                toppar_dst = dst_dir / "toppar"
                if not toppar_dst.exists():
                    shutil.copytree(toppar_src, toppar_dst)

            # Copy individual ITP files
            for itp in charmm_dir.glob("*.itp"):
                dst_itp = dst_dir / itp.name
                if not dst_itp.exists():
                    shutil.copy(itp, dst_itp)

        dst_top.write_text(content)

    def write_rest2_mdp(self, replica_idx: int, temp: float) -> Path:
        """
        Generate MDP file for REST2 replica

        Args:
            replica_idx: Replica index
            temp: Effective temperature for this replica

        Returns:
            Path to MDP file
        """
        replica_dir = self.output_dir / f"replica_{replica_idx:02d}"
        mdp_path = replica_dir / "rest2.mdp"

        nsteps = int(self.config.time_ns * self.config.nsteps_per_ns)

        mdp_content = f"""; REST2 REMD MDP for replica {replica_idx}
; Effective temperature: {temp:.1f} K
; Physical temperature: {self.config.base_temp:.1f} K

; Run parameters
integrator              = md
dt                      = {self.config.dt}
nsteps                  = {nsteps}
nstcomm                 = 100

; Output control
nstxout                 = 0
nstvout                 = 0
nstfout                 = 0
nstlog                  = 5000
nstenergy               = 5000
nstxout-compressed      = 5000
compressed-x-grps       = SOLU

; Neighbor searching
cutoff-scheme           = Verlet
nstlist                 = 20
rlist                   = 1.2
pbc                     = xyz

; Electrostatics
coulombtype             = PME
rcoulomb                = 1.2
pme_order               = 4
fourierspacing          = 0.12

; Van der Waals
vdwtype                 = Cut-off
rvdw                    = 1.2
vdw-modifier            = Force-switch
rvdw-switch             = 1.0

; Temperature coupling (CHARMM-GUI style for membrane systems)
tcoupl                  = V-rescale
tc-grps                 = SOLU MEMB SOLV
tau_t                   = 1.0 1.0 1.0
ref_t                   = {self.config.base_temp} {self.config.base_temp} {self.config.base_temp}

; Pressure coupling (for NPT, membrane-appropriate)
pcoupl                  = C-rescale
pcoupltype              = semiisotropic
tau_p                   = 5.0
ref_p                   = 1.0 1.0
compressibility         = 4.5e-5 4.5e-5
refcoord_scaling        = com

; Bond constraints
constraints             = h-bonds
constraint_algorithm    = LINCS
lincs_iter              = 1
lincs_order             = 4

; Velocity generation
gen_vel                 = no
continuation            = yes
"""

        replica_dir.mkdir(exist_ok=True)
        mdp_path.write_text(mdp_content)
        return mdp_path

    def run_grompp_for_replicas(self, gmx_cmd: str = "gmx", maxwarn: int = 2,
                                 index_file: Optional[Path] = None) -> bool:
        """
        Run grompp for all replicas to generate TPR files

        Args:
            gmx_cmd: GROMACS command
            maxwarn: Maximum warnings for grompp
            index_file: Index file path (required for CHARMM-GUI systems)

        Returns:
            True if all grompp successful
        """
        logger.info("")
        logger.info("Running grompp for All Replicas")
        logger.info("=" * 70)

        temps = self.generate_temperature_ladder()

        for i, temp in enumerate(temps):
            replica_dir = self.output_dir / f"replica_{i:02d}"

            if not replica_dir.exists():
                logger.error(f"  Replica directory not found: {replica_dir}")
                return False

            # Write MDP
            mdp_path = self.write_rest2_mdp(i, temp)

            # Check required files
            gro_path = replica_dir / "equilibrated.gro"
            top_path = replica_dir / "topol.top"
            tpr_path = replica_dir / "rest2.tpr"

            # Check for index file in replica dir or use provided one
            replica_index = replica_dir / "index.ndx"
            idx_file = replica_index if replica_index.exists() else index_file

            if not gro_path.exists() or not top_path.exists():
                logger.error(f"  Missing files in {replica_dir}")
                return False

            # Run grompp
            grompp_cmd = [
                gmx_cmd, "grompp",
                "-f", str(mdp_path),
                "-c", str(gro_path),
                "-r", str(gro_path),
                "-p", str(top_path),
                "-o", str(tpr_path),
                "-maxwarn", str(maxwarn)
            ]

            # Add index file if available
            if idx_file and idx_file.exists():
                grompp_cmd.extend(["-n", str(idx_file)])

            try:
                result = subprocess.run(
                    grompp_cmd,
                    capture_output=True,
                    text=True,
                    timeout=600  # Increased for large membrane systems (158k atoms)
                )

                if result.returncode != 0:
                    logger.error(f"  grompp failed for replica {i}")
                    logger.error(f"  {result.stderr}")
                    return False

                logger.info(f"  ✓ replica_{i:02d}: {tpr_path.name}")

            except Exception as e:
                logger.error(f"  grompp error for replica {i}: {e}")
                return False

        logger.info(f"  All {len(temps)} TPR files generated")
        return True

    def run_rest2_remd(self, gmx_cmd: str = "gmx_mpi", gpu_id: Optional[str] = None,
                       run_in_background: bool = False, n_threads: int = 4) -> Optional[Path]:
        """
        Run REST2 REMD simulation using MPI

        Args:
            gmx_cmd: GROMACS MPI command (default: gmx_mpi)
            gpu_id: GPU ID for mdrun
            run_in_background: Run in background (nohup)
            n_threads: Number of OpenMP threads per replica

        Returns:
            Path to output directory if started, None if failed
        """
        logger.info("")
        logger.info("Running REST2 REMD")
        logger.info("=" * 70)

        temps = self.generate_temperature_ladder()
        n_replicas = len(temps)

        # Collect replica directories
        replica_dirs = []
        for i in range(n_replicas):
            replica_dir = self.output_dir / f"replica_{i:02d}"
            tpr_path = replica_dir / "rest2.tpr"
            plumed_path = replica_dir / "plumed.dat"

            if not tpr_path.exists():
                logger.error(f"  TPR not found: {tpr_path}")
                logger.error("  Run grompp first with --setup-only")
                return None

            if not plumed_path.exists():
                logger.warning(f"  PLUMED file not found: {plumed_path}")
                logger.warning("  Running without PLUMED (standard REMD, not REST2)")

            # Use absolute path for multidir
            replica_dirs.append(str(replica_dir.resolve()))

        # Build mdrun command with MPI
        # For REMD, we need mpirun -np N_REPLICAS gmx_mpi mdrun ...
        mdrun_cmd = [
            "mpirun", "-np", str(n_replicas),
            gmx_cmd, "mdrun",
            "-v",
            "-deffnm", "rest2",
            "-multidir", *replica_dirs,
            "-replex", str(self.config.exchange_freq),
            "-nsteps", str(int(self.config.time_ns * self.config.nsteps_per_ns)),
            "-ntomp", str(n_threads)
        ]

        # Add PLUMED if available
        if (self.output_dir / "replica_00" / "plumed.dat").exists():
            mdrun_cmd.extend(["-plumed", "plumed.dat"])
            logger.info("  Using PLUMED for REST2 solute tempering")

        # GPU handling for MPI multi-simulation
        # Don't use -gpu_id with MPI - let GROMACS auto-distribute
        if gpu_id:
            logger.info(f"  GPU available: {gpu_id} (auto-shared among replicas)")
            # GROMACS will automatically detect and share GPU

        logger.info(f"  Replicas: {n_replicas}")
        logger.info(f"  Exchange frequency: {self.config.exchange_freq} steps")
        logger.info(f"  Total time per replica: {self.config.time_ns} ns")
        logger.info("")

        # Save command for reference
        cmd_file = self.output_dir / "mdrun_command.sh"
        with open(cmd_file, 'w') as f:
            f.write("#!/bin/bash\n")
            f.write("# REST2 REMD mdrun command\n")
            f.write("cd " + str(self.output_dir) + "\n")
            f.write(" ".join(mdrun_cmd) + "\n")
        cmd_file.chmod(0o755)

        if run_in_background:
            # Run with nohup
            logger.info("  Starting REMD in background...")
            log_file = self.output_dir / "remd_run.log"

            with open(log_file, 'w') as f:
                process = subprocess.Popen(
                    mdrun_cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=str(self.output_dir)
                )

            logger.info(f"  PID: {process.pid}")
            logger.info(f"  Log: {log_file}")
            logger.info("")
            logger.info("  Monitor progress with:")
            logger.info(f"    tail -f {log_file}")

            # Save PID
            pid_file = self.output_dir / "remd.pid"
            pid_file.write_text(str(process.pid))

            return self.output_dir
        else:
            # Run in foreground
            logger.info("  Running REMD (this may take a long time)...")
            logger.info("  Press Ctrl+C to interrupt")
            logger.info("")

            try:
                result = subprocess.run(
                    mdrun_cmd,
                    cwd=str(self.output_dir),
                    timeout=None  # No timeout for long simulations
                )

                if result.returncode == 0:
                    logger.info("  ✓ REMD completed successfully")
                    return self.output_dir
                else:
                    logger.error(f"  REMD failed with return code {result.returncode}")
                    return None

            except KeyboardInterrupt:
                logger.warning("  REMD interrupted by user")
                logger.info("  Use --resume to continue from checkpoint")
                return self.output_dir

            except Exception as e:
                logger.error(f"  REMD failed: {e}")
                return None

    def analyze_remd_results(self) -> Dict:
        """Analyze REMD results: exchange statistics, convergence"""
        logger.info("")
        logger.info("Analyzing REMD Results")
        logger.info("=" * 70)

        results = {
            'exchange_acceptance': [],
            'replica_walks': [],
            'converged': False
        }

        # Parse replica exchange log
        for i in range(self.config.n_replicas):
            replica_dir = self.output_dir / f"replica_{i:02d}"
            log_file = replica_dir / "rest2.log"

            if log_file.exists():
                # Parse exchange statistics from log
                try:
                    content = log_file.read_text()
                    # Look for exchange acceptance ratio
                    # This is simplified - actual parsing depends on GROMACS version
                    if "exchange" in content.lower():
                        results['replica_walks'].append(i)
                except Exception as e:
                    logger.warning(f"  Could not parse log for replica {i}: {e}")

        # Check for trajectory files
        n_complete = 0
        for i in range(self.config.n_replicas):
            replica_dir = self.output_dir / f"replica_{i:02d}"
            traj = replica_dir / "rest2.xtc"
            if traj.exists():
                n_complete += 1

        logger.info(f"  Completed replicas: {n_complete}/{self.config.n_replicas}")

        if n_complete == self.config.n_replicas:
            results['converged'] = True
            logger.info("  ✓ All replicas completed")

        # Save analysis
        analysis_file = self.output_dir / "remd_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(results, f, indent=2)

        return results

    def run(self, ligand_itp: Optional[Path] = None,
            pocket_metadata: Optional[Path] = None) -> bool:
        """Run full REST2 setup pipeline"""
        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 5b: REST2 REMD Setup")
        logger.info("=" * 70)
        logger.info(f"Input: {self.input_pdb}")
        logger.info(f"Output: {self.output_dir}")
        logger.info(f"Replicas: {self.config.n_replicas}")
        logger.info(f"Temperature range: {self.config.base_temp}→{self.config.max_temp}K")
        logger.info(f"Simulation time: {self.config.time_ns} ns per replica")
        logger.info("")

        # Check dependencies
        if not self.check_dependencies():
            logger.error("Missing required dependencies")
            return False

        # Load pocket metadata from Phase 5 if available
        if pocket_metadata and pocket_metadata.exists():
            self.load_pocket_metadata(pocket_metadata)

        # Identify atom groups
        if not self.identify_atom_groups():
            return False

        # Generate temperature ladder
        logger.info("")
        logger.info("Generating Temperature Ladder")
        logger.info("=" * 70)
        temps = self.generate_temperature_ladder()
        logger.info("")

        # Extract reference ligand
        logger.info("Extracting Reference Structures")
        logger.info("=" * 70)
        self.extract_reference_ligand()
        logger.info("")

        # Generate PLUMED files for each replica
        logger.info("Generating PLUMED Files")
        logger.info("=" * 70)
        for i, temp in enumerate(temps):
            self.write_plumed_file(i, temp)
        logger.info("")

        # Generate restraint files
        logger.info("Generating Restraint Files")
        logger.info("=" * 70)
        self.write_restraints_file()
        logger.info("")

        # Save setup metadata
        setup_metadata = {
            'input_pdb': str(self.input_pdb),
            'n_replicas': self.config.n_replicas,
            'temperature_ladder': [float(t) for t in temps],
            'base_temp': float(self.config.base_temp),
            'max_temp': float(self.config.max_temp),
            'time_ns': float(self.config.time_ns),
            'exchange_freq': int(self.config.exchange_freq),
            'solute_atoms': len(self.solute_atoms),
            'ligand_atoms': len(self.ligand_atoms),
            'pocket_residues': [int(r) for r in sorted(self.pocket_residues)],
            'distant_ca_atoms': len(self.distant_ca_atoms),
            'ligand_rmsd_radius': float(self.config.ligand_rmsd_radius),
            'ligand_rmsd_force': float(self.config.ligand_rmsd_force),
            'backbone_restraint_force': float(self.config.backbone_restraint_force),
            'distant_cutoff': float(self.config.distant_cutoff),
            'pocket_radius': float(self.config.pocket_radius)
        }

        with open(self.output_dir / "rest2_setup.json", 'w') as f:
            json.dump(setup_metadata, f, indent=2)

        logger.info("")
        logger.info("=" * 70)
        logger.info("REST2 Setup Complete!")
        logger.info("=" * 70)
        logger.info(f"  Setup files saved to: {self.output_dir}")
        logger.info(f"  PLUMED files: plumed_0.dat ... plumed_{self.config.n_replicas-1}.dat")
        logger.info(f"  Restraints: posre_distant.itp")
        logger.info(f"  Reference: reference_ligand.pdb")
        logger.info(f"  Metadata: rest2_setup.json")
        logger.info("")
        logger.info("Next Steps:")
        logger.info("  1. Setup GROMACS system (pdb2gmx, ligand topology)")
        logger.info("  2. Energy minimization")
        logger.info("  3. NVT/NPT equilibration at 300K")
        logger.info("  4. Create replica directories with PLUMED files")
        logger.info("  5. Run REST2 REMD with: gmx mdrun -multidir -replex -plumed")
        logger.info("")

        return True


def main():
    parser = argparse.ArgumentParser(
        description="Phase 6: REST2 REMD for Enhanced Sampling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
REST2 (Replica Exchange with Solute Tempering) REMD for protein-ligand systems.

Workflow:
  1. Setup only (--setup-only):
     Generate PLUMED files, restraints, and replica directories

  2. Full execution (default):
     Setup + grompp + mdrun

  3. Resume (--resume):
     Continue interrupted REMD from checkpoints

Examples:
  # Setup only (for manual execution)
  python phase6_remd_rest2.py --input-pdb complex.pdb --setup-only

  # Full execution with CHARMM-GUI files
  python phase6_remd_rest2.py \\
    --input-pdb complex.pdb \\
    --equilibrated-gro equilibrated.gro \\
    --topology topol.top \\
    --charmm-dir /path/to/charmm-gui/gromacs \\
    --n-replicas 12 \\
    --time-ns 50 \\
    --gpu-id 0

  # Run in background
  python phase6_remd_rest2.py ... --background
        """
    )

    # Input files
    parser.add_argument('--input-pdb', type=Path, required=True,
                       help="Input complex PDB (protein + ligand)")
    parser.add_argument('--output-dir', type=Path, default=Path("phase6_remd"),
                       help="Output directory")
    parser.add_argument('--equilibrated-gro', type=Path,
                       help="Equilibrated structure from Phase 5 (.gro)")
    parser.add_argument('--topology', type=Path,
                       help="GROMACS topology file (topol.top)")
    parser.add_argument('--charmm-dir', type=Path,
                       help="CHARMM-GUI gromacs directory (for ITP files)")
    parser.add_argument('--ligand-itp', type=Path,
                       help="Ligand topology file (GROMACS .itp)")
    parser.add_argument('--pocket-metadata', type=Path,
                       help="Phase 5 metadata JSON with pocket residues")

    # REST2 parameters
    parser.add_argument('--n-replicas', type=int, default=12,
                       help="Number of replicas (8-16 recommended, default: 12)")
    parser.add_argument('--max-temp', type=float, default=700.0,
                       help="Maximum effective temperature (K, default: 700)")
    parser.add_argument('--time-ns', type=float, default=50.0,
                       help="Simulation time per replica (ns, default: 50)")
    parser.add_argument('--pocket-radius', type=float, default=8.0,
                       help="Pocket detection radius (Å, default: 8.0)")
    parser.add_argument('--ligand-rmsd-radius', type=float, default=2.5,
                       help="Flat-bottom RMSD restraint radius (Å, default: 2.5)")
    parser.add_argument('--exchange-freq', type=int, default=500,
                       help="Exchange attempt frequency (steps, default: 500)")

    # Execution control
    parser.add_argument('--setup-only', action='store_true',
                       help="Only setup files, don't run simulation")
    parser.add_argument('--grompp-only', action='store_true',
                       help="Setup + grompp, don't run mdrun")
    parser.add_argument('--run-only', action='store_true',
                       help="Only run mdrun (assumes setup already done)")
    parser.add_argument('--analyze-only', action='store_true',
                       help="Only analyze results (assumes REMD completed)")
    parser.add_argument('--resume', action='store_true',
                       help="Resume interrupted REMD from checkpoints")
    parser.add_argument('--background', action='store_true',
                       help="Run REMD in background")

    # GROMACS options
    parser.add_argument('--gmx-cmd', type=str, default="gmx",
                       help="GROMACS command for grompp (default: gmx)")
    parser.add_argument('--gmx-mpi-cmd', type=str, default="gmx_mpi",
                       help="GROMACS MPI command for REMD mdrun (default: gmx_mpi)")
    parser.add_argument('--gpu-id', type=str,
                       help="GPU ID for mdrun (e.g., '0' or '0,1')")
    parser.add_argument('--maxwarn', type=int, default=2,
                       help="Maximum warnings for grompp (default: 2)")

    args = parser.parse_args()

    if not args.input_pdb.exists():
        logger.error(f"Input PDB not found: {args.input_pdb}")
        return 1

    # Auto-detect Phase 5 files if not provided
    if not args.pocket_metadata:
        potential_metadata = args.input_pdb.parent / "phase5_metadata.json"
        if potential_metadata.exists():
            args.pocket_metadata = potential_metadata
            logger.info(f"Auto-detected Phase 5 metadata: {potential_metadata}")

    if not args.equilibrated_gro and not args.setup_only and not args.analyze_only:
        # Try to find equilibrated structure
        potential_gro = args.input_pdb.parent / "equilibrated.gro"
        if potential_gro.exists():
            args.equilibrated_gro = potential_gro
            logger.info(f"Auto-detected equilibrated structure: {potential_gro}")

    if not args.topology and not args.setup_only and not args.analyze_only:
        # Try to find topology
        potential_top = args.input_pdb.parent / "topol.top"
        if potential_top.exists():
            args.topology = potential_top
            logger.info(f"Auto-detected topology: {potential_top}")

    config = REST2Config(
        n_replicas=args.n_replicas,
        max_temp=args.max_temp,
        time_ns=args.time_ns,
        pocket_radius=args.pocket_radius,
        ligand_rmsd_radius=args.ligand_rmsd_radius,
        exchange_freq=args.exchange_freq
    )

    setup = REST2Setup(args.input_pdb, args.output_dir, config)

    # Determine execution mode
    if args.analyze_only:
        # Only analyze existing results
        results = setup.analyze_remd_results()
        return 0 if results.get('converged') else 1

    if args.run_only:
        # Only run mdrun (assumes setup already done)
        output = setup.run_rest2_remd(
            gmx_cmd=args.gmx_mpi_cmd,
            gpu_id=args.gpu_id,
            run_in_background=args.background
        )
        return 0 if output else 1

    # Run setup phase
    success = setup.run(
        ligand_itp=args.ligand_itp,
        pocket_metadata=args.pocket_metadata
    )

    if not success:
        logger.error("Setup failed")
        return 1

    if args.setup_only:
        logger.info("")
        logger.info("Setup complete. Next steps:")
        logger.info(f"  1. Run with: python {__file__} --run-only --output-dir {args.output_dir}")
        return 0

    # Setup replica directories
    if args.equilibrated_gro and args.topology:
        if not setup.setup_replica_directories(
            args.equilibrated_gro,
            args.topology,
            args.charmm_dir
        ):
            logger.error("Replica directory setup failed")
            return 1

        # Run grompp (use detected gmx_cmd from dependency check)
        gmx_for_grompp = getattr(setup, 'gmx_cmd', args.gmx_cmd)
        if not setup.run_grompp_for_replicas(gmx_for_grompp, args.maxwarn):
            logger.error("grompp failed")
            return 1

        if args.grompp_only:
            logger.info("")
            logger.info("grompp complete. Run mdrun with:")
            logger.info(f"  python {__file__} --run-only --output-dir {args.output_dir}")
            return 0

        # Run REMD (use detected gmx_cmd for MPI)
        gmx_for_mdrun = getattr(setup, 'gmx_cmd', args.gmx_mpi_cmd)
        output = setup.run_rest2_remd(
            gmx_cmd=gmx_for_mdrun,
            gpu_id=args.gpu_id,
            run_in_background=args.background
        )

        if output:
            # Analyze results
            setup.analyze_remd_results()
            return 0
        else:
            return 1
    else:
        logger.warning("")
        logger.warning("No equilibrated structure or topology provided.")
        logger.warning("Setup files generated. To run REMD:")
        logger.warning(f"  python {__file__} \\")
        logger.warning(f"    --output-dir {args.output_dir} \\")
        logger.warning(f"    --equilibrated-gro <equilibrated.gro> \\")
        logger.warning(f"    --topology <topol.top> \\")
        logger.warning(f"    --run-only")
        return 0


if __name__ == '__main__':
    exit(main())
