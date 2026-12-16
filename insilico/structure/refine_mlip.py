#!/usr/bin/env python3
"""
Phase 7: AIMNet2 Quantum Refinement of Pocket Sidechains & Ligand

Refines binding pocket residue rotamers and ligand pose using AIMNet2 MLIP.
Backbone is fully fixed — only pocket sidechains + ligand are optimized.

Key design choices (learned from benchmarking):
- LBFGS optimizer (not BFGS): BFGS builds a full N×N Hessian, which is
  O(N³) per step for eigendecomposition. With 9k atoms this means 6 GB
  Hessian and ~14 min/step. LBFGS uses O(m·N) memory → ~1 sec/step.
- pocket_sidechain mode: Fixes all backbone + non-pocket sidechains.
  Only pocket sidechains + ligand are free to move.
- AIMNet2-QR model (B97M-D4/QZVP): Highest accuracy model available,
  designed for crystal structure quantum refinement.
- Sidechain torsion perturbation: Trial 1 runs unperturbed (baseline),
  trials 2+ perturb pocket chi-1 angles by ±15° to explore different
  local minima. Without perturbation, deterministic L-BFGS always
  converges to the same minimum (observed: 0.01-0.03 Å RMSD spread).
- Hierarchical clustering: With n_trials >= 3, trials are clustered by
  pocket RMSD (average linkage, 1.0 Å cutoff). Best structure is
  selected from the dominant (largest) cluster by lowest energy.

Usage:
    # Auto-detect optimal fmax via mini-pilot (recommended)
    python phase7_aimnet2.py \\
        --input-pdb complex.pdb \\
        --output-dir ./phase4_aimnet2 \\
        --mini-pilot \\
        --n-trials 5 \\
        --constrain-mode pocket_sidechain \\
        --solvent --solvent-dielectric 20

    # Direct mode with known fmax
    python phase7_aimnet2.py \\
        --input-pdb complex.pdb \\
        --output-dir ./phase4_aimnet2 \\
        --fmax 0.5 \\
        --constrain-mode pocket_sidechain \\
        --solvent --solvent-dielectric 20 \\
        --n-trials 5
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# GBSA Implicit Solvent Calculator
# ============================================================================

# mbondi2 Born radii (nm) and OBC scaling factors by element
_GBSA_PARAMS = {
    'H': (0.12, 0.85),
    'C': (0.17, 0.72),
    'N': (0.155, 0.79),
    'O': (0.15, 0.85),
    'F': (0.15, 0.88),
    'P': (0.185, 0.86),
    'S': (0.18, 0.96),
    'Cl': (0.17, 0.80),
}
_GBSA_DEFAULT = (0.15, 0.80)

# Unit conversion constants
_KJ_MOL_TO_EV = 1.0 / 96.485
_KJ_MOL_NM_TO_EV_A = 1.0 / 964.85


class OpenMMGBSACalculator:
    """ASE-compatible calculator wrapping OpenMM GBSAOBCForce for implicit solvation."""

    def __init__(self, atoms, solvent_dielectric=78.5, solute_dielectric=1.0):
        import openmm as mm

        self.n_atoms = len(atoms)
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()

        # Build OpenMM system with ONLY GBSAOBCForce
        self.system = mm.System()
        for sym in symbols:
            mass = {'H': 1.008, 'C': 12.011, 'N': 14.007,
                    'O': 15.999, 'S': 32.065, 'P': 30.974, 'F': 18.998}.get(sym, 12.0)
            self.system.addParticle(mass)

        self.gbsa_force = mm.GBSAOBCForce()
        self.gbsa_force.setSolventDielectric(solvent_dielectric)
        self.gbsa_force.setSoluteDielectric(solute_dielectric)

        # Assign radii with H-N bond detection
        for i, sym in enumerate(symbols):
            radius, scale = _GBSA_PARAMS.get(sym, _GBSA_DEFAULT)
            if sym == 'H':
                # Check if bonded to N (nearest heavy atom within 1.3 A)
                for j, sym_j in enumerate(symbols):
                    if sym_j == 'N':
                        dist = np.linalg.norm(positions[i] - positions[j])
                        if dist < 1.3:
                            radius = 0.13
                            break
            # charge=0 initially, updated each step from AIMNet2
            self.gbsa_force.addParticle(0.0, radius, scale)

        self.system.addForce(self.gbsa_force)

        integrator = mm.VerletIntegrator(0.001)
        self.platform = mm.Platform.getPlatformByName('CPU')
        self.context = mm.Context(self.system, integrator, self.platform)
        self.results = {}

    def set_charges(self, charges):
        """Update partial charges from AIMNet2."""
        for i in range(self.n_atoms):
            _, radius, scale = self.gbsa_force.getParticleParameters(i)
            self.gbsa_force.setParticleParameters(i, float(charges[i]), radius, scale)
        self.gbsa_force.updateParametersInContext(self.context)

    def calculate(self, positions):
        """Compute GBSA solvation energy and forces.

        Args:
            positions: atomic positions in Angstroms (N, 3)

        Returns:
            dict with 'energy' (eV) and 'forces' (eV/A)
        """
        import openmm as mm

        pos_nm = [(float(positions[i, 0]) * 0.1,
                    float(positions[i, 1]) * 0.1,
                    float(positions[i, 2]) * 0.1) for i in range(self.n_atoms)]
        self.context.setPositions(pos_nm)

        state = self.context.getState(getEnergy=True, getForces=True)

        energy_eV = state.getPotentialEnergy()._value * _KJ_MOL_TO_EV
        forces_raw = state.getForces(asNumpy=True)._value  # kJ/(mol·nm)
        forces_eV_A = forces_raw * _KJ_MOL_NM_TO_EV_A

        self.results = {'energy': energy_eV, 'forces': forces_eV_A}
        return self.results


class AIMNet2GBSACalculator:
    """Composite calculator: AIMNet2 (QM) + GBSA (solvation).

    Each step:
    1. AIMNet2 computes energy, forces, and Mulliken charges
    2. Charges are passed to GBSA calculator
    3. GBSA computes solvation energy and forces
    4. Total = AIMNet2 + GBSA
    """

    implemented_properties = ['energy', 'forces']

    def __init__(self, aimnet2_calc, gbsa_calc):
        self.aimnet2_calc = aimnet2_calc
        self.gbsa_calc = gbsa_calc
        self.results = {}
        self.atoms = None

    def calculate(self, atoms=None, properties=None, system_changes=None):
        from ase.calculators.calculator import all_changes
        if atoms is not None:
            self.atoms = atoms

        # 1. AIMNet2: energy + forces + charges
        self.aimnet2_calc.calculate(atoms=self.atoms, properties=['energy', 'forces'],
                                     system_changes=all_changes)
        e_qm = float(self.aimnet2_calc.results['energy'])
        f_qm = np.array(self.aimnet2_calc.results['forces'])
        charges = self.aimnet2_calc.results['charges']

        # 2. GBSA: pass charges, compute solvation
        self.gbsa_calc.set_charges(charges)
        gbsa_results = self.gbsa_calc.calculate(self.atoms.get_positions())
        e_solv = float(gbsa_results['energy'])
        f_solv = np.array(gbsa_results['forces'])

        # 3. Sum
        self.results = {
            'energy': e_qm + e_solv,
            'forces': f_qm + f_solv,
            'charges': charges,
            'energy_qm': e_qm,
            'energy_solv': e_solv,
        }

    def get_potential_energy(self, atoms=None, force_consistent=False):
        self.calculate(atoms=atoms)
        return self.results['energy']

    def get_forces(self, atoms=None):
        self.calculate(atoms=atoms)
        return self.results['forces']


# ============================================================================
# Utility Functions
# ============================================================================

def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Calculate RMSD between two structures using Kabsch algorithm."""
    P_center = P.mean(axis=0)
    Q_center = Q.mean(axis=0)
    P_centered = P - P_center
    Q_centered = Q - Q_center

    H = P_centered.T @ Q_centered
    U, S, Vt = np.linalg.svd(H)

    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T

    P_rotated = P_centered @ R.T
    diff = P_rotated - Q_centered
    rmsd = np.sqrt((diff ** 2).sum() / len(P))

    return rmsd, R, Q_center - P_center @ R.T


class AIMNet2PocketRefiner:
    """
    Protein-ligand pocket refinement with AIMNet2.

    Optimizes pocket sidechain rotamers and ligand pose at quantum level.
    Backbone remains completely fixed.
    """

    def __init__(self, input_pdb: Path, output_dir: Path,
                 fmax: float = 0.5,
                 max_steps: int = 500,
                 constrain_mode: str = 'pocket_sidechain',
                 model: str = 'aimnet2-qr',
                 device: str = 'auto',
                 solvent: bool = False,
                 solvent_dielectric: float = 78.5,
                 solute_dielectric: float = 1.0,
                 n_trials: int = 1,
                 perturbation_deg: float = 15.0,
                 cluster_cutoff: float = 1.0,
                 peptide_chain: str = None,
                 ligand_resname: str = None):
        # peptide_chain: a peptide ligand is protein, so it cannot be found by
        # "not protein"; give its chain/segid to treat it as the ligand.
        self.peptide_chain = peptide_chain
        self.ligand_resname = ligand_resname
        self.input_pdb = Path(input_pdb)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.fmax = fmax
        self.max_steps = max_steps
        self.constrain_mode = constrain_mode
        self.model = model
        self.device = device
        self.solvent = solvent
        self.solvent_dielectric = solvent_dielectric
        self.solute_dielectric = solute_dielectric
        self.n_trials = n_trials
        self.perturbation_deg = perturbation_deg
        self.cluster_cutoff = cluster_cutoff

        self.aimnet2_available = False
        self.actual_device = None

    def check_aimnet2(self) -> bool:
        """Check AIMNet2 availability and set device."""
        try:
            from aimnet2calc import AIMNet2ASE
            import torch

            self.aimnet2_available = True

            if self.device == 'auto':
                self.actual_device = 'cuda' if torch.cuda.is_available() else 'cpu'
            else:
                self.actual_device = self.device

            logger.info(f"  AIMNet2 available: {self.actual_device}")
            return True

        except ImportError as e:
            logger.error(f"  AIMNet2 not available: {e}")
            return False

    def load_structure(self) -> 'ase.Atoms':
        """Load PDB structure into ASE Atoms object."""
        from ase.io import read

        logger.info("")
        logger.info("=" * 70)
        logger.info("Loading Structure")
        logger.info("=" * 70)

        atoms = read(str(self.input_pdb))
        atoms.set_pbc(False)
        atoms.set_cell(None)

        logger.info(f"  Atoms: {len(atoms)}")
        logger.info(f"  Elements: {set(atoms.get_chemical_symbols())}")

        return atoms

    def detect_structural_features(self) -> Dict:
        """
        Detect structural features for constraints.
        Uses original input PDB directly for reliable residue detection.
        """
        logger.info("")
        logger.info("Detecting Structural Features")
        logger.info("=" * 70)

        import MDAnalysis as mda

        u = mda.Universe(str(self.input_pdb))

        # Detect ligand.
        # A peptide ligand IS protein, so "not protein" never finds it. Without the
        # peptide chain this function used to return all-empty index lists, and the
        # refinement then optimised nothing while still reporting success -- a silent
        # no-op in a stage the peptide route treats as mandatory.
        peptide_chain = getattr(self, 'peptide_chain', None)
        if peptide_chain:
            pep_sel = f"segid {peptide_chain}"
            ligand = u.select_atoms(f"protein and {pep_sel}")
            if len(ligand) == 0:
                pep_sel = f"chainID {peptide_chain}"
                ligand = u.select_atoms(f"protein and {pep_sel}")
            receptor_sel = f"protein and not {pep_sel}"
            logger.info(f"  Peptide-ligand mode: chain {peptide_chain}")
        else:
            ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")
            receptor_sel = "protein"

        if len(ligand) == 0:
            raise ValueError(
                "No ligand detected in " + str(self.input_pdb) + ".\n"
                "  A small-molecule ligand is selected as 'not protein'; a PEPTIDE ligand\n"
                "  is protein and needs --peptide-chain <id>.\n"
                "  Refusing to continue: with no ligand this stage optimises nothing and\n"
                "  would still report success.")

        logger.info(f"  Ligand atoms: {len(ligand)}"
                    f" ({len(ligand.residues)} residues)")
        ligand_indices = ligand.indices.tolist()

        # Find pocket using CA-ligand centroid distance (sidechain-invariant)
        # This ensures reproducible pocket detection regardless of sidechain conformation
        # 12Å CA-centroid captures all 15 key BW positions including ARG6.59 (CA at 11.4Å)
        POCKET_CA_CUTOFF = 12.0
        protein = u.select_atoms(receptor_sel)
        backbone_ca = u.select_atoms(f"({receptor_sel}) and name CA")
        ligand_centroid = ligand.center_of_mass()
        ca_dists = np.linalg.norm(backbone_ca.positions - ligand_centroid, axis=1)
        pocket_ca_mask = ca_dists < POCKET_CA_CUTOFF
        pocket_resids = set(int(r) for r in backbone_ca.resids[pocket_ca_mask])

        # All protein atoms belonging to pocket residues
        resid_sel = " or ".join([f"resid {rid}" for rid in sorted(pocket_resids)])
        pocket_atoms = u.select_atoms(f"protein and ({resid_sel})")
        pocket_indices = pocket_atoms.indices.tolist()
        logger.info(f"  Pocket detection: CA-centroid ≤{POCKET_CA_CUTOFF}Å")
        logger.info(f"  Pocket atoms: {len(pocket_indices)} ({len(pocket_resids)} residues)")

        # Backbone atoms
        backbone_all = u.select_atoms("protein and (name N or name CA or name C or name O)")
        logger.info(f"  Backbone CA: {len(backbone_ca)}")
        logger.info(f"  Backbone all (N,CA,C,O): {len(backbone_all)}")

        # Pocket sidechain atoms
        pocket_sidechains = u.select_atoms(
            f"protein and not (name N or name CA or name C or name O) and ({resid_sel})"
        )
        logger.info(f"  Pocket sidechains: {len(pocket_sidechains)} ({len(pocket_resids)} residues)")

        # Pocket backbone atoms (N,CA,C,O within pocket residues)
        pocket_backbone = u.select_atoms(
            f"protein and (name N or name CA or name C or name O) and ({resid_sel})"
        )

        # Detect TM helices vs loops using CA-CA(i+3) distance
        # Alpha helix: CA(i)-CA(i+3) ≈ 5.4 Å (< 6.5 Å cutoff)
        # Only segments >= 8 consecutive helix residues count as TM helix
        ca_positions = backbone_ca.positions
        ca_resids = backbone_ca.resids
        helix_like = np.zeros(len(backbone_ca), dtype=bool)
        for i in range(len(backbone_ca) - 3):
            d3 = np.linalg.norm(ca_positions[i] - ca_positions[i + 3])
            if d3 < 6.5:
                helix_like[i:i + 4] = True

        # Group into consecutive segments, only keep long ones (>=8 = TM helix)
        MIN_HELIX_LEN = 8
        helix_resids = set()
        seg_start = None
        for i in range(len(helix_like)):
            if helix_like[i]:
                if seg_start is None:
                    seg_start = i
            else:
                if seg_start is not None:
                    seg_len = i - seg_start
                    if seg_len >= MIN_HELIX_LEN:
                        for j in range(seg_start, i):
                            helix_resids.add(int(ca_resids[j]))
                    seg_start = None
        # Handle last segment
        if seg_start is not None:
            seg_len = len(helix_like) - seg_start
            if seg_len >= MIN_HELIX_LEN:
                for j in range(seg_start, len(helix_like)):
                    helix_resids.add(int(ca_resids[j]))

        loop_resids = set(int(r) for r in ca_resids) - helix_resids

        # Loop backbone atoms within pocket
        pocket_loop_resids = pocket_resids & loop_resids
        pocket_helix_resids = pocket_resids & helix_resids
        if pocket_loop_resids:
            loop_sel = " or ".join([f"resid {rid}" for rid in sorted(pocket_loop_resids)])
            pocket_loop_backbone = u.select_atoms(
                f"protein and (name N or name CA or name C or name O) and ({loop_sel})"
            )
        else:
            pocket_loop_backbone = u.select_atoms("protein and resid 0")  # empty

        logger.info(f"  Helix residues: {len(helix_resids)}, Loop residues: {len(loop_resids)}")
        logger.info(f"  Pocket loop backbone: {len(pocket_loop_backbone)} ({len(pocket_loop_resids)} residues)")
        logger.info(f"  Pocket helix backbone: {len(pocket_helix_resids)} residues (fixed)")

        return {
            'backbone_ca_indices': backbone_ca.indices.tolist(),
            'backbone_all_indices': backbone_all.indices.tolist(),
            'ligand_indices': ligand_indices,
            'pocket_indices': pocket_indices,
            'pocket_sidechain_indices': pocket_sidechains.indices.tolist(),
            'pocket_backbone_indices': pocket_backbone.indices.tolist(),
            'pocket_loop_backbone_indices': pocket_loop_backbone.indices.tolist(),
        }

    def create_constraint_mask(self, atoms: 'ase.Atoms', features: Dict) -> np.ndarray:
        """
        Create constraint mask for atoms.

        Modes:
        - 'none': No constraints (full optimization)
        - 'backbone': Fix all backbone atoms (N,CA,C,O)
        - 'adaptive': Tight on distant backbone, loose on pocket backbone
        - 'pocket_sidechain': Fix everything except pocket sidechains + ligand (recommended)
        - 'pocket_with_backbone': Also free pocket backbone (all atoms within 8A)
        - 'loop_backbone': Also free loop backbone in pocket (TM backbone stays fixed)
        """
        n_atoms = len(atoms)
        constraint_mask = np.zeros(n_atoms)

        if self.constrain_mode == 'none':
            logger.info("  Constraints: None (full optimization)")

        elif self.constrain_mode == 'backbone':
            backbone_indices = features.get('backbone_all_indices', [])
            constraint_mask[backbone_indices] = 1.0
            logger.info(f"  Constraints: All backbone fixed ({len(backbone_indices)} atoms)")

        elif self.constrain_mode == 'adaptive':
            backbone_ca = features.get('backbone_ca_indices', [])
            pocket_set = set(features.get('pocket_indices', []))
            pocket_bb = [i for i in backbone_ca if i in pocket_set]
            distant_bb = [i for i in backbone_ca if i not in pocket_set]
            constraint_mask[distant_bb] = 0.8
            constraint_mask[pocket_bb] = 0.3
            logger.info(f"  Constraints: Adaptive")
            logger.info(f"    Pocket backbone (loose): {len(pocket_bb)}")
            logger.info(f"    Distant backbone (tight): {len(distant_bb)}")

        elif self.constrain_mode == 'pocket_sidechain':
            # Fix everything EXCEPT pocket sidechains + ligand
            free_indices = set(features.get('ligand_indices', []))
            free_indices |= set(features.get('pocket_sidechain_indices', []))
            constraint_mask[:] = 1.0
            for idx in free_indices:
                constraint_mask[idx] = 0.0
            n_fixed = int((constraint_mask > 0.5).sum())
            logger.info(f"  Constraints: Pocket Sidechain Only")
            logger.info(f"    Fixed: {n_fixed} (backbone + non-pocket sidechains)")
            logger.info(f"    Free: {len(free_indices)} (pocket sidechains + ligand)")

        elif self.constrain_mode == 'pocket_with_backbone':
            # Free pocket sidechains + pocket backbone + ligand
            free_indices = set(features.get('ligand_indices', []))
            free_indices |= set(features.get('pocket_sidechain_indices', []))
            free_indices |= set(features.get('pocket_backbone_indices', []))
            constraint_mask[:] = 1.0
            for idx in free_indices:
                constraint_mask[idx] = 0.0
            n_fixed = int((constraint_mask > 0.5).sum())
            logger.info(f"  Constraints: Pocket + Backbone")
            logger.info(f"    Fixed: {n_fixed} (non-pocket atoms)")
            logger.info(f"    Free: {len(free_indices)} (pocket all + ligand)")

        elif self.constrain_mode == 'loop_backbone':
            # Free pocket sidechains + loop backbone in pocket + ligand
            # TM helix backbone stays fixed
            free_indices = set(features.get('ligand_indices', []))
            free_indices |= set(features.get('pocket_sidechain_indices', []))
            free_indices |= set(features.get('pocket_loop_backbone_indices', []))
            constraint_mask[:] = 1.0
            for idx in free_indices:
                constraint_mask[idx] = 0.0
            n_fixed = int((constraint_mask > 0.5).sum())
            n_loop_bb = len(features.get('pocket_loop_backbone_indices', []))
            logger.info(f"  Constraints: Loop Backbone + Pocket Sidechain")
            logger.info(f"    Fixed: {n_fixed} (TM backbone + non-pocket)")
            logger.info(f"    Free: {len(free_indices)} (loop BB {n_loop_bb} + pocket SC + ligand)")

        return constraint_mask

    def run_aimnet2_optimization(self, atoms: 'ase.Atoms',
                                  constraint_mask: np.ndarray,
                                  trial: int = 0) -> Optional['ase.Atoms']:
        """Run AIMNet2 geometry optimization with LBFGS."""
        logger.info("")
        logger.info("=" * 70)
        logger.info("Running AIMNet2 Optimization")
        logger.info("=" * 70)

        from aimnet2calc import AIMNet2ASE, AIMNet2Calculator
        from ase.optimize import LBFGS
        from ase.constraints import FixAtoms
        import torch

        # Load model
        # Priority: pre-downloaded QR model > model name string
        qr_model_path = '/tmp/aimnet2_models/aimnet2-qr_b97md4_qzvp_2.jpt'
        if self.model == 'aimnet2-qr' and os.path.exists(qr_model_path):
            logger.info(f"  Model: AIMNet2-QR (B97M-D4/QZVP) [local]")
            base_calc = AIMNet2Calculator(qr_model_path)
        else:
            logger.info(f"  Model: {self.model}")
            base_calc = AIMNet2Calculator(self.model)

        # Verify GPU
        logger.info(f"  Calculator device: {base_calc.device}")
        if self.actual_device == 'cuda' and str(base_calc.device) != 'cuda':
            logger.warning("  Forcing CUDA...")
            base_calc.device = torch.device('cuda')
            base_calc.model = base_calc.model.to('cuda')

        aimnet2_calc = AIMNet2ASE(base_calc)

        # Wrap with GBSA if solvent mode
        if self.solvent:
            gbsa_calc = OpenMMGBSACalculator(
                atoms,
                solvent_dielectric=self.solvent_dielectric,
                solute_dielectric=self.solute_dielectric
            )
            calc = AIMNet2GBSACalculator(aimnet2_calc, gbsa_calc)
            logger.info(f"  Solvent: GBSA implicit solvation (OBC2, ε_solv={self.solvent_dielectric}, ε_sol={self.solute_dielectric})")
        else:
            calc = aimnet2_calc
            logger.info(f"  Solvent: Vacuum (gas-phase)")

        atoms.calc = calc

        # Test calculation to verify setup
        if torch.cuda.is_available():
            logger.info(f"  GPU memory: {torch.cuda.memory_allocated(0)/1e9:.3f} GB")
        t0 = time.time()
        test_e = atoms.get_potential_energy()
        t1 = time.time()
        logger.info(f"  Test energy: {t1-t0:.1f} sec")
        if self.solvent and hasattr(calc, 'results'):
            e_qm = float(calc.results.get('energy_qm', 0))
            e_solv = float(calc.results.get('energy_solv', 0))
            logger.info(f"    QM energy: {e_qm:.3f} eV")
            logger.info(f"    Solvation: {e_solv:.3f} eV ({e_solv / _KJ_MOL_TO_EV:.1f} kJ/mol)")

        # Apply constraints
        if constraint_mask.max() > 0:
            fixed_indices = np.where(constraint_mask > 0.5)[0]
            if len(fixed_indices) > 0:
                atoms.set_constraint(FixAtoms(indices=fixed_indices))
                logger.info(f"  Fixed atoms: {len(fixed_indices)}")

        logger.info(f"  Max steps: {self.max_steps}")
        logger.info(f"  Convergence: {self.fmax} eV/Å")
        logger.info("")
        logger.info("  Starting optimization...")

        traj_name = f'optimization_trial{trial}.traj' if trial > 0 else 'optimization.traj'
        opt = LBFGS(atoms, trajectory=str(self.output_dir / traj_name),
                    memory=20)

        t_start = time.time()
        try:
            opt.run(fmax=self.fmax, steps=self.max_steps)

            elapsed = time.time() - t_start
            forces = atoms.get_forces()
            max_force = np.sqrt((forces**2).sum(axis=1).max())
            converged = max_force < self.fmax
            energy = float(atoms.get_potential_energy())

            logger.info(f"  Converged: {converged}")
            logger.info(f"  Steps: {opt.nsteps}")
            logger.info(f"  Time: {elapsed:.1f} sec ({elapsed/max(opt.nsteps,1):.1f} sec/step)")
            logger.info(f"  Final fmax: {max_force:.3f} eV/Å")
            logger.info(f"  Final energy: {energy:.3f} eV")

            self._last_opt_info = {
                'converged': bool(converged), 'steps': int(opt.nsteps),
                'energy': energy, 'fmax': float(max_force),
            }
            return atoms

        except Exception as e:
            elapsed = time.time() - t_start
            logger.error(f"  Optimization error after {elapsed:.0f}s: {e}")
            self._last_opt_info = {
                'converged': False, 'steps': getattr(opt, 'nsteps', 0),
                'energy': float('inf'), 'fmax': float('inf'),
            }
            return atoms

    def save_refined_structure(self, atoms: 'ase.Atoms') -> Path:
        """Save refined structure to PDB, preserving original PDB formatting.

        ASE's PDB writer strips chain IDs, SSBOND, CONECT, HETATM records etc.
        Instead, we read the original input PDB and replace only the x,y,z
        coordinates with the optimized values, preserving all other formatting
        needed by downstream tools like CHARMM-GUI.
        """
        output_pdb = self.output_dir / "BEST_full_aimnet2.pdb"
        positions = atoms.get_positions()

        atom_idx = 0
        lines_out = []
        with open(self.input_pdb) as f:
            for line in f:
                if line.startswith(('ATOM  ', 'HETATM')):
                    if atom_idx < len(positions):
                        x, y, z = positions[atom_idx]
                        # PDB format: x=30-38, y=38-46, z=46-54 (8.3f each)
                        new_line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
                        lines_out.append(new_line)
                        atom_idx += 1
                    else:
                        lines_out.append(line)
                else:
                    lines_out.append(line)

        with open(output_pdb, 'w') as f:
            f.writelines(lines_out)

        if atom_idx != len(positions):
            logger.warning(f"  Atom count mismatch: PDB has {atom_idx} ATOM/HETATM, "
                          f"ASE has {len(positions)}")

        logger.info(f"  Saved: {output_pdb}")
        return output_pdb

    def _calc_ligand_displacement(self, pdb1: Path, pdb2: Path) -> Optional[float]:
        """Calculate ligand center-of-mass displacement between two structures."""
        import MDAnalysis as mda

        try:
            u1 = mda.Universe(str(pdb1))
            u2 = mda.Universe(str(pdb2))

            def find_lig(u):
                pep = getattr(self, 'peptide_chain', None)
                if pep:
                    for sel in (f"protein and segid {pep}", f"protein and chainID {pep}"):
                        lig = u.select_atoms(sel)
                        if len(lig) > 0:
                            return lig
                    return None
                # 설정으로 받은 resname 을 먼저 보고, 그다음이 이 프로젝트에서 쓰던 목록이다
                names = ([getattr(self, 'ligand_resname', None)] if
                         getattr(self, 'ligand_resname', None) else [])
                for resname in names + ['LIG', 'UNK', 'OCA', 'NNA', 'XUQ', '0WU', 'XVT', 'PPI']:
                    lig = u.select_atoms(f'resname {resname}')
                    if len(lig) > 0:
                        return lig
                # Fallback: non-protein, non-water
                lig = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")
                return lig if len(lig) > 0 else None

            lig1 = find_lig(u1)
            lig2 = find_lig(u2)
            if lig1 is None or lig2 is None:
                return None
            return float(np.linalg.norm(lig1.center_of_mass() - lig2.center_of_mass()))
        except Exception:
            return None

    def _perturb_sidechain_torsions(self, atoms: 'ase.Atoms', features: Dict,
                                     perturbation_deg: float = 15.0,
                                     seed: Optional[int] = None) -> 'ase.Atoms':
        """Perturb pocket sidechain chi-1 torsion angles for conformational diversity.

        For each pocket residue with a sidechain (not GLY/ALA):
        1. Identify CA-CB bond axis
        2. Generate random rotation angle within ±perturbation_deg
        3. Rotate all sidechain atoms beyond CB around CA-CB axis
           using Rodrigues' rotation formula

        Trial 1 should remain unperturbed (baseline), trials 2+ get perturbation.
        """
        import MDAnalysis as mda

        perturbed = atoms.copy()
        positions = perturbed.get_positions()
        rng = np.random.default_rng(seed)
        u = mda.Universe(str(self.input_pdb))

        SKIP_RESIDUES = {'GLY', 'ALA'}

        pocket_sc_indices = set(features.get('pocket_sidechain_indices', []))

        # Group sidechain atoms by residue
        pocket_resids = set()
        for idx in pocket_sc_indices:
            atom = u.atoms[idx]
            if atom.resname not in SKIP_RESIDUES:
                pocket_resids.add((atom.resid, atom.segid))

        n_perturbed = 0
        for resid, segid in pocket_resids:
            sel = f'resid {resid} and segid {segid}'
            ca = u.select_atoms(f'{sel} and name CA')
            cb = u.select_atoms(f'{sel} and name CB')
            if len(ca) == 0 or len(cb) == 0:
                continue

            ca_idx = ca.indices[0]
            cb_idx = cb.indices[0]

            # All sidechain atoms beyond CB
            sc_atoms = u.select_atoms(f'{sel} and not name N CA C O CB')
            if len(sc_atoms) == 0:
                continue
            sc_indices = sc_atoms.indices

            # Random rotation angle around CA-CB axis
            angle_rad = np.radians(rng.uniform(-perturbation_deg, perturbation_deg))
            axis = positions[cb_idx] - positions[ca_idx]
            norm = np.linalg.norm(axis)
            if norm < 1e-6:
                continue
            axis = axis / norm

            # Rodrigues' rotation formula
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            pivot = positions[ca_idx]

            for idx in sc_indices:
                v = positions[idx] - pivot
                v_rot = (v * cos_a +
                         np.cross(axis, v) * sin_a +
                         axis * np.dot(axis, v) * (1 - cos_a))
                positions[idx] = pivot + v_rot

            n_perturbed += 1

        perturbed.set_positions(positions)
        logger.info(f"  Perturbed {n_perturbed} residue chi-1 angles (±{perturbation_deg}°)")
        return perturbed

    def _cluster_trials(self, all_atoms: Dict[int, 'ase.Atoms'],
                         trial_results: list,
                         features: Dict,
                         cluster_cutoff: float = 1.0) -> dict:
        """Cluster trial results by pocket RMSD, select dominant basin's best.

        Algorithm:
        1. Compute pairwise pocket-region RMSD between all trials
        2. Hierarchical clustering (average linkage, cutoff Å)
        3. Identify largest cluster (dominant basin)
        4. Within largest cluster, select lowest energy (converged first)
        """
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        from collections import Counter

        trial_ids = sorted(all_atoms.keys())
        n = len(trial_ids)

        if n < 2:
            return {
                'best_trial': trial_ids[0],
                'n_clusters': 1,
                'cluster_sizes': [1],
                'dominant_cluster_size': 1,
                'pairwise_rmsd': {'mean': 0.0, 'max': 0.0, 'min': 0.0},
                'method': 'single_trial',
                'cutoff': cluster_cutoff,
            }

        # Pocket + ligand atom indices for focused RMSD
        pocket_idx = (features.get('pocket_sidechain_indices', []) +
                      features.get('ligand_indices', []))

        # Pairwise RMSD matrix
        rmsd_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                pos_i = all_atoms[trial_ids[i]].get_positions()[pocket_idx]
                pos_j = all_atoms[trial_ids[j]].get_positions()[pocket_idx]
                rmsd_val = kabsch_rmsd(pos_i, pos_j)[0]
                rmsd_matrix[i, j] = rmsd_val
                rmsd_matrix[j, i] = rmsd_val

        condensed = squareform(rmsd_matrix)

        if n == 2:
            # With only 2 trials, clustering is trivial
            trial_energy_map = {tr['trial']: tr['energy'] for tr in trial_results}
            best_trial = min(trial_ids, key=lambda t: trial_energy_map.get(t, float('inf')))
            return {
                'best_trial': best_trial,
                'n_clusters': 1 if condensed[0] < cluster_cutoff else 2,
                'cluster_sizes': [2] if condensed[0] < cluster_cutoff else [1, 1],
                'dominant_cluster_size': 2 if condensed[0] < cluster_cutoff else 1,
                'pairwise_rmsd': {
                    'mean': float(condensed[0]),
                    'max': float(condensed[0]),
                    'min': float(condensed[0]),
                },
                'method': 'pairwise_comparison',
                'cutoff': cluster_cutoff,
            }

        # Hierarchical clustering
        Z = linkage(condensed, method='average')
        labels = fcluster(Z, t=cluster_cutoff, criterion='distance')

        cluster_counts = Counter(labels)
        largest_cluster_id = cluster_counts.most_common(1)[0][0]

        # Trials in dominant cluster
        dominant_trials = [trial_ids[i] for i in range(n)
                          if labels[i] == largest_cluster_id]

        # Within dominant cluster: converged+lowest energy first
        trial_energy_map = {tr['trial']: tr['energy'] for tr in trial_results}
        trial_converged_map = {tr['trial']: tr['converged'] for tr in trial_results}

        converged_dominant = [t for t in dominant_trials if trial_converged_map.get(t)]
        if converged_dominant:
            best_trial = min(converged_dominant,
                           key=lambda t: trial_energy_map.get(t, float('inf')))
        else:
            best_trial = min(dominant_trials,
                           key=lambda t: trial_energy_map.get(t, float('inf')))

        # Build cluster detail
        clusters = {}
        for cid in sorted(set(labels)):
            members = [trial_ids[i] for i in range(n) if labels[i] == cid]
            clusters[f'cluster_{cid}'] = {
                'members': members,
                'size': len(members),
                'is_dominant': bool(cid == largest_cluster_id),
                'energies': [round(float(trial_energy_map.get(t, 0)), 3) for t in members],
            }

        return {
            'best_trial': best_trial,
            'n_clusters': len(set(labels)),
            'cluster_sizes': sorted(cluster_counts.values(), reverse=True),
            'dominant_cluster_size': len(dominant_trials),
            'pairwise_rmsd': {
                'mean': float(np.mean(condensed)),
                'max': float(np.max(condensed)),
                'min': float(np.min(condensed)),
            },
            'method': 'hierarchical_average',
            'cutoff': cluster_cutoff,
            'clusters': clusters,
        }

    def run_mini_pilot(self) -> Optional[Path]:
        """Auto-detect optimal fmax via 2-point mini-pilot, then run final refinement.

        Workflow:
          1. Run pilot with fmax=0.5 (1 trial)
          2. Run pilot with fmax=3.0 (1 trial)
          3. Calculate ligand displacement ratio → select fmax
          4. Run final refinement with selected fmax and self.n_trials

        Decision rule (validated on 4 OR receptors, 4/4 correct):
          displacement_ratio = disp(3.0) / disp(0.5)
          ratio < 0.4  → GENTLE  (fmax=3.0): structure near-optimal
          ratio >= 0.4 → AGGRESSIVE (fmax=0.5): structure needs correction

        Evidence:
          OR51E2  ratio=0.30 → fmax=3.0 ✓
          consOR2 ratio=0.21 → fmax=3.0 ✓
          consOR1 ratio=0.41 → fmax=0.5 ✓
          consOR4 ratio=0.41 → fmax=0.5 ✓
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("Mini-Pilot Workflow: Auto-detecting optimal fmax")
        logger.info("=" * 70)
        logger.info(f"  Step 1/3: Pilot fmax=0.5 vs fmax=3.0 (1 trial each)")
        logger.info(f"  Step 2/3: Displacement ratio analysis → select fmax")
        logger.info(f"  Step 3/3: Final refinement (n_trials={self.n_trials})")
        logger.info("")

        final_output_dir = self.output_dir
        final_n_trials = self.n_trials

        # Common kwargs for pilot refiners
        common_kwargs = dict(
            input_pdb=self.input_pdb,
            max_steps=self.max_steps,
            constrain_mode=self.constrain_mode,
            model=self.model,
            device=self.device,
            solvent=self.solvent,
            solvent_dielectric=self.solvent_dielectric,
            solute_dielectric=self.solute_dielectric,
            peptide_chain=self.peptide_chain,
            ligand_resname=self.ligand_resname,
        )

        # Step 1: Run pilots
        pilot_pdbs = {}
        for pilot_fmax in [0.5, 3.0]:
            logger.info("")
            logger.info("=" * 70)
            logger.info(f"  PILOT: fmax={pilot_fmax}")
            logger.info("=" * 70)

            pilot_dir = final_output_dir / f'mini_pilot_{pilot_fmax}'
            pilot = AIMNet2PocketRefiner(
                output_dir=pilot_dir,
                fmax=pilot_fmax,
                n_trials=1,
                **common_kwargs
            )
            pilot_pdb = pilot.run()
            if pilot_pdb and pilot_pdb.exists():
                pilot_pdbs[pilot_fmax] = pilot_pdb
            else:
                logger.error(f"  Pilot fmax={pilot_fmax} failed")

        if len(pilot_pdbs) < 2:
            logger.warning("  Mini-pilot incomplete — using conservative fmax=0.5")
            winner_fmax = 0.5
            disp_ratio = None
        else:
            # Step 2: Calculate displacement ratio
            disp_05 = self._calc_ligand_displacement(self.input_pdb, pilot_pdbs[0.5])
            disp_30 = self._calc_ligand_displacement(self.input_pdb, pilot_pdbs[3.0])

            logger.info("")
            logger.info("=" * 70)
            logger.info("Mini-Pilot Displacement Analysis")
            logger.info("=" * 70)
            logger.info(f"  Ligand displacement (fmax=0.5): "
                        f"{disp_05:.3f} A" if disp_05 is not None else "  Ligand displacement (fmax=0.5): N/A")
            logger.info(f"  Ligand displacement (fmax=3.0): "
                        f"{disp_30:.3f} A" if disp_30 is not None else "  Ligand displacement (fmax=3.0): N/A")

            if disp_05 is not None and disp_30 is not None and disp_05 > 0.01:
                disp_ratio = disp_30 / disp_05
                logger.info(f"  Displacement ratio: {disp_ratio:.2f}")
                logger.info(f"  Threshold: < 0.4 → GENTLE, >= 0.4 → AGGRESSIVE")

                if disp_ratio < 0.4:
                    winner_fmax = 3.0
                    logger.info(f"  → GENTLE (fmax=3.0): structure is near-optimal")
                else:
                    winner_fmax = 0.5
                    logger.info(f"  → AGGRESSIVE (fmax=0.5): structure needs correction")
            else:
                disp_ratio = None
                winner_fmax = 0.5
                logger.info(f"  Insufficient displacement data → conservative fmax=0.5")

        # Step 3: Final refinement
        logger.info("")
        logger.info("=" * 70)
        logger.info(f"Final Refinement: fmax={winner_fmax}, n_trials={final_n_trials}")
        logger.info("=" * 70)

        self.fmax = winner_fmax
        self.n_trials = final_n_trials
        self.output_dir = final_output_dir
        result_pdb = self.run()

        # Save mini-pilot summary
        pilot_summary = {
            'workflow': 'mini_pilot',
            'pilot_fmax_values': [0.5, 3.0],
            'pilot_0.5_displacement': self._calc_ligand_displacement(
                self.input_pdb, pilot_pdbs.get(0.5)) if 0.5 in pilot_pdbs else None,
            'pilot_3.0_displacement': self._calc_ligand_displacement(
                self.input_pdb, pilot_pdbs.get(3.0)) if 3.0 in pilot_pdbs else None,
            'displacement_ratio': disp_ratio,
            'displacement_threshold': 0.4,
            'winner_fmax': winner_fmax,
            'final_n_trials': final_n_trials,
        }
        with open(final_output_dir / 'mini_pilot_summary.json', 'w') as f:
            json.dump(pilot_summary, f, indent=2)
        logger.info(f"  Mini-pilot summary: {final_output_dir / 'mini_pilot_summary.json'}")

        return result_pdb

    def run(self) -> Optional[Path]:
        """Run Phase 7 AIMNet2 refinement."""
        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 7: AIMNet2 Pocket Sidechain & Ligand Refinement")
        logger.info("=" * 70)
        logger.info(f"  Input: {self.input_pdb}")
        logger.info(f"  Output: {self.output_dir}")
        logger.info(f"  Model: {self.model}")
        logger.info(f"  Constraint: {self.constrain_mode}")
        logger.info(f"  fmax: {self.fmax} eV/Å")
        if self.n_trials > 1:
            logger.info(f"  Trials: {self.n_trials} (best-of-N by lowest energy)")
        if self.solvent:
            logger.info(f"  Solvent: GBSA (OBC2, ε_solv={self.solvent_dielectric}, ε_sol={self.solute_dielectric})")
        else:
            logger.info(f"  Solvent: Vacuum")

        # Check AIMNet2
        if not self.check_aimnet2():
            return None

        # Load structure
        atoms_original = self.load_structure()
        if atoms_original is None:
            return None

        # Detect features (use original PDB for reliable residue names)
        features = self.detect_structural_features()

        # Run trial(s)
        all_atoms = {}  # trial -> atoms
        trial_results = []

        for trial in range(1, self.n_trials + 1):
            if self.n_trials > 1:
                logger.info("")
                logger.info(f"  {'='*60}")
                logger.info(f"  Trial {trial}/{self.n_trials}")
                logger.info(f"  {'='*60}")

            atoms = atoms_original.copy()

            # Trial 1: unperturbed baseline; Trial 2+: sidechain perturbation
            if trial > 1 and self.n_trials > 1 and self.perturbation_deg > 0:
                atoms = self._perturb_sidechain_torsions(
                    atoms, features,
                    perturbation_deg=self.perturbation_deg,
                    seed=trial * 42,
                )

            constraint_mask = self.create_constraint_mask(atoms, features)

            atoms_refined = self.run_aimnet2_optimization(
                atoms, constraint_mask, trial=trial if self.n_trials > 1 else 0)

            if atoms_refined is None:
                logger.error(f"  Trial {trial} optimization failed")
                continue

            info = getattr(self, '_last_opt_info', {})
            energy = info.get('energy', float('inf'))
            rmsd = kabsch_rmsd(atoms_original.get_positions(),
                               atoms_refined.get_positions())[0]

            trial_results.append({
                'trial': trial, 'energy': energy, 'rmsd': float(rmsd),
                'steps': info.get('steps', 0), 'converged': info.get('converged', False),
                'fmax': info.get('fmax', float('inf')),
            })
            all_atoms[trial] = atoms_refined.copy()

            logger.info(f"  RMSD from input: {rmsd:.3f} Å")

        if not all_atoms:
            logger.error("All trials failed")
            return None

        # Select best trial via clustering or simple energy selection
        cluster_result = None
        if self.n_trials >= 3 and self.perturbation_deg > 0:
            # Cluster-based selection: dominant basin + lowest energy
            cluster_result = self._cluster_trials(
                all_atoms, trial_results, features,
                cluster_cutoff=self.cluster_cutoff)
            best_trial = cluster_result['best_trial']
            best_tr = next(tr for tr in trial_results if tr['trial'] == best_trial)
            best_energy = best_tr['energy']
            best_atoms = all_atoms[best_trial]
            selection_method = (
                f"clustering ({cluster_result['n_clusters']} clusters, "
                f"dominant={cluster_result['dominant_cluster_size']}/{self.n_trials})")
        else:
            # Simple energy-based selection
            converged_trials = [tr for tr in trial_results if tr['converged']]
            if converged_trials:
                best_tr = min(converged_trials, key=lambda t: t['energy'])
            else:
                best_tr = min(trial_results, key=lambda t: t['fmax'])
            best_trial = best_tr['trial']
            best_energy = best_tr['energy']
            best_atoms = all_atoms[best_trial]
            selection_method = ("lowest energy (converged)"
                               if converged_trials else "lowest fmax (none converged)")

        # Summary for multi-trial
        if self.n_trials > 1:
            logger.info("")
            logger.info("=" * 70)
            logger.info("Trial Summary")
            logger.info("=" * 70)
            logger.info(f"  Selection: {selection_method}")
            if cluster_result:
                logger.info(f"  Pairwise RMSD: mean={cluster_result['pairwise_rmsd']['mean']:.3f} Å, "
                           f"max={cluster_result['pairwise_rmsd']['max']:.3f} Å")
            for tr in trial_results:
                marker = " <-- BEST" if tr['trial'] == best_trial else ""
                conv_mark = "+" if tr['converged'] else " "
                perturb_mark = "" if tr['trial'] == 1 else " [perturbed]"
                logger.info(f"  Trial {tr['trial']}: [{conv_mark}] E={tr['energy']:.3f} eV, "
                           f"RMSD={tr['rmsd']:.3f} Å, steps={tr['steps']}, "
                           f"fmax={tr['fmax']:.3f}{perturb_mark}{marker}")

        # Save best result
        rmsd = kabsch_rmsd(atoms_original.get_positions(),
                           best_atoms.get_positions())[0]
        output_pdb = self.save_refined_structure(best_atoms)

        # Metadata
        metadata = {
            'input_pdb': str(self.input_pdb),
            'n_atoms': len(atoms_original),
            'model': self.model,
            'constraint_mode': self.constrain_mode,
            'solvent': self.solvent,
            'solvent_model': 'GBSA-OBC2' if self.solvent else 'vacuum',
            'solvent_dielectric': self.solvent_dielectric if self.solvent else None,
            'solute_dielectric': self.solute_dielectric if self.solvent else None,
            'fmax': self.fmax,
            'max_steps': self.max_steps,
            'device': self.actual_device,
            'n_trials': self.n_trials,
            'best_trial': best_trial,
            'best_energy': best_energy,
            'rmsd': float(rmsd),
            'output_pdb': str(output_pdb),
            'features': {
                'n_backbone': len(features.get('backbone_all_indices', [])),
                'n_ligand': len(features.get('ligand_indices', [])),
                'n_pocket': len(features.get('pocket_indices', [])),
                'n_pocket_sidechain': len(features.get('pocket_sidechain_indices', []))
            },
            'trials': trial_results,
        }

        # Add perturbation & clustering info
        if self.perturbation_deg > 0 and self.n_trials > 1:
            metadata['perturbation'] = {
                'method': 'chi1_torsion',
                'perturbation_deg': self.perturbation_deg,
                'trial_1_unperturbed': True,
            }
        if cluster_result:
            metadata['clustering'] = cluster_result

        with open(self.output_dir / "phase7_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 7 Complete!")
        logger.info("=" * 70)
        logger.info(f"  Output: {output_pdb}")
        logger.info(f"  RMSD: {rmsd:.3f} Å")
        if self.n_trials > 1:
            logger.info(f"  Best trial: {best_trial}/{self.n_trials} (E={best_energy:.3f} eV)")
        logger.info("")

        return output_pdb


def main():
    parser = argparse.ArgumentParser(
        description="Phase 7: AIMNet2 Pocket Sidechain & Ligand Refinement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Constraint modes:
  pocket_sidechain : Fix backbone + non-pocket sidechains, optimize pocket
                     sidechains + ligand only (recommended, fastest)
  backbone         : Fix all backbone (N,CA,C,O), optimize all sidechains
  adaptive         : Tight constraints on distant backbone, loose on pocket
  none             : Full optimization (very slow for large structures)

Models:
  aimnet2-qr       : B97M-D4/QZVP - highest accuracy (recommended)
  aimnet2          : wB97M-D3 - general purpose
  aimnet2_b973c    : B97-3c - fastest

Examples:
  # Recommended: auto-detect fmax via mini-pilot + 5 trials
  python phase7_aimnet2.py --input-pdb complex.pdb --mini-pilot --n-trials 5 \\
      --constrain-mode pocket_sidechain --solvent --solvent-dielectric 20

  # Direct mode with known fmax (e.g., from experimental structure analysis)
  python phase7_aimnet2.py --input-pdb complex.pdb --fmax 3.0 --n-trials 3 \\
      --constrain-mode pocket_sidechain --solvent --solvent-dielectric 20
        """
    )

    parser.add_argument('--peptide-chain', type=str, default=None,
                        help="Chain/segid of a PEPTIDE ligand. A peptide is protein and "
                             "cannot be selected as 'not protein'; without this the "
                             "stage finds no ligand and refuses to run.")
    parser.add_argument('--ligand-resname', type=str, default=None,
                        help="Ligand residue name, used when measuring displacement.")
    parser.add_argument('--input-pdb', type=Path, required=True,
                       help="Input PDB (protein-ligand complex)")
    parser.add_argument('--output-dir', type=Path, default=Path("phase7_aimnet2"),
                       help="Output directory")
    parser.add_argument('--fmax', type=float, default=0.5,
                       help="Force convergence (eV/Å, default: 0.5)")
    parser.add_argument('--max-steps', type=int, default=500,
                       help="Maximum optimization steps (default: 500)")
    parser.add_argument('--constrain-mode',
                       choices=['none', 'backbone', 'adaptive', 'pocket_sidechain',
                                'pocket_with_backbone', 'loop_backbone'],
                       default='pocket_sidechain',
                       help="Constraint strategy (default: pocket_sidechain)")
    parser.add_argument('--model',
                       default='aimnet2-qr',
                       help="AIMNet2 model (default: aimnet2-qr)")
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'],
                       default='auto',
                       help="Device (default: auto)")
    parser.add_argument('--solvent', action='store_true', default=False,
                       help="Add GBSA implicit solvation (OBC2 model)")
    parser.add_argument('--solvent-dielectric', type=float, default=78.5,
                       help="Solvent dielectric constant (default: 78.5 for water, "
                            "use 2-20 for membrane-embedded GPCR pockets)")
    parser.add_argument('--solute-dielectric', type=float, default=1.0,
                       help="Solute dielectric constant (default: 1.0)")
    parser.add_argument('--n-trials', type=int, default=5,
                       help="Number of independent optimization trials. "
                            "Best result (lowest energy) is selected. (default: 5)")
    parser.add_argument('--mini-pilot', action='store_true', default=False,
                       help="Auto-detect optimal fmax via 2-point mini-pilot "
                            "(fmax=0.5 vs 3.0, 1 trial each). Recommended when "
                            "optimal fmax is unknown. Overrides --fmax.")
    parser.add_argument('--perturbation-deg', type=float, default=15.0,
                       help="Sidechain chi-1 perturbation range in degrees per trial. "
                            "Trial 1 is always unperturbed. Set 0 to disable. (default: 15)")
    parser.add_argument('--cluster-cutoff', type=float, default=1.0,
                       help="RMSD cutoff (Å) for hierarchical clustering of trials. "
                            "Only used when n_trials >= 3. (default: 1.0)")

    args = parser.parse_args()

    if not args.input_pdb.exists():
        logger.error(f"Input PDB not found: {args.input_pdb}")
        return 1

    refiner = AIMNet2PocketRefiner(
        args.input_pdb,
        args.output_dir,
        fmax=args.fmax,
        max_steps=args.max_steps,
        constrain_mode=args.constrain_mode,
        model=args.model,
        device=args.device,
        solvent=args.solvent,
        solvent_dielectric=args.solvent_dielectric,
        solute_dielectric=args.solute_dielectric,
        n_trials=args.n_trials,
        perturbation_deg=args.perturbation_deg,
        cluster_cutoff=args.cluster_cutoff,
        peptide_chain=args.peptide_chain,
        ligand_resname=args.ligand_resname,
    )

    if args.mini_pilot:
        output_pdb = refiner.run_mini_pilot()
    else:
        output_pdb = refiner.run()

    if output_pdb and output_pdb.exists():
        return 0
    else:
        logger.error("Phase 7 failed")
        return 1


if __name__ == '__main__':
    exit(main())
