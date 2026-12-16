#!/usr/bin/env python3
"""
Phase 5: Rosetta FastRelax for Binding Pocket Optimization

Strategy: Physics-based refinement focused on binding pocket
- Detect binding pocket residues (8Å around ligand)
- Apply coordinate constraints to distant residues
- Run FastRelax with looser constraints on pocket
- Preserve overall structure while optimizing pocket geometry

Usage:
    python phase5_pocket_relax.py \
        --input-pdb complex.pdb \
        --output-dir ./phase5_pocket_relax \
        --pocket-radius 8.0
"""

import argparse
import json
import logging
import subprocess
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set
from dataclasses import dataclass
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


@dataclass
class PocketRelaxConfig:
    """Pocket-focused relax configuration"""
    rosetta_bin: Path = Path("/opt/tools/rosetta.binary.ubuntu.release-408/main/source/bin")
    database: Path = Path("/opt/tools/rosetta.binary.ubuntu.release-408/main/database")
    binary_suffix: str = ".static.linuxgccrelease"
    pocket_radius: float = 8.0  # Å around ligand
    pocket_constraint_weight: float = 0.5  # Looser constraints for pocket
    distal_constraint_weight: float = 2.0  # Tighter constraints for distant residues
    nstruct: int = 1


class PocketRelaxOptimizer:
    """Rosetta FastRelax with binding pocket focus"""

    def __init__(self, input_pdb: Path, output_dir: Path, config: PocketRelaxConfig = None,
                 ligand_smiles: Optional[str] = None, peptide_chain: Optional[str] = None):
        self.input_pdb = Path(input_pdb)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or PocketRelaxConfig()

        self.pocket_residues: Set[int] = set()
        self.ligand_params: Optional[Path] = None
        self.ligand_smiles: Optional[str] = ligand_smiles  # Store SMILES from command line
        self.peptide_chain: Optional[str] = peptide_chain  # Peptide chain ID for protein-peptide mode
        self.is_peptide_mode: bool = peptide_chain is not None

    def check_rosetta(self) -> bool:
        """Check if Rosetta relax is available"""
        relax_bin = self.config.rosetta_bin / f"relax{self.config.binary_suffix}"
        if not relax_bin.exists():
            logger.error(f"Rosetta relax not found: {relax_bin}")
            return False
        return True

    def detect_binding_pocket(self) -> Set[int]:
        """
        Detect binding pocket residues
        Returns set of residue IDs within pocket_radius of ligand or peptide
        """
        logger.info("=" * 70)
        logger.info("Detecting Binding Pocket")
        logger.info("=" * 70)

        try:
            import MDAnalysis as mda
            from scipy.spatial.distance import cdist
        except ImportError:
            logger.error("MDAnalysis required for pocket detection")
            return set()

        # Load structure
        u = mda.Universe(str(self.input_pdb))

        # Find ligand or peptide
        if self.is_peptide_mode and self.peptide_chain:
            # Peptide mode: use peptide chain as "ligand"
            ligand = u.select_atoms(f"protein and segid {self.peptide_chain}")
            if len(ligand) == 0:
                # Try chainID selection
                ligand = u.select_atoms(f"protein and chainID {self.peptide_chain}")
            if len(ligand) > 0:
                logger.info(f"  Peptide ligand (chain {self.peptide_chain}): {len(ligand)} atoms, {len(ligand.residues)} residues")
                # Get receptor (protein excluding peptide chain)
                protein_ca = u.select_atoms(f"protein and name CA and not segid {self.peptide_chain}")
                if len(protein_ca) == 0:
                    protein_ca = u.select_atoms(f"protein and name CA and not chainID {self.peptide_chain}")
            else:
                logger.warning(f"  Peptide chain {self.peptide_chain} not found")
                return set()
        else:
            # Small molecule mode: find non-protein ligand
            ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL and not name H*")
            if len(ligand) == 0:
                logger.warning("  No ligand found, using all residues")
                return set()
            logger.info(f"  Ligand: {len(ligand)} atoms")
            protein_ca = u.select_atoms("protein and name CA")

        # Calculate distances
        dists = cdist(protein_ca.positions, ligand.positions)
        min_dists = dists.min(axis=1)

        # Identify pocket residues
        pocket_mask = min_dists < self.config.pocket_radius
        pocket_resids = protein_ca.resids[pocket_mask]

        self.pocket_residues = set(pocket_resids)

        logger.info(f"  Pocket residues (≤{self.config.pocket_radius}Å): {len(self.pocket_residues)}")
        logger.info(f"  Distal residues: {len(protein_ca) - len(self.pocket_residues)}")

        return self.pocket_residues

    def _get_ligand_smiles(self) -> Optional[str]:
        """
        Try to get ligand SMILES from various sources (in priority order):
        1. Command line argument (--ligand-smiles)
        2. YAML config in phase1 output
        3. Known ligand types
        """
        # Priority 1: Use SMILES from command line if provided
        if self.ligand_smiles:
            logger.info(f"  Using ligand SMILES from command line: {self.ligand_smiles}")
            return self.ligand_smiles

        # Priority 2: Search for YAML files with SMILES info
        yaml_search_paths = [
            self.input_pdb.parent.parent / "phase1_cofolding" / "boltz2" / "*.yaml",
            self.input_pdb.parent.parent.parent / "phase1_cofolding" / "boltz2" / "*.yaml",
            self.input_pdb.parent.parent / "phase1_cofolding" / "*.yaml",
        ]

        import glob
        for pattern in yaml_search_paths:
            for yaml_file in glob.glob(str(pattern)):
                try:
                    import yaml
                    with open(yaml_file, 'r') as f:
                        config = yaml.safe_load(f)

                    # Extract SMILES from config
                    if 'sequences' in config:
                        for seq in config['sequences']:
                            if 'ligand' in seq and 'smiles' in seq['ligand']:
                                smiles = seq['ligand']['smiles']
                                logger.info(f"  Found ligand SMILES from {yaml_file}: {smiles}")
                                return smiles
                except Exception as e:
                    continue

        return None

    def prepare_ligand_params(self) -> Optional[Path]:
        """
        Prepare ligand params file from SMILES or PDB structure
        Required for Rosetta to handle ligand properly

        Strategy:
        1. Extract ligand coordinates from input PDB
        2. Generate 3D structure from SMILES
        3. Align SMILES-generated structure to original coordinates
        4. Generate Rosetta params using molfile_to_params.py
        5. Update input PDB with standardized atom names
        """
        logger.info("")
        logger.info("Preparing Ligand Parameters")
        logger.info("-" * 50)

        params_dir = self.output_dir / "ligand_params"
        params_dir.mkdir(exist_ok=True)

        try:
            import MDAnalysis as mda
            from rdkit import Chem
            from rdkit.Chem import AllChem, rdMolAlign
            import numpy as np
        except ImportError:
            logger.warning("  RDKit/MDAnalysis not available, skipping ligand params")
            return None

        u = mda.Universe(str(self.input_pdb))
        ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")

        if len(ligand) == 0:
            logger.warning("  No ligand found in structure")
            return None

        logger.info(f"  Found ligand: {len(ligand)} atoms")

        # Get SMILES (priority: command line > YAML config)
        smiles = self._get_ligand_smiles()

        if not smiles:
            logger.warning("  No SMILES provided - cannot generate proper params")
            logger.warning("  Please provide --ligand-smiles argument")
            return None

        logger.info(f"  SMILES: {smiles}")

        # Extract original ligand coordinates (heavy atoms only for alignment)
        ligand_heavy = ligand.select_atoms("not name H*")
        original_coords = ligand_heavy.positions.copy()
        original_elements = [atom.name[0] for atom in ligand_heavy]

        logger.info(f"  Original ligand heavy atoms: {len(ligand_heavy)}")

        # Generate molecule from SMILES with hydrogens
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.error(f"  Failed to parse SMILES: {smiles}")
            return None

        mol = Chem.AddHs(mol)

        # Generate 3D coordinates
        result = AllChem.EmbedMolecule(mol, randomSeed=42)
        if result != 0:
            logger.warning("  EmbedMolecule failed, trying with more attempts")
            result = AllChem.EmbedMolecule(mol, maxAttempts=100, randomSeed=42)

        if result != 0:
            logger.error("  Failed to generate 3D coordinates")
            return None

        AllChem.MMFFOptimizeMolecule(mol)

        # Get heavy atom count from SMILES molecule
        mol_heavy_count = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
        logger.info(f"  SMILES molecule heavy atoms: {mol_heavy_count}")

        if mol_heavy_count != len(ligand_heavy):
            logger.warning(f"  Heavy atom count mismatch: SMILES={mol_heavy_count}, PDB={len(ligand_heavy)}")
            logger.warning("  Proceeding anyway - coordinates may not align perfectly")

        # Align generated molecule to original coordinates using Kabsch algorithm
        try:
            from rdkit.Chem import rdMolTransforms
            from scipy.spatial import procrustes
            from scipy.spatial.transform import Rotation

            # Get heavy atom indices in RDKit molecule
            heavy_indices = [i for i, atom in enumerate(mol.GetAtoms()) if atom.GetAtomicNum() > 1]

            if len(heavy_indices) == len(original_coords):
                conf = mol.GetConformer()

                # Get RDKit heavy atom coordinates
                rdkit_heavy_coords = np.array([conf.GetAtomPosition(i) for i in heavy_indices])

                # Use Kabsch algorithm to align RDKit coords to original coords
                # Center both sets
                orig_center = original_coords.mean(axis=0)
                rdkit_center = rdkit_heavy_coords.mean(axis=0)

                orig_centered = original_coords - orig_center
                rdkit_centered = rdkit_heavy_coords - rdkit_center

                # Compute optimal rotation using SVD
                H = rdkit_centered.T @ orig_centered
                U, S, Vt = np.linalg.svd(H)

                # Handle reflection case
                d = np.linalg.det(Vt.T @ U.T)
                if d < 0:
                    Vt[-1] *= -1

                R = Vt.T @ U.T

                # Apply transformation to ALL atoms (including hydrogens)
                all_coords = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())])
                all_transformed = (all_coords - rdkit_center) @ R.T + orig_center

                # Set transformed coordinates
                for i in range(mol.GetNumAtoms()):
                    conf.SetAtomPosition(i, all_transformed[i].tolist())

                # Verify alignment
                aligned_heavy = np.array([conf.GetAtomPosition(i) for i in heavy_indices])
                rmsd = np.sqrt(np.mean(np.sum((aligned_heavy - original_coords)**2, axis=1)))
                logger.info(f"  Aligned ligand to original coordinates (RMSD: {rmsd:.2f} Å)")

                if rmsd > 2.0:
                    logger.warning(f"  Alignment RMSD is high ({rmsd:.2f} Å), atoms may not match correctly")
            else:
                logger.warning(f"  Heavy atom count mismatch, cannot align")
        except Exception as e:
            logger.warning(f"  Alignment failed: {e}, using generated coordinates")

        # Save as SDF file (molfile_to_params.py works best with SDF)
        ligand_sdf = params_dir / "ligand.sdf"

        try:
            writer = Chem.SDWriter(str(ligand_sdf))
            writer.write(mol)
            writer.close()
            logger.info(f"  Wrote ligand SDF: {ligand_sdf}")
        except Exception as e:
            logger.error(f"  Failed to write SDF: {e}")
            return None

        # Use Rosetta's molfile_to_params.py
        mol_to_params = self.config.rosetta_bin.parent / "scripts" / "python" / "public" / "molfile_to_params.py"

        if not mol_to_params.exists():
            # Try alternative path
            mol_to_params = self.config.rosetta_bin.parent.parent / "scripts" / "python" / "public" / "molfile_to_params.py"

        if not mol_to_params.exists():
            logger.error(f"  molfile_to_params.py not found")
            logger.error(f"  Searched: {mol_to_params}")
            return None

        logger.info(f"  Using molfile_to_params.py: {mol_to_params}")

        try:
            cmd = [
                "python", str(mol_to_params),
                "-n", "LIG",
                "-p", str(params_dir / "LIG"),
                "--clobber",
                "--keep-names",  # Keep atom names from input file
                str(ligand_sdf)
            ]

            logger.info(f"  Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=str(params_dir))

            params_file = params_dir / "LIG.params"
            conformer_pdb = params_dir / "LIG_0001.pdb"

            if result.returncode == 0 and params_file.exists():
                logger.info(f"  ✓ Generated ligand params: {params_file}")

                # Verify params file content
                with open(params_file, 'r') as f:
                    content = f.read()
                    atom_lines = [l for l in content.split('\n') if l.startswith('ATOM')]
                    logger.info(f"  Params contains {len(atom_lines)} atoms")

                # Update input PDB to use standardized atom names from params
                if conformer_pdb.exists():
                    self._replace_ligand_in_pdb(conformer_pdb)
                    logger.info(f"  ✓ Updated ligand atoms in input PDB")

                return params_file
            else:
                logger.error(f"  molfile_to_params.py failed (return code: {result.returncode})")
                if result.stdout:
                    logger.error(f"  stdout: {result.stdout[:500]}")
                if result.stderr:
                    logger.error(f"  stderr: {result.stderr[:500]}")
                return None

        except subprocess.TimeoutExpired:
            logger.error("  molfile_to_params.py timed out")
            return None
        except Exception as e:
            logger.error(f"  molfile_to_params.py error: {e}")
            return None

    def _match_atoms_by_element(self, orig_elements: list, smiles_elements: list,
                                 orig_coords: np.ndarray, heavy_indices: list) -> dict:
        """Match atoms between original PDB and SMILES molecule by element type"""
        import numpy as np

        if len(orig_elements) != len(smiles_elements):
            return {}

        # Group by element
        orig_by_elem = {}
        for i, elem in enumerate(orig_elements):
            if elem not in orig_by_elem:
                orig_by_elem[elem] = []
            orig_by_elem[elem].append((i, orig_coords[i]))

        smiles_by_elem = {}
        for i, elem in enumerate(smiles_elements):
            if elem not in smiles_by_elem:
                smiles_by_elem[elem] = []
            smiles_by_elem[elem].append(heavy_indices[i])

        # Check element counts match
        for elem in orig_by_elem:
            if elem not in smiles_by_elem or len(orig_by_elem[elem]) != len(smiles_by_elem[elem]):
                return {}

        # Match atoms (simple order-based matching for now)
        matched = {}
        for elem in orig_by_elem:
            orig_list = orig_by_elem[elem]
            smiles_list = smiles_by_elem[elem]

            for (orig_idx, coords), rdkit_idx in zip(orig_list, smiles_list):
                matched[rdkit_idx] = coords

        return matched

    def _replace_ligand_in_pdb(self, conformer_pdb: Path):
        """
        Update ligand atom names in input PDB to match Rosetta params file.
        IMPORTANT: Keep original coordinates, only change atom names!

        Strategy:
        1. Read conformer PDB to get standardized atom names
        2. Match original atoms to conformer atoms by element
        3. Update atom names in original PDB while preserving coordinates
        """
        import numpy as np

        # Read conformer atom names (has correct naming for Rosetta)
        conformer_atoms = []  # [(name, element), ...]
        with open(conformer_pdb, 'r') as f:
            for line in f:
                if line.startswith('HETATM'):
                    atom_name = line[12:16].strip()
                    element = line[76:78].strip() if len(line) > 76 else atom_name[0]
                    conformer_atoms.append((atom_name, element))

        if not conformer_atoms:
            logger.warning("  No HETATM lines in conformer PDB")
            return

        # Read input PDB and collect original ligand atoms
        with open(self.input_pdb, 'r') as f:
            pdb_lines = f.readlines()

        # Collect original ligand lines with their indices
        original_lig_lines = []  # [(line_idx, line, element), ...]
        for i, line in enumerate(pdb_lines):
            if line.startswith('HETATM') and 'LIG' in line:
                atom_name = line[12:16].strip()
                element = line[76:78].strip() if len(line) > 76 else atom_name[0]
                original_lig_lines.append((i, line, element))

        if not original_lig_lines:
            logger.warning("  No ligand atoms found in input PDB")
            return

        # Group atoms by element for matching
        orig_by_elem = {}
        for idx, line, elem in original_lig_lines:
            if elem not in orig_by_elem:
                orig_by_elem[elem] = []
            orig_by_elem[elem].append((idx, line))

        conf_by_elem = {}
        for name, elem in conformer_atoms:
            if elem not in conf_by_elem:
                conf_by_elem[elem] = []
            conf_by_elem[elem].append(name)

        # Check if atom counts match
        match_ok = True
        for elem in orig_by_elem:
            if elem not in conf_by_elem:
                logger.warning(f"  Element {elem} not found in conformer")
                match_ok = False
            elif len(orig_by_elem[elem]) != len(conf_by_elem[elem]):
                logger.warning(f"  Element {elem} count mismatch: orig={len(orig_by_elem[elem])}, conf={len(conf_by_elem[elem])}")
                match_ok = False

        if not match_ok:
            logger.warning("  Cannot match atoms by element, keeping original names")
            return

        # Create name mapping (match by element order)
        atom_serial = 1
        new_pdb_lines = pdb_lines.copy()

        for elem in orig_by_elem:
            orig_list = orig_by_elem[elem]
            conf_names = conf_by_elem[elem]

            for (line_idx, orig_line), new_name in zip(orig_list, conf_names):
                # Update atom name in line (columns 13-16, 0-indexed: 12-16)
                # Format: HETATM serial name resName chainID resSeq ...
                #         0     6     12   17      21      22
                if len(new_name) == 1:
                    new_name_padded = f" {new_name}  "
                elif len(new_name) == 2:
                    new_name_padded = f" {new_name} "
                elif len(new_name) == 3:
                    new_name_padded = f" {new_name}"
                else:
                    new_name_padded = new_name[:4]

                # Keep original coordinates (columns 30-54)
                new_line = (
                    f"HETATM{atom_serial:5d} {new_name_padded}"
                    + orig_line[16:76]  # Keep resName, chain, resSeq, coords, occupancy, tempFactor
                )
                # Add element column if available
                if len(orig_line) > 76:
                    new_line += orig_line[76:]
                else:
                    new_line += f"           {elem:>2}  \n"

                new_pdb_lines[line_idx] = new_line
                atom_serial += 1

        # Write updated PDB
        with open(self.input_pdb, 'w') as f:
            f.writelines(new_pdb_lines)

        logger.info(f"  Updated {len(original_lig_lines)} ligand atom names (coordinates preserved)")

    def _standardize_ligand_atoms(self, params_file: Path, conformer_pdb: Path):
        """
        Standardize ligand atom names in input PDB to match params file
        This ensures Rosetta can recognize the ligand correctly

        Strategy:
        1. Parse params file to get expected heavy atom names
        2. Parse input PDB to get current ligand heavy atom names
        3. Use RDKit to match atoms by connectivity (not position)
        4. Rename atoms in PDB to match params
        """
        logger.info("  Standardizing ligand atom names to match params file...")

        # Read expected atom names from params file
        params_atoms = []
        with open(params_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM'):
                    parts = line.split()
                    if len(parts) >= 2:
                        atom_name = parts[1]
                        params_atoms.append(atom_name)

        logger.info(f"    Params expects atoms: {params_atoms}")

        # Read conformer PDB to get standard atom names and positions
        conformer_atoms = {}
        with open(conformer_pdb, 'r') as f:
            for line in f:
                if line.startswith('HETATM'):
                    atom_name = line[12:16].strip()
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    conformer_atoms[atom_name] = (x, y, z)

        # Try RDKit-based atom matching by connectivity
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            import numpy as np

            # Get ligand SMILES
            smiles = self._get_ligand_smiles()
            if not smiles:
                logger.warning("  No SMILES available, using simple renaming")
                self._simple_atom_rename(params_atoms)
                return

            # Create molecule from SMILES with standard atom naming
            mol_template = Chem.MolFromSmiles(smiles)
            if mol_template is None:
                logger.warning(f"  Could not parse SMILES: {smiles}")
                self._simple_atom_rename(params_atoms)
                return

            mol_template = Chem.AddHs(mol_template)
            AllChem.EmbedMolecule(mol_template, randomSeed=42)

            # Read ligand from input PDB
            ligand_pdb = self.output_dir / "ligand_params" / "ligand.pdb"
            if not ligand_pdb.exists():
                # Extract ligand from input PDB
                self._extract_ligand_pdb(ligand_pdb)

            mol_pdb = Chem.MolFromPDBFile(str(ligand_pdb), removeHs=False, sanitize=False)
            if mol_pdb is None:
                logger.warning("  Could not load ligand from PDB")
                self._simple_atom_rename(params_atoms)
                return

            # Match atoms using substructure matching
            # Get heavy atom indices only
            heavy_template = [i for i, atom in enumerate(mol_template.GetAtoms()) if atom.GetAtomicNum() > 1]
            heavy_pdb = [i for i, atom in enumerate(mol_pdb.GetAtoms()) if atom.GetAtomicNum() > 1]

            if len(heavy_template) != len(heavy_pdb):
                logger.warning(f"  Heavy atom count mismatch: template={len(heavy_template)}, pdb={len(heavy_pdb)}")
                self._simple_atom_rename(params_atoms)
                return

            # Create mapping based on connectivity order
            # For linear molecules like fatty acids, this is straightforward
            atom_mapping = self._match_atoms_by_connectivity(mol_template, mol_pdb, conformer_atoms)

            if atom_mapping:
                self._apply_atom_mapping(atom_mapping)
                logger.info(f"    Renamed {len(atom_mapping)} ligand atoms")
            else:
                self._simple_atom_rename(params_atoms)

        except ImportError:
            logger.warning("  RDKit not available, using simple renaming")
            self._simple_atom_rename(params_atoms)
        except Exception as e:
            logger.warning(f"  Atom matching failed: {e}, using simple renaming")
            self._simple_atom_rename(params_atoms)

    def _extract_ligand_pdb(self, output_path: Path):
        """Extract ligand atoms from input PDB to separate file"""
        with open(self.input_pdb, 'r') as f_in:
            with open(output_path, 'w') as f_out:
                for line in f_in:
                    if line.startswith('HETATM') and 'LIG' in line:
                        f_out.write(line)
                f_out.write("END\n")

    def _match_atoms_by_connectivity(self, mol_template, mol_pdb, conformer_atoms: dict) -> dict:
        """
        Match atoms between template (from SMILES) and PDB ligand
        Uses graph-based matching for accurate correspondence
        """
        from rdkit import Chem
        import numpy as np

        # Get heavy atoms only (exclude hydrogens)
        template_heavy = [(i, atom) for i, atom in enumerate(mol_template.GetAtoms()) if atom.GetAtomicNum() > 1]
        pdb_heavy = [(i, atom) for i, atom in enumerate(mol_pdb.GetAtoms()) if atom.GetAtomicNum() > 1]

        # For linear chains like fatty acids, match by element and chain position
        # Sort by connectivity (find terminal atom and traverse)

        def get_chain_order(mol, heavy_indices):
            """Get atoms in chain order for linear molecules"""
            # Find terminal atom (degree 1 for linear chain, or carboxyl carbon)
            adj = {}
            for i in heavy_indices:
                atom = mol.GetAtomWithIdx(i)
                neighbors = [n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() in heavy_indices]
                adj[i] = neighbors

            # Find terminal (degree 1)
            terminals = [i for i, n in adj.items() if len(n) == 1]

            if not terminals:
                return heavy_indices  # Not a simple chain

            # Traverse from terminal
            order = []
            visited = set()
            current = terminals[0]

            while current is not None:
                order.append(current)
                visited.add(current)
                next_atom = None
                for neighbor in adj[current]:
                    if neighbor not in visited:
                        next_atom = neighbor
                        break
                current = next_atom

            return order

        template_indices = [i for i, _ in template_heavy]
        pdb_indices = [i for i, _ in pdb_heavy]

        template_order = get_chain_order(mol_template, template_indices)
        pdb_order = get_chain_order(mol_pdb, pdb_indices)

        if len(template_order) != len(pdb_order):
            return {}

        # Create mapping from PDB atom names to conformer atom names
        mapping = {}

        # Get conformer atom names (C1, C2, etc.) in order
        conformer_carbon_names = sorted([n for n in conformer_atoms.keys() if n.startswith('C')],
                                        key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
        conformer_oxygen_names = sorted([n for n in conformer_atoms.keys() if n.startswith('O')],
                                        key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)

        # Match by element and order
        c_idx = 0
        o_idx = 0

        for pdb_idx in pdb_order:
            pdb_atom = mol_pdb.GetAtomWithIdx(pdb_idx)
            pdb_atom_info = pdb_atom.GetPDBResidueInfo()
            if pdb_atom_info:
                old_name = pdb_atom_info.GetName().strip()
            else:
                old_name = f"{pdb_atom.GetSymbol()}{pdb_idx}"

            symbol = pdb_atom.GetSymbol()

            if symbol == 'C' and c_idx < len(conformer_carbon_names):
                mapping[old_name] = conformer_carbon_names[c_idx]
                c_idx += 1
            elif symbol == 'O' and o_idx < len(conformer_oxygen_names):
                mapping[old_name] = conformer_oxygen_names[o_idx]
                o_idx += 1

        return mapping

    def _simple_atom_rename(self, params_atoms: list):
        """
        Simple atom renaming based on element type and order
        For cases where RDKit matching fails
        """
        logger.info("    Using simple atom renaming by element order...")

        # Read current ligand atoms from PDB
        with open(self.input_pdb, 'r') as f:
            lines = f.readlines()

        # Separate params atoms by element
        params_by_element = {}
        for atom in params_atoms:
            element = atom[0]
            if element not in params_by_element:
                params_by_element[element] = []
            params_by_element[element].append(atom)

        # Collect ligand atom names from PDB by element
        pdb_atoms_by_element = {}
        for line in lines:
            if line.startswith('HETATM') and 'LIG' in line:
                atom_name = line[12:16].strip()
                element = atom_name[0]
                if element not in pdb_atoms_by_element:
                    pdb_atoms_by_element[element] = []
                if atom_name not in [a for a in pdb_atoms_by_element[element]]:
                    pdb_atoms_by_element[element].append(atom_name)

        # Create mapping
        mapping = {}
        for element in pdb_atoms_by_element:
            if element in params_by_element:
                pdb_list = pdb_atoms_by_element[element]
                params_list = params_by_element[element]

                # Match in order (assumes similar ordering)
                for i, pdb_name in enumerate(pdb_list):
                    if i < len(params_list):
                        mapping[pdb_name] = params_list[i]

        if mapping:
            self._apply_atom_mapping(mapping)
            logger.info(f"    Simple rename: {mapping}")

    def _create_atom_mapping(self, ligand, standard_atoms: dict) -> dict:
        """
        Create mapping from old ligand atom names to standard names
        Uses element type and position matching
        """
        import numpy as np
        from scipy.spatial.distance import cdist

        # Separate atoms by element
        old_atoms_by_element = {}
        for atom in ligand:
            element = atom.element or atom.name[0]
            if element not in old_atoms_by_element:
                old_atoms_by_element[element] = []
            old_atoms_by_element[element].append((atom.name, atom.position))

        new_atoms_by_element = {}
        for atom_name, pos in standard_atoms.items():
            element = atom_name[0]
            if element not in new_atoms_by_element:
                new_atoms_by_element[element] = []
            new_atoms_by_element[element].append((atom_name, np.array(pos)))

        # Match atoms by element and closest distance after superposition
        mapping = {}
        for element in old_atoms_by_element:
            if element not in new_atoms_by_element:
                continue

            old_list = old_atoms_by_element[element]
            new_list = new_atoms_by_element[element]

            if len(old_list) != len(new_list):
                logger.warning(f"    Element {element}: count mismatch ({len(old_list)} vs {len(new_list)})")
                continue

            # For each old atom, find the closest new atom (after centering)
            old_positions = np.array([pos for _, pos in old_list])
            new_positions = np.array([pos for _, pos in new_list])

            # Center both sets
            old_center = old_positions.mean(axis=0)
            new_center = new_positions.mean(axis=0)
            old_centered = old_positions - old_center
            new_centered = new_positions - new_center

            # Compute distance matrix and assign
            dists = cdist(old_centered, new_centered)

            # Greedy assignment
            used_new = set()
            for i, (old_name, _) in enumerate(old_list):
                min_dist = float('inf')
                best_j = -1
                for j in range(len(new_list)):
                    if j not in used_new and dists[i, j] < min_dist:
                        min_dist = dists[i, j]
                        best_j = j
                if best_j >= 0:
                    used_new.add(best_j)
                    new_name = new_list[best_j][0]
                    mapping[old_name] = new_name

        return mapping

    def _apply_atom_mapping(self, atom_mapping: dict):
        """Apply atom name mapping to input PDB file"""
        with open(self.input_pdb, 'r') as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            if line.startswith('HETATM') and 'LIG' in line:
                atom_name = line[12:16].strip()
                if atom_name in atom_mapping:
                    new_name = atom_mapping[atom_name]
                    # Pad atom name to 4 characters (left-justified for 1-char elements)
                    if len(new_name) == 1:
                        new_name_padded = f" {new_name}  "
                    elif len(new_name) == 2:
                        new_name_padded = f" {new_name} "
                    elif len(new_name) == 3:
                        new_name_padded = f" {new_name}"
                    else:
                        new_name_padded = new_name[:4]
                    line = line[:12] + new_name_padded + line[16:]
            new_lines.append(line)

        with open(self.input_pdb, 'w') as f:
            f.writelines(new_lines)

    def create_constraint_file(self) -> Path:
        """
        Create Rosetta constraint file
        - Tight constraints on distal residues (preserve structure)
        - Loose constraints on pocket residues (allow optimization)
        """
        logger.info("")
        logger.info("Creating Constraint File")
        logger.info("=" * 70)

        constraint_file = self.output_dir / "pocket_constraints.cst"

        try:
            import MDAnalysis as mda
        except ImportError:
            logger.error("MDAnalysis required")
            return constraint_file

        u = mda.Universe(str(self.input_pdb))
        protein = u.select_atoms("protein")

        with open(constraint_file, 'w') as f:
            # Apply coordinate constraints to all CA atoms
            for residue in u.select_atoms("protein and name CA").residues:
                resid = residue.resid
                ca = residue.atoms.select_atoms("name CA")

                if len(ca) == 0:
                    continue

                pos = ca.positions[0]

                # Determine constraint weight based on pocket membership
                if resid in self.pocket_residues:
                    weight = self.config.pocket_constraint_weight
                else:
                    weight = self.config.distal_constraint_weight

                # CoordinateConstraint format:
                # CoordinateConstraint CA <resid> CA <resid> <x> <y> <z> HARMONIC 0.0 <weight>
                f.write(f"CoordinateConstraint CA {resid} CA {resid} "
                       f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f} "
                       f"HARMONIC 0.0 {weight:.3f}\n")

        logger.info(f"  Created constraints for {len(u.select_atoms('protein and name CA'))} CA atoms")
        logger.info(f"  Pocket weight: {self.config.pocket_constraint_weight}")
        logger.info(f"  Distal weight: {self.config.distal_constraint_weight}")

        return constraint_file

    def run_fastrelax(self, constraint_file: Path) -> Optional[Path]:
        """Run Rosetta FastRelax with pocket-focused constraints"""
        logger.info("")
        logger.info("=" * 70)
        logger.info("Running Rosetta FastRelax (Pocket-Focused)")
        logger.info("=" * 70)

        relax_bin = self.config.rosetta_bin / f"relax{self.config.binary_suffix}"

        output_prefix = "pocket_relaxed"

        cmd = [
            str(relax_bin),
            "-database", str(self.config.database),
            "-s", str(self.input_pdb),
            "-out:path:all", str(self.output_dir),
            "-out:prefix", f"{output_prefix}_",
            "-nstruct", str(self.config.nstruct),
            "-relax:fast",
            "-relax:constrain_relax_to_start_coords",
            "-relax:coord_constrain_sidechains",
            "-relax:ramp_constraints", "false",  # Keep constraints constant
            "-constraints:cst_file", str(constraint_file),
            "-constraints:cst_fa_weight", "1.0",
            "-ex1", "-ex2",
            "-use_input_sc",  # Use input side chain conformations as starting point
            "-flip_HNQ",  # Flip HIS, ASN, GLN to optimize H-bonds
            "-no_optH", "false",  # Optimize hydrogen placement
        ]

        # Add ligand params - REQUIRED for correct ligand handling
        if self.ligand_params and self.ligand_params.exists():
            cmd.extend(["-extra_res_fa", str(self.ligand_params)])
            logger.info(f"  ✓ Using ligand params: {self.ligand_params}")
        else:
            # If no ligand params, check if there's a ligand in the structure
            try:
                import MDAnalysis as mda
                u = mda.Universe(str(self.input_pdb))
                ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")
                if len(ligand) > 0:
                    logger.error("  ✗ ERROR: Ligand found but no params file available!")
                    logger.error("  Rosetta requires ligand params to handle ligand correctly.")
                    logger.error("  Please provide --ligand-smiles argument to generate params.")
                    logger.error("  Aborting FastRelax to prevent incorrect ligand handling.")
                    return None
            except:
                pass

        logger.info(f"  Input: {self.input_pdb}")
        logger.info(f"  Constraints: {constraint_file}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=None,  # No timeout - allow full relaxation
                cwd=str(self.output_dir)
            )

            if result.returncode != 0:
                logger.error(f"  FastRelax failed:")
                logger.error(f"  {result.stderr[:500]}")
                return None

            # Find output PDB
            output_pdbs = list(self.output_dir.glob(f"{output_prefix}_*.pdb"))

            if not output_pdbs:
                logger.error("  No output PDB found")
                return None

            relaxed_pdb = output_pdbs[0]
            logger.info(f"  ✓ Relaxed structure: {relaxed_pdb}")

            return relaxed_pdb

        except subprocess.TimeoutExpired:
            logger.error("  FastRelax timed out")
            return None
        except Exception as e:
            logger.error(f"  FastRelax error: {e}")
            return None

    def extract_rosetta_energy(self, pdb_file: Path) -> Optional[float]:
        """Extract Rosetta energy from PDB file"""
        try:
            with open(pdb_file, 'r') as f:
                for line in f:
                    if line.startswith("pose") and "total_score" in line:
                        # Parse: pose <score_value>
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1])
        except Exception as e:
            logger.warning(f"  Could not extract energy: {e}")

        return None

    def fix_pdb_for_rosetta(self, input_pdb: Path) -> Path:
        """Fix PDB structure for Rosetta compatibility using PDBFixer"""
        fixed_pdb = self.output_dir / "fixed_for_rosetta.pdb"

        # Check if already fixed
        if fixed_pdb.exists():
            logger.info("  Using existing fixed PDB")
            return fixed_pdb

        try:
            from pdbfixer import PDBFixer
            from openmm.app import PDBFile

            logger.info("  Fixing PDB for Rosetta compatibility...")

            fixer = PDBFixer(filename=str(input_pdb))

            # Find and fix missing residues/atoms
            fixer.findMissingResidues()
            fixer.findMissingAtoms()
            fixer.addMissingAtoms()

            # Add missing hydrogens with standard naming
            fixer.addMissingHydrogens(7.0)

            # Write fixed structure
            with open(fixed_pdb, 'w') as f:
                PDBFile.writeFile(fixer.topology, fixer.positions, f)

            logger.info(f"  Fixed PDB saved: {fixed_pdb}")
            return fixed_pdb

        except ImportError:
            logger.warning("  PDBFixer not available, trying manual fix")
            return self.manual_fix_pdb(input_pdb)
        except Exception as e:
            logger.warning(f"  PDBFixer failed: {e}, trying manual fix")
            return self.manual_fix_pdb(input_pdb)

    def manual_fix_pdb(self, input_pdb: Path) -> Path:
        """Manual PDB fix for CHARMM atom names -> standard names"""
        fixed_pdb = self.output_dir / "fixed_for_rosetta.pdb"

        # CHARMM to standard atom name mapping
        atom_name_fixes = {
            'HT1': 'H1', 'HT2': 'H2', 'HT3': 'H3',  # N-terminal
            'HN': 'H',  # Backbone amide
            'OT1': 'O', 'OT2': 'OXT',  # C-terminal
            'HG11': '1HG1', 'HG12': '2HG1', 'HG13': '3HG1',
            'HG21': '1HG2', 'HG22': '2HG2', 'HG23': '3HG2',
            'HD11': '1HD1', 'HD12': '2HD1', 'HD13': '3HD1',
            'HD21': '1HD2', 'HD22': '2HD2', 'HD23': '3HD2',
            'HE21': '1HE2', 'HE22': '2HE2',
            'HH11': '1HH1', 'HH12': '2HH1',
            'HH21': '1HH2', 'HH22': '2HH2',
        }

        with open(input_pdb, 'r') as f:
            lines = f.readlines()

        fixed_lines = []
        for line in lines:
            if line.startswith('ATOM') or line.startswith('HETATM'):
                atom_name = line[12:16].strip()
                if atom_name in atom_name_fixes:
                    new_name = atom_name_fixes[atom_name]
                    # Pad atom name to 4 characters
                    new_name_padded = f"{new_name:>4}" if len(new_name) <= 4 else new_name[:4]
                    line = line[:12] + new_name_padded + line[16:]
            fixed_lines.append(line)

        with open(fixed_pdb, 'w') as f:
            f.writelines(fixed_lines)

        logger.info(f"  Manually fixed PDB saved: {fixed_pdb}")
        return fixed_pdb

    def run(self) -> Optional[Path]:
        """Run full pocket-focused relaxation pipeline"""
        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 5: Rosetta Pocket FastRelax")
        logger.info("=" * 70)
        logger.info(f"Input: {self.input_pdb}")
        logger.info(f"Output: {self.output_dir}")
        logger.info("")

        # Check Rosetta availability
        if not self.check_rosetta():
            return None

        # Fix PDB for Rosetta compatibility (CHARMM names -> standard)
        logger.info("Preparing structure for Rosetta...")
        working_pdb = self.fix_pdb_for_rosetta(self.input_pdb)
        self.input_pdb = working_pdb  # Use fixed structure

        # Detect pocket
        self.pocket_residues = self.detect_binding_pocket()

        if not self.pocket_residues:
            logger.warning("No pocket detected, running standard relax")

        # Prepare ligand params (only for small molecule mode)
        if self.is_peptide_mode:
            logger.info("Peptide mode: skipping ligand params preparation")
            self.ligand_params = None
        else:
            self.ligand_params = self.prepare_ligand_params()

        # Create constraints
        constraint_file = self.create_constraint_file()

        # Run FastRelax
        relaxed_pdb = self.run_fastrelax(constraint_file)

        if not relaxed_pdb:
            logger.error("FastRelax failed")
            return None

        # Extract energy
        energy = self.extract_rosetta_energy(relaxed_pdb)

        # Copy to final output (both names for compatibility)
        final_pdb = self.output_dir / "BEST_relaxed.pdb"
        final_pdb_legacy = self.output_dir / "BEST_pocket_relaxed.pdb"
        shutil.copy(relaxed_pdb, final_pdb)
        shutil.copy(relaxed_pdb, final_pdb_legacy)  # Legacy name for compatibility

        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 5 Complete!")
        logger.info("=" * 70)
        logger.info(f"  Output: {final_pdb}")
        if energy is not None:
            logger.info(f"  Rosetta Energy: {energy:.2f}")
        logger.info("")

        # Save metadata
        metadata = {
            'input_pdb': str(self.input_pdb),
            'pocket_residues': [int(r) for r in sorted(self.pocket_residues)],
            'n_pocket_residues': len(self.pocket_residues),
            'pocket_radius': float(self.config.pocket_radius),
            'pocket_constraint_weight': float(self.config.pocket_constraint_weight),
            'distal_constraint_weight': float(self.config.distal_constraint_weight),
            'rosetta_energy': float(energy) if energy is not None else None,
            'output_pdb': str(final_pdb),
            'is_peptide_mode': self.is_peptide_mode,
            'peptide_chain': self.peptide_chain
        }

        with open(self.output_dir / "phase5_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        return final_pdb


def main():
    parser = argparse.ArgumentParser(description="Phase 5: Pocket-Focused FastRelax")
    parser.add_argument('--input-pdb', type=Path, required=True,
                       help="Input complex PDB (protein + ligand)")
    parser.add_argument('--output-dir', type=Path, default=Path("phase5_pocket_relax"),
                       help="Output directory")
    parser.add_argument('--pocket-radius', type=float, default=8.0,
                       help="Pocket detection radius (Å)")
    parser.add_argument('--pocket-weight', type=float, default=0.5,
                       help="Constraint weight for pocket residues")
    parser.add_argument('--distal-weight', type=float, default=2.0,
                       help="Constraint weight for distal residues")
    parser.add_argument('--ligand-params', type=Path,
                       help="Rosetta ligand params file (.params)")
    parser.add_argument('--ligand-smiles', type=str,
                       help="Ligand SMILES string for params generation (e.g., 'CCCCCCCC(=O)O' for octanoic acid)")
    parser.add_argument('--peptide-chain', type=str, default=None,
                       help="Peptide chain ID for protein-peptide mode (e.g., 'B'). "
                            "When specified, the peptide chain is treated as the ligand.")
    parser.add_argument('--full-relax', action='store_true',
                       help="Full structure relax (no pocket-specific constraints)")

    args = parser.parse_args()

    if not args.input_pdb.exists():
        logger.error(f"Input PDB not found: {args.input_pdb}")
        return 1

    # Full relax mode: uniform constraints across entire structure
    if args.full_relax:
        logger.info("Full structure relax mode (no pocket-specific constraints)")
        config = PocketRelaxConfig(
            pocket_radius=999.0,  # Include all residues as "pocket"
            pocket_constraint_weight=1.0,  # Uniform weight
            distal_constraint_weight=1.0   # Same weight for all
        )
    else:
        config = PocketRelaxConfig(
            pocket_radius=args.pocket_radius,
            pocket_constraint_weight=args.pocket_weight,
            distal_constraint_weight=args.distal_weight
        )

    # Determine mode: peptide vs small molecule
    peptide_chain = args.peptide_chain
    ligand_smiles = args.ligand_smiles if not peptide_chain else None

    if peptide_chain:
        logger.info(f"Peptide mode enabled: treating chain {peptide_chain} as ligand")

    # Pass ligand SMILES or peptide chain to optimizer
    optimizer = PocketRelaxOptimizer(args.input_pdb, args.output_dir, config,
                                     ligand_smiles=ligand_smiles,
                                     peptide_chain=peptide_chain)

    # Set ligand params if provided (only for small molecule mode)
    if args.ligand_params and args.ligand_params.exists() and not peptide_chain:
        optimizer.ligand_params = args.ligand_params
        logger.info(f"Using provided ligand params: {args.ligand_params}")

    best_pdb = optimizer.run()

    if best_pdb and best_pdb.exists():
        return 0
    else:
        logger.error("Phase 5 failed")
        return 1


if __name__ == '__main__':
    exit(main())
