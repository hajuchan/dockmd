#!/usr/bin/env python3
"""
Phase 1: Structure Quality Assessment & Fixing

Combines:
- Quality assessment (pLDDT, GPCR region analysis)
- PDBFixer (missing atoms, hydrogens, nonstandard residues)
- Disulfide bond detection and marking

Usage:
    python phase1_quality_fix.py \
        --input-pdb complex.pdb \
        --output-dir ./phase1_quality \
        --ph 7.4
"""

import argparse
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class StructureQualityFixer:
    """Structure quality assessment and fixing"""

    def __init__(self, input_pdb: Path, output_dir: Path, ph: float = 7.4):
        self.input_pdb = Path(input_pdb)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ph = ph

        self.quality_report = {}
        self.fixed_pdb = None

    def assess_quality(self) -> Dict:
        """Assess structure quality (pLDDT from B-factors)"""
        logger.info("")
        logger.info("=" * 70)
        logger.info("Structure Quality Assessment")
        logger.info("=" * 70)

        try:
            from Bio.PDB import PDBParser
        except ImportError:
            logger.error("BioPython required")
            return {}

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', str(self.input_pdb))

        # Extract pLDDT from B-factors
        plddts = []
        residue_plddts = {}

        for model in structure:
            for chain in model:
                for residue in chain:
                    if residue.id[0] == ' ' and 'CA' in residue:
                        ca = residue['CA']
                        bfactor = ca.bfactor

                        # Convert to 0-100 scale if needed
                        if bfactor <= 1.0:
                            bfactor *= 100

                        plddts.append(bfactor)
                        residue_plddts[residue.id[1]] = bfactor

        if not plddts:
            logger.warning("  No pLDDT data found in B-factors")
            return {}

        mean_plddt = np.mean(plddts)
        median_plddt = np.median(plddts)
        min_plddt = np.min(plddts)

        logger.info(f"  Mean pLDDT: {mean_plddt:.1f}")
        logger.info(f"  Median pLDDT: {median_plddt:.1f}")
        logger.info(f"  Min pLDDT: {min_plddt:.1f}")

        # Identify low-confidence regions
        low_conf_threshold = 70.0
        low_conf_residues = [res for res, plddt in residue_plddts.items() if plddt < low_conf_threshold]

        if low_conf_residues:
            logger.info(f"  Low confidence residues (<{low_conf_threshold}): {len(low_conf_residues)}")
            logger.info(f"    Residues: {low_conf_residues[:10]}..." if len(low_conf_residues) > 10 else f"    Residues: {low_conf_residues}")

        self.quality_report = {
            'mean_plddt': float(mean_plddt),
            'median_plddt': float(median_plddt),
            'min_plddt': float(min_plddt),
            'n_residues': len(plddts),
            'n_low_confidence': len(low_conf_residues),
            'low_confidence_residues': low_conf_residues
        }

        return self.quality_report

    def clean_pdb_basic(self, input_pdb: Path, output_pdb: Path) -> bool:
        """Basic PDB cleanup (remove CONECT, ANISOU, etc.)"""
        try:
            with open(input_pdb, 'r') as f:
                lines = f.readlines()

            cleaned_lines = []
            for line in lines:
                # Remove unnecessary records
                if line.startswith(('CONECT', 'ANISOU', 'MASTER', 'END')):
                    continue
                cleaned_lines.append(line)

            # Add END
            if cleaned_lines and not cleaned_lines[-1].startswith('END'):
                cleaned_lines.append("END\n")

            with open(output_pdb, 'w') as f:
                f.writelines(cleaned_lines)

            return True

        except Exception as e:
            logger.error(f"  Basic cleanup failed: {e}")
            return False

    def run_pdbfixer(self, input_pdb: Path, output_pdb: Path) -> bool:
        """
        Run PDBFixer to:
        - Replace nonstandard residues
        - Add missing atoms
        - Add hydrogens (pH 7.4)
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("Running PDBFixer")
        logger.info("=" * 70)

        try:
            from pdbfixer import PDBFixer
            from openmm.app import PDBFile
        except ImportError:
            logger.error("  PDBFixer or OpenMM not available")
            return False

        try:
            fixer = PDBFixer(filename=str(input_pdb))

            # 1. Replace nonstandard residues
            fixer.findNonstandardResidues()
            if fixer.nonstandardResidues:
                logger.info(f"  Found {len(fixer.nonstandardResidues)} nonstandard residues")
                fixer.replaceNonstandardResidues()
                logger.info("  ✓ Replaced nonstandard residues")

            # 2. DO NOT remove heterogens (keep ligand!)
            # Skip: fixer.removeHeterogens()

            # 3. Find missing residues (but don't add to avoid structure changes)
            fixer.findMissingResidues()
            if fixer.missingResidues:
                logger.info(f"  ⚠ Found {len(fixer.missingResidues)} missing residues (not adding to preserve structure)")

            # 4. Add missing atoms (important for stability)
            fixer.findMissingAtoms()
            n_missing = sum(len(atoms) for atoms in fixer.missingAtoms.values())
            if n_missing > 0:
                logger.info(f"  Found {n_missing} missing atoms")
                fixer.addMissingAtoms()
                logger.info("  ✓ Added missing atoms")

            # 5. Add missing hydrogens
            logger.info(f"  Adding hydrogens at pH {self.ph}")
            fixer.addMissingHydrogens(self.ph)
            logger.info("  ✓ Added hydrogens")

            # Save
            PDBFile.writeFile(fixer.topology, fixer.positions, open(str(output_pdb), 'w'))
            logger.info(f"  ✓ Saved: {output_pdb}")

            return True

        except Exception as e:
            logger.error(f"  PDBFixer failed: {e}")
            return False

    def detect_disulfide_bonds(self, pdb_file: Path, distance_threshold: float = 3.0) -> List[Tuple]:
        """
        Detect disulfide bonds by SG-SG distance
        Returns list of (chain1, res1, chain2, res2) tuples
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("Detecting Disulfide Bonds")
        logger.info("=" * 70)

        try:
            from Bio.PDB import PDBParser
        except ImportError:
            logger.error("  BioPython required")
            return []

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', str(pdb_file))

        # Collect CYS SG atoms
        cys_sg_atoms = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    if residue.resname == 'CYS' and 'SG' in residue:
                        sg = residue['SG']
                        cys_sg_atoms.append({
                            'chain': chain.id,
                            'resnum': residue.id[1],
                            'atom': sg,
                            'coord': sg.coord
                        })

        logger.info(f"  Found {len(cys_sg_atoms)} CYS residues")

        # Find disulfide bonds (SG-SG < threshold)
        disulfide_pairs = []

        for i in range(len(cys_sg_atoms)):
            for j in range(i + 1, len(cys_sg_atoms)):
                cys1 = cys_sg_atoms[i]
                cys2 = cys_sg_atoms[j]

                distance = np.linalg.norm(cys1['coord'] - cys2['coord'])

                if distance < distance_threshold:
                    disulfide_pairs.append((
                        cys1['chain'], cys1['resnum'],
                        cys2['chain'], cys2['resnum'],
                        distance
                    ))

                    logger.info(f"  ✓ Disulfide: {cys1['chain']}:{cys1['resnum']} - {cys2['chain']}:{cys2['resnum']} ({distance:.2f} Å)")

        if not disulfide_pairs:
            logger.info("  No disulfide bonds detected")

        return disulfide_pairs

    def regenerate_ligand_conect(self, fixed_pdb: Path, output_pdb: Path) -> bool:
        """
        Regenerate CONECT records for ligand based on bond distances
        This is critical for ligand visualization (stick mode)
        PDBFixer renumbers atoms, so we need to regenerate CONECT
        """
        try:
            import MDAnalysis as mda
            from scipy.spatial.distance import pdist, squareform
        except ImportError:
            logger.warning("  MDAnalysis not available, skipping CONECT regeneration")
            shutil.copy(fixed_pdb, output_pdb)
            return False

        try:
            # Load structure
            u = mda.Universe(str(fixed_pdb))

            # Find ligand (non-protein, non-water)
            ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL")

            if len(ligand) == 0:
                logger.info("  No ligand found, no CONECT to add")
                shutil.copy(fixed_pdb, output_pdb)
                return True

            # Calculate pairwise distances
            coords = ligand.positions
            dists = squareform(pdist(coords))

            # Determine bonds based on distance (typical bond length: 1.2-1.8 Å)
            # Use conservative cutoff: 1.8 Å
            bond_cutoff = 1.8

            conect_lines = []
            for i, atom in enumerate(ligand):
                # Use actual serial number from PDB (id attribute)
                atom_idx = atom.id
                bonded_atoms = []

                for j in range(len(ligand)):
                    if i != j and dists[i, j] < bond_cutoff:
                        bonded_idx = ligand[j].id
                        bonded_atoms.append(bonded_idx)

                if bonded_atoms:
                    # Format: CONECT atom1 atom2 atom3 ...
                    conect_line = f"CONECT{atom_idx:5d}"
                    for bonded in bonded_atoms[:4]:  # Max 4 bonds per line
                        conect_line += f"{bonded:5d}"
                    conect_line += "\n"
                    conect_lines.append(conect_line)

            # Read fixed PDB
            with open(fixed_pdb, 'r') as f:
                fixed_lines = f.readlines()

            # Find where to insert CONECT (before END or at end)
            insert_idx = len(fixed_lines)
            for i in range(len(fixed_lines) - 1, -1, -1):
                if fixed_lines[i].startswith('END'):
                    insert_idx = i
                    break

            # Insert CONECT records
            new_lines = fixed_lines[:insert_idx] + conect_lines + fixed_lines[insert_idx:]

            with open(output_pdb, 'w') as f:
                f.writelines(new_lines)

            logger.info(f"  ✓ Regenerated {len(conect_lines)} CONECT records for ligand")
            logger.info(f"    Ligand: {len(ligand)} atoms, bond cutoff: {bond_cutoff} Å")

            return True

        except Exception as e:
            logger.warning(f"  Could not regenerate CONECT records: {e}")
            # Fall back to just copying fixed_pdb
            shutil.copy(fixed_pdb, output_pdb)
            return False

    def add_ssbond_records(self, input_pdb: Path, output_pdb: Path, disulfide_pairs: List[Tuple]) -> bool:
        """Add SSBOND records to PDB file"""
        if not disulfide_pairs:
            # No disulfides, just copy
            shutil.copy(input_pdb, output_pdb)
            return True

        try:
            with open(input_pdb, 'r') as f:
                lines = f.readlines()

            # Insert SSBOND records after header, before ATOM
            ssbond_lines = []
            for idx, (chain1, res1, chain2, res2, distance) in enumerate(disulfide_pairs, start=1):
                # SSBOND format (PDB standard)
                ssbond_line = f"SSBOND {idx:3d} CYS {chain1} {res1:4d}    CYS {chain2} {res2:4d}                          {distance:.2f}\n"
                ssbond_lines.append(ssbond_line)

            # Find insertion point (before first ATOM/HETATM)
            insert_idx = 0
            for i, line in enumerate(lines):
                if line.startswith(('ATOM', 'HETATM')):
                    insert_idx = i
                    break

            # Insert SSBOND records
            new_lines = lines[:insert_idx] + ssbond_lines + lines[insert_idx:]

            with open(output_pdb, 'w') as f:
                f.writelines(new_lines)

            logger.info(f"  ✓ Added {len(disulfide_pairs)} SSBOND records")
            return True

        except Exception as e:
            logger.error(f"  Failed to add SSBOND records: {e}")
            return False

    def run(self) -> Optional[Path]:
        """Run full quality assessment and fixing pipeline"""
        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 3.1: Quality Assessment & Structure Fixing")
        logger.info("=" * 70)
        logger.info(f"Input: {self.input_pdb}")
        logger.info(f"Output: {self.output_dir}")
        logger.info("")

        # Step 1: Quality assessment
        quality_report = self.assess_quality()

        # Step 2: Basic cleanup
        logger.info("")
        logger.info("Basic PDB Cleanup")
        logger.info("=" * 70)
        cleaned_pdb = self.output_dir / "cleaned.pdb"
        if not self.clean_pdb_basic(self.input_pdb, cleaned_pdb):
            logger.error("Basic cleanup failed")
            cleaned_pdb = self.input_pdb

        # Step 3: PDBFixer
        fixed_pdb = self.output_dir / "fixed.pdb"
        if not self.run_pdbfixer(cleaned_pdb, fixed_pdb):
            logger.warning("PDBFixer failed, using cleaned PDB")
            fixed_pdb = cleaned_pdb

        # Step 4: Detect disulfide bonds
        disulfide_pairs = self.detect_disulfide_bonds(fixed_pdb)

        # Step 5: Add SSBOND records
        temp_pdb = self.output_dir / "temp_with_ssbond.pdb"
        self.add_ssbond_records(fixed_pdb, temp_pdb, disulfide_pairs)

        # Step 6: Regenerate CONECT records for ligand (critical for ligand visualization)
        # PDBFixer renumbers atoms, so we regenerate based on bond distances
        logger.info("")
        logger.info("Regenerating Ligand Connectivity")
        logger.info("=" * 70)
        final_pdb = self.output_dir / "BEST_fixed.pdb"
        self.regenerate_ligand_conect(temp_pdb, final_pdb)

        # Clean up temp file
        if temp_pdb.exists():
            temp_pdb.unlink()

        # Save quality report (convert numpy types to Python types)
        quality_report['disulfide_bonds'] = len(disulfide_pairs)
        quality_report['disulfide_pairs'] = [
            {
                'chain1': str(c1),
                'res1': int(r1),
                'chain2': str(c2),
                'res2': int(r2),
                'distance': float(d)
            }
            for c1, r1, c2, r2, d in disulfide_pairs
        ]

        with open(self.output_dir / "quality_report.json", 'w') as f:
            json.dump(quality_report, f, indent=2)

        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 3.1 Complete!")
        logger.info("=" * 70)
        logger.info(f"  Output: {final_pdb}")
        logger.info(f"  Mean pLDDT: {quality_report.get('mean_plddt', 0):.1f}")
        logger.info(f"  Disulfide bonds: {len(disulfide_pairs)}")
        logger.info("")

        return final_pdb


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Quality Assessment & Structure Fixing"
    )
    parser.add_argument('--input-pdb', type=Path, required=True,
                       help="Input PDB file")
    parser.add_argument('--output-dir', type=Path, default=Path("phase1_quality"),
                       help="Output directory")
    parser.add_argument('--ph', type=float, default=7.4,
                       help="pH for hydrogen addition (default: 7.4)")

    args = parser.parse_args()

    if not args.input_pdb.exists():
        logger.error(f"Input PDB not found: {args.input_pdb}")
        return 1

    fixer = StructureQualityFixer(args.input_pdb, args.output_dir, ph=args.ph)
    output_pdb = fixer.run()

    if output_pdb and output_pdb.exists():
        return 0
    else:
        logger.error("Phase 1 failed")
        return 1


if __name__ == '__main__':
    exit(main())
