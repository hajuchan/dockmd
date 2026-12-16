#!/usr/bin/env python3
"""
Extract Protein-Ligand Complex from Membrane System

Removes membrane, water, ions from GROMACS structure.
Keeps only protein + ligand for downstream refinement.
"""

import argparse
import logging
import sys
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.core.universe import Universe


def setup_logging(verbose: bool = False):
    """Configure logging"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )


def extract_protein_ligand(input_file: Path, output_pdb: Path,
                          ligand_resname: str = None) -> bool:
    """
    Extract protein-ligand complex from membrane system

    Args:
        input_file: Input structure (GRO or PDB)
        output_pdb: Output PDB file (protein + ligand only)
        ligand_resname: Ligand residue name (if known)

    Returns:
        True if successful
    """
    logging.info("=" * 70)
    logging.info("Extracting Protein-Ligand Complex")
    logging.info("=" * 70)
    logging.info(f"Input: {input_file}")
    logging.info(f"Output: {output_pdb}")
    logging.info("")

    # Load structure
    try:
        u = mda.Universe(str(input_file))
    except Exception as e:
        logging.error(f"Failed to load structure: {e}")
        return False

    logging.info(f"Total atoms: {len(u.atoms)}")

    # Select protein
    protein = u.select_atoms("protein")
    logging.info(f"Protein atoms: {len(protein)}")

    if len(protein) == 0:
        logging.error("No protein found in structure!")
        return False

    # Select ligand
    if ligand_resname:
        # Use specified ligand name
        ligand = u.select_atoms(f"resname {ligand_resname}")
        logging.info(f"Ligand atoms (resname {ligand_resname}): {len(ligand)}")
    else:
        # Auto-detect ligand (non-protein, non-water, non-membrane, non-ion)
        # Exclude common membrane lipids and solvents
        excluded = [
            "HOH", "SOL", "TIP3", "TIP4", "WAT",  # Water
            "NA", "CL", "K", "CA", "MG", "ZN",    # Ions
            "POPC", "POPE", "POPS", "DPPC",       # Phospholipids
            "DOPC", "DOPE", "DOPS", "DLPC",
            "CHOL", "CHL1",                        # Cholesterol
            "PALM", "OLEO", "STEA",                # Fatty acids
        ]

        exclude_query = " and ".join([f"not resname {res}" for res in excluded])
        ligand = u.select_atoms(f"not protein and {exclude_query}")

        logging.info(f"Auto-detected ligand atoms: {len(ligand)}")

        if len(ligand) > 0:
            # Show ligand residues
            ligand_resnames = set(ligand.resnames)
            logging.info(f"Ligand residues: {', '.join(ligand_resnames)}")

    if len(ligand) == 0:
        logging.warning("No ligand found! Writing protein only.")
        complex_atoms = protein
    else:
        # Combine protein + ligand
        complex_atoms = protein + ligand

    logging.info("")
    logging.info(f"Final complex: {len(complex_atoms)} atoms")
    logging.info(f"  Protein: {len(protein)} atoms")
    logging.info(f"  Ligand: {len(ligand)} atoms")
    logging.info("")

    # Write output
    try:
        complex_atoms.write(str(output_pdb))
        logging.info(f"✓ Wrote protein-ligand complex: {output_pdb}")
        return True
    except Exception as e:
        logging.error(f"Failed to write output: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Extract protein-ligand complex from membrane system",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--input", type=Path, required=True,
                        help="Input structure (GRO or PDB)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output PDB file (protein + ligand)")
    parser.add_argument("--ligand-resname", type=str, default=None,
                        help="Ligand residue name (optional, auto-detect if not provided)")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()
    setup_logging(args.verbose)

    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Extract complex
    success = extract_protein_ligand(
        args.input,
        args.output,
        args.ligand_resname
    )

    if success:
        logging.info("=" * 70)
        logging.info("Extraction Complete")
        logging.info("=" * 70)
        return 0
    else:
        logging.error("Extraction failed")
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.error(f"Extraction failed: {exc}", exc_info=True)
        sys.exit(1)
