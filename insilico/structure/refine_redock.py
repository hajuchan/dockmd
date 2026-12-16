#!/usr/bin/env python3
"""
Phase 4: SurfDock Ligand Position Refinement
==============================================

Takes the Phase 3 structure (protein + ligand complex) and refines the ligand
position using SurfDock surface-aware deep learning docking.

Features:
- Surface-aware docking using ESM2 protein embeddings
- Generates multiple refined poses (default: 10)
- Selects best pose based on confidence score
- Outputs refined complex ready for CHARMM-GUI membrane insertion

Usage:
------
python phase4_surfdock_refinement.py \
    --input /path/to/phase3_complex.pdb \
    --output /path/to/phase4_output \
    --ligand-resname LIG \
    --n-poses 10

Author: Juchan Ha
Date: 2026-02-05
"""

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

from rdkit import Chem
from rdkit.Chem import AllChem
import MDAnalysis as mda

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class SurfDockRefinement:
    """SurfDock-based ligand position refinement"""

    def __init__(
        self,
        input_complex: Path,
        output_dir: Path,
        ligand_resname: str = "LIG",
        n_poses: int = 10,
        surfdock_dir: Path = Path("/workspace/utils/SurfDock"),
        surfdock_env: str = "SurfDock"
    ):
        self.input_complex = Path(input_complex)
        self.output_dir = Path(output_dir)
        self.ligand_resname = ligand_resname
        self.n_poses = n_poses
        self.surfdock_dir = Path(surfdock_dir)
        self.surfdock_env = surfdock_env

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = self.output_dir / "data"
        self.results_dir = self.output_dir / "results"

    def run(self) -> Path:
        """Run complete SurfDock refinement pipeline"""

        logger.info("="*80)
        logger.info("PHASE 4: SurfDock Ligand Position Refinement")
        logger.info("="*80)
        logger.info(f"Input complex: {self.input_complex}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Ligand residue: {self.ligand_resname}")
        logger.info(f"Number of poses: {self.n_poses}")
        logger.info("")

        # Step 1: Separate protein and ligand
        logger.info("[1/5] Separating protein and ligand...")
        receptor_pdb, ligand_sdf = self._separate_complex()
        logger.info(f"  ✓ Receptor: {receptor_pdb}")
        logger.info(f"  ✓ Ligand: {ligand_sdf}")
        logger.info("")

        # Step 2: Prepare SurfDock input structure
        logger.info("[2/5] Preparing SurfDock input structure...")
        receptor_name, receptor_processed, ligand_input = self._prepare_surfdock_input(
            receptor_pdb, ligand_sdf
        )
        logger.info(f"  ✓ Receptor name: {receptor_name}")
        logger.info(f"  ✓ Processed receptor: {receptor_processed}")
        logger.info(f"  ✓ Ligand input: {ligand_input}")
        logger.info("")

        # Step 3: Setup SurfDock directories
        logger.info("[3/5] Setting up SurfDock output directories...")
        output_base, surface_dir, csv_dir, esm_dir, docking_dir = self._setup_surfdock_dirs()
        logger.info(f"  ✓ Output base: {output_base}")
        logger.info("")

        # Step 4: Run SurfDock
        logger.info("[4/5] Running SurfDock refinement...")
        script_path = self._generate_surfdock_script(
            receptor_name=receptor_name,
            ligand_input=ligand_input,
            output_base=output_base,
            surface_dir=surface_dir,
            csv_dir=csv_dir,
            esm_dir=esm_dir,
            docking_dir=docking_dir
        )

        self._execute_surfdock(script_path)
        logger.info("")

        # Step 5: Parse results and select best pose
        logger.info("[5/5] Selecting best refined pose...")
        best_complex = self._select_best_pose(
            docking_dir=docking_dir,
            receptor_pdb=receptor_pdb
        )
        logger.info(f"  ✓ Best refined complex: {best_complex}")
        logger.info("")

        logger.info("="*80)
        logger.info("PHASE 4 COMPLETE")
        logger.info("="*80)
        logger.info(f"Output: {best_complex}")
        logger.info("")

        return best_complex

    def _separate_complex(self) -> Tuple[Path, Path]:
        """Separate protein-ligand complex into receptor PDB and ligand SDF"""

        u = mda.Universe(str(self.input_complex))

        # Find ligand by residue name
        ligand_sel = u.select_atoms(f"resname {self.ligand_resname}")
        if len(ligand_sel) == 0:
            raise ValueError(f"No ligand found with resname '{self.ligand_resname}'")

        # Extract protein (everything except ligand)
        protein_sel = u.select_atoms(f"protein and not resname {self.ligand_resname}")

        # Save receptor
        receptor_pdb = self.output_dir / "receptor.pdb"
        protein_sel.write(str(receptor_pdb))

        # Save ligand as PDB first
        ligand_pdb = self.output_dir / "ligand.pdb"
        ligand_sel.write(str(ligand_pdb))

        # Convert ligand PDB to SDF using OpenBabel
        ligand_sdf = self.output_dir / "ligand.sdf"
        try:
            subprocess.run(
                [
                    "obabel",
                    str(ligand_pdb),
                    "-O",
                    str(ligand_sdf),
                    "-h"  # Add hydrogens
                ],
                check=True,
                capture_output=True,
                text=True
            )
        except subprocess.CalledProcessError as e:
            logger.error(f"OpenBabel conversion failed: {e.stderr}")
            raise

        return receptor_pdb, ligand_sdf

    def _prepare_surfdock_input(
        self, receptor_pdb: Path, ligand_sdf: Path
    ) -> Tuple[str, Path, Path]:
        """Prepare input structure for SurfDock"""

        self.data_dir.mkdir(parents=True, exist_ok=True)

        receptor_name = receptor_pdb.stem
        receptor_dir = self.data_dir / receptor_name
        receptor_dir.mkdir(parents=True, exist_ok=True)

        # Copy and rename files following SurfDock convention
        receptor_processed = receptor_dir / f"{receptor_name}_protein_processed.pdb"
        ligand_input = receptor_dir / f"{receptor_name}_ligand.sdf"

        shutil.copy(receptor_pdb, receptor_processed)
        shutil.copy(ligand_sdf, ligand_input)

        # Reduce receptor with OpenBabel (remove hydrogens, clean structure)
        try:
            subprocess.run(
                [
                    "obabel",
                    str(receptor_processed),
                    "-O",
                    str(receptor_processed),
                    "--reduce"
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            logger.info("  ✓ Receptor cleaned with OpenBabel")
        except Exception as e:
            logger.warning(f"  ⚠ OpenBabel reduce failed ({e}), continuing with original")

        return receptor_name, receptor_processed, ligand_input

    def _setup_surfdock_dirs(self) -> Tuple[Path, Path, Path, Path, Path]:
        """Setup SurfDock output directory structure"""

        output_base = self.output_dir / "surfdock_output"
        surface_dir = output_base / "surface"
        csv_dir = output_base / "csv"
        esm_dir = output_base / "esm_embeddings"
        docking_dir = output_base / "docking_results"

        # Clear existing output to force fresh run
        for clear_dir in [surface_dir, docking_dir]:
            if clear_dir.exists():
                shutil.rmtree(clear_dir)

        # Create all directories
        for d in [surface_dir, csv_dir, esm_dir, docking_dir]:
            d.mkdir(parents=True, exist_ok=True)

        return output_base, surface_dir, csv_dir, esm_dir, docking_dir

    def _generate_surfdock_script(
        self,
        receptor_name: str,
        ligand_input: Path,
        output_base: Path,
        surface_dir: Path,
        csv_dir: Path,
        esm_dir: Path,
        docking_dir: Path
    ) -> Path:
        """Generate bash script for SurfDock execution using proven implementation"""

        script_path = self.output_dir / "run_surfdock.sh"

        # CSV files
        out_csv_file = csv_dir / f"{receptor_name}_input.csv"
        score_csv_file = csv_dir / f"{receptor_name}_score_inplace.csv"

        # ESM embedding paths
        sequence_out_file = esm_dir / f"{receptor_name}.fasta"
        full_protein_esm_dir = esm_dir / "esm_embedding_output"
        pocket_emb_dir = esm_dir / "esm_embedding_pocket_output"
        pocket_emb_pt = esm_dir / "esm2_3billion_embeddings.pt"

        # Model weight paths (using fixed SurfDock)
        surfdock_dir = Path("/workspace/utils/SurfDock_fixed")
        diffusion_model = surfdock_dir / "model_weights" / "docking"
        confidence_model = surfdock_dir / "model_weights" / "posepredict"
        screen_model = surfdock_dir / "model_weights" / "screen"

        # Random port for accelerate
        import random
        port = random.randint(29500, 29600)

        script_content = f"""#!/bin/bash
set -e

echo "============================================"
echo "SurfDock Refinement Pipeline"
echo "============================================"
echo "Receptor: {receptor_name}"
echo "Samples: {self.n_poses}"
echo ""

source $(conda info --base)/etc/profile.d/conda.sh
conda activate {self.surfdock_env}

export HOME=/tmp
export MPLCONFIGDIR=/tmp
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0

echo "Step 1: Computing Target Surface"

mkdir -p "{surface_dir}"
cd "{surface_dir}"
python {surfdock_dir}/comp_surface/prepare_target/computeTargetMesh_test_samples.py \\
    --data_dir {self.data_dir} \\
    --out_dir {surface_dir}

echo "✓ Surface computed"
echo ""

echo "Step 2: Generating Input CSV"

python {surfdock_dir}/inference_utils/construct_csv_input.py \\
    --data_dir {self.data_dir} \\
    --surface_out_dir {surface_dir} \\
    --output_csv_file {out_csv_file} \\
    --Screen_ligand_library_file {ligand_input}

echo "✓ CSV created"
echo ""

echo "Step 3: Generating ESM Embeddings"

python {surfdock_dir}/datasets/esm_embedding_preparation.py \\
    --out_file {sequence_out_file} \\
    --protein_ligand_csv {out_csv_file}

python {surfdock_dir}/esm/scripts/extract.py \\
    esm2_t33_650M_UR50D \\
    {sequence_out_file} \\
    {full_protein_esm_dir} \\
    --repr_layers 33 \\
    --include per_tok \\
    --truncation_seq_length 4096

python {surfdock_dir}/datasets/get_pocket_embedding.py \\
    --protein_pocket_csv {out_csv_file} \\
    --embeddings_dir {full_protein_esm_dir} \\
    --pocket_emb_save_dir {pocket_emb_dir}

python {surfdock_dir}/datasets/esm_pocket_embeddings_to_pt.py \\
    --esm_embeddings_path {pocket_emb_dir} \\
    --output_path {pocket_emb_pt}

echo "✓ ESM embeddings generated"
echo ""

echo "Step 4: Running Docking"

cd {surfdock_dir}/bash_scripts/test_scripts

accelerate launch \\
    --num_processes 1 \\
    --main_process_port {port} \\
    {surfdock_dir}/inference_accelerate.py \\
    --data_csv {out_csv_file} \\
    --model_dir {diffusion_model} \\
    --ckpt best_ema_inference_epoch_model.pt \\
    --confidence_model_dir {confidence_model} \\
    --confidence_ckpt best_model.pt \\
    --save_docking_result \\
    --mdn_dist_threshold_test 3.0 \\
    --esm_embeddings_path {pocket_emb_pt} \\
    --run_name SurfDock_refinement \\
    --project SurfDock_refinement \\
    --out_dir {docking_dir} \\
    --batch_size 400 \\
    --batch_size_molecule 10 \\
    --samples_per_complex {self.n_poses} \\
    --save_docking_result_number {self.n_poses} \\
    --inference_steps 20 \\
    --head_index 0 \\
    --tail_index 10000 \\
    --inference_mode Screen

echo "✓ Docking completed"
echo ""

echo "Step 5: Rescoring Poses"

python {surfdock_dir}/inference_utils/construct_csv_input.py \\
    --data_dir {self.data_dir} \\
    --surface_out_dir {surface_dir} \\
    --output_csv_file {score_csv_file} \\
    --Screen_ligand_library_file {ligand_input} \\
    --is_docking_result_dir \\
    --docking_result_dir {docking_dir}

accelerate launch \\
    --num_processes 1 \\
    --main_process_port {port} \\
    {surfdock_dir}/evaluate_score_in_place.py \\
    --data_csv {score_csv_file} \\
    --confidence_model_dir {screen_model} \\
    --confidence_ckpt best_model.pt \\
    --model_version version6 \\
    --mdn_dist_threshold_test 3.0 \\
    --esm_embeddings_path {pocket_emb_pt} \\
    --run_name SurfDock_scoring \\
    --project SurfDock_scoring \\
    --out_dir {docking_dir} \\
    --batch_size 40

echo "✓ Rescoring completed"
echo ""

echo "============================================"
echo "Pipeline Completed!"
echo "============================================"
echo "Results: {docking_dir}"

find {docking_dir} -name "*.sdf" | head -5
"""

        script_path.write_text(script_content)
        script_path.chmod(0o755)

        logger.info(f"  ✓ Generated script: {script_path}")

        return script_path

    def _execute_surfdock(self, script_path: Path):
        """Execute SurfDock refinement script"""

        try:
            result = subprocess.run(
                ['bash', str(script_path)],
                capture_output=True,
                text=True,
                timeout=7200,  # 2 hour timeout
                cwd=str(self.output_dir)
            )

            if result.returncode != 0:
                logger.error("SurfDock execution failed!")
                logger.error("STDERR:")
                for line in result.stderr.split('\n')[-50:]:  # Last 50 lines
                    if line.strip():
                        logger.error(f"  {line}")
                raise RuntimeError(f"SurfDock failed with exit code {result.returncode}")

            logger.info("  ✓ SurfDock execution completed successfully")

        except subprocess.TimeoutExpired:
            logger.error("SurfDock execution timed out (2 hours)")
            raise
        except Exception as e:
            logger.error(f"SurfDock execution failed: {e}")
            raise

    def _select_best_pose(
        self, docking_dir: Path, receptor_pdb: Path
    ) -> Path:
        """Parse SurfDock results and select best pose based on confidence"""

        # Find all SDF files in docking results
        sdf_files = list(docking_dir.glob("**/*.sdf"))

        if not sdf_files:
            raise ValueError("No SDF output files found from SurfDock")

        logger.info(f"  Found {len(sdf_files)} refined poses")

        # Parse poses and extract confidence scores
        poses = []
        for sdf_file in sdf_files:
            try:
                suppl = Chem.SDMolSupplier(str(sdf_file), removeHs=False)
                for mol_idx, mol in enumerate(suppl):
                    if mol is None:
                        continue

                    # Extract confidence score from SDF properties
                    confidence = None
                    if mol.HasProp('confidence'):
                        confidence = float(mol.GetProp('confidence'))
                    elif mol.HasProp('score'):
                        confidence = float(mol.GetProp('score'))
                    else:
                        # Use file-based ranking if no property
                        confidence = 1.0 / (len(poses) + 1)

                    poses.append({
                        'file': sdf_file,
                        'mol_idx': mol_idx,
                        'confidence': confidence,
                        'mol': mol
                    })

            except Exception as e:
                logger.warning(f"  ⚠ Failed to parse {sdf_file}: {e}")
                continue

        if not poses:
            raise ValueError("No valid poses found in SurfDock output")

        # Sort by confidence (higher is better)
        poses.sort(key=lambda x: x['confidence'], reverse=True)

        best_pose = poses[0]
        logger.info(f"  Best pose confidence: {best_pose['confidence']:.4f}")
        logger.info(f"  Source: {best_pose['file']}")

        # Save best ligand pose
        self.results_dir.mkdir(parents=True, exist_ok=True)
        best_ligand_sdf = self.results_dir / "BEST_ligand_refined.sdf"

        writer = Chem.SDWriter(str(best_ligand_sdf))
        writer.write(best_pose['mol'])
        writer.close()

        logger.info(f"  ✓ Saved best ligand: {best_ligand_sdf}")

        # Convert ligand to PDB for complex assembly
        best_ligand_pdb = self.results_dir / "BEST_ligand_refined.pdb"
        subprocess.run(
            [
                "obabel",
                str(best_ligand_sdf),
                "-O",
                str(best_ligand_pdb)
            ],
            check=True,
            capture_output=True
        )

        # Create final complex (receptor + refined ligand)
        best_complex = self.results_dir / "BEST_refined_complex.pdb"
        self._combine_complex(receptor_pdb, best_ligand_pdb, best_complex)

        # Save refinement metadata
        metadata = {
            'input_complex': str(self.input_complex),
            'best_pose_confidence': float(best_pose['confidence']),
            'n_poses_generated': len(poses),
            'source_file': str(best_pose['file']),
            'output_complex': str(best_complex)
        }

        metadata_file = self.results_dir / "refinement_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"  ✓ Saved metadata: {metadata_file}")

        return best_complex

    def _combine_complex(
        self, receptor_pdb: Path, ligand_pdb: Path, output_pdb: Path
    ):
        """Combine receptor and ligand into single complex PDB"""

        # Load receptor
        u_receptor = mda.Universe(str(receptor_pdb))

        # Load ligand
        u_ligand = mda.Universe(str(ligand_pdb))

        # Merge universes
        u_complex = mda.Merge(u_receptor.atoms, u_ligand.atoms)

        # Write combined complex
        u_complex.atoms.write(str(output_pdb))

        logger.info(f"  ✓ Created complex: {output_pdb}")


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4: SurfDock Ligand Position Refinement",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--input',
        type=Path,
        required=True,
        help='Input protein-ligand complex PDB (from Phase 3)'
    )

    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Output directory for refined structures'
    )

    parser.add_argument(
        '--ligand-resname',
        type=str,
        default='UNL',
        help='Ligand residue name in input PDB (default: UNL)'
    )

    parser.add_argument(
        '--n-poses',
        type=int,
        default=10,
        help='Number of refined poses to generate (default: 10)'
    )

    parser.add_argument(
        '--surfdock-dir',
        type=Path,
        default=Path('/workspace/utils/SurfDock_fixed'),
        help='SurfDock installation directory'
    )

    parser.add_argument(
        '--surfdock-env',
        type=str,
        default='SurfDock',
        help='Conda environment name for SurfDock'
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.input.exists():
        logger.error(f"Input complex not found: {args.input}")
        sys.exit(1)

    if not args.surfdock_dir.exists():
        logger.error(f"SurfDock directory not found: {args.surfdock_dir}")
        sys.exit(1)

    # Run refinement
    try:
        refiner = SurfDockRefinement(
            input_complex=args.input,
            output_dir=args.output,
            ligand_resname=args.ligand_resname,
            n_poses=args.n_poses,
            surfdock_dir=args.surfdock_dir,
            surfdock_env=args.surfdock_env
        )

        best_complex = refiner.run()

        logger.info("")
        logger.info("="*80)
        logger.info("SUCCESS!")
        logger.info("="*80)
        logger.info(f"Best refined complex: {best_complex}")
        logger.info("")

    except Exception as e:
        logger.error("")
        logger.error("="*80)
        logger.error("REFINEMENT FAILED")
        logger.error("="*80)
        logger.error(f"Error: {e}")
        logger.error("")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
