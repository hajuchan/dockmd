#!/bin/bash

# 재배치 후 경로 기준점 (insilico 패키지 루트의 부모)
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# =============================================================================
# Holo Pipeline Runner (Native Pose Preservation Strategy)
#
# This script runs the multi-model holo prediction pipeline with:
# - Boltz-2 (conda env: torch)
# - Chai-1 (conda env: torch)
# - RoseTTAFold-AA (conda env: RFAA) - optional, requires weights
# - AlphaFold3 (optional, requires --skip-af3 flag to skip)
#
# Pipeline Phases:
# - Phase 1: Cofolding Ensemble (Boltz-2, Chai-1, RFAA, AF3)
# - Phase 2: Native Pose Extraction & Evaluation (from ORIGINAL models)
# - Phase 3: Quality Assessment & Structure Fixing (pLDDT, PDBFixer, Disulfides)
# - Phase 4: AIMNet2 QM Refinement (mini-pilot fmax selection, GBSA ε=20, n=5)
# - [Manual]: CHARMM-GUI Membrane Insertion
# - Phase 5: Short Membrane MD (10-20 ns, system stabilization)
# - Phase 6: REST2 REMD Conformational Sampling (enhanced sampling)
#
# Strategy:
#   Cofolding → Fix → AIMNet2 → CHARMM-GUI → Short MD (10-20 ns) → REST2/REMD
#
#   References for Short MD duration:
#   - GPCR-ModSim (NAR 2016): 5 ns stepwise + 5 ns unrestrained equilibration
#   - CHARMM-GUI Enhanced Sampler (Protein Science 2022): 11.25 ns 6-step protocol
#   - Frontiers Mol Biosci 2022 (gREST/REUS): 1.05 ns equilibration before REMD
#   - JCTC 2019 (TIES-PM/REST2): 2 ns equilibration + 4-20 ns production
#   - PLoS Comp Biol 2021: 10 ns minimum for GPCR virtual screening
#
# Usage:
#   ./run_holo_pipeline.sh <sequence.fasta> <ligand_smiles> [OPTIONS]
#
# Example:
# OR51E2 (basic):
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/OR51E2/OR51E2.fasta \
#     "CCC(=O)O" \
#     --use-smart-residue-selection
#
# OR51E2 (with full Gαβγ heterotrimer + Nb35):
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/OR51E2/OR51E2.fasta \
#     "CCC(=O)O" \
#     --g-alpha /workspace/datasets/standard_sequences/miniGs399.fasta \
#     --g-beta /workspace/datasets/standard_sequences/Gb1_GNB1.fasta \
#     --g-gamma /workspace/datasets/standard_sequences/Gg2_GNG2.fasta \
#     --nb35 /workspace/datasets/standard_sequences/nb35_standard.fasta \
#     --use-smart-residue-selection
#
# OR51E2 (legacy: mini-Gαs only):
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/OR51E2/OR51E2.fasta \
#     "CCC(=O)O" \
#     --g-alpha /workspace/datasets/standard_sequences/miniGs399.fasta \
#     --use-smart-residue-selection
#
# OR51E2 (resume with CHARMM-GUI):
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/OR51E2/OR51E2.fasta \
#     "CCC(=O)O" \
#     --skip-af3 \
#     --skip-phase123 \
#     --skip-phase5 \
#     --charmm-dir /workspace/datasets/OR51E2/charmm-gui-6666894720/gromacs \
#     --remd-ns 50 \
#     --gpu-id 0

# CHARMM-GUI membrane insertion 후 실행 (peptide)
#  /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/CXCR7/mouse_CXCR7/peptide_MGVKFFTLSTRFFPS/receptor.fasta \
#     "" \
#     --peptide "MGVKFFTLSTRFFPS" \
#     --skip-phase123 \
#     --charmm-dir /workspace/datasets/CXCR7/mouse_CXCR7/peptide_MGVKFFTLSTRFFPS/charmm-gui-6942363347/gromacs \
#     --short-md-ns 20 \
#     --remd-ns 50 \
#     --n-replicas 12 \
#     --gpu-id 0

# OR52cs
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/OR52cs/OR52cs.fasta \
#     "CCCCCCCC(=O)O" \
#     --g-alpha /workspace/datasets/standard_sequences/miniGs399.fasta \
#     --use-smart-residue-selection

# OR1cs
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/consOR1/consOR1.fasta \
#      "CC(C)C1CCC(C)CC1O" \
#     --g-alpha /workspace/datasets/standard_sequences/miniGs399.fasta \
#     --use-smart-residue-selection

# OR2cs
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/consOR2/consOR2.fasta \
#     "CC(=C)C1CC=C(C)C(=O)C1" \
#     --g-alpha /workspace/datasets/standard_sequences/miniGs399.fasta \
#     --use-smart-residue-selection

# OR4cs
# /workspace/code/holo_alternative/run_holo_pipeline.sh \
#     /workspace/datasets/consOR4/consOR4.fasta \
#     "CC1=NCCS1" \
#     --g-alpha /workspace/datasets/standard_sequences/miniGs399.fasta \
#     --use-smart-residue-selection

#=============================================================================

set -e

# Check arguments
if [ $# -lt 2 ]; then
    echo "Usage: $0 <sequence.fasta> \"<ligand_smiles>\" [OPTIONS]"
    echo ""
    echo "Note: For peptide ligands, use --peptide instead of ligand_smiles:"
    echo "  $0 <receptor.fasta> \"\" --peptide \"PEPTIDESEQUENCE\""
    echo ""
    echo "Options:"
    echo "  --peptide <seq>         Peptide ligand sequence (replaces SMILES for peptide mode)"
    echo "  --pdb-id <id>           PDB ID for GPCRdb API (e.g., 8f76 for OR51E2)"
    echo ""
    echo "  G-protein heterotrimer (Gαβγ + Nb35):"
    echo "  --g-alpha <path>        Gα subunit (miniGs399) FASTA"
    echo "  --g-beta <path>         Gβ subunit (Gb1/GNB1) FASTA"
    echo "  --g-gamma <path>        Gγ subunit (Gg2/GNG2) FASTA"
    echo "  --nb35 <path>           Nb35 nanobody FASTA"
    echo ""
    echo "  Legacy mode (mini-Gαs only):"
    echo "  --mini-gas <path>       mini-Gαs sequence FASTA (legacy)"
    echo ""
    echo "  --skip-af3              Skip AlphaFold3 prediction"
    echo "  --skip-phase123         Skip Phase 1-3 (use existing structure)"
    echo "  --skip-phase4           Skip Phase 4 (AIMNet2 QM refinement)"
    echo "  --skip-phase5           Skip Phase 5 (membrane equilibration)"
    echo "  --skip-phase6           Skip Phase 6 (REST2 REMD)"
    echo "  --skip-phase56          Skip Phase 5-6 (MD, REMD)"
    echo "  --skip-membrane         Skip CHARMM-GUI membrane insertion prompt"
    echo "  --charmm-dir <path>     Path to CHARMM-GUI gromacs directory (for Phase 5)"
    echo "  --short-md-ns <ns>      Short MD time before REMD (default: 20 ns, recommended: 10-20 ns)"
    echo "  --remd-ns <ns>          REMD simulation time per replica (default: 50 ns)"
    echo "  --n-replicas <n>        Number of REMD replicas (default: 12)"
    echo "  --ligand-itp <path>     Path to ligand ITP file (GROMACS topology)"
    echo "  --ligand-prm <path>     Path to ligand PRM file (CHARMM parameters)"
    echo "  --gpu-id <id>           GPU ID for GROMACS (e.g., 0 or 0,1)"
    echo ""
    echo "Examples:"
    echo "  # Initial run (receptor only)"
    echo "  ./run_holo_pipeline.sh /workspace/datasets/OR51E2/OR51E2.fasta \"CCC(=O)O\" --skip-af3"
    echo ""
    echo "  # Heterotrimer run (receptor + Gαβγ + Nb35)"
    echo "  ./run_holo_pipeline.sh /workspace/datasets/OR51E2/OR51E2.fasta \"CCC(=O)O\" \\"
    echo "      --g-alpha /workspace/datasets/standard_sequences/miniGs399.fasta \\"
    echo "      --g-beta /workspace/datasets/standard_sequences/Gb1_GNB1.fasta \\"
    echo "      --g-gamma /workspace/datasets/standard_sequences/Gg2_GNG2.fasta \\"
    echo "      --nb35 /workspace/datasets/standard_sequences/nb35_standard.fasta --skip-af3"
    echo ""
    echo "  # Resume with CHARMM-GUI membrane system (Option 2: Short MD → REMD → AIMNet2)"
    echo "  ./run_holo_pipeline.sh /workspace/datasets/OR51E2/OR51E2.fasta \"CCC(=O)O\" \\"
    echo "      --skip-phase123 \\"
    echo "      --charmm-dir /path/to/charmm-gui/gromacs \\"
    echo "      --short-md-ns 20 --remd-ns 50 --gpu-id 0 \\"
    echo "      --ligand-itp /path/to/ligand.itp --ligand-prm /path/to/ligand.prm"
    echo ""
    echo "  # Skip membrane insertion (for non-membrane proteins)"
    echo "  ./run_holo_pipeline.sh /workspace/datasets/OR51E2/OR51E2.fasta \"CCC(=O)O\" --skip-af3 --skip-membrane"
    echo ""
    echo "  # Skip REMD, only run Short MD → AIMNet2"
    echo "  ./run_holo_pipeline.sh /workspace/datasets/OR51E2/OR51E2.fasta \"CCC(=O)O\" \\"
    echo "      --skip-phase123 --skip-phase6 \\"
    echo "      --charmm-dir /path/to/charmm-gui/gromacs \\"
    echo "      --short-md-ns 20 --gpu-id 0"
    echo ""
    echo "  # Peptide ligand mode (protein-peptide binding prediction)"
    echo "  ./run_holo_pipeline.sh /workspace/datasets/receptor.fasta \"\" \\"
    echo "      --peptide \"ACDEFGHIKLMNPQRSTVWY\" --skip-af3"
    exit 1
fi

SEQUENCE_FASTA="$1"
LIGAND_SMILES="$2"
PEPTIDE=""        # Peptide ligand sequence (for protein-peptide mode)
PDB_ID=""         # PDB ID for GPCRdb API (e.g., 8f76)
# G-protein heterotrimer (new mode)
G_ALPHA=""
G_BETA=""
G_GAMMA=""
NB35=""
# Legacy mode
MINI_GAS=""
SKIP_AF3=""
SKIP_BOLTZ2=""
SKIP_CHAI1=""
SKIP_RFAA=""
SKIP_PHASE123=""
SKIP_PHASE4=""
SKIP_PHASE5=""
SKIP_PHASE6=""
SKIP_PHASE56=""
SKIP_PHASE234567=""
SKIP_MEMBRANE=""
CHARMM_DIR=""
SHORT_MD_NS="20"  # Default: 20 ns short MD before REMD (literature: 10-20 ns)
REMD_NS="50"      # Default: 50 ns per replica
N_REPLICAS="12"   # Default: 12 replicas
GPU_ID=""
LIGAND_ITP=""
LIGAND_PRM=""
USE_SMART_RESIDUE=""

# Parse optional flags
i=1
for arg in "$@"; do
    i=$((i+1))
    if [ "$arg" == "--peptide" ]; then
        PEPTIDE="${!i}"
    elif [ "$arg" == "--pdb-id" ]; then
        PDB_ID="${!i}"
    # G-protein heterotrimer (new mode)
    elif [ "$arg" == "--g-alpha" ]; then
        G_ALPHA="${!i}"
    elif [ "$arg" == "--g-beta" ]; then
        G_BETA="${!i}"
    elif [ "$arg" == "--g-gamma" ]; then
        G_GAMMA="${!i}"
    elif [ "$arg" == "--nb35" ]; then
        NB35="${!i}"
    # Legacy mode
    elif [ "$arg" == "--mini-gas" ]; then
        MINI_GAS="${!i}"
    elif [ "$arg" == "--skip-af3" ]; then
        SKIP_AF3="--skip-af3"
    elif [ "$arg" == "--skip-boltz2" ]; then
        SKIP_BOLTZ2="--skip-boltz2"
    elif [ "$arg" == "--skip-chai1" ]; then
        SKIP_CHAI1="--skip-chai1"
    elif [ "$arg" == "--skip-rfaa" ]; then
        SKIP_RFAA="--skip-rfaa"
    elif [ "$arg" == "--skip-phase123" ]; then
        SKIP_PHASE123="true"
    elif [ "$arg" == "--skip-phase234567" ]; then
        SKIP_PHASE234567="true"
    elif [ "$arg" == "--skip-phase4" ]; then
        SKIP_PHASE4="true"
    elif [ "$arg" == "--skip-phase5" ]; then
        SKIP_PHASE5="true"
    elif [ "$arg" == "--skip-phase6" ]; then
        SKIP_PHASE6="true"
    elif [ "$arg" == "--skip-phase56" ]; then
        SKIP_PHASE56="true"
    elif [ "$arg" == "--skip-membrane" ]; then
        SKIP_MEMBRANE="true"
    elif [ "$arg" == "--output-dir" ]; then
        OUTPUT_DIR="${!i}"
    elif [ "$arg" == "--charmm-dir" ]; then
        CHARMM_DIR="${!i}"
    elif [ "$arg" == "--short-md-ns" ]; then
        SHORT_MD_NS="${!i}"
    elif [ "$arg" == "--remd-ns" ]; then
        REMD_NS="${!i}"
    elif [ "$arg" == "--n-replicas" ]; then
        N_REPLICAS="${!i}"
    elif [ "$arg" == "--gpu-id" ]; then
        GPU_ID="${!i}"
    elif [ "$arg" == "--ligand-itp" ]; then
        LIGAND_ITP="${!i}"
    elif [ "$arg" == "--ligand-prm" ]; then
        LIGAND_PRM="${!i}"
    elif [ "$arg" == "--use-smart-residue-selection" ]; then
        USE_SMART_RESIDUE="--use-smart-residue-selection"
    fi
done

# Get directory from sequence file and set default output dir if not specified
SEQ_DIR=$(dirname "$SEQUENCE_FASTA")
if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR="${SEQ_DIR}/holo_output"
fi

echo "============================================================"
echo "Holo Pipeline (Multimer Support)"
echo "============================================================"
echo "Receptor: $SEQUENCE_FASTA"
if [ -n "$PEPTIDE" ]; then
    echo "Peptide Ligand: $PEPTIDE"
    echo "Mode: Protein-Peptide Binding Prediction"
else
    echo "Ligand: $LIGAND_SMILES"
    echo "Mode: Protein-Small Molecule Binding Prediction"
fi
if [ -n "$MINI_GAS" ]; then
    echo "mini-Gαs: $MINI_GAS"
fi
if [ -n "$NB35" ]; then
    echo "Nb35: $NB35"
fi
echo "Output: $OUTPUT_DIR"
echo "Skip AF3: ${SKIP_AF3:-No}"
echo "Binding Pocket-Aware: Yes (default)"
echo ""

# Activate torch environment (Boltz-2, Chai-1)
echo "Activating torch environment..."

# Check if skipping Phase 1-3 (using existing structure)
if [ "$SKIP_PHASE123" == "true" ]; then
    echo "============================================================"
    echo "Skipping Phase 1-3 (using existing structure)"
    echo "============================================================"

    # Check if CHARMM-GUI directory was provided
    if [ -n "$CHARMM_DIR" ]; then
        # Use CHARMM-GUI step5_input.gro
        CHARMM_GRO="${CHARMM_DIR}/step5_input.gro"

        if [ ! -f "$CHARMM_GRO" ]; then
            echo "ERROR: CHARMM-GUI structure not found: $CHARMM_GRO"
            echo "Expected file: ${CHARMM_DIR}/step5_input.gro"
            exit 1
        fi

        echo "Using CHARMM-GUI structure: $CHARMM_GRO"
        BEST_PDB="$CHARMM_GRO"

        # Copy to expected location
        mkdir -p "${OUTPUT_DIR}/charmm_gui"
        cp "$CHARMM_GRO" "${OUTPUT_DIR}/charmm_gui/step5_input.gro"
        echo "Copied to: ${OUTPUT_DIR}/charmm_gui/step5_input.gro"
    else
        # Use existing structure from Phase 3
        BEST_PDB="${OUTPUT_DIR}/phase3_structure_fix/BEST_fixed.pdb"

        if [ ! -f "$BEST_PDB" ]; then
            echo "ERROR: Expected structure not found: $BEST_PDB"
            echo "Please run Phase 1-3 first without --skip-phase123"
            echo "Or provide CHARMM-GUI directory with --charmm-dir"
            exit 1
        fi

        echo "Using existing structure: $BEST_PDB"
    fi

    echo ""

    # Load Phase 2 results if available
    PHASE2_DIR="${OUTPUT_DIR}/phase2_native_pose"
    if [ -f "${PHASE2_DIR}/native_poses.json" ]; then
        NATIVE_POSES_JSON="${PHASE2_DIR}/native_poses.json"
        BEST_NATIVE_PDB="${PHASE2_DIR}/BEST_native_pose.pdb"
        echo "Loaded Phase 2 results: ${PHASE2_DIR}/native_poses.json"
    else
        NATIVE_POSES_JSON=""
        BEST_NATIVE_PDB=""
    fi

else
    # Run Phase 1: Multi-model Cofolding (with multimer support)
    echo "============================================================"
    echo "Phase 1: Multi-model Cofolding"
    if [ -n "$PEPTIDE" ]; then
        echo "  Mode: Protein-Peptide Cofolding"
    elif [ -n "$G_ALPHA" ] || [ -n "$G_BETA" ] || [ -n "$G_GAMMA" ]; then
        echo "  Mode: Heterotrimeric G-protein (Gαβγ + Nb35)"
    elif [ -n "$MINI_GAS" ] || [ -n "$NB35" ]; then
        echo "  Mode: Legacy Multimer (mini-Gαs + Nb35)"
    else
        echo "  Mode: Receptor-Ligand Prediction"
    fi
    echo "============================================================"

    # Build Phase 1 command
    PHASE1_CMD="python3 "${REPO_DIR}"/insilico/structure/cofold.py \
        --sequence \"$SEQUENCE_FASTA\" \
        --ligand \"$LIGAND_SMILES\" \
        --output-dir \"${OUTPUT_DIR}/phase1_cofolding\" \
        --binding-aware \
        $SKIP_AF3 \
        $SKIP_BOLTZ2 \
        $SKIP_CHAI1 \
        $SKIP_RFAA \
        $USE_SMART_RESIDUE"

    # Add peptide if provided (protein-peptide mode)
    if [ -n "$PEPTIDE" ]; then
        PHASE1_CMD="$PHASE1_CMD --peptide \"$PEPTIDE\""
        echo "  Peptide ligand: $PEPTIDE"
    fi

    # Add PDB ID if provided (for GPCRdb API)
    if [ -n "$PDB_ID" ]; then
        PHASE1_CMD="$PHASE1_CMD --pdb-id \"$PDB_ID\""
        echo "  PDB ID (GPCRdb): $PDB_ID"
    fi

    # G-protein heterotrimer mode (new)
    if [ -n "$G_ALPHA" ]; then
        if [ ! -f "$G_ALPHA" ]; then
            echo "ERROR: Gα FASTA not found: $G_ALPHA"
            exit 1
        fi
        PHASE1_CMD="$PHASE1_CMD --g-alpha \"$G_ALPHA\""
        echo "  Gα (mini-Gs): $G_ALPHA"
    fi

    if [ -n "$G_BETA" ]; then
        if [ ! -f "$G_BETA" ]; then
            echo "ERROR: Gβ FASTA not found: $G_BETA"
            exit 1
        fi
        PHASE1_CMD="$PHASE1_CMD --g-beta \"$G_BETA\""
        echo "  Gβ (GNB1): $G_BETA"
    fi

    if [ -n "$G_GAMMA" ]; then
        if [ ! -f "$G_GAMMA" ]; then
            echo "ERROR: Gγ FASTA not found: $G_GAMMA"
            exit 1
        fi
        PHASE1_CMD="$PHASE1_CMD --g-gamma \"$G_GAMMA\""
        echo "  Gγ (GNG2): $G_GAMMA"
    fi

    # Add Nb35 if provided
    if [ -n "$NB35" ]; then
        if [ ! -f "$NB35" ]; then
            echo "ERROR: Nb35 FASTA not found: $NB35"
            exit 1
        fi
        PHASE1_CMD="$PHASE1_CMD --nb35 \"$NB35\""
        echo "  Nb35: $NB35"
    fi

    # Legacy mode: mini-Gαs only
    if [ -n "$MINI_GAS" ]; then
        if [ ! -f "$MINI_GAS" ]; then
            echo "ERROR: mini-Gαs FASTA not found: $MINI_GAS"
            exit 1
        fi
        PHASE1_CMD="$PHASE1_CMD --mini-gas \"$MINI_GAS\""
        echo "  mini-Gαs (legacy): $MINI_GAS"
    fi

    echo ""
    eval $PHASE1_CMD

    if [ $? -ne 0 ]; then
        echo "ERROR: Phase 1 failed"
        exit 1
    fi

    BEST_PDB="${OUTPUT_DIR}/phase1_cofolding/BEST_ensemble.pdb"

    if [ ! -f "$BEST_PDB" ]; then
        echo "ERROR: Best ensemble PDB not found"
        exit 1
    fi

    echo ""
    echo "============================================================"
    echo "Phase 1 Complete!"
    echo "============================================================"
    echo "Best ensemble: $BEST_PDB"
    if [ -n "$G_ALPHA" ] || [ -n "$G_BETA" ] || [ -n "$G_GAMMA" ]; then
        echo "  Note: Chimera includes receptor + Gα + Gβ + Gγ + Nb35"
        echo "  Each region selected from best pLDDT model"
    elif [ -n "$MINI_GAS" ] || [ -n "$NB35" ]; then
        echo "  Note: Chimera includes receptor + mini-Gαs + Nb35"
        echo "  Each region selected from best pLDDT model"
    fi
    echo ""

    # Check if Phase 2-7 should be skipped (Phase 1 only mode)
    if [ "$SKIP_PHASE234567" == "true" ]; then
        echo "============================================================"
        echo "Phase 1 Complete! (Phase 2-7 skipped)"
        echo "============================================================"
        echo "Best ensemble: $BEST_PDB"
        echo ""
        exit 0
    fi

    # Check if Phase 5-6 should be skipped
    if [ "$SKIP_PHASE56" == "true" ]; then
        echo "Phase 5-6 skipped (--skip-phase56 flag)"
        echo ""
        echo "============================================================"
        echo "Pipeline Complete!"
        echo "============================================================"
        echo "Final structure: $BEST_PDB"
        echo ""
        exit 0
    fi

    # Run Phase 2: Native Pose Extraction & Evaluation
    echo "============================================================"
    echo "Phase 2: Native Pose Extraction & Evaluation"
    echo "============================================================"
    echo "  Extract native ligand poses from ORIGINAL cofolding models"
    echo "  Evaluate geometry quality and select best pose"
    echo "  Rationale: Extract from original structures before any fixing"
    echo ""

    PHASE2_DIR="${OUTPUT_DIR}/phase2_native_pose"

    # Build Phase 2 command
    PHASE2_CMD="python3 "${REPO_DIR}"/insilico/structure/pose_select.py \
        --cofold-dir \"${OUTPUT_DIR}/phase1_cofolding\" \
        --output-dir \"$PHASE2_DIR\""

    # Add peptide chain if in peptide mode
    if [ -n "$PEPTIDE" ]; then
        PHASE2_CMD="$PHASE2_CMD --peptide-chain B"
        echo "  Peptide mode: treating chain B as peptide ligand"
    fi

    # Pass consensus protein PDB for merging with best ligand
    CONSENSUS_PDB="${OUTPUT_DIR}/phase1_cofolding/BEST_ensemble.pdb"
    if [ -f "$CONSENSUS_PDB" ]; then
        PHASE2_CMD="$PHASE2_CMD --protein-pdb \"$CONSENSUS_PDB\""
        echo "  Using consensus protein from Phase 1: $CONSENSUS_PDB"
    fi

    eval $PHASE2_CMD

    if [ $? -eq 0 ] && [ -f "${PHASE2_DIR}/native_poses.json" ]; then
        echo "Phase 2 complete: ${PHASE2_DIR}/native_poses.json"
        NATIVE_POSES_JSON="${PHASE2_DIR}/native_poses.json"
        BEST_NATIVE_PDB="${PHASE2_DIR}/BEST_native_pose.pdb"
        # Update BEST_PDB to the selected native pose
        BEST_PDB="$BEST_NATIVE_PDB"
    else
        echo "Phase 2 skipped or failed (continuing with ensemble)"
        NATIVE_POSES_JSON=""
        BEST_NATIVE_PDB=""
    fi

    echo ""

    # Run Phase 3: Quality Assessment & Structure Fixing
    echo "============================================================"
    echo "Phase 3: Quality Assessment & Structure Fixing"
    echo "============================================================"
    echo "  Quality: pLDDT analysis, low-confidence region detection"
    echo "  Fixing: PDBFixer (missing atoms, hydrogens, nonstandard residues)"
    echo "  Validation: Disulfide bond detection and marking"
    echo "  Input: Best native pose from Phase 2"
    echo ""

    PHASE3_DIR="${OUTPUT_DIR}/phase3_structure_fix"
    python3 "${REPO_DIR}"/insilico/structure/fix.py \
        --input-pdb "$BEST_PDB" \
        --output-dir "$PHASE3_DIR" \
        --ph 7.4

    if [ $? -eq 0 ] && [ -f "${PHASE3_DIR}/BEST_fixed.pdb" ]; then
        echo "Phase 3 complete: ${PHASE3_DIR}/BEST_fixed.pdb"
        BEST_PDB="${PHASE3_DIR}/BEST_fixed.pdb"
    else
        echo "Phase 3 skipped or failed (continuing with Phase 2 output)"
    fi

    echo ""

fi

# ==========================================================================
# Phase 4: AIMNet2 QM Refinement (pocket sidechain + ligand, GBSA ε=20)
# ==========================================================================
# Quantum-level refinement of binding pocket after structure fixing
# Optimizes pocket sidechains + ligand using AIMNet2 MLIP with GBSA solvation
# Dielectric ε=20 tuned for GPCR transmembrane binding pocket environment

if [ "$SKIP_PHASE4" != "true" ]; then
    echo "============================================================"
    echo "Phase 4: AIMNet2 QM Refinement (Mini-Pilot Workflow)"
    echo "============================================================"
    echo "  Strategy: Auto-detect optimal fmax via 2-point mini-pilot"
    echo "    1. Pilot: fmax=0.5 vs fmax=3.0 (1 trial each, ~10 min)"
    echo "    2. Displacement ratio analysis → select optimal fmax"
    echo "       ratio < 0.4 → GENTLE (fmax=3.0, near-optimal structure)"
    echo "       ratio >= 0.4 → AGGRESSIVE (fmax=0.5, needs correction)"
    echo "    3. Final refinement with selected fmax (n_trials=5, ~25 min)"
    echo "    4. GBSA implicit solvation (OBC2, ε=20 for GPCR TM pocket)"
    echo ""

    PHASE4_DIR="${OUTPUT_DIR}/phase4_aimnet2"
    mkdir -p "$PHASE4_DIR"

    AIMNET_INPUT="$BEST_PDB"

    # If input is a membrane system, extract protein-ligand complex
    if [[ "$BEST_PDB" == *.gro ]]; then
        TEMP_COMPLEX="${PHASE4_DIR}/protein_ligand_input.pdb"
        python3 "${REPO_DIR}"/insilico/structure/extract.py \
            --input "$BEST_PDB" \
            --output "$TEMP_COMPLEX" 2>/dev/null
        if [ -f "$TEMP_COMPLEX" ]; then
            AIMNET_INPUT="$TEMP_COMPLEX"
        fi
    fi

    echo "  Input: $AIMNET_INPUT"
    echo ""

    python3 "${REPO_DIR}"/insilico/structure/refine_mlip.py \
        --input-pdb "$AIMNET_INPUT" \
        --output-dir "$PHASE4_DIR" \
        --constrain-mode pocket_sidechain \
        --mini-pilot \
        --n-trials 5 \
        --max-steps 500 \
        --solvent \
        --solvent-dielectric 20

    if [ $? -eq 0 ] && [ -f "${PHASE4_DIR}/BEST_full_aimnet2.pdb" ]; then
        echo "Phase 4 complete: ${PHASE4_DIR}/BEST_full_aimnet2.pdb"
        BEST_PDB="${PHASE4_DIR}/BEST_full_aimnet2.pdb"

        # Show mini-pilot result if available
        if [ -f "${PHASE4_DIR}/mini_pilot_summary.json" ]; then
            echo "  Mini-pilot: $(python3 -c "
import json
with open('${PHASE4_DIR}/mini_pilot_summary.json') as f:
    d = json.load(f)
r = d.get('displacement_ratio')
f = d.get('winner_fmax')
print(f'ratio={r:.2f} → fmax={f}' if r else f'fmax={f} (fallback)')
" 2>/dev/null || echo "see mini_pilot_summary.json")"
        fi
    else
        echo "Phase 4 failed (continuing with Phase 3 output)"
    fi

    echo ""
else
    echo "============================================================"
    echo "Phase 4: AIMNet2 QM Refinement SKIPPED (--skip-phase4)"
    echo "============================================================"
    echo "  Using structure from Phase 3 without QM refinement"
    echo ""
fi

echo ""

# Membrane insertion prompt (if not skipped and no CHARMM-GUI dir provided)
if [ "$SKIP_MEMBRANE" != "true" ] && [ -z "$CHARMM_DIR" ]; then
    echo "============================================================"
    echo "⚠️  MANUAL STEP: CHARMM-GUI Membrane Insertion"
    echo "============================================================"
    echo "For GPCR structures, membrane insertion is CRITICAL before"
    echo "continuing with MD equilibration."
    echo ""
    echo "Structure for membrane insertion (Rosetta-relaxed):"
    echo "  ${BEST_PDB}"
    echo ""
    echo "Instructions:"
    echo "  1. Go to CHARMM-GUI Membrane Builder:"
    echo "     https://www.charmm-gui.org/?doc=input/membrane"
    echo ""
    echo "  2. Upload Rosetta-relaxed structure (includes native ligand pose):"
    echo "     ${BEST_PDB}"
    echo ""
    echo "  3. Select membrane type (e.g., POPC for GPCR)"
    echo ""
    echo "  4. Download GROMACS files"
    echo ""
    echo "  5. Re-run pipeline with CHARMM-GUI output:"
    echo "     ./run_holo_pipeline.sh \\"
    echo "         $SEQUENCE_FASTA \\"
    echo "         \"$LIGAND_SMILES\" \\"
    echo "         --skip-phase123 \\"
    echo "         --charmm-dir /path/to/charmm-gui/gromacs \\"
    echo "         --production-ns 100 --gpu-id 0"
    echo ""
    echo "============================================================"
    echo "Pipeline Paused - Waiting for Membrane Insertion"
    echo "============================================================"
    echo "Phase 1-4 complete:"
    echo "  Phase 1: Cofolding ensemble (Boltz-2, Chai-1, RFAA, AF3)"
    echo "  Phase 2: Native pose extracted from original models"
    echo "  Phase 3: Structure fixed (PDBFixer + Disulfide)"
    echo "  Phase 4: AIMNet2 QM Refinement (mini-pilot → optimal fmax, n=5)"
    echo ""
    echo "Please perform membrane insertion on the relaxed structure,"
    echo "then re-run with:"
    echo "  --skip-phase123"
    echo "  --charmm-dir /path/to/charmm-gui/gromacs"
    echo "  --production-ns 100  # Optional: add production MD"
    echo "  --gpu-id 0           # Optional: use GPU"
    echo ""
    exit 0
fi

# Check if CHARMM-GUI has ligand (if provided)
SKIP_MD_NO_LIGAND=false
if [ -n "$CHARMM_DIR" ]; then
    CHARMM_INPUT="${CHARMM_DIR}/step5_input.gro"
    if [ -f "$CHARMM_INPUT" ]; then
        HAS_LIGAND=$(grep -cE "LIG|PPI|UNL" "$CHARMM_INPUT" 2>/dev/null || echo "0")

        if [ "$HAS_LIGAND" -eq "0" ]; then
            echo "============================================================"
            echo "⚠️  WARNING: CHARMM-GUI structure has NO LIGAND!"
            echo "============================================================"
            echo "  The membrane system does not contain the ligand."
            echo ""
            echo "  Please create a NEW CHARMM-GUI membrane system:"
            echo "  1. Upload the Rosetta-relaxed structure:"
            echo "     $BEST_PDB"
            echo "  2. This structure includes the docked ligand"
            echo "  3. Download new GROMACS files"
            echo "  4. Re-run with --charmm-dir pointing to new files"
            echo ""
            SKIP_MD_NO_LIGAND=true
        fi
    fi
fi

# ==========================================================================
# Phase 5: Short Membrane MD (10-20 ns before REMD)
# ==========================================================================
# Literature-based protocol:
#   - GPCR-ModSim (NAR 2016): 5+5 ns equilibration
#   - CHARMM-GUI Enhanced Sampler: 11.25 ns 6-step protocol
#   - Frontiers Mol Biosci 2022: 1.05 ns before gREST/REUS
#   - JCTC 2019: 2 ns equilibration + 4-20 ns production before REST2
#   - Recommended: 10-20 ns short MD to stabilize system before REMD
# ==========================================================================
if [ "$SKIP_PHASE5" != "true" ] && [ -n "$CHARMM_DIR" ]; then
    echo "============================================================"
    echo "Phase 5: Short Membrane MD (System Stabilization)"
    echo "============================================================"
    echo "  Strategy: Short MD before REMD enhanced sampling"
    echo "    1. CHARMM-GUI 6-step equilibration (~11 ns)"
    echo "    2. Short production MD ($SHORT_MD_NS ns)"
    echo "    3. Verify RMSD convergence"
    echo "    4. Extract equilibrated structure for REMD"
    echo ""
    echo "  Literature references:"
    echo "    - GPCR-ModSim (NAR 2016): 10 ns equilibration"
    echo "    - CHARMM-GUI Enhanced Sampler (Protein Sci 2022): 11.25 ns"
    echo "    - Frontiers Mol Biosci 2022 (gREST/REUS): 1.05 ns + production"
    echo ""

    # Verify CHARMM-GUI directory
    if [ ! -d "$CHARMM_DIR" ]; then
        echo "ERROR: CHARMM-GUI directory not found: $CHARMM_DIR"
        echo "Please provide valid --charmm-dir path"
        exit 1
    fi

    # Use original CHARMM-GUI structure
    MD_INPUT_STRUCTURE="${CHARMM_DIR}/step5_input.gro"
    echo "  Using CHARMM-GUI structure for MD"

    # Check for required files
    if [ ! -f "$MD_INPUT_STRUCTURE" ]; then
        echo "ERROR: Input structure not found: $MD_INPUT_STRUCTURE"
        exit 1
    fi

    # Auto-detect CHARMM-GUI files
    CHARMM_TOPOLOGY="${CHARMM_DIR}/topol.top"
    CHARMM_INDEX="${CHARMM_DIR}/index.ndx"

    if [ ! -f "$CHARMM_TOPOLOGY" ]; then
        echo "ERROR: CHARMM-GUI topology not found: $CHARMM_TOPOLOGY"
        exit 1
    fi

    PHASE5_DIR="${OUTPUT_DIR}/phase5_membrane_md"

    # Auto-detect GROMACS command (gmx_mpi with full path)
    GMX_CMD="gmx_mpi"
    if ! command -v gmx_mpi &> /dev/null; then
        # Try full path
        if [ -x "/usr/local/gromacs-2024.3-plumed-mpi/bin/gmx_mpi" ]; then
            GMX_CMD="/usr/local/gromacs-2024.3-plumed-mpi/bin/gmx_mpi"
            echo "  Using GROMACS: $GMX_CMD"
        else
            echo "  ERROR: gmx_mpi not found in PATH"
            echo "  Tried: gmx_mpi, /usr/local/gromacs-2024.3-plumed-mpi/bin/gmx_mpi"
            exit 1
        fi
    fi

    # Build Phase 5 command - Short MD (10-20 ns)
    PHASE5_CMD="python3 "${REPO_DIR}"/insilico/dynamics/membrane_md.py \
        --structure \"$MD_INPUT_STRUCTURE\" \
        --topology \"$CHARMM_TOPOLOGY\" \
        --charmm_dir \"$CHARMM_DIR\" \
        --output \"$PHASE5_DIR\" \
        --system_name \"$(basename $SEQ_DIR)\" \
        --resume \
        --production_ns $SHORT_MD_NS \
        --gmx_cmd \"$GMX_CMD\""

    echo "  Short MD time: $SHORT_MD_NS ns (before REMD)"
    echo ""
    echo "  Ligand Restraint Protocol (prevent escape):"
    echo "    - Strong (1000 kJ/mol/nm²): step6.0-6.4 equilibration"
    echo "    - Medium (300 kJ/mol/nm²): step6.5-6.6 equilibration"
    echo "    - Light (50 kJ/mol/nm²): production phase"
    echo "    - Reference: step3_MD_stabilization.py"

    # Add GPU ID if specified
    if [ -n "$GPU_ID" ]; then
        PHASE5_CMD="$PHASE5_CMD --gpu_id $GPU_ID"
        echo "  GPU: $GPU_ID"
    fi

    # Add index file if exists
    if [ -f "$CHARMM_INDEX" ]; then
        PHASE5_CMD="$PHASE5_CMD --index \"$CHARMM_INDEX\""
    fi

    # Enable ligand restraints (default: true)
    PHASE5_CMD="$PHASE5_CMD --enable_ligand_restraints"
    echo "  Ligand restraints: ENABLED"

    echo ""
    eval $PHASE5_CMD

    if [ $? -eq 0 ]; then
        # Find the final equilibrated structure
        LAST_STAGE=$(ls -d ${PHASE5_DIR}/[0-9][0-9]_* 2>/dev/null | tail -n 1)

        if [ -n "$LAST_STAGE" ]; then
            EQUIL_GRO=$(ls ${LAST_STAGE}/*.gro 2>/dev/null | head -n 1)

            if [ -f "$EQUIL_GRO" ]; then
                echo "Phase 5 complete: $EQUIL_GRO"
                echo ""

                # Extract protein-ligand complex (remove membrane, water, ions)
                echo "Extracting protein-ligand complex from membrane system..."
                COMPLEX_PDB="${PHASE5_DIR}/protein_ligand_complex.pdb"

                python3 "${REPO_DIR}"/insilico/structure/extract.py \
                    --input "$EQUIL_GRO" \
                    --output "$COMPLEX_PDB" 2>/dev/null

                if [ -f "$COMPLEX_PDB" ]; then
                    BEST_PDB="$COMPLEX_PDB"
                    echo "✓ Extracted protein-ligand complex: $BEST_PDB"
                else
                    echo "WARNING: Could not extract complex, using full structure"
                    EQUIL_PDB="${PHASE5_DIR}/equilibrated_full.pdb"
                    $GMX_CMD editconf -f "$EQUIL_GRO" -o "$EQUIL_PDB" 2>/dev/null

                    if [ -f "$EQUIL_PDB" ]; then
                        BEST_PDB="$EQUIL_PDB"
                    else
                        BEST_PDB="$EQUIL_GRO"
                    fi
                fi
            fi
        fi

        # Quality check
        echo ""
        echo "Running equilibration quality check..."
        python3 "${REPO_DIR}"/insilico/dynamics/qc.py \
            --equilibration-dir "$PHASE5_DIR" 2>/dev/null || echo "  (Quality check skipped)"

    else
        echo "Phase 5 failed or skipped (continuing with previous structure)"
    fi

    echo ""
elif [ "$SKIP_PHASE5" == "true" ]; then
    echo "============================================================"
    echo "Phase 5: Membrane Equilibration SKIPPED (--skip-phase5)"
    echo "============================================================"
    echo ""
elif [ -z "$CHARMM_DIR" ]; then
    echo "============================================================"
    echo "Phase 5: Membrane Equilibration SKIPPED (no --charmm-dir)"
    echo "============================================================"
    echo "  To run membrane equilibration, provide --charmm-dir"
    echo ""
fi

# Track whether MD was performed (membrane equilibration)
MD_PERFORMED=false
MEMBRANE_EQUILIBRATED_GRO=""
PHASE5_DIR="${OUTPUT_DIR}/phase5_membrane_md"

if [ -n "$CHARMM_DIR" ] && [ "$SKIP_PHASE5" != "true" ]; then
    LAST_STAGE=$(ls -d ${PHASE5_DIR}/[0-9][0-9]_* 2>/dev/null | tail -n 1)
    if [ -n "$LAST_STAGE" ] && [ -f "${LAST_STAGE}/.done" ]; then
        MD_PERFORMED=true
        MEMBRANE_EQUILIBRATED_GRO=$(ls ${LAST_STAGE}/*.gro 2>/dev/null | head -n 1)
        echo "  Note: MD equilibration was performed (Phase 5)"
    fi
fi

# ==========================================================================
# Phase 6: REST2 REMD Enhanced Sampling
# ==========================================================================
# Run after short MD (Phase 5) for conformational sampling
# Literature:
#   - JCTC 2019 (TIES-PM): 2 ns eq + 4-20 ns production per replica
#   - Frontiers Mol Biosci 2022: 500-1000 ns total with gREST
# ==========================================================================
if [ "$SKIP_PHASE6" != "true" ] && [ "$SKIP_PHASE56" != "true" ]; then
    echo "============================================================"
    echo "Phase 6: REST2 REMD Enhanced Sampling"
    echo "============================================================"
    echo "  Strategy: Replica Exchange with Solute Tempering (REST2)"
    echo "    1. Use equilibrated structure from Phase 5 (short MD)"
    echo "    2. Heat only ligand + pocket (6-8Å) - solute tempering"
    echo "    3. Flat-bottom RMSD restraint on ligand (preserve native pose)"
    echo "    4. Backbone restraints on distant residues (>12Å)"
    echo "    5. Free side chain sampling in binding pocket"
    echo ""
    echo "  Parameters:"
    echo "    - Replicas: $N_REPLICAS"
    echo "    - Time per replica: $REMD_NS ns"
    echo "    - Temperature range: 300→700K (effective)"
    echo ""

    PHASE6_DIR="${OUTPUT_DIR}/phase6_remd_rest2"

    # Use structure from Phase 5 (short MD output) or best available
    REMD_INPUT_STRUCTURE="$BEST_PDB"
    REMD_MEMBRANE_GRO=""

    # Try to use Phase 5 equilibrated structure
    if [ "$MD_PERFORMED" == "true" ]; then
        PHASE5_EQUIL_GRO=$(ls ${PHASE5_DIR}/[0-9][0-9]_*/*.gro 2>/dev/null | tail -n 1)
        if [ -f "$PHASE5_EQUIL_GRO" ]; then
            REMD_MEMBRANE_GRO="$PHASE5_EQUIL_GRO"
            echo "  Using Phase 5 equilibrated structure: $REMD_MEMBRANE_GRO"
        fi
    fi

    # Build Phase 6 command
    PHASE6_CMD="python3 "${REPO_DIR}"/insilico/dynamics/rest2.py \
        --input-pdb \"$BEST_PDB\" \
        --output-dir \"$PHASE6_DIR\" \
        --n-replicas $N_REPLICAS \
        --max-temp 700.0 \
        --time-ns $REMD_NS \
        --pocket-radius 8.0 \
        --ligand-rmsd-radius 2.5"

    if [ -n "$REMD_MEMBRANE_GRO" ] && [ -f "$REMD_MEMBRANE_GRO" ]; then
        PHASE6_CMD="$PHASE6_CMD --equilibrated-gro \"$REMD_MEMBRANE_GRO\""
        PHASE6_CMD="$PHASE6_CMD --topology \"$CHARMM_TOPOLOGY\""
        PHASE6_CMD="$PHASE6_CMD --charmm-dir \"$CHARMM_DIR\""
        echo "  Using membrane system for REMD"
    fi

    if [ -n "$LIGAND_ITP" ] && [ -f "$LIGAND_ITP" ]; then
        PHASE6_CMD="$PHASE6_CMD --ligand-itp \"$LIGAND_ITP\""
        echo "  Using ligand ITP: $LIGAND_ITP"
    fi

    if [ -n "$LIGAND_PRM" ] && [ -f "$LIGAND_PRM" ]; then
        PHASE6_CMD="$PHASE6_CMD --ligand-prm \"$LIGAND_PRM\""
        echo "  Using ligand PRM: $LIGAND_PRM"
    fi

    if [ -n "$GPU_ID" ]; then
        PHASE6_CMD="$PHASE6_CMD --gpu-id $GPU_ID"
    fi

    echo ""
    eval $PHASE6_CMD

    if [ $? -eq 0 ] && [ -f "${PHASE6_DIR}/rest2_setup.json" ]; then
        echo "Phase 6 complete: ${PHASE6_DIR}/"
        echo "  ✓ REST2 REMD simulation completed"
        echo "  ✓ Best conformations extracted"

        # Update BEST_PDB if REMD produced output
        REMD_BEST="${PHASE6_DIR}/BEST_remd.pdb"
        if [ -f "$REMD_BEST" ]; then
            BEST_PDB="$REMD_BEST"
            echo "  ✓ Best REMD structure: $BEST_PDB"
        fi
    else
        echo "Phase 6 skipped or failed (continuing with previous output)"
    fi

    echo ""
else
    if [ "$SKIP_PHASE6" == "true" ]; then
        echo "============================================================"
        echo "Phase 6: REST2 REMD SKIPPED (--skip-phase6)"
        echo "============================================================"
        echo "  Proceeding directly to Phase 7 (AIMNet2)"
        echo ""
    fi
fi

echo "============================================================"
echo "Full Pipeline Complete!"
echo "============================================================"
echo ""
echo "Pipeline Summary:"
echo "  Phase 1: Cofolding Ensemble (Boltz-2, Chai-1, RFAA, AF3)"
if [ -n "$MINI_GAS" ] || [ -n "$NB35" ]; then
    echo "    - Multimer: Receptor + mini-Gαs + Nb35 + Ligand"
    echo "    - Binding Pocket-Aware chimera (region-wise best pLDDT)"
fi
echo "  Phase 2: Native Pose Extraction"
echo "  Phase 3: Structure Fixing (PDBFixer + Disulfide)"
echo "  Phase 4: AIMNet2 QM Refinement (mini-pilot fmax selection, GBSA ε=20, n=5)"
echo "  [Manual]: CHARMM-GUI Membrane Insertion"
echo "  Phase 5: Short MD ($SHORT_MD_NS ns) - System Stabilization"
echo "  Phase 6: REST2 REMD ($N_REPLICAS replicas × $REMD_NS ns) - Enhanced Sampling"
echo ""
echo "Final structure: $BEST_PDB"
echo ""
echo "Literature references for protocol:"
echo "  - GPCR-ModSim (NAR 2016): 10 ns equilibration protocol"
echo "  - CHARMM-GUI Enhanced Sampler (Protein Sci 2022): 11.25 ns"
echo "  - Frontiers Mol Biosci 2022: gREST/REUS for kinase-ligand"
echo "  - JCTC 2019: TIES-PM with REST2 for binding free energy"
echo "  - AQuaRef (Nat Commun 2025): AIMNet2 quantum refinement"
echo "  - Chai-1 (bioRxiv 2024): 75.1% DockQ for multimer prediction"
echo "  - Boltz-2 (bioRxiv 2025): 20s multimer structure + affinity"
echo ""

exit 0
