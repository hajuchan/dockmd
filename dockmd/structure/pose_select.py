#!/usr/bin/env python3
"""
Phase 2: Native Pose Extraction & Evaluation

Extract and evaluate native ligand poses from cofolding models:
- Boltz-2, Chai-1, RoseTTAFold-AA, AlphaFold3

Compare geometry quality and select best native pose for downstream refinement.

Usage:
    python phase2_native_pose.py \
        --cofold-dir /path/to/cofold_out \
        --output-dir ./phase2_native
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


@dataclass
class NativePose:
    """Container for native ligand pose information"""
    model_name: str
    pdb_path: Path
    ligand_coords: np.ndarray
    ligand_atoms: List[str]
    pocket_residues: List[int]
    pocket_plddt: float
    geometry_score: float
    interaction_count: int


class NativePoseExtractor:
    """Extract and evaluate native poses from cofolding models"""

    def __init__(self, cofold_dir: Path, output_dir: Path, peptide_chain: str = None,
                 protein_pdb: Path = None, max_poses_per_model: int = 5,
                 pose_rmsd_cutoff: float = 2.0):
        self.max_poses_per_model = max_poses_per_model
        self.pose_rmsd_cutoff = pose_rmsd_cutoff
        self.convergence: Dict[str, Any] = {'verdict': 'not_evaluated'}
        self.cofold_dir = Path(cofold_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.native_poses: Dict[str, NativePose] = {}
        self.peptide_chain = peptide_chain  # e.g., 'B' for peptide ligand
        self.is_peptide_mode = peptide_chain is not None
        self.protein_pdb = Path(protein_pdb) if protein_pdb else None

    def _convert_cif_to_pdb(self, cif_file: Path, pdb_file: Path) -> bool:
        """
        Convert CIF to PDB format using BioPython with standard formatting
        Same as phase1_cofolding.py convert_cif_to_pdb_standard
        """
        try:
            from Bio.PDB import MMCIFParser, PDBIO
            parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure('protein', str(cif_file))

            # Write directly with proper PDB formatting
            with open(pdb_file, 'w') as f:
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
                            if len(resname) > 3:
                                if '_' in resname:
                                    resname = resname.split('_')[0][:3]
                                else:
                                    # Remove trailing digits: "LIG3" -> "LIG"
                                    import re
                                    resname_no_digit = re.sub(r'\d+$', '', resname)
                                    if len(resname_no_digit) >= 2:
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
                                    f"          "                    # 67-76: spaces
                                    f"{formatted_element}"           # 77-78: Element symbol
                                    f"  "                            # 79-80: Charge
                                    "\n"
                                )

                                f.write(pdb_line)
                                atom_number += 1

                f.write("END\n")

            logger.info(f"  ✓ Converted CIF → PDB (standard format)")
            return True

        except Exception as e:
            logger.error(f"  ✗ CIF to PDB conversion failed: {e}")
            return False

    #: Model name -> (directory, best-pose filename) under the cofolding output.
    MODEL_DIRS = {
        'Boltz-2': ('boltz2', 'boltz2_best.pdb'),
        'Chai-1': ('chai1', 'chai1_best.pdb'),
        'RoseTTAFold-AA': ('rfaa', 'rfaa_best.pdb'),
        'AlphaFold3': ('af3', 'af3_best.pdb'),
    }

    def _candidate_pdbs(self, model_dir: Path, best_name: str) -> list:
        """Every pose PDB this model left behind, best first.

        Cofolding generates many structures per model (AF3 runs 5 seeds x 5 diffusion
        samples; Boltz-2 and Chai-1 produce ~50 each) and then collapses them to one
        ``*_best.pdb`` by pLDDT. AF3 additionally keeps its top five under
        ``af3_all_poses/``, with a comment in cofold.py saying they are "for ligand
        consensus evaluation in Phase 2" -- but nothing ever read that directory, so
        those poses were written and abandoned.

        That mattered little once small molecules took their poses from docking, but
        for a PEPTIDE ligand cofolding IS the pose generator: capping the ensemble at
        one pose per model throws away the only pose diversity the peptide route has.
        """
        out = []
        best = model_dir / best_name
        if best.exists():
            out.append(best)
        for extra in sorted(model_dir.glob('*_all_poses/*.pdb')) + \
                sorted(model_dir.glob('*_pose_*.pdb')):
            if extra.resolve() not in {o.resolve() for o in out}:
                out.append(extra)
        return out

    def extract_all_poses(self) -> Dict[str, NativePose]:
        """Extract native poses from all available models.

        Keys are ``<Model>`` when a model yields one pose and ``<Model>#<k>`` when it
        yields several, so the downstream comparison becomes pose-vs-pose rather than
        model-vs-model, and ``native_poses.json`` carries the whole ensemble.
        """
        logger.info("=" * 70)
        logger.info("Extracting Native Ligand Poses")
        logger.info("=" * 70)

        cap = getattr(self, 'max_poses_per_model', 5)

        for model_name, (subdir, best_name) in self.MODEL_DIRS.items():
            model_dir = self.cofold_dir / subdir
            candidates = self._candidate_pdbs(model_dir, best_name)
            if not candidates:
                logger.info(f"\n  {model_name}: Not found (skipped)")
                continue
            if cap and len(candidates) > cap:
                logger.info(f"\n  {model_name}: {len(candidates)} poses found, "
                            f"keeping first {cap} (--max-poses-per-model)")
                candidates = candidates[:cap]
            else:
                logger.info(f"\n  Extracting {model_name} ({len(candidates)} pose(s))...")

            kept = 0
            for k, pdb_path in enumerate(candidates, 1):
                key = model_name if len(candidates) == 1 else f"{model_name}#{k}"
                try:
                    pose = self._extract_single_pose(key, pdb_path)
                    if pose:
                        self.native_poses[key] = pose
                        kept += 1
                        logger.info(f"    [{key}] {pdb_path.name}: "
                                    f"{len(pose.ligand_coords)} atoms, "
                                    f"pocket pLDDT {pose.pocket_plddt:.1f}, "
                                    f"geometry {pose.geometry_score:.3f}")
                except Exception as e:
                    logger.warning(f"    [{key}] {pdb_path.name} failed: {e}")
            if kept == 0:
                logger.warning(f"    {model_name}: no pose could be extracted")

        logger.info(f"\n  Total extracted: {len(self.native_poses)} poses "
                    f"from {len({k.split('#')[0] for k in self.native_poses})} model(s)")
        if len(self.native_poses) == 1:
            logger.warning("  Only one pose -- pose-to-pose spread cannot be measured")
        return self.native_poses

    def _extract_single_pose(self, model_name: str, pdb_path: Path) -> Optional[NativePose]:
        """Extract ligand pose from a single model"""
        try:
            import MDAnalysis as mda
            from scipy.spatial.distance import cdist
        except ImportError:
            logger.error("  MDAnalysis required for pose extraction")
            return None

        # If PDB doesn't exist, try to convert from CIF
        if not pdb_path.exists():
            cif_path = pdb_path.with_suffix('.cif')
            if not cif_path.exists():
                # Try looking in parent directory
                cif_files = list(pdb_path.parent.rglob("*.cif"))
                if cif_files:
                    cif_path = cif_files[0]

            if cif_path.exists():
                logger.info(f"  PDB not found, converting from CIF...")
                temp_pdb = pdb_path.parent / f"{pdb_path.stem}_from_cif.pdb"
                if self._convert_cif_to_pdb(cif_path, temp_pdb):
                    pdb_path = temp_pdb
                    logger.info(f"  Successfully converted CIF to PDB")
                else:
                    logger.warning(f"  CIF conversion failed")
                    return None
            else:
                logger.warning(f"  Neither PDB nor CIF found")
                return None

        # Load structure with error handling
        try:
            # Suppress MDAnalysis warnings about PDB format issues
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                u = mda.Universe(str(pdb_path))
        except ValueError as e:
            # Specific handling for PDB parsing errors
            if "could not convert string to float" in str(e):
                logger.warning(f"  Failed to load structure: PDB format error")
                logger.warning(f"  File: {pdb_path}")
                logger.warning(f"  Detail: {e}")
                return None
            logger.warning(f"  Failed to load structure: {e}")
            return None
        except Exception as e:
            logger.warning(f"  Failed to load structure: {e}")
            logger.warning(f"  File: {pdb_path}")
            logger.warning(f"  Type: {type(e).__name__}")
            return None

        # Extract ligand based on mode
        if self.is_peptide_mode and self.peptide_chain:
            # Peptide mode: select peptide chain as ligand
            # Try chainID first, then segid
            ligand = u.select_atoms(f"chainID {self.peptide_chain}")
            if len(ligand) == 0:
                ligand = u.select_atoms(f"segid {self.peptide_chain}")
            if len(ligand) == 0:
                # Try using resname or resid range for peptide
                # Peptides often have different resid ranges
                all_protein = u.select_atoms("protein")
                if len(all_protein) > 0:
                    # Get unique chain IDs or segids
                    chains = set(all_protein.chainIDs)
                    if len(chains) > 1:
                        # Multiple chains: assume largest is receptor, others are peptide
                        chain_sizes = {}
                        for chain in chains:
                            chain_atoms = u.select_atoms(f"protein and chainID {chain}")
                            chain_sizes[chain] = len(chain_atoms)
                        # Get non-largest chain
                        sorted_chains = sorted(chain_sizes.items(), key=lambda x: x[1], reverse=True)
                        if len(sorted_chains) > 1:
                            peptide_chain_id = sorted_chains[1][0]
                            ligand = u.select_atoms(f"protein and chainID {peptide_chain_id}")
                            logger.info(f"    Auto-detected peptide chain: {peptide_chain_id}")

            if len(ligand) > 0:
                logger.info(f"    Peptide ligand (chain {self.peptide_chain}): {len(ligand)} atoms")
        else:
            # Small molecule mode: Extract ligand (non-protein, non-water)
            ligand = u.select_atoms("not protein and not resname HOH SOL TIP3 NA CL and not name H*")

        if len(ligand) == 0:
            logger.warning(f"  No ligand found in {pdb_path}")
            return None

        ligand_coords = ligand.positions
        ligand_atoms = ligand.names

        # Extract pocket (8Å around ligand)
        # For peptide mode, exclude peptide chain from receptor
        if self.is_peptide_mode and self.peptide_chain:
            protein_ca = u.select_atoms(f"protein and name CA and not chainID {self.peptide_chain}")
            if len(protein_ca) == 0:
                protein_ca = u.select_atoms(f"protein and name CA and not segid {self.peptide_chain}")
        else:
            protein_ca = u.select_atoms("protein and name CA")

        if len(protein_ca) == 0:
            logger.warning(f"  No protein CA atoms found for pocket detection")
            return None

        dists = cdist(protein_ca.positions, ligand_coords)
        min_dists = dists.min(axis=1)
        pocket_resids = protein_ca.resids[min_dists < 8.0].tolist()

        # Load pLDDT from JSON if available
        json_path = pdb_path.parent / f"{pdb_path.stem}_plddt.json"
        pocket_plddt = 0.0
        if json_path.exists():
            with open(json_path) as f:
                plddt_dict = json.load(f)
            pocket_plddts = [plddt_dict.get(str(r), 0) for r in pocket_resids]
            pocket_plddt = np.mean(pocket_plddts) if pocket_plddts else 0.0
        else:
            # Try to extract from B-factor column
            pocket_plddt = self._extract_plddt_from_bfactor(u, pocket_resids)

        # Evaluate binding geometry
        geometry_score = self._score_binding_geometry(u, ligand)

        # Count interactions
        interaction_count = self._count_interactions(u, ligand)

        return NativePose(
            model_name=model_name,
            pdb_path=pdb_path,
            ligand_coords=ligand_coords,
            ligand_atoms=ligand_atoms.tolist(),
            pocket_residues=pocket_resids,
            pocket_plddt=pocket_plddt,
            geometry_score=geometry_score,
            interaction_count=interaction_count
        )

    def _extract_plddt_from_bfactor(self, universe, pocket_resids: List[int]) -> float:
        """Extract pLDDT from B-factor column"""
        plddts = []
        for resid in pocket_resids:
            try:
                residue = universe.select_atoms(f"protein and resid {resid} and name CA")
                if len(residue) > 0:
                    bfactor = residue.tempfactors[0]
                    # Check if it's in 0-100 range (pLDDT) or 0-1 range
                    if bfactor < 2.0:
                        bfactor *= 100.0
                    plddts.append(bfactor)
            except:
                continue

        return np.mean(plddts) if plddts else 0.0

    def _score_binding_geometry(self, universe, ligand) -> float:
        """
        Score binding geometry quality
        Based on buried surface area, contacts, and pocket shape
        """
        from scipy.spatial.distance import cdist

        # Get protein atoms near ligand
        protein = universe.select_atoms("protein")
        protein_coords = protein.positions
        ligand_coords = ligand.positions

        # Calculate minimum distances
        dists = cdist(ligand_coords, protein_coords)
        min_dists_per_ligand_atom = dists.min(axis=1)

        # Metrics
        # 1. Buried surface area proxy (fraction of ligand atoms with close contacts)
        buried_fraction = (min_dists_per_ligand_atom < 4.0).sum() / len(min_dists_per_ligand_atom)

        # 2. Optimal packing (not too tight, not too loose)
        ideal_dist = 3.5  # Å
        packing_score = np.exp(-np.mean((min_dists_per_ligand_atom - ideal_dist)**2) / 2.0)

        # 3. Number of contacts
        contact_count = (dists < 4.5).sum()
        contact_score = min(contact_count / 20.0, 1.0)  # Normalize

        # Combined score
        geometry_score = (
            buried_fraction * 0.3 +
            packing_score * 0.4 +
            contact_score * 0.3
        )

        return geometry_score

    def _count_interactions(self, universe, ligand) -> int:
        """Count potential protein-ligand interactions"""
        from scipy.spatial.distance import cdist

        protein = universe.select_atoms("protein")

        # H-bond donors/acceptors in protein
        hbond_donors = universe.select_atoms("protein and (name N or name O)")
        hbond_acceptors = universe.select_atoms("protein and (name O or name N)")

        # Count potential H-bonds (simplified: distance < 3.5 Å)
        interactions = 0

        # Donor-acceptor distances
        if len(hbond_donors) > 0:
            dists = cdist(ligand.positions, hbond_donors.positions)
            interactions += (dists < 3.5).sum()

        if len(hbond_acceptors) > 0:
            dists = cdist(ligand.positions, hbond_acceptors.positions)
            interactions += (dists < 3.5).sum()

        return int(interactions)

    def align_and_compare(self) -> pd.DataFrame:
        """
        Compare native poses using ligand consensus scoring.

        Based on MULTICOM_ligand (CASP16): pairwise RMSD consensus selects
        the ligand pose most agreed upon by multiple models.

        Score = consensus_score + geometry_bonus
        where consensus_score = 1 / (1 + avg_pairwise_rmsd)
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("Comparing Native Poses (Ligand Consensus Scoring)")
        logger.info("=" * 70)

        if len(self.native_poses) < 2:
            logger.warning("  Need at least 2 poses for comparison")
            return pd.DataFrame()

        model_names = list(self.native_poses.keys())

        # Pairwise POSE RMSD: superpose on the receptor, then measure the ligand in
        # place. Also keep the old conformation-only number so earlier runs stay
        # comparable. Pairs that cannot be compared are recorded as None and excluded
        # from the average rather than counted as agreement.
        pairwise_lig_rmsd = {}
        pairwise_conf_rmsd = {}
        logger.info("\n  Pairwise RMSD (pose = receptor-superposed; "
                    "conf = ligand-only Kabsch, superseded):")

        for i, name_a in enumerate(model_names):
            for j, name_b in enumerate(model_names):
                if i >= j:
                    continue
                pose_rmsd = self._pose_rmsd(self.native_poses[name_a],
                                            self.native_poses[name_b])
                conf_rmsd = self._calculate_conformation_rmsd(
                    self.native_poses[name_a].ligand_coords,
                    self.native_poses[name_b].ligand_coords)
                for key in ((name_a, name_b), (name_b, name_a)):
                    pairwise_lig_rmsd[key] = pose_rmsd
                    pairwise_conf_rmsd[key] = conf_rmsd
                shown = "n/a" if pose_rmsd is None else f"{pose_rmsd:.2f} A"
                logger.info(f"    {name_a} vs {name_b}: pose {shown}, "
                            f"conf {conf_rmsd:.2f} A")

        # Consensus scoring: lower avg RMSD to others = higher consensus
        comparison_data = []
        for name in model_names:
            pose = self.native_poses[name]
            rmsds = [pairwise_lig_rmsd[(name, other)]
                     for other in model_names if other != name]
            comparable = [r for r in rmsds if r is not None]
            n_skipped = len(rmsds) - len(comparable)
            # 비교 불가를 0 으로 치면 "완벽히 일치" 로 집계된다. 비교 가능한 것이
            # 하나도 없으면 합의 점수를 매기지 않는다.
            avg_lig_rmsd = float(np.mean(comparable)) if comparable else None
            confs = [pairwise_conf_rmsd[(name, other)]
                     for other in model_names if other != name]
            avg_conf_rmsd = float(np.mean(confs)) if confs else 0.0

            consensus_score = (0.0 if avg_lig_rmsd is None
                               else 1.0 / (1.0 + avg_lig_rmsd))
            geometry_bonus = pose.geometry_score * 0.2

            combined_score = consensus_score + geometry_bonus

            comparison_data.append({
                'model': name,
                'avg_pose_rmsd_to_others': avg_lig_rmsd,
                'avg_conformation_rmsd_to_others': avg_conf_rmsd,
                'n_pairs_not_comparable': n_skipped,
                'avg_lig_rmsd_to_others': avg_lig_rmsd,   # 예전 칼럼 이름 유지
                'consensus_score': consensus_score,
                'pocket_plddt': pose.pocket_plddt,
                'geometry_score': pose.geometry_score,
                'interactions': pose.interaction_count,
                'combined_score': combined_score
            })

        df = pd.DataFrame(comparison_data).sort_values('combined_score', ascending=False)

        logger.info("\n  Ligand Pose Consensus:")
        logger.info("  " + "-" * 95)
        logger.info(f"  {'Model':<18} {'Avg Pose RMSD':<14} {'Consensus':<12} "
                    f"{'Geometry':<12} {'Interactions':<14} {'Score':<10}")
        logger.info("  " + "-" * 95)

        for _, row in df.iterrows():
            pose_txt = ("n/a" if row['avg_pose_rmsd_to_others'] is None
                        else f"{row['avg_pose_rmsd_to_others']:.2f}")
            logger.info(f"  {row['model']:<18} {pose_txt:<14} "
                       f"{row['consensus_score']:<12.3f} {row['geometry_score']:<12.3f} "
                       f"{row['interactions']:<14d} {row['combined_score']:<10.3f}"
                       + (f"  [{row['n_pairs_not_comparable']} pair(s) not comparable]"
                          if row['n_pairs_not_comparable'] else ""))

        logger.info("  " + "-" * 95)

        # ---- 앙상블 수렴 판정 -------------------------------------------
        # 설정의 validation.pose_rmsd_cutoff 를 여기서 집행한다. 그전까지 이 키는
        # 선언만 되고 읽는 곳이 없었다 — 설정이 기준을 선언하는데 코드가 읽지
        # 않으면, 읽히는 척해서 없는 것보다 나쁘다.
        #
        # 평균이 아니라 **최대 쌍거리**로 판정한다. 평균을 쓰면 두 무리로 갈린
        # 앙상블이 서로를 상쇄해 모든 포즈가 비슷한 값을 갖는다 (cofold 에서 실측:
        # 무리 사이 2.1 A 인데 평균의 전체 폭은 0.017 A 였다). 최대 쌍거리는
        # 그 분기를 그대로 드러낸다.
        cutoff = float(getattr(self, 'pose_rmsd_cutoff', 2.0) or 2.0)
        pairs = [(v, a, b) for (a, b), v in pairwise_lig_rmsd.items()
                 if v is not None and a < b]
        n_total = len([1 for (a, b) in pairwise_lig_rmsd if a < b])
        if not pairs:
            self.convergence = {
                'verdict': 'not_evaluated', 'cutoff': cutoff,
                'reason': '비교 가능한 포즈 쌍이 없습니다',
                'n_pairs': 0, 'n_pairs_not_comparable': n_total}
            logger.warning("  앙상블 수렴을 판정하지 못했습니다 — 비교 가능한 쌍이 없음")
        else:
            worst, wa, wb = max(pairs)
            self.convergence = {
                'verdict': 'converged' if worst <= cutoff else 'not_converged',
                'cutoff': cutoff, 'max_pairwise_rmsd': round(float(worst), 3),
                'worst_pair': [wa, wb], 'n_pairs': len(pairs),
                'n_pairs_not_comparable': n_total - len(pairs),
                'statistic': 'max_pairwise',
            }
            if worst <= cutoff:
                logger.info("  앙상블 수렴: 최대 쌍거리 %.2f A <= %.2f A 기준 "
                            "(%s vs %s)", worst, cutoff, wa, wb)
            else:
                logger.warning(
                    "  앙상블이 수렴하지 않았습니다: 최대 쌍거리 %.2f A > %.2f A 기준 "
                    "(%s vs %s). 실험 구조가 없다면 앙상블 일치가 유일한 신뢰도 "
                    "근거이므로, 이 상태의 대표 포즈 하나를 믿고 뒤 단계를 쌓으면 "
                    "안 됩니다", worst, cutoff, wa, wb)
            if self.convergence['n_pairs_not_comparable']:
                logger.warning("  쌍 %d개는 비교하지 못해 판정에서 빠졌습니다 "
                               "(통과로 세지 않음)",
                               self.convergence['n_pairs_not_comparable'])

        return df

    # ------------------------------------------------------------------ pose RMSD
    def _receptor_ca_selection(self) -> str:
        """CA selection for the RECEPTOR only.

        In peptide mode the peptide is protein too, so it must be excluded or the
        superposition would be driven partly by the very thing being compared.
        """
        if self.is_peptide_mode and self.peptide_chain:
            return (f"protein and name CA and not chainID {self.peptide_chain}",
                    f"protein and name CA and not segid {self.peptide_chain}")
        return ("protein and name CA", "protein and name CA")

    def _ligand_selection(self) -> tuple:
        if self.is_peptide_mode and self.peptide_chain:
            return (f"chainID {self.peptide_chain}", f"segid {self.peptide_chain}")
        return ("not protein and not resname HOH SOL TIP3 NA CL",) * 2

    @staticmethod
    def _pick(u, selections):
        for sel in selections:
            ag = u.select_atoms(sel)
            if len(ag):
                return ag
        return None

    def _pose_rmsd(self, pose_a: 'NativePose', pose_b: 'NativePose') -> Optional[float]:
        """Ligand RMSD after superposing B onto A **on the receptor**.

        This is pose agreement: do two models put the ligand in the same place inside
        the same pocket. The earlier metric ran Kabsch on the ligand coordinates
        themselves, which measures the ligand's internal CONFORMATION instead — two
        models placing the ligand in different pockets scored as agreeing as long as
        the shapes matched. For a 20-residue peptide, whose internal degrees of freedom
        dwarf a small molecule's, that difference decides the ranking.

        Atom correspondence is explicit, never positional: residue id + atom name.
        Truncating to the shorter list (the old ``[:min_len]``) pairs unrelated atoms
        as soon as two models model a different number of residues.

        Returns None when the structures share too little to compare; the caller
        treats that as "not comparable" rather than as a good or bad score.
        """
        import MDAnalysis as mda
        import warnings as _w
        from .superpose import inplace_rmsd, NotComparable
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            ua = mda.Universe(str(pose_a.pdb_path))
            ub = mda.Universe(str(pose_b.pdb_path))

        ca_a = self._pick(ua, self._receptor_ca_selection())
        ca_b = self._pick(ub, self._receptor_ca_selection())
        if ca_a is None or ca_b is None:
            logger.warning("    No receptor CA atoms to superpose on")
            return None

        lig_a = self._pick(ua, self._ligand_selection())
        lig_b = self._pick(ub, self._ligand_selection())
        if lig_a is None or lig_b is None:
            logger.warning("    Ligand not found in one of the structures")
            return None

        frame_a = {int(r): p for r, p in zip(ca_a.resids, ca_a.positions)}
        frame_b = {int(r): p for r, p in zip(ca_b.resids, ca_b.positions)}
        tgt_a = {(int(r), str(n)): p for r, n, p in
                 zip(lig_a.resids, lig_a.names, lig_a.positions)}
        tgt_b = {(int(r), str(n)): p for r, n, p in
                 zip(lig_b.resids, lig_b.names, lig_b.positions)}
        try:
            res = inplace_rmsd(frame_a, frame_b, tgt_a, tgt_b)
        except NotComparable as e:
            logger.warning("    Not comparable: %s", e)
            return None
        if res.warning:
            logger.warning("    %s", res.warning)
        return res.rmsd

    def _calculate_conformation_rmsd(self, coords1: np.ndarray, coords2: np.ndarray) -> float:
        """Ligand RMSD after Kabsch on the LIGAND itself.

        SUPERSEDED as the consensus metric by ``_pose_rmsd``: this measures internal
        conformation, not where the ligand sits. Kept and still reported so numbers
        from earlier runs remain comparable (this project's rule: do not change a
        method silently).
        """
        # Handle different number of atoms (take minimum)
        min_len = min(len(coords1), len(coords2))
        coords1 = coords1[:min_len]
        coords2 = coords2[:min_len]

        if len(coords1) == 0:
            return float('inf')

        # Center both coordinate sets
        centroid1 = coords1.mean(axis=0)
        centroid2 = coords2.mean(axis=0)

        coords1_centered = coords1 - centroid1
        coords2_centered = coords2 - centroid2

        # Kabsch algorithm for optimal rotation
        H = coords1_centered.T @ coords2_centered
        U, S, Vt = np.linalg.svd(H)

        # Handle reflection
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1, 1, d])

        R = Vt.T @ D @ U.T

        # Apply rotation and translation
        coords2_aligned = (coords2_centered @ R) + centroid1

        # Calculate RMSD
        diff = coords1 - coords2_aligned
        rmsd = np.sqrt((diff ** 2).sum() / len(coords1))

        return rmsd

    def select_best_pose(self, comparison_df: pd.DataFrame) -> Tuple[str, Path]:
        """Select best native pose based on combined score"""
        # If comparison failed but we have poses, select the first/only one
        if comparison_df.empty:
            if self.native_poses:
                # Only one pose available - use it directly
                best_model = list(self.native_poses.keys())[0]
                best_pose = self.native_poses[best_model]
                logger.info("")
                logger.info(f"  ⭐ Best native pose: {best_model} (only pose available)")
                logger.info(f"     Pocket pLDDT: {best_pose.pocket_plddt:.1f}")
                logger.info(f"     Geometry score: {best_pose.geometry_score:.3f}")
                return best_model, best_pose.pdb_path
            return None, None

        best = comparison_df.iloc[0]
        best_model = best['model']
        best_pose = self.native_poses[best_model]

        logger.info("")
        logger.info(f"  ⭐ Best native pose: {best_model}")
        logger.info(f"     Pocket pLDDT: {best['pocket_plddt']:.1f}")
        logger.info(f"     Geometry score: {best['geometry_score']:.3f}")
        logger.info(f"     Combined score: {best['combined_score']:.1f}")

        return best_model, best_pose.pdb_path

    def _merge_protein_with_ligand(self, best_pose: NativePose, output_pdb: Path):
        """Merge Phase 1 consensus protein with best model's ligand.

        When protein and ligand come from different models, aligns the ligand
        model to the protein model first (Kabsch on CA atoms) so ligand
        coordinates are in the correct frame.
        """
        import MDAnalysis as mda
        import warnings

        logger.info(f"  Merging consensus protein with {best_pose.model_name} ligand...")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u_protein = mda.Universe(str(self.protein_pdb))
            u_best = mda.Universe(str(best_pose.pdb_path))

        # Extract protein from consensus model (exclude existing ligand)
        protein_atoms = u_protein.select_atoms("protein")

        # Extract ligand from best model
        if self.is_peptide_mode and self.peptide_chain:
            best_ligand = u_best.select_atoms(f"chainID {self.peptide_chain}")
            if len(best_ligand) == 0:
                best_ligand = u_best.select_atoms(f"segid {self.peptide_chain}")
        else:
            best_ligand = u_best.select_atoms(
                "not protein and not resname HOH SOL TIP3 NA CL"
            )

        if len(best_ligand) == 0:
            logger.warning(f"  No ligand found in {best_pose.model_name}, falling back to full copy")
            shutil.copy(best_pose.pdb_path, output_pdb)
            return

        # Align ligand model to protein model before merging
        # (necessary when protein and ligand come from different models
        #  that may be in different coordinate frames)
        protein_ca = protein_atoms.select_atoms("name CA")
        best_protein = u_best.select_atoms("protein")
        best_ca = best_protein.select_atoms("name CA")

        min_ca = min(len(protein_ca), len(best_ca))
        if min_ca >= 10:
            # Kabsch alignment: rotate best model to match protein model
            ref_pos = protein_ca.positions[:min_ca]
            mob_pos = best_ca.positions[:min_ca]

            ref_center = ref_pos.mean(axis=0)
            mob_center = mob_pos.mean(axis=0)

            ref_centered = ref_pos - ref_center
            mob_centered = mob_pos - mob_center

            H = mob_centered.T @ ref_centered
            U, S, Vt = np.linalg.svd(H)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            D = np.diag([1, 1, d])
            R = Vt.T @ D @ U.T

            # Transform ligand coordinates
            lig_pos = best_ligand.positions.copy()
            lig_transformed = (lig_pos - mob_center) @ R.T + ref_center
            best_ligand.positions = lig_transformed

            ca_rmsd = np.sqrt(np.mean(np.sum(
                (ref_pos - ((mob_pos - mob_center) @ R.T + ref_center))**2, axis=1)))
            logger.info(f"  Aligned ligand model to protein (CA RMSD: {ca_rmsd:.3f} A)")
        else:
            logger.warning(f"  Too few CA atoms for alignment ({min_ca}), using raw coordinates")

        # Merge protein + ligand
        merged = mda.Merge(protein_atoms, best_ligand)
        merged.atoms.write(str(output_pdb))

        logger.info(f"  Merged: {len(protein_atoms)} protein atoms + {len(best_ligand)} ligand atoms")
        logger.info(f"  Protein source: {self.protein_pdb.name}")
        logger.info(f"  Ligand source: {best_pose.model_name} ({best_pose.pdb_path.name})")

    def save_results(self, comparison_df: pd.DataFrame, best_model: str):
        """Save extraction results.

        Independent protein/ligand selection:
        - Protein: from Phase 1 consensus (protein_pdb)
        - Ligand: from consensus scoring (comparison_df top model)
        """
        # Save comparison table
        comparison_df.to_csv(self.output_dir / "native_pose_comparison.csv", index=False)

        # Save native poses info as JSON
        poses_info = {}
        for model_name, pose in self.native_poses.items():
            poses_info[model_name] = {
                'pdb_path': str(pose.pdb_path),
                'n_atoms': len(pose.ligand_coords),
                'pocket_residues': pose.pocket_residues,
                'pocket_plddt': float(pose.pocket_plddt),
                'geometry_score': float(pose.geometry_score),
                'interaction_count': pose.interaction_count
            }

        with open(self.output_dir / "native_poses.json", 'w') as f:
            json.dump(poses_info, f, indent=2)

        # 수렴 판정은 별도 파일로 쓴다. native_poses.json 은 모델 이름을 키로 하는
        # 사전이고 cli 의 discover_poses 가 그렇게 읽으므로, 여기에 키를 하나 더하면
        # 그것을 포즈로 집계한다.
        with open(self.output_dir / "pose_consensus.json", 'w') as f:
            json.dump(getattr(self, 'convergence', {'verdict': 'not_evaluated'}),
                      f, indent=2, ensure_ascii=False)

        # Determine best ligand model from consensus scoring
        best_ligand_model = best_model
        if not comparison_df.empty:
            best_ligand_model = comparison_df.iloc[0]['model']

        if best_ligand_model and best_ligand_model in self.native_poses:
            best_ligand_pose = self.native_poses[best_ligand_model]
            best_pdb = self.output_dir / "BEST_native_pose.pdb"

            if self.protein_pdb and self.protein_pdb.exists():
                if best_ligand_model == best_model:
                    # Same model for protein and ligand — use protein_pdb with its ligand
                    # But protein_pdb may not contain the ligand, so merge
                    self._merge_protein_with_ligand(best_ligand_pose, best_pdb)
                else:
                    # Different models: merge Phase 1's protein + best ligand
                    logger.info(f"  Independent selection: protein={best_model}, ligand={best_ligand_model}")
                    self._merge_protein_with_ligand(best_ligand_pose, best_pdb)
            else:
                # No protein PDB from Phase 1 — copy best ligand model entirely
                shutil.copy(best_ligand_pose.pdb_path, best_pdb)

            logger.info("")
            logger.info(f"  Saved best pose: {best_pdb}")
            logger.info(f"    Protein source: {self.protein_pdb.name if self.protein_pdb else best_model}")
            logger.info(f"    Ligand source: {best_ligand_model}")

        logger.info(f"  Saved comparison: {self.output_dir / 'native_pose_comparison.csv'}")
        logger.info(f"  Saved metadata: {self.output_dir / 'native_poses.json'}")

    def run(self) -> Path:
        """Run full native pose extraction pipeline"""
        # Extract all poses
        self.extract_all_poses()

        if not self.native_poses:
            logger.error("  No native poses extracted")
            return None

        # Compare poses
        comparison_df = self.align_and_compare()

        # Select best
        best_model, best_pdb = self.select_best_pose(comparison_df)

        # Save results
        self.save_results(comparison_df, best_model)

        logger.info("")
        logger.info("=" * 70)
        logger.info("Phase 2 Complete!")
        logger.info("=" * 70)

        return self.output_dir / "BEST_native_pose.pdb" if best_model else None


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Native Pose Extraction")
    parser.add_argument('--max-poses-per-model', type=int, default=5,
                        help="Keep at most this many poses per cofolding model. "
                             "Cofolding generates tens of structures per model and "
                             "collapses them to one *_best.pdb; the extra poses are the "
                             "only pose diversity a peptide ligand has, since peptides "
                             "get no docking stage. 1 restores the old behaviour.")
    parser.add_argument('--pose-rmsd-cutoff', type=float, default=2.0,
                        help='앙상블 수렴 기준 (A). 최대 쌍거리가 이보다 크면 '
                             '수렴하지 않은 것으로 판정한다 '
                             '(평균이 아니라 최대 쌍거리인 이유는 평균이 '
                             '두 무리로 갈린 앙상블을 가리기 때문)')
    parser.add_argument('--cofold-dir', '--phase0-dir', dest='cofold_dir', type=Path, required=True,
                       help="Phase 0 output directory")
    parser.add_argument('--output-dir', type=Path, default=Path("phase2_native"),
                       help="Output directory")
    parser.add_argument('--peptide-chain', type=str, default=None,
                       help="Peptide chain ID (e.g., 'B') for protein-peptide mode")
    parser.add_argument('--protein-pdb', type=Path, default=None,
                       help="Phase 1 consensus protein PDB (merge best ligand into this)")

    args = parser.parse_args()

    if not args.cofold_dir.exists():
        logger.error(f"Cofolding output directory not found: {args.cofold_dir}")
        return 1

    extractor = NativePoseExtractor(args.cofold_dir, args.output_dir,
                                     peptide_chain=args.peptide_chain,
                                     protein_pdb=args.protein_pdb,
                                    max_poses_per_model=args.max_poses_per_model,
                                    pose_rmsd_cutoff=args.pose_rmsd_cutoff)
    best_pdb = extractor.run()

    if best_pdb and best_pdb.exists():
        return 0
    else:
        logger.error("Phase 2 failed")
        return 1


if __name__ == '__main__':
    exit(main())
