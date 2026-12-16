#!/usr/bin/env python3
"""소분자를 포켓에 배치한다 — smina 래퍼.

왜 이 단계가 있는가
-------------------
소분자는 cofold 에 넣지 않는다(Golf 가 포켓을 holo 로 고정하므로 리간드가 필요 없고,
리간드마다 수용체를 새로 예측하면 리간드 간 비교에 수용체 예측의 차이가 섞인다).
그래서 리간드를 **여기서** 넣는다. ``refine_redock`` 은 입력에 이미 리간드가 있어야
하므로(복합체를 떼어내 SurfDock 에 넘기는 구조) 리간드 없는 골격에는 쓸 수 없다.

예측 포켓에 강체 도킹을 하는 것은 교차도킹 영역이고, 거기서 성공률이 크게 떨어진다는
보고가 있다. 완화책은 **포켓 유연성**이며, 이 파이프라인에서는 뒤따르는
``refine_relax``(Rosetta FastRelax) 와 ``refine_mlip``(AIMNet2 곁사슬 최적화) 이 그 역할을
한다. 백본이 틀린 경우는 어느 쪽으로도 구제되지 않으므로 1단계의 ``vs_exp`` 에서 걸러야 한다.

박스 중심을 정하는 순서
-----------------------
    1. ``pocket.center``                 좌표를 직접 준 경우
    2. 실험 구조의 리간드 중심           GPCR 문헌이 쓴 방식(템플릿 리간드 중심)
    3. ``pocket.bw`` 잔기들의 중심       BW 로 포켓을 정의한 경우
    4. 없으면 **거부**                   중심을 추측하지 않는다 — 엉뚱한 포켓에 도킹하면
                                         하류 전체가 조용히 틀린다

smina 플래그(``-r -l --center_x --size_x --num_modes --exhaustiveness --out``)는 설치본에
대고 확인하지 않았다. 처음 돌릴 때 ``--dry-run`` 으로 명령을 먼저 확인할 것.

    python -m insilico.structure.dock \\
        --receptor fix/BEST_fixed.pdb --smiles 'CCC(=O)[O-]' \\
        --ligand-resname PRP --reference 8f76.pdb \\
        --output-dir dock/ --n-poses 10
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_BOX = 22.0          # Å, class A GPCR 오르토스테릭 포켓을 덮는 크기
DEFAULT_EXHAUSTIVENESS = 16


class DockError(RuntimeError):
    pass


# ---------------------------------------------------------------- 좌표
def _atoms(pdb: Path):
    """(resname, resid, chain, x, y, z) 를 순수 파싱으로."""
    for ln in Path(pdb).read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")):
            continue
        try:
            yield (ln[17:20].strip(), int(ln[22:26]), ln[21].strip(),
                   float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        except ValueError:
            continue


def _centroid(points) -> tuple[float, float, float]:
    pts = list(points)
    if not pts:
        raise DockError("중심을 계산할 원자가 없습니다")
    n = len(pts)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n,
            sum(p[2] for p in pts) / n)


def ligand_centroid(pdb: Path, resname: str) -> tuple[float, float, float]:
    pts = [(x, y, z) for rn, _, _, x, y, z in _atoms(pdb) if rn == resname.strip()]
    if not pts:
        raise DockError(
            f"{Path(pdb).name} 에 리간드 {resname} 가 없습니다 — "
            "참조 구조의 리간드 resname 을 확인하십시오")
    return _centroid(pts)


def bw_pocket_centroid(pdb: Path, receptor_json: Path, bw_list) -> tuple[float, float, float]:
    """BW 로 지정한 포켓 잔기들의 중심. receptor.json 이 BW->resid 를 준다."""
    from insilico.receptor import Receptor
    rec = Receptor.from_json(receptor_json)
    resids = {rec.resid_of(b) for b in bw_list}
    pts = [(x, y, z) for _, rid, _, x, y, z in _atoms(pdb) if rid in resids]
    if not pts:
        raise DockError(
            f"구조에서 포켓 잔기 {sorted(resids)} 를 찾지 못했습니다 — "
            "receptor.json 의 번호와 구조의 번호가 어긋났을 수 있습니다")
    return _centroid(pts)


def pocket_center(receptor: Path, *, center=None, reference: Path = None,
                  ligand_resname: str = "LIG", receptor_json: Path = None,
                  bw_list=None) -> tuple[tuple[float, float, float], str]:
    """박스 중심과 그 출처. 정할 수 없으면 예외 — 추측하지 않는다."""
    if center:
        if len(center) != 3:
            raise DockError("pocket.center 는 좌표 세 개여야 합니다")
        return (float(center[0]), float(center[1]), float(center[2])), "pocket.center"
    if reference and Path(reference).exists():
        return ligand_centroid(reference, ligand_resname), \
               f"실험 구조의 리간드 중심 ({Path(reference).name}:{ligand_resname})"
    if bw_list and receptor_json and Path(receptor_json).exists():
        return bw_pocket_centroid(receptor, receptor_json, bw_list), \
               f"BW 포켓 잔기 중심 ({', '.join(map(str, bw_list))})"
    raise DockError(
        "도킹 박스 중심을 정할 수 없습니다. 다음 중 하나를 주십시오:\n"
        "  --center X Y Z                    좌표 직접\n"
        "  --reference <실험구조.pdb>         그 리간드 중심 (GPCR 문헌의 방식)\n"
        "  --receptor-json + --pocket-bw      BW 로 포켓 지정\n"
        "중심을 추측하면 엉뚱한 포켓에 도킹되고 하류 전체가 조용히 틀립니다")


# ---------------------------------------------------------------- 리간드
def sdf_from_smiles(smiles: str, dest: Path, *, n_conformers: int = 8,
                    resname: str = "LIG", seed: int = 0xC0FFEE) -> tuple[Path, int]:
    """SMILES -> 3D conformer 앙상블 SDF. rdkit ETKDGv3 + MMFF.

    Glide 가 LigPrep/ConfGen 으로 conformer 를 미리 만들어 두는 자리에 해당한다.
    강체 수용체 도킹에서 리간드의 내부 자유도는 **입력 conformer 집합이 덮는 만큼만**
    탐색되므로, 하나만 넣으면 그 conformer 근방만 본다. 냄새물질은 작아서 N 을 늘려도
    비용이 거의 없다.

    (파일, 실제로 만들어진 conformer 수) 를 돌려준다. 요청한 수보다 적을 수 있다 —
    작고 단단한 분자는 서로 다른 conformer 가 그만큼 나오지 않는다.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise DockError(
            "rdkit 이 없어 SMILES 에서 3D 구조를 만들 수 없습니다. "
            "`conda install -c conda-forge rdkit` 후 다시 실행하십시오") from exc
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise DockError(f"rdkit 이 SMILES 를 파싱하지 못했습니다: {smiles}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.5          # 사실상 같은 conformer 는 버린다
    params.useSmallRingTorsions = True
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=int(n_conformers), params=params)
    if not len(ids):
        # 가지치기 때문에 하나도 못 얻는 경우가 있어 한 번만 완화해 재시도한다
        params.pruneRmsThresh = -1.0
        ids = AllChem.EmbedMultipleConfs(mol, numConfs=int(n_conformers), params=params)
    if not len(ids):
        raise DockError(f"3D 좌표 생성에 실패했습니다: {smiles}")
    try:
        AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)
    except Exception as exc:                                      # noqa: BLE001
        logger.warning("MMFF 최적화를 건너뜁니다 (%s) — ETKDG 좌표를 그대로 씁니다", exc)

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(dest))
    for cid in ids:
        mol.SetProp("_Name", f"{resname}_conf{cid}")
        writer.write(mol, confId=cid)
    writer.close()
    return dest, len(ids)


# ---------------------------------------------------------------- 도킹
def build_command(receptor: Path, ligand: Path, out_sdf: Path,
                  center: tuple[float, float, float], *, box: float = DEFAULT_BOX,
                  n_poses: int = 10, exhaustiveness: int = DEFAULT_EXHAUSTIVENESS,
                  scoring: str = None, seed: int = 42, cpu: int = None,
                  exe: str = "smina") -> list[str]:
    cx, cy, cz = center
    cmd = [exe, "-r", str(receptor), "-l", str(ligand), "-o", str(out_sdf),
           "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}",
           "--center_z", f"{cz:.3f}",
           "--size_x", f"{box:g}", "--size_y", f"{box:g}", "--size_z", f"{box:g}",
           "--num_modes", str(n_poses), "--exhaustiveness", str(exhaustiveness),
           "--seed", str(seed)]
    if scoring:
        cmd += ["--scoring", scoring]
    if cpu:
        cmd += ["--cpu", str(cpu)]
    return cmd


def parse_sdf_poses(sdf: Path) -> list[dict]:
    """SDF 에서 포즈별 점수를 읽는다. smina 는 minimizedAffinity 태그를 남긴다."""
    text = Path(sdf).read_text(encoding="utf-8", errors="replace")
    blocks = [b for b in text.split("$$$$") if b.strip()]
    out = []
    for i, b in enumerate(blocks, 1):
        score = None
        lines = b.splitlines()
        for j, ln in enumerate(lines):
            if "minimizedAffinity" in ln or "<affinity>" in ln.lower():
                for nxt in lines[j + 1:j + 3]:
                    try:
                        score = float(nxt.strip().split()[0])
                        break
                    except (ValueError, IndexError):
                        continue
                if score is not None:
                    break
        out.append({"pose_id": f"dock_{i:03d}", "index": i, "affinity": score})
    return out


def write_complexes(receptor: Path, sdf: Path, out_dir: Path, *,
                    ligand_resname: str = "LIG", chain: str = "L") -> list[Path]:
    """포즈마다 수용체+리간드 복합체 PDB 를 쓴다.

    하류 단계(refine_relax / refine_mlip / membrane_md)가 **리간드가 든 복합체**를
    기대하므로, 도킹 결과를 그 형태로 되돌려 줘야 파이프라인이 이어진다.
    """
    try:
        from rdkit import Chem, RDLogger
    except ImportError as exc:
        raise DockError(
            "rdkit 이 없어 SDF 포즈를 복합체 PDB 로 합칠 수 없습니다") from exc
    RDLogger.DisableLog("rdApp.*")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_lines = [ln for ln in Path(receptor).read_text(
        encoding="utf-8", errors="replace").splitlines()
        if ln.startswith(("ATOM  ", "HETATM", "SSBOND", "CRYST1"))]
    written = []
    supplier = Chem.SDMolSupplier(str(sdf), removeHs=False)
    for i, mol in enumerate(supplier, 1):
        if mol is None:
            logger.warning("포즈 %d 를 읽지 못해 건너뜁니다", i)
            continue
        pdb_block = Chem.MolToPDBBlock(mol, flavor=4).splitlines()
        lig = []
        for ln in pdb_block:
            if ln.startswith(("ATOM  ", "HETATM")):
                ln = "HETATM" + ln[6:17] + f"{ligand_resname:>3}" + f" {chain}" + ln[22:]
                lig.append(ln)
        dest = out_dir / f"dock_{i:03d}.pdb"
        dest.write_text("\n".join(rec_lines + lig) + "\nEND\n", encoding="utf-8")
        written.append(dest)
    return written


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="insilico.structure.dock", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--receptor", type=Path, required=True, help="리간드 없는 수용체 PDB")
    p.add_argument("--smiles", default=None, help="리간드 SMILES")
    p.add_argument("--ligand-sdf", type=Path, default=None, help="이미 만든 3D SDF")
    p.add_argument("--ligand-resname", default="LIG")
    p.add_argument("--output-dir", type=Path, default=Path("dock"))
    p.add_argument("--center", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    p.add_argument("--reference", type=Path, default=None,
                   help="실험 구조. 그 리간드 중심을 박스 중심으로 (GPCR 문헌의 방식)")
    p.add_argument("--reference-resname", default=None,
                   help="실험 구조 '안' 리간드의 resname. 교차 도킹(다른 리간드가 결합해 "
                        "있던 구조)에서는 도킹할 리간드의 resname 과 다르므로 따로 준다. "
                        "생략하면 --ligand-resname 을 쓴다 (같은 리간드 재도킹)")
    p.add_argument("--strip-resname", default=None,
                   help="도킹 전에 수용체에서 뗄 residue. 실험 홀로 구조를 수용체로 쓸 때 "
                        "원래 결합해 있던 리간드를 떼는 용도")
    p.add_argument("--receptor-json", type=Path, default=None)
    p.add_argument("--pocket-bw", action="append", default=None,
                   help="포켓을 정의할 BW 번호, 반복 가능 (예: --pocket-bw 6x51)")
    p.add_argument("--box", type=float, default=DEFAULT_BOX)
    p.add_argument("--n-poses", type=int, default=10,
                   help="도킹이 돌려줄 포즈 수 (smina --num_modes)")
    p.add_argument("--n-conformers", type=int, default=8,
                   help="입력 리간드 conformer 수. 강체 수용체 도킹에서는 입력 conformer 가 "
                        "덮는 만큼만 내부 자유도가 탐색된다 (Glide 의 ConfGen 자리)")
    p.add_argument("--exhaustiveness", type=int, default=DEFAULT_EXHAUSTIVENESS)
    p.add_argument("--scoring", default=None, help="smina 채점 함수 (기본: vinardo 아님)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", type=int, default=None)
    p.add_argument("--exe", default="smina")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    try:
        if not a.receptor.exists():
            raise DockError(f"수용체 구조가 없습니다: {a.receptor}")
        a.output_dir.mkdir(parents=True, exist_ok=True)

        receptor = a.receptor
        stripped_info = None
        if a.strip_resname:
            # 박스 중심을 먼저 잡는다. 떼고 나면 그 리간드가 없어서 중심을 못 찾는다.
            from ..fep.apo_builder import strip_ligand
            if a.reference is None and a.center is None:
                a.reference = a.receptor      # 떼기 전 구조에서 중심을 읽는다
            receptor = a.output_dir / "receptor_stripped.pdb"
            n = strip_ligand(a.receptor, a.strip_resname, receptor)
            stripped_info = {"from": str(a.receptor), "resname": a.strip_resname,
                             "n_atoms_removed": n, "receptor": str(receptor)}
            logger.info("수용체에서 %s 를 떼어냈습니다 (%d원자) -> %s",
                        a.strip_resname, n, receptor)
            logger.warning("실험 홀로 구조를 수용체로 씁니다. 곁사슬이 원래 리간드 모양으로 "
                           "굳어 있으므로 이것은 교차 도킹이며, 같은 리간드 재도킹보다 "
                           "정확도가 크게 떨어집니다. pose_check 의 충돌 항목을 보십시오")

        center, source = pocket_center(
            a.receptor if a.strip_resname else receptor,
            center=a.center, reference=a.reference,
            ligand_resname=a.reference_resname or a.ligand_resname,
            receptor_json=a.receptor_json, bw_list=a.pocket_bw)
        logger.info("박스 중심 (%.2f, %.2f, %.2f)  크기 %g Å  — 출처: %s",
                    *center, a.box, source)

        if a.ligand_sdf:
            lig = a.ligand_sdf
        elif a.smiles:
            lig, n_conf = sdf_from_smiles(
                a.smiles, a.output_dir / "ligand.sdf",
                n_conformers=a.n_conformers, resname=a.ligand_resname)
            logger.info("SMILES -> conformer %d개 (요청 %d) -> %s",
                        n_conf, a.n_conformers, lig.name)
            if n_conf < a.n_conformers:
                logger.info("   작고 단단한 분자는 서로 다른 conformer 가 적게 나옵니다")
        else:
            raise DockError("--smiles 또는 --ligand-sdf 가 필요합니다")

        out_sdf = a.output_dir / "poses.sdf"
        cmd = build_command(receptor, lig, out_sdf, center, box=a.box,
                            n_poses=a.n_poses, exhaustiveness=a.exhaustiveness,
                            scoring=a.scoring, seed=a.seed, cpu=a.cpu, exe=a.exe)
        logger.info("%s", " ".join(cmd))
        if a.dry_run:
            return 0
        if not shutil.which(a.exe):
            raise DockError(
                f"{a.exe} 를 찾을 수 없습니다. `conda install -c conda-forge smina` "
                "후 다시 실행하거나 --exe 로 경로를 주십시오")
        if subprocess.run(cmd).returncode != 0:
            raise DockError("도킹이 실패했습니다")

        poses = parse_sdf_poses(out_sdf)
        complexes = write_complexes(receptor, out_sdf, a.output_dir,
                                    ligand_resname=a.ligand_resname)
        for pose, path in zip(poses, complexes):
            pose["path"] = str(path)
        manifest = {"center": list(center), "center_source": source, "box": a.box,
                    "receptor": str(receptor), "poses": poses}
        if stripped_info:
            # 교차 도킹이었다는 사실이 결과 파일에 남아야 한다. 나중에 RMSD 를 보고
            # '왜 이렇게 나쁘지' 할 때 이 한 줄이 답이다.
            manifest["cross_docking"] = stripped_info
        (a.output_dir / "poses.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("포즈 %d개 -> %s", len(complexes), a.output_dir)
        for pose in poses[:5]:
            logger.info("   %s  affinity=%s", pose["pose_id"], pose["affinity"])
        return 0
    except DockError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
