#!/usr/bin/env python3
"""SQM 포즈 재채점 — 매몰 포켓에서 native 포즈와 decoy 를 가른다.

왜 포즈 게이트에 넣는가: 폐쇄형 포켓에서는 MD 안정성이 약한 검증이다(틀린 포즈도
빠져나가지 못하고 갇힌다). 문헌에서 QM/SQM 정밀화가 기여한다고 보고된 지점이
바로 native 포즈와 decoy 의 구별이므로, 포즈 앙상블의 순위 매기기에 들어갈 자리가 있다.

계산하는 것 — 절단 포켓 상호작용 에너지:
    E_int = E(pocket+ligand) − E(pocket) − E(ligand)
포켓은 리간드 주변 whole-residue 로 잘라내고, 끊긴 펩타이드 결합은 수소로 캡핑한다.
이는 근사다: 장거리 정전기와 포켓 밖 분극이 빠진다. 따라서 **같은 수용체의 포즈끼리
비교**하는 용도로만 쓴다(서로 다른 수용체·변이체 간 비교에는 쓰지 말 것).

엔진: xtb (GFN2-xTB). 설치:
    conda install -c conda-forge xtb

Usage:
    python -m insilico.validate.sqm_score \
        --complex pose_001.pdb --ligand-resname LIG \
        --radius 6.0 --solvent water --output pose_001_sqm.json
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

HARTREE_TO_KCAL = 627.5094740631


@dataclass
class SQMScore:
    label: str
    e_int_kcal: Optional[float] = None
    e_complex_h: Optional[float] = None
    e_pocket_h: Optional[float] = None
    e_ligand_h: Optional[float] = None
    n_pocket_residues: Optional[int] = None
    n_atoms_complex: Optional[int] = None
    charge_pocket: Optional[int] = None
    charge_ligand: Optional[int] = None
    solvent: Optional[str] = None
    note: str = ""

    def __str__(self) -> str:  # pragma: no cover
        v = "n/a" if self.e_int_kcal is None else f"{self.e_int_kcal:+.2f}"
        return f"{self.label}: E_int(절단포켓, GFN2) = {v} kcal/mol"


def _require(name: str) -> str:
    exe = shutil.which(name)
    if exe is None:  # pragma: no cover
        raise SystemExit(f"{name} 를 찾지 못했습니다:\n    conda install -c conda-forge {name}")
    return exe


def _require_mda():
    try:
        import MDAnalysis  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("MDAnalysis 가 필요합니다:\n"
                         "    conda install -c conda-forge mdanalysis") from exc


def extract_pocket(complex_pdb: Path, ligand_resname: str, radius: float,
                   out_dir: Path) -> tuple[Path, Path, Path, int, int]:
    """리간드 주변 whole-residue 포켓을 잘라 3개의 xyz 를 쓴다.

    끊긴 펩타이드 결합은 수소로 캡핑한다(잘린 N/C 말단 쪽에 H 추가). 캡핑은
    MDAnalysis 의 결합 정보 없이 기하만으로 하므로, 각 조각의 말단 N·C 에
    수소를 하나씩 붙이는 단순 방식이다 — 전하 중성화 목적이지 구조 정밀화가 아니다.
    """
    _require_mda()
    import MDAnalysis as mda
    import numpy as np

    u = mda.Universe(str(complex_pdb))
    lig = u.select_atoms(f"resname {ligand_resname}")
    if lig.n_atoms == 0:
        # 펩타이드 리간드는 아미노산 resname 들로 이루어져 단일 resname 으로 잡히지 않는다.
        # 그리고 20잔기면 절단 포켓이 수백 원자가 되어 GFN2 비용이 소분자와 전혀 다르다 —
        # 여기서 분명히 거부하고 그 이유를 말한다.
        raise ValueError(
            f"리간드를 찾지 못했습니다: resname {ligand_resname}\n"
            "  펩타이드 리간드라면 이 모듈로는 채점할 수 없습니다 — 아미노산 resname 들로\n"
            "  이루어져 단일 resname 으로 선택되지 않고, 20잔기면 절단 포켓이 수백 원자가\n"
            "  되어 GFN2 비용이 소분자와 다릅니다. 펩타이드 포즈 순위는 계면 지표나\n"
            "  MM-GBSA(fep/endpoint.py) 쪽이 맞습니다.")

    pocket = u.select_atoms(
        f"byres (protein and around {radius} (resname {ligand_resname}))")
    if pocket.n_atoms == 0:
        raise ValueError("포켓 잔기를 찾지 못했습니다 — radius 를 키우십시오")
    n_res = len(pocket.residues)
    logger.info("포켓 %d잔기 %d원자 / 리간드 %d원자",
                n_res, pocket.n_atoms, lig.n_atoms)

    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_xyz(ag, path: Path, extra: list[tuple[str, np.ndarray]] = ()):
        names = [a.element.strip() if getattr(a, "element", "") else a.name[0]
                 for a in ag]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"{ag.n_atoms + len(extra)}\n{path.stem}\n")
            for nm, pos in zip(names, ag.positions):
                fh.write(f"{nm:2s} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f}\n")
            for nm, pos in extra:
                fh.write(f"{nm:2s} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f}\n")

    # 캡핑 수소: 각 연속 조각의 말단 N / C 에서 1.0 Å 바깥으로
    caps: list[tuple[str, "np.ndarray"]] = []
    resids = sorted({int(r.resid) for r in pocket.residues})
    frags, cur = [], [resids[0]]
    for a, b in zip(resids, resids[1:]):
        (cur.append(b) if b == a + 1 else (frags.append(cur), cur := [b]))
    frags.append(cur)
    for fr in frags:
        for rid, atname in ((fr[0], "N"), (fr[-1], "C")):
            sel = pocket.select_atoms(f"resid {rid} and name {atname}")
            ca = pocket.select_atoms(f"resid {rid} and name CA")
            if sel.n_atoms and ca.n_atoms:
                v = sel.positions[0] - ca.positions[0]
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    caps.append(("H", sel.positions[0] + v / nrm * 1.0))
    logger.info("캡핑 수소 %d개 (조각 %d개)", len(caps), len(frags))

    f_cx = out_dir / "complex.xyz"
    f_pk = out_dir / "pocket.xyz"
    f_lg = out_dir / "ligand.xyz"
    _write_xyz(pocket + lig, f_cx, caps)
    _write_xyz(pocket, f_pk, caps)
    _write_xyz(lig, f_lg)

    q_pocket = int(round(float(sum(getattr(a, "charge", 0.0) for a in pocket))))
    q_lig = int(round(float(sum(getattr(a, "charge", 0.0) for a in lig))))
    return f_cx, f_pk, f_lg, q_pocket, q_lig


def xtb_energy(xyz: Path, charge: int = 0, solvent: Optional[str] = "water",
               gfn: int = 2, workdir: Optional[Path] = None) -> Optional[float]:
    """xtb 단일점 에너지(Hartree). 실패하면 None."""
    exe = _require("xtb")
    wd = workdir or xyz.parent
    cmd = [exe, xyz.name, "--gfn", str(gfn), "--sp", "--chrg", str(charge)]
    if solvent:
        cmd += ["--alpb", solvent]
    proc = subprocess.run(cmd, cwd=wd, capture_output=True, text=True)
    (wd / f"{xyz.stem}_xtb.log").write_text(
        (proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""), encoding="utf-8")
    m = re.search(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", proc.stdout or "")
    if m:
        return float(m.group(1))
    logger.error("xtb 에너지를 읽지 못했습니다: %s", wd / f"{xyz.stem}_xtb.log")
    return None


def score(complex_pdb: Path, ligand_resname: str = "LIG", radius: float = 6.0,
          solvent: Optional[str] = "water", gfn: int = 2,
          ligand_charge: Optional[int] = None, label: Optional[str] = None,
          keep: Optional[Path] = None) -> SQMScore:
    """절단 포켓 상호작용 에너지를 계산한다."""
    lbl = label or complex_pdb.stem
    tmp = keep or Path(tempfile.mkdtemp(prefix="sqm_"))
    f_cx, f_pk, f_lg, q_pk, q_lg = extract_pocket(complex_pdb, ligand_resname, radius, tmp)
    if ligand_charge is not None:
        q_lg = ligand_charge

    e_cx = xtb_energy(f_cx, q_pk + q_lg, solvent, gfn, tmp)
    e_pk = xtb_energy(f_pk, q_pk, solvent, gfn, tmp)
    e_lg = xtb_energy(f_lg, q_lg, solvent, gfn, tmp)

    res = SQMScore(label=lbl, e_complex_h=e_cx, e_pocket_h=e_pk, e_ligand_h=e_lg,
                   charge_pocket=q_pk, charge_ligand=q_lg, solvent=solvent,
                   note="절단 포켓 근사 — 같은 수용체의 포즈끼리만 비교할 것")
    if None not in (e_cx, e_pk, e_lg):
        res.e_int_kcal = (e_cx - e_pk - e_lg) * HARTREE_TO_KCAL
    try:
        res.n_pocket_residues = int(Path(f_pk).read_text().splitlines()[0])
    except Exception:  # pragma: no cover
        pass
    return res


def rank_poses(scores: list[SQMScore]) -> list[tuple[str, float]]:
    """E_int 오름차순(음수일수록 유리) 포즈 순위."""
    ok = [(s.label, s.e_int_kcal) for s in scores if s.e_int_kcal is not None]
    return sorted(ok, key=lambda x: x[1])


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--complex", type=Path, required=True, nargs="+",
                   help="복합체 PDB. 여러 개 주면 포즈 순위까지 낸다")
    p.add_argument("--ligand-resname", default="LIG")
    p.add_argument("--radius", type=float, default=6.0)
    p.add_argument("--solvent", default="water", help="ALPB 용매. 'none' 이면 기체상")
    p.add_argument("--gfn", type=int, default=2)
    p.add_argument("--ligand-charge", type=int, default=None)
    p.add_argument("--keep-dir", type=Path, default=None, help="중간 xyz/로그 보존 위치")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    solvent = None if str(args.solvent).lower() in {"none", ""} else args.solvent
    results = []
    for i, pdb in enumerate(args.complex):
        keep = (args.keep_dir / pdb.stem) if args.keep_dir else None
        res = score(pdb, args.ligand_resname, args.radius, solvent, args.gfn,
                    args.ligand_charge, keep=keep)
        print(res)
        results.append(res)

    payload = {"scores": [asdict(r) for r in results],
               "ranking": rank_poses(results)}
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("저장: %s", args.output)
    if len(results) > 1:
        logger.info("포즈 순위(유리한 쪽부터): %s",
                    ", ".join(f"{n}({v:+.1f})" for n, v in payload["ranking"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
