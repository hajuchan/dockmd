#!/usr/bin/env python3
"""apo 다리 빌더 — 검증된 holo 에서 리간드만 제거해 apo 계를 만든다.

핵심 원칙: **apo 를 따로 예측하거나 모델링하지 않는다.** 두 다리가 같은 부모
좌표에서 나와야 ΔΔG = ΔG_mut(holo) − ΔG_mut(apo) 에서 전역 구조 차이가 상쇄된다.
apo 를 독립적으로 만들면 그 구조 차이가 변이 효과를 덮어쓴다.

절차 (``golffree_strip_*`` 계열을 일반화):
    1. 평형화된 holo 프레임에서 리간드 분자만 제거
    2. 생긴 빈 공간을 물로 채움 (resolvate)
    3. 잔여 전하를 계산해 중화 (gmx genion 이 요구하는 '연속 용매 그룹' 문제를
       피하려 벌크 물을 직접 이온으로 치환)
    4. topol.top 을 부모에서 파생해 분자 개수 갱신
    5. 막·수용체 QC 와 검증

폐쇄형(occluded) 포켓 주의: 리간드가 빠지면 포켓이 무너지고 그 이완이 느리다.
apo 재평형화는 holo 보다 **길게** 잡고, ``insilico.analysis.water`` 의
물 개수 평탄역으로 수렴을 판정하라.

Usage:
    python -m insilico.fep.apo_builder \
        --structure holo_equil.gro --topology topol.top \
        --ligand-resname LIG --output-dir apo_leg
"""
from __future__ import annotations

import argparse
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ApoSystem:
    structure: Optional[Path] = None
    topology: Optional[Path] = None
    removed_atoms: int = 0
    residual_charge: float = 0.0
    ions_added: dict[str, int] = field(default_factory=dict)
    waters_converted: int = 0
    ok: bool = False
    note: str = ""


def _require_mda():
    try:
        import MDAnalysis  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("MDAnalysis 가 필요합니다:\n"
                         "    conda install -c conda-forge mdanalysis") from exc


def strip_ligand(structure: Path, ligand_resname: str, out_structure: Path) -> int:
    """리간드 분자를 제거한 구조를 쓴다. 반환값은 제거된 원자 수."""
    _require_mda()
    import MDAnalysis as mda

    u = mda.Universe(str(structure))
    lig = u.select_atoms(f"resname {ligand_resname}")
    if lig.n_atoms == 0:
        raise ValueError(f"리간드를 찾지 못했습니다: resname {ligand_resname}")
    keep = u.select_atoms(f"not (resname {ligand_resname})")
    out_structure.parent.mkdir(parents=True, exist_ok=True)
    keep.write(str(out_structure))
    logger.info("리간드 제거: %d원자 (%s) -> 남은 %d원자",
                lig.n_atoms, ligand_resname, keep.n_atoms)
    return int(lig.n_atoms)


def ligand_charge_from_topology(topology: Path, ligand_resname: str) -> Optional[float]:
    """topol.top / itp 에서 리간드 분자의 총 전하를 읽는다.

    [ atoms ] 섹션의 charge 열(7번째)을 합산한다. 찾지 못하면 None.
    """
    text = topology.read_text(encoding="utf-8", errors="replace")
    # 포함된 itp 까지 뒤진다
    texts = [text]
    for inc in re.findall(r'^\s*#include\s+"([^"]+)"', text, re.MULTILINE):
        cand = topology.parent / inc
        if cand.exists():
            texts.append(cand.read_text(encoding="utf-8", errors="replace"))

    for t in texts:
        blocks = re.split(r"\[\s*moleculetype\s*\]", t)
        for b in blocks[1:]:
            name_m = re.search(r"^\s*(\S+)\s+\d+", b, re.MULTILINE)
            if not name_m or name_m.group(1).upper() != ligand_resname.upper():
                continue
            am = re.search(r"\[\s*atoms\s*\](.*?)(\[|\Z)", b, re.DOTALL)
            if not am:
                continue
            total = 0.0
            for line in am.group(1).splitlines():
                st = line.strip()
                if not st or st.startswith((";", "#")):
                    continue
                cols = st.split()
                if len(cols) >= 7:
                    try:
                        total += float(cols[6])
                    except ValueError:
                        continue
            return total
    return None


def derive_topology(parent_top: Path, out_top: Path, ligand_resname: str,
                    ion_delta: Optional[dict[str, int]] = None,
                    water_delta: int = 0, water_resname: str = "SOL") -> Path:
    """부모 topol.top 에서 apo 용 top 을 파생한다 — 손으로 쓰지 않는다.

    [ molecules ] 에서 리간드 줄을 지우고, 이온·물 개수를 보정한다.
    나머지(지질, force field include)는 그대로 둔다.
    """
    lines = parent_top.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    in_mol = False
    for line in lines:
        st = line.strip()
        if st.startswith("["):
            in_mol = st.replace(" ", "").lower().startswith("[molecules]")
            out.append(line)
            continue
        if in_mol and st and not st.startswith((";", "#")):
            cols = st.split()
            if len(cols) >= 2:
                name, cnt = cols[0], cols[1]
                if name.upper() == ligand_resname.upper():
                    logger.info("[molecules] 리간드 줄 제거: %s", st)
                    continue
                if water_delta and name.upper() == water_resname.upper():
                    try:
                        new = int(cnt) + water_delta
                        out.append(f"{name:<20s} {new}")
                        logger.info("[molecules] %s %s -> %d", name, cnt, new)
                        continue
                    except ValueError:
                        pass
                if ion_delta and name.upper() in {k.upper() for k in ion_delta}:
                    key = next(k for k in ion_delta if k.upper() == name.upper())
                    try:
                        new = int(cnt) + ion_delta[key]
                        out.append(f"{name:<20s} {new}")
                        logger.info("[molecules] %s %s -> %d", name, cnt, new)
                        continue
                    except ValueError:
                        pass
        out.append(line)
    out_top.parent.mkdir(parents=True, exist_ok=True)
    out_top.write_text("\n".join(out) + "\n", encoding="utf-8")
    return out_top


def plan_neutralisation(residual_charge: float,
                        cation: str = "NA", anion: str = "CL") -> dict[str, int]:
    """잔여 전하를 중화하는 데 필요한 이온 수.

    리간드가 −1 이었다면 제거 후 계는 +1 이 되므로 음이온을 1개 더해야 한다.
    벌크 물을 이온으로 치환하는 방식이므로 물 개수는 같은 수만큼 줄어든다.
    """
    q = int(round(residual_charge))
    if q == 0:
        return {}
    return {anion: q} if q > 0 else {cation: -q}


def build(structure: Path, topology: Path, ligand_resname: str, output_dir: Path,
          cation: str = "NA", anion: str = "CL",
          water_resname: str = "SOL") -> ApoSystem:
    """holo -> apo 계를 만든다 (구조 + 파생 topology + 중화 계획)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    res = ApoSystem()

    apo_struct = output_dir / f"apo{structure.suffix or '.gro'}"
    try:
        res.removed_atoms = strip_ligand(structure, ligand_resname, apo_struct)
    except Exception as exc:
        res.note = f"리간드 제거 실패: {exc}"
        return res
    res.structure = apo_struct

    qlig = ligand_charge_from_topology(topology, ligand_resname)
    if qlig is None:
        logger.warning("토폴로지에서 리간드 전하를 읽지 못했습니다 — 0 으로 가정합니다. "
                       "하전 리간드라면 --ligand-charge 로 지정하십시오")
        qlig = 0.0
    res.residual_charge = -qlig          # 리간드를 빼면 계 전하는 −q 만큼 변한다
    res.ions_added = plan_neutralisation(res.residual_charge, cation, anion)
    res.waters_converted = sum(res.ions_added.values())
    logger.info("리간드 전하 %.2f -> 제거 후 잔여 전하 %+.2f -> 이온 %s (물 %d개 치환)",
                qlig, res.residual_charge, res.ions_added or "없음", res.waters_converted)

    res.topology = derive_topology(
        topology, output_dir / "topol_apo.top", ligand_resname,
        ion_delta=res.ions_added, water_delta=-res.waters_converted,
        water_resname=water_resname)
    res.ok = True
    res.note = ("apo 재평형화는 holo 보다 길게. insilico.analysis.water 의 "
                "물 개수 평탄역으로 수렴을 판정할 것")
    return res


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", type=Path, required=True,
                   help="평형화된 holo 구조 (.gro/.pdb)")
    p.add_argument("--topology", type=Path, required=True, help="부모 topol.top")
    p.add_argument("--ligand-resname", default="LIG")
    p.add_argument("--ligand-charge", type=float, default=None,
                   help="토폴로지에서 못 읽을 때 직접 지정")
    p.add_argument("--cation", default="NA")
    p.add_argument("--anion", default="CL")
    p.add_argument("--water-resname", default="SOL")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    res = build(args.structure, args.topology, args.ligand_resname, args.output_dir,
                args.cation, args.anion, args.water_resname)
    if args.ligand_charge is not None and res.ok:
        res.residual_charge = -args.ligand_charge
        res.ions_added = plan_neutralisation(res.residual_charge, args.cation, args.anion)
        res.waters_converted = sum(res.ions_added.values())
        derive_topology(args.topology, args.output_dir / "topol_apo.top",
                        args.ligand_resname, res.ions_added, -res.waters_converted,
                        args.water_resname)
        logger.info("--ligand-charge 로 재계산: 이온 %s", res.ions_added or "없음")
    if not res.ok:
        logger.error(res.note)
        return 1
    logger.info("apo 구조: %s", res.structure)
    logger.info("apo 토폴로지: %s", res.topology)
    logger.info("%s", res.note)
    logger.info("다음: 물 채우기(gmx solvate 또는 strip_fillvoid)와 최소화 후 "
                "장시간 재평형화")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
