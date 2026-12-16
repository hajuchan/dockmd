#!/usr/bin/env python3
"""pmx 하이브리드 구조·토폴로지 생성 — FEP 경로의 변이 도입.

FEP 경로에서는 **변이체 구조라는 것이 없다.** 하나의 하이브리드 토폴로지가
λ=0 에서 야생형, λ=1 에서 변이체로 작동하고 변환은 시뮬레이션 중에 일어난다.
덕분에 "변이체를 독립 모델링하지 말라"는 제약이 구조적으로 지켜진다.

3단계 (pmx 공식 절차):
    1. pmx mutate   : 하이브리드 잔기를 넣은 구조
    2. gmx pdb2gmx  : 그 구조의 토폴로지 (force field 는 *-mut 변종)
    3. pmx gentop   : 토폴로지의 B-state 칸을 채움  ← 빠뜨리면 변환이 일어나지 않는다

막 시스템 주의: pmx 는 단백질 외 분자를 버리므로, 막·리간드가 있는 계는
단백질만 추출해 여기를 통과시킨 뒤 ``insilico.fep.topology_splice`` 로
원래 topol.top 에 체인별 .itp 를 끼워 넣는다.

Usage:
    python -m insilico.mutate.hybrid \
        --input protein.pdb --mutations mutations.txt \
        --forcefield amber99sb-star-ildn-mut --output-dir hybrid_T205A
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_FF = "amber99sb-star-ildn-mut"
DEFAULT_WATER = "tip3p"


@dataclass
class HybridResult:
    structure: Optional[Path] = None          # 하이브리드 잔기를 담은 구조
    topology: Optional[Path] = None           # B-state 가 채워진 top
    chain_itps: list[Path] = field(default_factory=list)
    forcefield: str = DEFAULT_FF
    ok: bool = False
    note: str = ""


def _require(name: str) -> str:
    exe = shutil.which(name)
    if exe is None:  # pragma: no cover
        hint = ("conda install -c conda-forge gromacs" if name.startswith("gmx")
                else "pip install . (pmx develop 브랜치)")
        raise SystemExit(f"{name} 를 찾지 못했습니다.\n    {hint}")
    return exe


def _run(cmd: list[str], cwd: Path, log: str, stdin: Optional[str] = None) -> bool:
    logger.info("실행: %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, input=stdin)
    (cwd / log).write_text((proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""),
                           encoding="utf-8")
    if proc.returncode != 0:
        logger.error("실패 (rc=%d) — 로그: %s", proc.returncode, cwd / log)
        return False
    return True


def available_forcefields() -> list[str]:
    """pmx 가 제공하는 하이브리드 force field 목록(= $GMXLIB/mutff 의 디렉터리)."""
    import os
    gmxlib = os.environ.get("GMXLIB")
    if not gmxlib:
        logger.warning("GMXLIB 이 설정되지 않았습니다 — `pmx gmxlib` 로 설정하십시오")
        return []
    root = Path(gmxlib)
    if not root.exists():
        return []
    return sorted(p.name.replace(".ff", "") for p in root.iterdir()
                  if p.is_dir() and p.name.endswith(".ff"))


def make_hybrid(input_pdb: Path, mutations: Path, output_dir: Path,
                forcefield: str = DEFAULT_FF, water: str = DEFAULT_WATER,
                keep_resid: bool = True) -> HybridResult:
    """하이브리드 구조와 B-state 토폴로지를 만든다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    res = HybridResult(forcefield=forcefield)
    pmx = _require("pmx")
    gmx = shutil.which("gmx") or shutil.which("gmx_mpi")
    if gmx is None:  # pragma: no cover
        raise SystemExit("gmx 를 찾지 못했습니다:\n    conda install -c conda-forge gromacs")

    local_in = output_dir / "input.pdb"
    shutil.copy(input_pdb, local_in)
    local_mut = output_dir / "mutations.txt"
    shutil.copy(mutations, local_mut)

    # 1) pmx mutate — --keep_resid 는 다중 체인에서 필수
    mutated = output_dir / "mutant.pdb"
    cmd = [pmx, "mutate", "-f", local_in.name, "-o", mutated.name,
           "-ff", forcefield, "--script", local_mut.name]
    if keep_resid:
        cmd.append("--keep_resid")
    else:
        logger.warning("--keep_resid 없이 실행합니다 — 다중 체인에서는 변이가 "
                       "엉뚱한 잔기에 들어갈 수 있습니다")
    if not _run(cmd, output_dir, "01_mutate.log"):
        res.note = "pmx mutate 실패"
        return res
    res.structure = mutated

    # 2) pdb2gmx — 같은 force field 로
    conf, top = output_dir / "conf.pdb", output_dir / "topol.top"
    if not _run([gmx, "pdb2gmx", "-f", mutated.name, "-o", conf.name,
                 "-p", top.name, "-ff", forcefield, "-water", water],
                output_dir, "02_pdb2gmx.log"):
        res.note = "pdb2gmx 실패 — 누락 원자가 있으면 PDBFixer/Rosetta 로 먼저 복원하십시오"
        return res

    # 3) pmx gentop — B-state 를 채운다 (이 단계가 빠지면 변환이 일어나지 않음)
    newtop = output_dir / "newtop.top"
    if not _run([pmx, "gentop", "-p", top.name, "-o", newtop.name],
                output_dir, "03_gentop.log"):
        res.note = "pmx gentop 실패"
        return res

    res.topology = newtop
    res.chain_itps = sorted(output_dir.glob("*Protein_chain_*.itp"))
    res.structure = conf
    res.ok = True
    logger.info("하이브리드 생성 완료: %s / %s (chain itp %d개)",
                conf.name, newtop.name, len(res.chain_itps))
    return res


def verify_b_state(topology: Path) -> dict[str, int]:
    """B-state 가 실제로 채워졌는지 확인한다 — gentop 누락의 가장 흔한 증상.

    [ atoms ] 섹션에서 typeB/chargeB 열이 있는 줄 수를 센다.
    """
    n_atoms = n_bstate = 0
    in_atoms = False
    for line in topology.read_text(encoding="utf-8", errors="replace").splitlines():
        st = line.strip()
        if st.startswith("["):
            in_atoms = st.replace(" ", "").lower().startswith("[atoms]")
            continue
        if not in_atoms or not st or st.startswith((";", "#")):
            continue
        cols = st.split()
        if len(cols) >= 8:
            n_atoms += 1
            if len(cols) >= 11:       # typeB chargeB massB 가 붙은 경우
                n_bstate += 1
    return {"atoms": n_atoms, "with_b_state": n_bstate}


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="단백질만 담긴 PDB")
    p.add_argument("--mutations", type=Path, required=True,
                   help="insilico.mutate.spec 이 만든 3열 파일")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--forcefield", default=DEFAULT_FF)
    p.add_argument("--water", default=DEFAULT_WATER)
    p.add_argument("--no-keep-resid", action="store_true")
    p.add_argument("--list-forcefields", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.list_forcefields:
        ffs = available_forcefields()
        print("\n".join(ffs) if ffs else "(GMXLIB 미설정 또는 비어 있음)")
        return 0

    res = make_hybrid(args.input, args.mutations, args.output_dir,
                      args.forcefield, args.water, not args.no_keep_resid)
    if not res.ok:
        logger.error("하이브리드 생성 실패: %s", res.note)
        return 1
    chk = verify_b_state(res.topology)
    logger.info("B-state 점검: atoms %d / B-state 있는 줄 %d", chk["atoms"], chk["with_b_state"])
    if chk["with_b_state"] == 0:
        logger.error("B-state 가 비어 있습니다 — pmx gentop 이 제대로 돌지 않았습니다")
        return 1
    logger.info("막 시스템이라면 다음: insilico.fep.topology_splice 로 "
                "원래 topol.top 에 체인 itp 를 끼워 넣으십시오")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
