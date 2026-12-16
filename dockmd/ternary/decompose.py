#!/usr/bin/env python3
"""계에서 구성요소 하나를 떼어내고 상자를 다시 유효하게 만든다.

왜 필요한가
-----------
이중차분(ΔΔG)은 언제나 "무엇을 떼었는가" 로 의미가 정해진다.

    리간드를 뗌   -> ΔΔG of 리간드 결합   = 변이의 **친화도** 효과
    Gα 를 뗌      -> ΔΔG of Golf 커플링   = 변이의 **커플링** 효과 (효능에 인접)

같은 pmx 기계(``fep/cycle.py``)가 두 경우를 모두 처리하며, 다른 것은 떼는 대상뿐이다.
이 모듈이 그 "떼기" 를 역할 이름 하나로 일반화한다.

복구된 단계 순서 (2026-12-16)
------------------------------
원래 이 순서는 ``build_golffree_arms.sh`` 에 있었고 **그 파일은 저장소에 없다.**
아래는 각 모듈의 usage 서명과 산출물 이름에서 데이터 흐름을 따라 복구한 것이다.
복구이지 원본이 아니므로, 처음 돌릴 때 각 단계의 산출물을 확인하십시오.

    1  strip_build       부모에서 해당 체인 삭제            -> stripped.gro, strip_provenance.json
    2  (gmx solvate)     비워진 부피를 물로 채움            -> solv_full.gro        [외부]
    3  strip_fillvoid    삭제된 체인이 비운 부피의 물만 유지 -> filled.gro, fillvoid.json
    4  void_audit        비워진 부피와 채움 정도를 측정      -> void_audit.json
    5  strip_neutralise  벌크 TIP3 -> 이온으로 전하 중화     -> neutral.gro, neutralise.json
    6  strip_topol       부모 토폴로지에서 파생              -> topol_stripped.top
    7  strip_index       CHARMM-GUI 인덱스 그룹 재생성       -> index.ndx
    8  strip_bw_check    새 토폴로지에서 BW->resid 재확인
    9  strip_membrane_qc 막/수용체 QC                        -> membrane_qc_after.json
    10 strip_validate    빌드 수용 판정
    -- 생산 MD --                                                                   [외부]
    11 strip_prod_accept 생산 후 수용 + 앵커 판독
    12 resolvate_test    수용체가 저수화되지 않았는지

타깃 일반화
-----------
strip 계통은 수용체를 ``resid 124`` (OR51E2 의 R3.50) 로 찾지만, 그 값은 이미
``GOLFFREE_REC_RESID`` / ``GOLFFREE_REC_RESNAME`` / ``GOLFFREE_GA_ATOMS`` 환경변수로
덮어쓸 수 있게 돼 있다. 이 모듈은 Receptor 정의에서 그 값을 **계산해서** 환경에 넣는다.
그래서 strip 모듈 자체는 한 줄도 고치지 않는다.

남은 타깃 의존성 (고치지 않았고, 고칠 필요도 없다)
  * "수용체가 첫 원자 블록이고 Gα 보다 완전히 앞선다" — strip_build 가 검사하고 거부한다.
  * 하류 인덱스 이동량 (-6204) — 삭제된 체인의 실제 원자수에서 나온다.
  둘 다 실패할 수 있는 가드로 지켜지므로, 전제가 깨지면 조용히 틀리지 않고 멈춘다.
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dockmd.receptor import Receptor, DEFAULT_CHAIN_ANCHOR

logger = logging.getLogger(__name__)

_STRIP = "dockmd.fep.strip"


@dataclass
class Step:
    name: str
    module: Optional[str]          # None = 외부 단계 (gmx, 생산 MD)
    args: list = field(default_factory=list)
    produces: tuple = ()
    external: bool = False
    note: str = ""


def strip_env(receptor: Receptor, role: str, *, anchor_bw: str = DEFAULT_CHAIN_ANCHOR) -> dict:
    """Receptor 정의 -> strip 계통이 읽는 환경변수.

    strip 모듈을 고치지 않고 타깃을 바꾸는 지점. 여기가 유일한 접점이다.
    """
    resid, resname = receptor.chain_anchor(anchor_bw)
    env = dict(os.environ)
    # cwd 가 출력 디렉터리이므로 저장소 루트를 PYTHONPATH 로 넘겨야 -m dockmd.… 가 import 된다
    _root = str(Path(__file__).resolve().parent.parent.parent)
    env["PYTHONPATH"] = os.pathsep.join([_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["GOLFFREE_REC_RESID"] = str(resid)
    env["GOLFFREE_REC_RESNAME"] = resname
    cs = receptor.chains.get(role)
    if cs is not None and cs.n_protein_atoms:
        env["GOLFFREE_GA_ATOMS"] = str(cs.n_protein_atoms)
    else:
        env.pop("GOLFFREE_GA_ATOMS", None)
        logger.warning(
            "%s: '%s' 의 원자수가 기록돼 있지 않아 크기 검사를 건너뜁니다. "
            "부모에서 한 번 기록해 두십시오: python -m dockmd.ternary.chains "
            "--receptor receptor.json --structure parent.gro --record",
            receptor.name, role)
    return env


def plan(receptor: Receptor, role: str, out: Path, *, parent_tpr="parent.tpr",
         parent_gro="parent.gro", parent_top="parent.top", gmx="gmx") -> list[Step]:
    """복구된 순서대로 단계 목록을 만든다. 실행하지 않는다."""
    o = lambda n: str(out / n)                                           # noqa: E731
    return [
        Step("strip_build", f"{_STRIP}.strip_build",
             [parent_tpr, parent_gro, o("stripped.gro"), o("strip_provenance.json")],
             ("stripped.gro", "strip_provenance.json"),
             note=f"'{role}' 체인 삭제"),
        Step("solvate", None,
             [gmx, "solvate", "-cp", o("stripped.gro"), "-o", o("solv_full.gro")],
             ("solv_full.gro",), external=True, note="외부: gmx solvate"),
        Step("fillvoid", f"{_STRIP}.strip_fillvoid",
             [parent_tpr, parent_gro, o("solv_full.gro"), "<n_kept_atoms>"],
             ("filled.gro", "fillvoid.json"),
             note="비워진 부피에 들어간 물만 유지"),
        Step("void_audit", f"{_STRIP}.void_audit",
             [parent_tpr, parent_gro, o("stripped.gro"), o("filled.gro"),
              o("void_audit.json")], ("void_audit.json",)),
        Step("neutralise", f"{_STRIP}.strip_neutralise",
             [parent_tpr, parent_gro, o("filled.gro"), o("neutral.gro"),
              o("neutralise.json")], ("neutral.gro", "neutralise.json"),
             note="벌크 TIP3 -> 이온, 개수는 계산값"),
        Step("topol", f"{_STRIP}.strip_topol",
             [parent_top, o("neutral.gro"), o("topol_stripped.top"), o("topol.json")],
             ("topol_stripped.top",), note="부모 토폴로지에서 파생"),
        Step("index", f"{_STRIP}.strip_index",
             [o("neutral.gro"), o("index.ndx")], ("index.ndx",)),
        Step("bw_check", f"{_STRIP}.strip_bw_check",
             [o("new.tpr"), o("neutral.gro")], (),
             note="새 토폴로지에서 BW->resid 재확인"),
        Step("membrane_qc", f"{_STRIP}.strip_membrane_qc",
             [o("membrane_qc_after.json"), str(out)], ("membrane_qc_after.json",)),
        Step("validate", f"{_STRIP}.strip_validate",
             [o("validate.json"), str(out)], ("validate.json",), note="빌드 수용 판정"),
        Step("production", None, [], (), external=True, note="외부: 생산 MD"),
        Step("prod_accept", f"{_STRIP}.strip_prod_accept",
             [o("prod_accept.json"), str(out)], ("prod_accept.json",)),
        Step("resolvate_test", f"{_STRIP}.resolvate_test",
             [gmx, o("resolvate.json"), f"stripped={o('neutral.gro')}"],
             ("resolvate.json",), note="수용체 저수화 여부"),
    ]


def run(receptor: Receptor, role: str, out: Path, *, dry_run: bool = False,
        start: str = None, stop: str = None, **kw) -> int:
    """복구된 순서대로 실행한다. 외부 단계에서는 멈추고 할 일을 알린다."""
    if role not in receptor.chains and role != "ligand":
        raise KeyError(
            f"'{role}' 이 {receptor.name} 의 체인 선언에 없습니다 "
            f"(선언된 역할: {sorted(receptor.chains) or '없음'})")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = strip_env(receptor, role)
    steps = plan(receptor, role, out, **kw)
    names = [s.name for s in steps]
    if start:
        steps = steps[names.index(start):]
    if stop:
        steps = steps[:[s.name for s in steps].index(stop) + 1]

    for st in steps:
        if st.external:
            print(f"\n[외부 단계] {st.name} — {st.note}")
            if st.args:
                print("   " + " ".join(str(a) for a in st.args))
            print(f"   끝나면: python -m dockmd.ternary.decompose run "
                  f"--role {role} --output-dir {out} --from "
                  f"{names[names.index(st.name) + 1]}")
            return 2
        argv = [sys.executable, "-m", st.module] + [str(a) for a in st.args]
        logger.info("[%s] %s", st.name, " ".join(argv))
        if dry_run:
            continue
        if subprocess.run(argv, env=env, cwd=out).returncode != 0:
            logger.error("[%s] 실패", st.name)
            return 1
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dockmd.ternary.decompose", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--receptor", type=Path, required=True, help="receptor.json")
        sp.add_argument("--role", required=True,
                        help="떼어낼 역할: g_alpha | ligand | ...")
        sp.add_argument("--output-dir", type=Path, default=Path("./stripped"))
        sp.add_argument("--parent-tpr", default="parent.tpr")
        sp.add_argument("--parent-gro", default="parent.gro")
        sp.add_argument("--parent-top", default="parent.top")
        sp.add_argument("--gmx", default="gmx")
        sp.add_argument("--dry-run", action="store_true")
        sp.add_argument("--from", dest="start", default=None)
        sp.add_argument("--to", dest="stop", default=None)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    r = Receptor.from_json(a.receptor)
    kw = dict(parent_tpr=a.parent_tpr, parent_gro=a.parent_gro,
              parent_top=a.parent_top, gmx=a.gmx)
    if a.cmd == "plan":
        e = strip_env(r, a.role)
        print(f"\n타깃 {r.name} / 떼어낼 역할 '{a.role}'")
        print(f"strip 계통에 넘길 환경: REC_RESID={e['GOLFFREE_REC_RESID']} "
              f"REC_RESNAME={e['GOLFFREE_REC_RESNAME']} "
              f"GA_ATOMS={e.get('GOLFFREE_GA_ATOMS', '(미기록 — 크기검사 생략)')}\n")
        print(f"{'단계':<16}{'구분':<8} 산출물")
        print("-" * 78)
        for s in plan(r, a.role, a.output_dir, **kw):
            kind = "외부" if s.external else "모듈"
            print(f"{s.name:<16}{kind:<8} {', '.join(s.produces) or '-'}"
                  + (f"   ({s.note})" if s.note else ""))
        print()
        return 0
    return run(r, a.role, a.output_dir, dry_run=a.dry_run,
               start=a.start, stop=a.stop, **kw)


if __name__ == "__main__":
    raise SystemExit(main())
