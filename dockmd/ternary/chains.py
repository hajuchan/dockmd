#!/usr/bin/env python3
"""체인 식별 — 단일 구현, 실패할 수 있는 가드.

``fep/strip/strip_chains.py`` 의 일반화. 원본은 두 가지를 전제한다.
  (1) 수용체는 ``resid 124`` 에 ARG 가 있는 세그먼트 (OR51E2 전용 번호)
  (2) 계에는 단백질 체인이 **정확히 둘** (수용체 + Gα)
(1)은 타깃이 바뀌면 깨지고, (2)는 Gβγ 나 나노바디가 들어오면 전부 거부한다.
cofold.py 가 ``--g-beta --g-gamma --nb35`` 를 받으므로 (2)는 실제 제약이다.

일반화의 규칙
-------------
수용체는 **조회**로 찾는다 — Receptor 정의가 주는 BW 앵커(기본 R3.50) 자리에
보존 잔기가 앉아 있는 세그먼트. 원본과 같은 성질이고, 번호만 타깃에서 온다.
    "첫 5137 원자" 도 아니고 "세그먼트 0번" 도 아니다.

나머지 역할은 **추측하지 않는다.** Receptor 정의가 segid 로 선언하고, 이 모듈은
그 선언을 검증만 한다. 선언되지 않은 단백질 체인이 있으면 거부한다 — 조용히
무시하면 엉뚱한 체인을 지우게 되고, 그게 원본이 막으려던 결함이다.

모든 함수는 0개에도, 2개 이상에도 예외를 던진다. 양쪽 분기는 ``chains_selftest.py`` 가
발화시켰으나 그 파일은 2026-12-16 삭제됐다. 가드는 그대로이고, 발화를 보이는 것은
이 저장소에 없다.

삭제된 가드 (2026-12-16)
------------------------
초안의 ``resolve_roles`` 에는 "선언된 체인이 수용체 앵커에도 답하면 거부" 검사가
있었다. **도달 불가능**이라 지웠다. 선언된 체인이 앵커에 답하면 히트가 2개가 되어
``find_receptor`` 가 항상 먼저 거부하고, 수용체 쪽이 답하지 않으면 그 체인이 수용체로
잡혀 "선언된 segid 가 계에 없음" 으로 거부된다. 어느 경로로도 그 검사에 닿지 않는다.
발화할 수 없는 단언(이 프로젝트가 명명한 self-certifying guard)의 거울상이고,
남겨 두면 보호되는 것처럼 보이면서 아무 일도 하지 않는다. 그 조건은 ``find_receptor``
의 유일성 검사가 덮는다.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dockmd.receptor import Receptor, DEFAULT_CHAIN_ANCHOR

logger = logging.getLogger(__name__)

__all__ = ["protein_segments", "find_receptor", "resolve_roles", "atoms_per_residue",
           "ResolvedChains"]


@dataclass
class ResolvedChains:
    """역할 -> 원자그룹. ``receptor`` 는 항상 있다."""
    groups: dict           # role -> AtomGroup
    segids: dict           # role -> segid
    counts: dict           # role -> 단백질 원자수
    anchor: tuple          # (resid, resname) 수용체 식별에 쓴 앵커

    def __getitem__(self, role):
        if role not in self.groups:
            raise KeyError(
                f"이 계에 '{role}' 역할의 체인이 없습니다 "
                f"(있는 역할: {', '.join(sorted(self.groups))})")
        return self.groups[role]

    def __contains__(self, role):
        return role in self.groups

    @property
    def roles(self):
        return sorted(self.groups)


def protein_segments(u):
    """[(segment, 그 세그먼트의 단백질 원자그룹)] — 단백질 원자를 가진 모든 세그먼트."""
    out = []
    for seg in u.segments:
        ag = seg.atoms.select_atoms("protein")
        if len(ag):
            out.append((seg, ag))
    return out


def _answers_anchor(ag, resid: int, resname: str) -> bool:
    ca = ag.select_atoms(f"resid {resid} and name CA")
    return len(ca) == 1 and ca.residues.resnames[0] == resname


def find_receptor(u, receptor: Receptor, anchor_bw: str = DEFAULT_CHAIN_ANCHOR):
    """앵커 자리에 보존 잔기를 가진 **유일한** 단백질 세그먼트.

    0개면 예외(토폴로지가 다르거나 번호가 어긋났거나 상류가 엉뚱한 체인을 넘겼다),
    2개 이상이어도 예외(동종이량체 상자 등 — 여기서 조용히 첫 번째를 집는 것이
    바로 '엉뚱한 체인' 결함이 들어오는 길목이다).
    """
    resid, resname = receptor.chain_anchor(anchor_bw)
    segs = protein_segments(u)
    hits = [(seg, ag) for seg, ag in segs if _answers_anchor(ag, resid, resname)]
    if len(hits) != 1:
        raise RuntimeError(
            f"수용체 식별 실패: 단백질 세그먼트 {len(segs)}개 중 {len(hits)}개가 "
            f'"resid {resid} and name CA" 에서 {resname} 를 답했습니다 '
            f"(BW {anchor_bw}, 타깃 {receptor.name}, "
            f"segid {[s.segid for s, _ in segs]}). 정확히 1개여야 합니다")
    return hits[0][1], (resid, resname)


def resolve_roles(u, receptor: Receptor, *, anchor_bw: str = DEFAULT_CHAIN_ANCHOR,
                  record: bool = False, strict_counts: bool = True) -> ResolvedChains:
    """계의 단백질 체인을 역할에 배정한다. 수용체는 조회, 나머지는 선언 검증.

    record=True  부모에서 처음 측정할 때. 원자수를 Receptor 에 기록한다.
    record=False 이후 실행. 기록된 원자수와 다르면 거부한다(다른 부모이거나 잘못된 체인).
    strict_counts=False 는 원자수 검사만 건너뛴다. 유일성 검사는 언제나 돈다.
    """
    rec_ag, anchor = find_receptor(u, receptor, anchor_bw)
    rec_segid = rec_ag.segments[0].segid

    groups = {"receptor": rec_ag}
    segids = {"receptor": rec_segid}
    counts = {"receptor": len(rec_ag)}

    others = {seg.segid: ag for seg, ag in protein_segments(u) if seg.segid != rec_segid}

    declared = {role: cs for role, cs in receptor.chains.items()
                if role not in ("receptor", "ligand", "peptide") and cs.segid}
    undeclared_roles = [role for role, cs in receptor.chains.items()
                        if role not in ("receptor", "ligand", "peptide") and not cs.segid]
    if undeclared_roles:
        raise RuntimeError(
            f"{receptor.name}: {undeclared_roles} 역할에 segid 가 선언되지 않았습니다. "
            "어느 체인인지 추측하지 않습니다 — receptor.json 의 chains 에 segid 를 적으십시오")

    for role, cs in sorted(declared.items()):
        if cs.segid not in others:
            raise RuntimeError(
                f"'{role}' 로 선언된 segid {cs.segid!r} 가 이 계에 없습니다 "
                f"(수용체 외 단백질 체인: {sorted(others) or '없음'}). "
                "이 상자는 선언된 구성이 아닙니다 — 어느 체인을 쓸지 추측하지 않습니다")
        ag = others.pop(cs.segid)
        if record:
            cs.n_protein_atoms = len(ag)
        elif strict_counts and cs.n_protein_atoms is not None and len(ag) != cs.n_protein_atoms:
            raise RuntimeError(
                f"'{role}' 원자수 불일치: {cs.segid} 의 단백질 원자가 {len(ag)}개, "
                f"기록된 값은 {cs.n_protein_atoms}개. 다른 부모이거나(기록을 갱신하십시오) "
                "잘못된 체인이 선택되었습니다")
        groups[role] = ag
        segids[role] = cs.segid
        counts[role] = len(ag)

    if others:
        raise RuntimeError(
            f"선언되지 않은 단백질 체인이 남았습니다: {sorted(others)} "
            f"(원자수 { {k: len(v) for k, v in others.items()} }). "
            "조용히 무시하면 지우거나 측정할 체인을 잘못 고르게 됩니다 — "
            "receptor.json 의 chains 에 역할을 선언하거나 상자를 확인하십시오")

    logger.info("체인 배정: %s", {r: f"{segids[r]}({counts[r]}원자)" for r in sorted(groups)})
    return ResolvedChains(groups=groups, segids=segids, counts=counts, anchor=anchor)


def atoms_per_residue(ag, label: str):
    """잔기당 원자수를 토폴로지에서 **유도**하고 균일성을 단언한다.

    strip_membrane_qc.py 의 하드코딩 134(POPC) / 74(CHL1) 를 대체한다. ``ag`` 의 잔기들이
    원자수가 서로 다르면 예외 — 쪼개지거나 잘리거나 깨진 지질이 그렇게 보이고,
    하드코딩된 제수는 바로 그 상황을 숨긴 채 틀린 지질 수를 돌려준다.
    """
    if len(ag) == 0:
        return 0, 0
    counts: dict[int, int] = {}
    for r in ag.residues:
        counts[len(r.atoms)] = counts.get(len(r.atoms), 0) + 1
    if len(counts) != 1:
        raise RuntimeError(
            f"{label}: 잔기들의 원자수가 균일하지 않습니다 — {counts} "
            "(잔기당 원자수 -> 그런 잔기의 개수). 하드코딩된 제수였다면 여기서 "
            "조용히 틀린 개수를 돌려줬을 것입니다")
    n_per = next(iter(counts))
    n_res = ag.n_residues
    if n_per * n_res != len(ag):
        raise RuntimeError(f"{label}: 잔기 {n_res}개 x 원자 {n_per}개 != 전체 {len(ag)}원자")
    return n_res, n_per


def _main(argv=None) -> int:
    """``python -m dockmd.ternary.chains`` — 체인 역할 배정과 원자수 기록.

    ``decompose`` 가 지울 체인의 크기를 검사하려면 부모에서 한 번 ``--record`` 로
    원자수를 적어 두어야 한다. 그 한 번을 위한 진입점이다.
    """
    import argparse

    p = argparse.ArgumentParser(
        description=("계의 단백질 체인을 역할에 배정한다. "
                     "--record 면 원자수를 receptor.json 에 기록한다."),
        epilog=("예: python -m dockmd.ternary.chains "
                "--receptor receptor.json --structure parent.gro --record"))
    p.add_argument("--receptor", type=Path, required=True, help="receptor.json")
    p.add_argument("--structure", type=Path, required=True,
                   help="부모 구조 (.gro/.pdb 등 MDAnalysis 가 읽는 형식)")
    p.add_argument("--topology", type=Path, default=None,
                   help="토폴로지가 따로일 때 (예: --topology parent.tpr --structure parent.gro)")
    p.add_argument("--anchor", default=DEFAULT_CHAIN_ANCHOR,
                   help=f"체인 식별에 쓸 BW 앵커 (기본 {DEFAULT_CHAIN_ANCHOR})")
    p.add_argument("--record", action="store_true",
                   help="각 체인의 단백질 원자수를 receptor.json 에 기록한다 (부모에서 한 번)")
    p.add_argument("--no-strict-counts", action="store_true",
                   help="기록된 원자수와의 대조를 건너뛴다. 유일성 검사는 언제나 돈다")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    import MDAnalysis as mda          # 이 모듈의 나머지는 Universe 를 받기만 한다

    receptor = Receptor.from_json(args.receptor)
    u = (mda.Universe(str(args.topology), str(args.structure))
         if args.topology else mda.Universe(str(args.structure)))

    try:
        rc = resolve_roles(u, receptor, anchor_bw=args.anchor, record=args.record,
                           strict_counts=not args.no_strict_counts)
    except KeyError as exc:
        # KeyError 는 메시지 전체를 따옴표로 감싸므로 그것만 벗긴다
        logger.error("%s", str(exc).strip("'\""))
        return 2
    except (RuntimeError, ValueError) as exc:
        # 상자가 선언과 다른 것은 입력 문제이지 버그가 아니다. 트레이스백 대신 사유만.
        logger.error("%s", exc)
        return 2

    print(f"\n앵커 {args.anchor} = resid {rc.anchor[0]} {rc.anchor[1]}")
    for role in rc.roles:
        print(f"  {role:<10} segid={str(rc.segids[role]):<8} 단백질 원자 {rc.counts[role]}")

    if args.record:
        receptor.to_json(args.receptor)
        print(f"\n원자수를 기록했습니다: {args.receptor}")
        print("  이후 실행에서 이 값과 다르면 거부합니다 (다른 부모이거나 잘못된 체인)")
    else:
        missing = [r for r in rc.roles
                   if r != "receptor" and r in receptor.chains
                   and receptor.chains[r].n_protein_atoms is None]
        if missing:
            print(f"\n{missing} 의 원자수가 아직 기록돼 있지 않습니다 — "
                  "부모에서 --record 로 한 번 기록해 두십시오")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
