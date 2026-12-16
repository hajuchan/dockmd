#!/usr/bin/env python3
"""막 시스템 topol.top 의 단백질 .itp 교체 — 하이브리드 토폴로지 끼워 넣기.

문제: pmx 는 단백질 외 분자를 버린다. 그래서 막·리간드가 있는 평형화된 계를
통째로 통과시킬 수 없다. 해결은 단백질만 하이브리드로 만든 뒤, **원래 topol.top
에서 단백질 .itp 만 바꿔 끼우고 지질·리간드·용매·이온 섹션은 그대로 두는 것**이다.

다행히 pmx 는 다중 체인에서 체인별 ``*_Protein_chain_X.itp`` 를 따로 내놓으므로
교체가 1:1 로 떨어진다.

``golffree_strip_topol.py`` 가 "부모 토폴로지에서 파생해 새 top 을 쓰는" 같은 일을
하고 있었고, 그 경험(손으로 쓴 top 의 문제점)을 반영했다.

Usage:
    python -m insilico.fep.topology_splice \
        --parent-top membrane/topol.top \
        --hybrid-itp hybrid/*_Protein_chain_A.itp \
        --output topol_hybrid.top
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

INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)
PROTEIN_ITP_RE = re.compile(r"(?i)(protein|chain[_\-]?[A-Z0-9])")


@dataclass
class SpliceReport:
    output: Optional[Path] = None
    replaced: list[tuple[str, str]] = field(default_factory=list)   # (old, new)
    kept_includes: list[str] = field(default_factory=list)
    molecules_before: list[tuple[str, str]] = field(default_factory=list)
    molecules_after: list[tuple[str, str]] = field(default_factory=list)
    ok: bool = False
    note: str = ""


def parse_molecules(top_text: str) -> list[tuple[str, str]]:
    """[ molecules ] 섹션을 (이름, 개수) 목록으로."""
    out: list[tuple[str, str]] = []
    in_sec = False
    for line in top_text.splitlines():
        st = line.strip()
        if st.startswith("["):
            in_sec = st.replace(" ", "").lower().startswith("[molecules]")
            continue
        if not in_sec or not st or st.startswith((";", "#")):
            continue
        cols = st.split()
        if len(cols) >= 2:
            out.append((cols[0], cols[1]))
    return out


def protein_includes(top_text: str) -> list[str]:
    """단백질로 보이는 #include 목록 (지질·이온·물 itp 는 제외)."""
    excl = ("tip3", "tip4", "spc", "ions", "pope", "popc", "chol", "lipid",
            "forcefield", "charmm36", "amber", "toppar")
    found = []
    for inc in INCLUDE_RE.findall(top_text):
        low = inc.lower()
        if any(e in low for e in excl):
            continue
        if PROTEIN_ITP_RE.search(low) or low.endswith(".itp"):
            found.append(inc)
    return found


def splice(parent_top: Path, hybrid_itps: list[Path], output: Path,
           itp_dir: Optional[Path] = None,
           mapping: Optional[dict[str, str]] = None) -> SpliceReport:
    """부모 top 의 단백질 include 를 하이브리드 itp 로 치환한다.

    mapping 이 주어지면 {옛 include 문자열: 새 파일명} 으로 명시 치환한다.
    없으면 발견 순서대로 1:1 대응시킨다(체인 수가 같아야 한다).
    """
    rep = SpliceReport()
    text = parent_top.read_text(encoding="utf-8", errors="replace")
    rep.molecules_before = parse_molecules(text)

    prot_incs = protein_includes(text)
    logger.info("부모 top 의 단백질 include %d개: %s", len(prot_incs), prot_incs)
    if not prot_incs:
        rep.note = "단백질 include 를 찾지 못했습니다 — --mapping 으로 직접 지정하십시오"
        return rep

    output.parent.mkdir(parents=True, exist_ok=True)
    dest_dir = itp_dir or output.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    if mapping is None:
        if len(prot_incs) != len(hybrid_itps):
            rep.note = (f"체인 수 불일치: 부모 {len(prot_incs)}개 vs "
                        f"하이브리드 {len(hybrid_itps)}개 — --mapping 으로 지정하십시오")
            return rep
        mapping = {old: Path(new).name for old, new in zip(prot_incs, hybrid_itps)}

    # itp 파일을 출력 위치로 복사
    for src in hybrid_itps:
        tgt = dest_dir / Path(src).name
        if Path(src).resolve() != tgt.resolve():
            shutil.copy(src, tgt)

    new_text = text
    for old, new in mapping.items():
        if f'"{old}"' not in new_text:
            logger.warning("부모 top 에 없는 include: %s", old)
            continue
        new_text = new_text.replace(f'#include "{old}"', f'#include "{new}"')
        rep.replaced.append((old, new))

    output.write_text(new_text, encoding="utf-8")
    rep.output = output
    rep.molecules_after = parse_molecules(new_text)
    rep.kept_includes = [i for i in INCLUDE_RE.findall(new_text)
                         if i not in {n for _, n in rep.replaced}]
    rep.ok = bool(rep.replaced)
    return rep


def check(rep: SpliceReport) -> list[str]:
    """교체 후 정합성 점검. 반환값이 비어 있으면 통과."""
    problems: list[str] = []
    if not rep.ok:
        problems.append(f"교체가 일어나지 않았습니다: {rep.note}")
        return problems
    before = dict(rep.molecules_before)
    after = dict(rep.molecules_after)
    if set(before) != set(after):
        problems.append(f"[molecules] 구성이 바뀌었습니다: "
                        f"{sorted(set(before) ^ set(after))}")
    for name, cnt in before.items():
        if after.get(name) != cnt:
            problems.append(f"[molecules] {name} 개수 변경: {cnt} -> {after.get(name)}")
    return problems


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parent-top", type=Path, required=True,
                   help="막 시스템의 원래 topol.top")
    p.add_argument("--hybrid-itp", type=Path, nargs="+", required=True,
                   help="pmx 가 만든 체인별 itp")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--itp-dir", type=Path, default=None,
                   help="itp 복사 위치 (기본: output 과 같은 폴더)")
    p.add_argument("--map", action="append", default=None, metavar="OLD=NEW",
                   help="명시 치환 (체인 수가 다를 때)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    mapping = None
    if args.map:
        mapping = {}
        for m in args.map:
            if "=" not in m:
                logger.error("--map 형식은 OLD=NEW 입니다: %s", m)
                return 1
            k, _, v = m.partition("=")
            mapping[k.strip()] = v.strip()

    rep = splice(args.parent_top, args.hybrid_itp, args.output, args.itp_dir, mapping)
    for old, new in rep.replaced:
        logger.info("교체: %s -> %s", old, new)
    problems = check(rep)
    if problems:
        for pr in problems:
            logger.error(pr)
        return 1
    logger.info("정합성 통과 — [molecules] %d종 그대로 유지", len(rep.molecules_after))
    logger.info("출력: %s", rep.output)
    logger.info("지질·리간드·용매 섹션은 손대지 않았습니다. 다음: grompp 로 확인하십시오")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
