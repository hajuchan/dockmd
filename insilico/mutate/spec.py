#!/usr/bin/env python3
"""변이 명세 — BW 넘버링 ↔ (chain, resid) 변환과 전하 변화 분류.

왜 별도 모듈인가:
  * ``pmx mutate`` 는 기본적으로 **모든 잔기를 1번부터 재번호**한다. 수용체 +
    G단백질 + 리간드 다중 체인 시스템에서 이게 돌아가면 변이가 엉뚱한 잔기에
    들어간다. 따라서 ``--keep_resid`` + **체인 ID** 가 필수이고, 변이 파일은
    ``<chain> <resid> <TARGET>`` 3열 형식이어야 한다.
  * GPCR 작업은 Ballesteros-Weinstein(5x43 등) 넘버링으로 하므로, 그 변환을
    여기서 일원화한다.
  * 전하가 바뀌는 변이(Asp/Glu/Lys/Arg → Ala 등)는 Ewald 유한크기 보정이나
    공동 연금술 이온이 필요하므로 **프로토콜이 갈린다**. 미리 분류해 둔다.

Usage:
    python -m insilico.mutate.spec \
        --config config/example.yaml --structure holo.pdb \
        --output mutations.txt
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

#: 생리 pH 에서의 곁사슬 형식전하
SIDECHAIN_CHARGE: dict[str, int] = {
    "ASP": -1, "GLU": -1, "LYS": +1, "ARG": +1,
    "HIS": 0,   # HID/HIE 중성 가정. HIP(+1) 를 쓰면 명시적으로 지정할 것
    "ALA": 0, "GLY": 0, "SER": 0, "THR": 0, "CYS": 0, "VAL": 0, "LEU": 0,
    "ILE": 0, "MET": 0, "PRO": 0, "PHE": 0, "TYR": 0, "TRP": 0, "ASN": 0, "GLN": 0,
}

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}

#: pmx 가 까다로워하는 변이 — 골격 자유도가 달라지는 경우
SPECIAL = {"PRO", "GLY"}

BW_RE = re.compile(r"^(\d)x(\d{2})$")


@dataclass
class Mutation:
    """변이 하나. resid 는 구조 파일의 실제 번호(재번호 전)."""
    chain: str
    resid: int
    target: str                      # 3문자 코드
    wt: Optional[str] = None         # 구조에서 읽은 야생형 3문자 코드
    bw: Optional[str] = None         # 5x43 형태
    charge_change: int = 0           # target - wt
    special: bool = False            # PRO/GLY 관여

    @property
    def label(self) -> str:
        wt1 = _three_to_one(self.wt) if self.wt else "?"
        t1 = _three_to_one(self.target)
        return f"{wt1}{self.resid}{t1}"

    def to_pmx_line(self) -> str:
        """pmx mutate --script 용 3열 (--keep_resid 전제)."""
        return f"{self.chain} {self.resid} {self.target}"


def _three_to_one(three: str) -> str:
    for k, v in ONE_TO_THREE.items():
        if v == three.upper():
            return k
    return "X"


def normalise_target(target: str) -> str:
    """'A' / 'ALA' / 'ala' 를 'ALA' 로."""
    t = target.strip().upper()
    if len(t) == 1:
        if t not in ONE_TO_THREE:
            raise ValueError(f"알 수 없는 1문자 아미노산: {target!r}")
        return ONE_TO_THREE[t]
    if t not in SIDECHAIN_CHARGE:
        raise ValueError(f"알 수 없는 3문자 아미노산: {target!r}")
    return t


def has_residue(structure, resname: str) -> bool:
    """구조에 그 resname 이 하나라도 있는가. 순수 PDB 파싱(MDAnalysis 불필요).

    "소분자인데 리간드가 없는 구조" 를 파이프라인 중간에서 잡는 데 쓴다. 그런 구조는
    경고만 내고 막 MD 까지 흘러가서 **리간드가 영영 들어가지 않은 계**가 되는데,
    그때는 이미 몇 시간을 쓴 뒤다.
    """
    want = str(resname).strip()
    try:
        for ln in Path(structure).read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == want:
                return True
    except OSError:
        return False
    return False


def read_structure_residues(pdb: Path) -> dict[tuple[str, int], str]:
    """PDB 에서 (chain, resid) -> resname 사전을 만든다. MDAnalysis 불필요."""
    out: dict[tuple[str, int], str] = {}
    with open(pdb, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            resname = line[17:20].strip().upper()
            chain = line[21].strip() or "A"
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            out.setdefault((chain, resid), resname)
    return out


def bw_to_resid(bw: str, chain: str, gpcrdb_map: dict[str, int]) -> int:
    """'5x43' -> resid. gpcrdb_map 은 {'5x43': 205, ...} 형태.

    매핑은 ``insilico.core.gpcrdb`` 로 받아 오거나 JSON 으로 주입한다.
    """
    if not BW_RE.match(bw):
        raise ValueError(f"BW 표기가 아닙니다: {bw!r} (예: 5x43)")
    if bw not in gpcrdb_map:
        raise KeyError(f"BW {bw} 가 매핑에 없습니다. gpcrdb 매핑을 확인하십시오")
    return int(gpcrdb_map[bw])


def build(entries: Iterable[dict], chain: str,
          notation: str = "resid",
          structure: Optional[Path] = None,
          gpcrdb_map: Optional[dict[str, int]] = None) -> list[Mutation]:
    """설정의 mutations.list 를 Mutation 목록으로 변환한다.

    entries 항목: {site: '5x43' 또는 205, to: 'ALA', chain: 선택}
    """
    resmap = read_structure_residues(structure) if structure else {}
    muts: list[Mutation] = []
    for e in entries:
        ch = str(e.get("chain", chain) or chain)
        site = e.get("site")
        target = normalise_target(str(e["to"]))
        bw = None
        if notation == "bw":
            if gpcrdb_map is None:
                raise ValueError("notation=bw 인데 gpcrdb 매핑이 없습니다")
            bw = str(site)
            resid = bw_to_resid(bw, ch, gpcrdb_map)
        else:
            resid = int(site)
        wt = resmap.get((ch, resid))
        if structure and wt is None:
            logger.warning("구조에서 (%s, %d) 를 찾지 못했습니다 — 체인 ID 를 확인하십시오",
                           ch, resid)
        dq = 0
        if wt:
            dq = SIDECHAIN_CHARGE.get(target, 0) - SIDECHAIN_CHARGE.get(wt, 0)
        muts.append(Mutation(chain=ch, resid=resid, target=target, wt=wt, bw=bw,
                             charge_change=dq,
                             special=(target in SPECIAL or (wt or "") in SPECIAL)))
    return muts


def partition(muts: list[Mutation]) -> dict[str, list[Mutation]]:
    """전하 보존 / 전하 변화로 나눈다 — 프로토콜이 갈리는 지점."""
    return {
        "charge_neutral": [m for m in muts if m.charge_change == 0],
        "charge_changing": [m for m in muts if m.charge_change != 0],
    }


def write_pmx_script(muts: list[Mutation], path: Path) -> Path:
    """pmx mutate --script 용 파일. --keep_resid 와 함께 쓸 것."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(m.to_pmx_line() for m in muts) + "\n", encoding="utf-8")
    return path


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--structure", type=Path, default=None,
                   help="야생형 잔기 확인용 PDB (권장)")
    p.add_argument("--gpcrdb-map", type=Path, default=None,
                   help="{'5x43': 205, ...} JSON (notation=bw 일 때)")
    p.add_argument("--output", type=Path, required=True, help="pmx mutate --script 파일")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from insilico.config import load
    cfg = load(args.config)
    mcfg = cfg["mutations"]
    gmap = json.loads(args.gpcrdb_map.read_text(encoding="utf-8")) if args.gpcrdb_map else None

    muts = build(mcfg.get("list", []), chain=str(mcfg.get("chain", "A")),
                 notation=str(mcfg.get("notation", "resid")),
                 structure=args.structure, gpcrdb_map=gmap)
    if not muts:
        logger.warning("변이 목록이 비어 있습니다 (mutations.list)")
        return 1

    write_pmx_script(muts, args.output)
    part = partition(muts)
    logger.info("변이 %d개 -> %s", len(muts), args.output)
    for m in muts:
        logger.info("  %-10s chain %s resid %-5d -> %-4s  Δq=%+d%s",
                    m.label, m.chain, m.resid, m.target, m.charge_change,
                    "  [특수: PRO/GLY]" if m.special else "")
    logger.info("전하 보존 %d개 / 전하 변화 %d개",
                len(part["charge_neutral"]), len(part["charge_changing"]))
    if part["charge_changing"]:
        logger.warning("전하 변화 변이는 Ewald 유한크기 보정 또는 공동 연금술 이온이 "
                       "필요합니다 — 별도 프로토콜로 돌리십시오")
    side = args.output.with_suffix(".json")
    side.write_text(json.dumps({k: [asdict(m) for m in v] for k, v in part.items()},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("분류 저장: %s", side)
    logger.info("pmx 호출 시 --keep_resid 를 반드시 붙이십시오 (기본값은 잔기 재번호)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
