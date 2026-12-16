#!/usr/bin/env python3
"""수용체 정의 — 타깃 특이 정보의 **단일 출처**.

이 패키지에서 "resid 124 가 R3.50 이다" 같은 타깃 특이 사실은 전부 여기에만 있다.
하류 모듈(체인 식별, strip, 지표, 변이 명세)은 resid 를 직접 쓰지 않고 BW 로 묻는다.
타깃을 바꾸는 일 = 이 객체를 새로 만드는 일, 그뿐이다.

왜 파일로 굳히는가
------------------
BW 할당은 서열·PDB·모티프에 따라 달라질 수 있다. 같은 실행 안에서 strip 단계와 지표
단계가 각자 BW 를 다시 할당하면, 두 단계가 서로 다른 잔기를 R3.50 으로 믿고도
아무 오류 없이 끝난다. 그래서 한 번 할당한 매핑을 ``receptor.json`` 으로 굳히고
이후 단계는 전부 그 파일을 읽는다. 재현성이 아니라 **정합성**을 위한 것이다.

BW 표기
-------
세 가지가 섞여 들어온다. 전부 정규형 ``"3.50"`` 으로 받는다.
    "3x50"      GPCRdb 축약 (사용자·mutate.spec)   -> 3.50
    "5x43"      같은 형식                          -> 5.43
    "3.50x50"   GPCRdb 완전형 (core.gpcrdb 출력)   -> 3.50
    "3.50"      정규형                             -> 3.50
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: 체인 역할. cofold.py 가 만들 수 있는 구성요소와 1:1.
ROLES = ("receptor", "g_alpha", "g_beta", "g_gamma", "nanobody", "ligand", "peptide")

#: 보존 잔기로 검증 가능한 정규 앵커. core.gpcrdb._CORE_ANCHOR_EXPECT 와 같은 값.
CORE_ANCHORS = {"2.50": "D", "3.50": "R", "7.53": "Y", "5.58": "YF"}

#: 체인 식별에 쓰는 기본 앵커. R3.50 은 모든 class A GPCR 에서 보존된다.
DEFAULT_CHAIN_ANCHOR = "3.50"

_BW_RE = re.compile(r"^(\d{1,2})(?:\.(\d{1,3})|x(\d{1,3}))(?:x\d{1,3})?$")


def normalise_bw(spec: str) -> str:
    """어떤 BW 표기든 정규형 ``"3.50"`` 으로. 못 읽으면 예외."""
    s = str(spec).strip()
    m = _BW_RE.match(s)
    if not m:
        raise ValueError(
            f"BW 번호를 읽을 수 없습니다: {spec!r} "
            "(허용: '3.50', '3x50', '3.50x50')")
    major = int(m.group(1))
    minor = int(m.group(2) if m.group(2) is not None else m.group(3))
    return f"{major}.{minor:02d}"


@dataclass
class ChainSpec:
    """계 안의 한 체인. ``segid`` 는 선언이고, 나머지는 검증용으로 기록된다."""
    role: str
    segid: Optional[str] = None
    chain_id: Optional[str] = None
    n_protein_atoms: Optional[int] = None   # 부모에서 측정해 기록 → 이후 단언
    resname: Optional[str] = None           # 리간드 역할일 때
    sequence: Optional[str] = None

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"알 수 없는 체인 역할: {self.role!r} (허용: {', '.join(ROLES)})")


@dataclass
class Receptor:
    """한 타깃의 정의. BW 매핑 + 체인 구성 + 리간드 식별자."""
    name: str
    sequence: str = ""
    bw: dict[int, str] = field(default_factory=dict)        # resid -> "3.50"
    chains: dict[str, ChainSpec] = field(default_factory=dict)
    ligand_resname: str = "LIG"
    or_class: str = "I"
    pdb_id: Optional[str] = None
    bw_source: str = "manual"          # gpcrdb | motif_or_alignment | manual
    bw_validation: dict = field(default_factory=dict)
    notes: str = ""
    _rev: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.bw = {int(k): normalise_bw(v) for k, v in self.bw.items()}
        rev: dict[str, list[int]] = {}
        for rid, b in self.bw.items():
            rev.setdefault(b, []).append(rid)
        dupes = {b: r for b, r in rev.items() if len(r) > 1}
        if dupes:
            raise ValueError(
                f"BW 번호가 여러 잔기에 중복 배정되었습니다: {dupes}. "
                "매핑이 깨졌다는 뜻이므로 하류에서 조용히 잘못된 잔기를 집게 됩니다")
        self._rev = {b: r[0] for b, r in rev.items()}
        for role, cs in list(self.chains.items()):
            if isinstance(cs, dict):
                self.chains[role] = ChainSpec(**cs)

    # ---------------------------------------------------------- 조회
    def resid_of(self, bw_spec: str) -> int:
        """BW -> resid. 매핑에 없으면 예외 (조용히 0 이나 None 을 주지 않는다)."""
        b = normalise_bw(bw_spec)
        if b not in self._rev:
            near = sorted(x for x in self._rev if x.split(".")[0] == b.split(".")[0])
            raise KeyError(
                f"{self.name} 의 BW 매핑에 {b} 가 없습니다. "
                f"같은 TM 에 있는 번호: {near[:8] or '없음'}")
        return self._rev[b]

    def bw_of(self, resid: int) -> str:
        if int(resid) not in self.bw:
            raise KeyError(f"{self.name} 의 BW 매핑에 resid {resid} 가 없습니다")
        return self.bw[int(resid)]

    def has_bw(self, bw_spec: str) -> bool:
        try:
            return normalise_bw(bw_spec) in self._rev
        except ValueError:
            return False

    def residue_letter(self, bw_spec: str) -> Optional[str]:
        """해당 BW 자리의 아미노산 한 글자. 서열이 없으면 None."""
        if not self.sequence:
            return None
        rid = self.resid_of(bw_spec)
        resids = sorted(self.bw)
        try:
            i = resids.index(rid)
        except ValueError:
            return None
        return self.sequence[i] if i < len(self.sequence) else None

    # ---------------------------------------------------------- 선택 문자열
    def ca_selection(self, bw_spec: str) -> str:
        """MDAnalysis 선택 문자열: 그 BW 자리의 CA 하나."""
        return f"resid {self.resid_of(bw_spec)} and name CA"

    def resid_selection(self, bw_specs) -> str:
        """여러 BW 를 resid 선택 하나로."""
        rids = sorted({self.resid_of(b) for b in bw_specs})
        if not rids:
            raise ValueError("BW 가 하나도 주어지지 않았습니다")
        return "resid " + " ".join(str(r) for r in rids)

    def chain_anchor(self, bw_spec: str = DEFAULT_CHAIN_ANCHOR) -> tuple[int, str]:
        """체인 식별용 (resid, 기대 resname 세 글자)."""
        b = normalise_bw(bw_spec)
        rid = self.resid_of(b)
        expect = CORE_ANCHORS.get(b)
        if expect is None:
            raise ValueError(
                f"{b} 는 정규 앵커가 아니므로 체인 식별에 쓸 수 없습니다 "
                f"(허용: {', '.join(sorted(CORE_ANCHORS))})")
        three = {"D": "ASP", "R": "ARG", "Y": "TYR", "F": "PHE"}
        if len(expect) > 1:                      # 5.58 = Y 또는 F
            return rid, three[expect[0]]
        return rid, three[expect]

    # ---------------------------------------------------------- 검증
    def validate_anchors(self) -> dict:
        """정규 앵커 자리에 보존 잔기가 실제로 앉아 있는지. 서열이 있을 때만."""
        out = {"checked": 0, "passed": 0, "detail": {}, "sequence_available": bool(self.sequence)}
        if not self.sequence:
            return out
        for b, expect in CORE_ANCHORS.items():
            if not self.has_bw(b):
                out["detail"][b] = "missing"
                continue
            aa = self.residue_letter(b)
            if aa is None:
                out["detail"][b] = "no-seq"
                continue
            out["checked"] += 1
            ok = aa in expect
            out["passed"] += int(ok)
            out["detail"][b] = f"{aa}{self.resid_of(b)}" + ("" if ok else f" (기대 {expect})")
        return out

    # ---------------------------------------------------------- 저장
    def to_json(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        d.pop("_rev", None)
        d["bw"] = {str(k): v for k, v in self.bw.items()}
        p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path) -> "Receptor":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d.pop("_rev", None)
        return cls(**d)

    @classmethod
    def build(cls, name: str, sequence: str, *, resids=None, or_class: str = "I",
              pdb_id: str = None, cache_dir=None, allow_anchor_mismatch: bool = False,
              **kw) -> "Receptor":
        """BW 를 할당하고 **그 출처까지 기록해서** 수용체 정의를 만든다.

        core.gpcrdb 의 ``assign_bw_numbering_to_sequence`` 는 세 방법을 순서대로 시도하고
        (GPCRdb API -> 모티프 검출 -> OR51E2 정렬 전이) 매핑만 돌려준다. 어느 방법이
        썼는지는 로그로만 남으므로, 받은 쪽은 gold standard 와 추측을 구별할 수 없다.
        레지스터가 한 칸 어긋난 매핑은 변이를 엉뚱한 잔기에 넣고 엉뚱한 체인을 지우면서
        아무 오류도 내지 않는다. 그래서 여기서 GPCRdb 를 **직접** 먼저 묻고, 그 성패로
        출처를 판정해 ``bw_source`` 에 싣는다.

        출처보다 중요한 건 ``bw_validation`` 이다 — 보존 잔기(D2.50 R3.50 Y5.58 Y7.53)가
        매핑이 말하는 자리에 실제로 앉아 있는지. 하나라도 어긋나면 기본적으로 거부한다.
        """
        from insilico.core import gpcrdb as G
        resids = list(resids) if resids else list(range(1, len(sequence) + 1))
        mapping, source = None, "motif_or_alignment"

        if pdb_id:
            cached = _cache_read(cache_dir, pdb_id)
            if cached is not None:
                mapping, source = cached, "gpcrdb"
                logger.info("%s: GPCRdb 매핑을 캐시에서 읽었습니다 (%s)", name, pdb_id)
            else:
                try:
                    got = G.fetch_gpcrdb_numbering_by_pdb(pdb_id, timeout=30)
                except Exception as exc:                       # noqa: BLE001
                    got = None
                    logger.warning("%s: GPCRdb 조회 실패 (%s: %s) — 대체 방법으로 갑니다",
                                   name, type(exc).__name__, str(exc)[:80])
                if got:
                    mapping = G.interpolate_bw_gaps(got, len(sequence), verbose=False)
                    source = "gpcrdb"
                    _cache_write(cache_dir, pdb_id, mapping)
                    logger.info("%s: GPCRdb 에서 %d 자리 (gold standard)", name, len(mapping))

        if mapping is None:
            mapping = G.assign_bw_numbering_to_sequence(
                sequence, or_class=or_class, pdb_id=None, resids=resids)
            if not mapping:
                raise RuntimeError(
                    f"{name}: BW 번호 할당에 실패했습니다. pdb_id 를 주시거나(GPCRdb 가 "
                    "gold standard 입니다) 서열을 확인하십시오 — 모티프 검출이 앵커를 "
                    "찾지 못했습니다")
            logger.warning(
                "%s: GPCRdb 를 쓰지 못해 모티프/정렬로 BW 를 할당했습니다. "
                "bw_source='motif_or_alignment' 로 기록합니다 — 어느 쪽인지는 "
                "core.gpcrdb 가 돌려주지 않으므로 구별하지 않습니다", name)

        r = cls(name=name, sequence=sequence, bw=mapping, or_class=or_class,
                pdb_id=pdb_id, bw_source=source, **kw)
        v = r.validate_anchors()
        r.bw_validation = v
        if v["checked"] and v["passed"] < v["checked"]:
            msg = (f"{name}: 보존 앵커 {v['passed']}/{v['checked']} 만 맞습니다 — {v['detail']}. "
                   f"BW 매핑이 어긋났을 가능성이 높고, 그대로 쓰면 변이가 엉뚱한 잔기에 "
                   f"들어가고 엉뚱한 체인이 삭제됩니다 (출처: {source})")
            if not allow_anchor_mismatch:
                raise RuntimeError(msg + " — 그래도 진행하려면 allow_anchor_mismatch=True")
            logger.warning(msg)
        elif not v["sequence_available"]:
            logger.warning("%s: 서열이 없어 앵커를 검증하지 못했습니다 — "
                           "BW 매핑이 맞는지 확인되지 않은 상태입니다", name)
        return r

    #: 구버전 이름. build() 를 쓰십시오.
    from_sequence = build


def _cache_path(cache_dir, pdb_id: str) -> Optional[Path]:
    if not cache_dir:
        return None
    return Path(cache_dir) / f"gpcrdb_{str(pdb_id).lower()}.json"


def _cache_read(cache_dir, pdb_id: str):
    """core.gpcrdb 의 GPCRDB_CACHE 는 메모리 전용이라 프로세스마다 다시 조회한다.
    파이프라인은 단계마다 새 프로세스이므로 디스크에 받아 둔다."""
    p = _cache_path(cache_dir, pdb_id)
    if p and p.exists():
        try:
            return {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
        except Exception as exc:                                # noqa: BLE001
            logger.warning("GPCRdb 캐시를 읽지 못했습니다 (%s) — 다시 조회합니다", exc)
    return None


def _cache_write(cache_dir, pdb_id: str, mapping: dict) -> None:
    p = _cache_path(cache_dir, pdb_id)
    if not p:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({str(k): v for k, v in mapping.items()}, indent=1),
                 encoding="utf-8")


def load(path) -> Receptor:
    return Receptor.from_json(path)


# ---------------------------------------------------------------- CLI
def _read_fasta(path) -> tuple[str, str]:
    """(이름, 서열). FASTA 도 평문 서열도 받는다."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    if raw.startswith(">"):
        lines = raw.splitlines()
        return lines[0][1:].strip().split()[0], "".join(lines[1:]).replace(" ", "")
    return Path(path).stem, "".join(raw.split())


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="insilico.receptor", description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="서열에서 receptor.json 을 만든다 (GPCRdb 조회 포함)")
    b.add_argument("--sequence", type=Path, required=True, help="FASTA 또는 평문 서열 파일")
    b.add_argument("--name", default=None, help="타깃 이름 (기본: FASTA 헤더)")
    b.add_argument("--pdb-id", default=None,
                   help="GPCRdb 조회용 PDB ID (예: 8f76). 이게 gold standard 경로다")
    b.add_argument("--or-class", default="I", choices=["I", "II"])
    b.add_argument("--ligand-resname", default="LIG")
    b.add_argument("--chain", action="append", default=None, metavar="ROLE:SEGID",
                   help="체인 선언, 반복 가능 (예: --chain g_alpha:seg_1_PROB)")
    b.add_argument("--cache-dir", type=Path, default=None,
                   help="GPCRdb 응답을 받아 둘 디렉터리 (프로세스마다 재조회 방지)")
    b.add_argument("--allow-anchor-mismatch", action="store_true",
                   help="보존 앵커가 어긋나도 진행 (권장하지 않음)")
    b.add_argument("-o", "--output", type=Path, default=Path("receptor.json"))

    s = sub.add_parser("show", help="receptor.json 을 읽어 요약")
    s.add_argument("receptor", type=Path)
    s.add_argument("--bw", action="append", default=None, help="조회할 BW (예: 3.50)")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    if a.cmd == "build":
        fa_name, seq = _read_fasta(a.sequence)
        chains = {}
        for spec in (a.chain or []):
            if ":" not in spec:
                raise SystemExit(f"--chain 형식은 ROLE:SEGID 입니다: {spec!r}")
            role, segid = spec.split(":", 1)
            chains[role] = ChainSpec(role=role, segid=segid)
        r = Receptor.build(a.name or fa_name, seq, or_class=a.or_class, pdb_id=a.pdb_id,
                           cache_dir=a.cache_dir, ligand_resname=a.ligand_resname,
                           chains=chains, allow_anchor_mismatch=a.allow_anchor_mismatch)
        out = r.to_json(a.output)
        v = r.bw_validation
        print(f"\n{r.name}: 잔기 {len(seq)}개, BW {len(r.bw)}자리 -> {out}")
        print(f"  BW 출처   : {r.bw_source}" + {
            "gpcrdb": "  (GPCRdb API — gold standard)",
            "motif_or_alignment": "  (모티프 검출 또는 OR51E2 정렬 전이 — 구별 안 됨)",
        }.get(r.bw_source, ""))
        print(f"  앵커 검증 : {v.get('passed')}/{v.get('checked')}  {v.get('detail')}")
        if r.bw_source != "gpcrdb":
            print("  ※ --pdb-id 를 주면 GPCRdb 에서 받아 옵니다. 네트워크가 막힌 곳에서는"
                  "\n     닿는 기기에서 한 번 만들어 receptor.json 을 옮기십시오.")
        if not chains:
            print("  ※ 체인 선언이 없습니다. 삼성분 계를 분해하려면 빌드 후"
                  "\n     --chain g_alpha:<segid> 로 선언하고 원자수를 기록하십시오.")
        print()
        return 0

    r = Receptor.from_json(a.receptor)
    print(f"\n{r.name}  (BW {len(r.bw)}자리, 출처 {r.bw_source}, 리간드 {r.ligand_resname})")
    if r.bw_validation:
        print(f"  앵커 검증 : {r.bw_validation.get('passed')}/"
              f"{r.bw_validation.get('checked')}  {r.bw_validation.get('detail')}")
    for role, cs in sorted(r.chains.items()):
        print(f"  {role:<10} segid={cs.segid}  원자수={cs.n_protein_atoms or '(미기록)'}")
    for spec in (a.bw or []):
        try:
            print(f"  {spec} -> resid {r.resid_of(spec)}   선택: {r.ca_selection(spec)}")
        except KeyError as e:
            print(f"  {spec} -> {e}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
