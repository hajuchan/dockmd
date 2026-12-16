#!/usr/bin/env python3
"""RRCS — 잔기-잔기 접촉 점수로 GPCR 활성화를 정량화한다.

Zhou 2019 (10.7554/eLife.50279) 이 class A GPCR 234개 구조에서 찾은
**보존된 활성화 경로 34개 잔기 쌍**을 BW 번호로 담는다. 접촉의 유무가 아니라
세기를 재므로, 골격이 가까운 채 곁사슬만 재배치되는 변화까지 잡힌다. 그래서
이 지표는 '이 구조가 얼마나 활성형에 가까운가' 를 연속값으로 준다 —
효능 데이터를 설명하는 구조적 특징을 찾는 데 쓸 수 있는 형태다.

ΔRRCS = RRCS(비교 구조) − RRCS(기준 구조).
음수는 접촉이 약해진 것, 양수는 강해진 것.

**접촉 점수의 거리 임계값은 검증하지 못했다.** Zhou 2019 는 점수를
"plateau-linear-plateau" 형태라고만 쓰고 수치는 Figure 2—figure supplement 1a
와 GPCR–CoINPocket (Ngo 2017) 에 둔다. 본문·PMC 어디에도 없고 GPCRana 논문은
전문이 열리지 않았다. 그래서 아래 기본값은 **널리 쓰이는 값이지 논문에서 확인한
값이 아니며**, 쓴 값을 결과 JSON 에 함께 남긴다. 논문과 같은 절대값이 필요하면
figure supplement 에서 확인해 ``ContactScore`` 에 넣을 것.

다만 선생님 용도(리간드·변이 비교)에서는 **같은 임계값으로 계산한 ΔRRCS 의
순위**가 알고 싶은 것이므로, 임계값이 논문과 달라도 순위 비교는 성립한다.
절대값을 논문 수치와 나란히 놓을 때만 문제가 된다.

Usage:
    python -m insilico.analysis.rrcs --structure active.pdb \
        --reference inactive.pdb --receptor-json receptor.json --output rrcs.json
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: Zhou 2019 의 보존된 활성화 경로 — 수용체 내부 34개 잔기 쌍 (BW 표기).
#: Round 1 의 32쌍에서 round 2 가 거른 4쌍(2x37:2x40, 2x42:4x45, 2x45:4x50,
#: 2x57:7x42)을 빼고, 5개 수용체에서 보존되어 되살린 6쌍을 더한 것.
ACTIVATION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("1.49", "7.50"), ("1.53", "7.53"), ("1.53", "7.54"), ("2.43", "7.53"),
    ("2.46", "2.50"), ("2.50", "3.39"), ("2.50", "7.49"), ("3.40", "6.48"),
    ("3.43", "6.40"), ("3.43", "6.41"), ("3.43", "7.49"), ("3.43", "7.53"),
    ("3.46", "3.50"), ("3.46", "6.37"), ("3.46", "7.53"), ("3.49", "3.50"),
    ("3.50", "3.53"), ("3.50", "6.37"), ("3.50", "7.53"), ("3.51", "5.57"),
    ("5.51", "6.44"), ("5.55", "6.41"), ("5.58", "6.40"), ("5.62", "6.37"),
    ("6.40", "7.49"), ("6.44", "6.48"), ("6.44", "7.45"), ("6.48", "7.45"),
    ("7.45", "7.49"), ("7.50", "7.55"), ("7.52", "7.53"), ("7.53", "8.50"),
    ("7.54", "8.50"), ("7.54", "8.51"),
)

#: 잘 알려진 미세 스위치. 보고할 때 이름을 붙여 주면 읽기 쉽다.
MICROSWITCHES: Dict[Tuple[str, str], str] = {
    ("3.49", "3.50"): "DRY ionic lock (D/E3.49-R3.50)",
    ("3.40", "6.48"): "PIF / toggle switch (3.40-W6.48)",
    ("6.44", "6.48"): "toggle switch packing (F6.44-W6.48)",
    ("2.50", "7.49"): "Na+ pocket (D2.50-N7.49)",
    ("3.43", "6.40"): "hydrophobic lock (3.43-6.40)",
    ("3.43", "6.41"): "hydrophobic lock (3.43-6.41)",
    ("7.53", "8.50"): "NPxxY (Y7.53-8.50)",
    ("3.50", "6.37"): "TM3-TM6 (R3.50-6.37)",
}

BACKBONE = frozenset(("N", "CA", "C", "O"))


@dataclass(frozen=True)
class ContactScore:
    """원자쌍 접촉 점수의 plateau-linear-plateau 매개변수.

    d <= d_full          -> 1.0
    d_full < d < d_zero  -> (d_zero - d) / (d_zero - d_full)
    d >= d_zero          -> 0.0
    """
    d_full: float = 3.23
    d_zero: float = 4.63
    verified: bool = False      # 논문에서 확인한 값인가

    def score(self, d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, dtype=float)
        out = np.clip((self.d_zero - d) / (self.d_zero - self.d_full), 0.0, 1.0)
        return out

    def as_dict(self) -> Dict[str, Any]:
        return {"d_full": self.d_full, "d_zero": self.d_zero,
                "verified_against_paper": self.verified,
                "note": ("Zhou 2019 본문에 수치가 없어 확인하지 못한 기본값입니다. "
                         "같은 임계값으로 계산한 ΔRRCS 의 순위 비교는 성립하지만, "
                         "논문의 절대값과 나란히 놓으려면 확인이 필요합니다")
                if not self.verified else "확인됨"}


def _residue_atoms(universe, resid: int, chain: Optional[str]):
    sel = f"resid {resid}"
    if chain:
        g = universe.select_atoms(f"{sel} and segid {chain}")
        if len(g) == 0:
            g = universe.select_atoms(f"{sel} and chainID {chain}")
    else:
        g = universe.select_atoms(sel)
    return g.select_atoms("not name H* and not type H")


def rrcs_pair(universe, resid_a: int, resid_b: int, *, chain: Optional[str] = None,
              cs: ContactScore = ContactScore()) -> Optional[float]:
    """한 잔기 쌍의 RRCS.

    서열에서 4잔기 이내로 가까운 쌍은 **곁사슬 중원자만** 센다. 골격은 활성화
    과정에서 거의 변하지 않으므로, 그것을 포함하면 가까운 쌍의 점수가 변화와
    무관한 상수에 묻힌다 (Zhou 2019 의 규칙).
    """
    ga = _residue_atoms(universe, resid_a, chain)
    gb = _residue_atoms(universe, resid_b, chain)
    if len(ga) == 0 or len(gb) == 0:
        return None
    if abs(resid_a - resid_b) <= 4:
        ga = ga.select_atoms("not name " + " ".join(sorted(BACKBONE)))
        gb = gb.select_atoms("not name " + " ".join(sorted(BACKBONE)))
        if len(ga) == 0 or len(gb) == 0:
            return 0.0          # 글리신처럼 곁사슬 중원자가 없는 경우
    d = np.linalg.norm(ga.positions[:, None, :] - gb.positions[None, :, :], axis=2)
    return float(cs.score(d).sum())


def rrcs_profile(structure: Path, receptor, *, chain: Optional[str] = None,
                 pairs=ACTIVATION_PAIRS,
                 cs: ContactScore = ContactScore()) -> Dict[str, Any]:
    """보존된 활성화 경로 전체의 RRCS.

    BW 번호 -> 잔기 번호 변환은 receptor.json 이 맡는다 (단일 진실 공급원).
    """
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        import MDAnalysis as mda
        u = mda.Universe(str(structure))

    scores: Dict[str, Optional[float]] = {}
    missing: List[str] = []
    for bw_a, bw_b in pairs:
        key = f"{bw_a}:{bw_b}"
        try:
            ra = receptor.resid_of(bw_a)
            rb = receptor.resid_of(bw_b)
        except (KeyError, ValueError) as exc:
            scores[key] = None
            missing.append(f"{key} ({exc})")
            continue
        if ra is None or rb is None:
            scores[key] = None
            missing.append(f"{key} (BW 번호가 receptor.json 에 없음)")
            continue
        scores[key] = rrcs_pair(u, ra, rb, chain=chain, cs=cs)
        if scores[key] is None:
            missing.append(f"{key} (구조에 잔기 {ra} 또는 {rb} 없음)")
    return {"structure": str(structure), "chain": chain,
            "contact_score": cs.as_dict(),
            "n_pairs": len(pairs),
            "n_scored": sum(1 for v in scores.values() if v is not None),
            "rrcs": scores, "unavailable": missing}


def delta_rrcs(profile: Dict[str, Any], reference: Dict[str, Any], *,
               threshold: float = 0.2) -> Dict[str, Any]:
    """ΔRRCS = 비교 − 기준. 어느 쪽이든 없는 쌍은 **0 이 아니라 None** 이다.

    없는 것을 0 으로 두면 '변화 없음' 으로 집계되어, 재지 못한 쌍이 안정된 쌍으로
    보고된다.
    """
    out: Dict[str, Any] = {}
    changed: List[Dict[str, Any]] = []
    for key in profile["rrcs"]:
        a, b = profile["rrcs"].get(key), reference["rrcs"].get(key)
        if a is None or b is None:
            out[key] = None
            continue
        d = round(a - b, 4)
        out[key] = d
        if abs(d) >= threshold:
            changed.append({"pair": key, "delta": d,
                            "rrcs": round(a, 4), "reference_rrcs": round(b, 4),
                            "direction": "gain" if d > 0 else "loss",
                            "microswitch": MICROSWITCHES.get(tuple(key.split(":")))})
    comparable = [v for v in out.values() if v is not None]
    changed.sort(key=lambda r: -abs(r["delta"]))
    return {
        "delta_rrcs": out,
        "threshold": threshold,
        "n_comparable": len(comparable),
        "n_not_comparable": len(out) - len(comparable),
        "n_changed": len(changed),
        "sum_abs_delta": round(float(np.abs(comparable).sum()), 4) if comparable else None,
        "sum_delta": round(float(np.sum(comparable)), 4) if comparable else None,
        "changed_pairs": changed,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="RRCS / ΔRRCS (Zhou 2019 활성화 경로)")
    p.add_argument("--structure", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=None,
                   help="기준 구조 (보통 비활성형). 주면 ΔRRCS 를 함께 낸다")
    p.add_argument("--receptor-json", type=Path, required=True,
                   help="BW -> 잔기 번호 변환표 (insilico receptor build 로 만든 것)")
    p.add_argument("--chain", default=None, help="수용체 체인 (기본: 전체)")
    p.add_argument("--d-full", type=float, default=3.23,
                   help="이 거리 이하는 접촉 점수 1.0")
    p.add_argument("--d-zero", type=float, default=4.63,
                   help="이 거리 이상은 접촉 점수 0.0")
    p.add_argument("--contact-score-verified", action="store_true",
                   help="임계값을 논문에서 확인했다고 표시 (결과에 기록된다)")
    p.add_argument("--threshold", type=float, default=0.2,
                   help="|ΔRRCS| 가 이보다 크면 '변화한 쌍' 으로 센다 (Zhou 2019 의 기준)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    from ..receptor import load as load_receptor
    receptor = load_receptor(a.receptor_json)
    cs = ContactScore(a.d_full, a.d_zero, a.contact_score_verified)
    if not cs.verified:
        logger.warning("접촉 점수 임계값 %.2f/%.2f 는 논문에서 확인하지 못한 값입니다. "
                       "같은 값으로 계산한 ΔRRCS 의 순위 비교는 성립하지만 "
                       "절대값을 논문 수치와 나란히 놓으려면 확인하십시오",
                       cs.d_full, cs.d_zero)

    res: Dict[str, Any] = {"profile": rrcs_profile(a.structure, receptor,
                                                   chain=a.chain, cs=cs)}
    logger.info("RRCS: %d/%d 쌍 계산됨", res["profile"]["n_scored"],
                res["profile"]["n_pairs"])
    for m in res["profile"]["unavailable"]:
        logger.warning("  재지 못함: %s", m)

    if a.reference:
        ref = rrcs_profile(a.reference, receptor, chain=a.chain, cs=cs)
        res["reference_profile"] = ref
        d = delta_rrcs(res["profile"], ref, threshold=a.threshold)
        res["delta"] = d
        logger.info("ΔRRCS: 비교 가능 %d쌍, |Δ|>=%.2f 인 쌍 %d개, Σ|Δ| = %s",
                    d["n_comparable"], a.threshold, d["n_changed"], d["sum_abs_delta"])
        if d["n_not_comparable"]:
            logger.warning("  %d쌍은 어느 한쪽에서 재지 못해 제외했습니다 "
                           "(0 으로 세지 않음)", d["n_not_comparable"])
        for row in d["changed_pairs"][:10]:
            name = f"  [{row['microswitch']}]" if row["microswitch"] else ""
            logger.info("  %-14s Δ=%+7.3f (%s)%s", row["pair"], row["delta"],
                        row["direction"], name)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("-> %s", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
