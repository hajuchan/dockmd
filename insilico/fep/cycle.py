#!/usr/bin/env python3
"""열역학 사이클 — ΔΔG_binding = ΔG_mut(holo) − ΔG_mut(apo).

pmx 공식 튜토리얼은 **단백질 안정성**(folded − unfolded) 예제다. 결합에 대한
변이 효과를 보려면 두 다리를 holo / apo 로 바꾼다.

    ΔΔG_binding = ΔG_mut(holo) − ΔG_mut(apo)

  * ``ΔG_mut(holo)`` : 리간드가 결합한 상태에서 WT 잔기 → 변이 잔기 연금술적 변환
  * ``ΔG_mut(apo)``  : 리간드 없는 수용체에서 같은 변환

수직 다리(실제 결합)는 계산하지 않는다. 수평 다리(비물리적 변환) 두 개의
차이로 ΔΔG 를 얻는다.

부호 약속: ΔΔG > 0 이면 변이가 결합을 **약화**시킨다.

예측 구조 기반에서 방어 가능한 주장은 절대값이 아니라 **분류와 순위**다.
``classify()`` 가 그 판정을 돕는다.

Usage:
    python -m insilico.fep.cycle \
        --holo holo_dg.json --apo apo_dg.json --label T205A --output ddg_T205A.json
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

KJ_PER_KCAL = 4.184

#: 분류 기준 (kcal/mol). 예측 구조 기반 FEP 의 보고 RMSE 가 ~1 kcal/mol 이므로
#: 그보다 작은 차이는 '구별 불가' 로 둔다.
DEFAULT_THRESHOLD_KCAL = 1.0

#: 무엇을 떼었느냐가 ΔΔG 의 의미를 정한다. 숫자만으로는 구별되지 않으므로 결과에 기록한다.
PARTITIONS = {
    "ligand":   ("리간드 결합", "변이가 리간드 **친화도**를 바꾸는 정도. "
                 "작용제/길항제 구분이나 효능 순위에는 쓸 수 없다"),
    "gprotein": ("G단백질 커플링", "변이가 수용체-G단백질 **커플링**을 바꾸는 정도. "
                 "효능에 인접하지만 효능 자체는 아니다 — "
                 "효능 아는 변이체로 검증(holdout)하기 전에는 외삽이다"),
}



@dataclass
class DDG:
    label: str
    ddg_kj: Optional[float] = None
    err_kj: Optional[float] = None
    dg_holo_kj: Optional[float] = None
    dg_apo_kj: Optional[float] = None
    verdict: str = "unknown"
    pose_id: Optional[str] = None
    partition: str = "ligand"
    warnings: list[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []
        if self.partition not in PARTITIONS:
            raise ValueError(
                f"알 수 없는 분할: {self.partition!r} (허용: {', '.join(PARTITIONS)})")

    @property
    def quantity(self) -> str:
        """이 ΔΔG 가 무엇의 변화인지. 보고할 때 숫자 옆에 반드시 적는다."""
        return PARTITIONS[self.partition][0]

    @property
    def ddg_kcal(self) -> Optional[float]:
        return None if self.ddg_kj is None else self.ddg_kj / KJ_PER_KCAL

    @property
    def err_kcal(self) -> Optional[float]:
        return None if self.err_kj is None else self.err_kj / KJ_PER_KCAL

    def __str__(self) -> str:  # pragma: no cover
        if self.ddg_kcal is None:
            return f"{self.label}: ΔΔG({self.quantity}) = n/a"
        e = "" if self.err_kcal is None else f" ± {self.err_kcal:.2f}"
        return (f"{self.label}: ΔΔG({self.quantity}) = {self.ddg_kcal:+.2f}{e} "
                f"kcal/mol [{self.verdict}]")


def _combine_error(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """독립 오차의 전파 (제곱합의 제곱근)."""
    if a is None and b is None:
        return None
    aa, bb = a or 0.0, b or 0.0
    return float((aa ** 2 + bb ** 2) ** 0.5)


def classify(ddg_kcal: Optional[float], err_kcal: Optional[float] = None,
             threshold: float = DEFAULT_THRESHOLD_KCAL) -> str:
    """결합 약화 / 강화 / 구별 불가 로 분류한다.

    오차가 주어지면 '오차를 고려해도 임계값을 넘는가' 로 판정한다.
    """
    if ddg_kcal is None:
        return "unknown"
    e = err_kcal or 0.0
    if ddg_kcal - e > threshold:
        return "destabilising"       # 결합 약화
    if ddg_kcal + e < -threshold:
        return "stabilising"         # 결합 강화
    return "indistinguishable"


def _load_leg(path: Path) -> tuple[Optional[float], Optional[float], list[str]]:
    """analyse.py 가 쓴 json 에서 (ΔG kJ, 오차 kJ, 경고) 를 읽는다."""
    warns: list[str] = []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    dg = data.get("dg_kj")
    err = data.get("err_kj")
    work = data.get("work") or {}
    if work.get("overlap_ok") is False:
        warns.append(f"{Path(path).name}: 일 분포가 겹치지 않음 (전이가 너무 빠름)")
    if dg is None:
        warns.append(f"{Path(path).name}: ΔG 가 비어 있음")
    note = data.get("note")
    if note:
        warns.append(f"{Path(path).name}: {note}")
    return dg, err, warns


def compute(holo: Path, apo: Path, label: str = "",
            threshold: float = DEFAULT_THRESHOLD_KCAL,
            pose_id: Optional[str] = None,
            partition: str = "ligand") -> DDG:
    """두 다리의 결과 파일에서 ΔΔG 를 계산한다.

    partition 은 **떼어낸 대상**이다. 같은 숫자라도 리간드를 뗀 것이면 친화도의 변화,
    G단백질을 뗀 것이면 커플링의 변화다. 숫자만으로는 구별되지 않으므로 결과에 싣는다.
    """
    dg_h, err_h, w1 = _load_leg(holo)
    dg_a, err_a, w2 = _load_leg(apo)
    res = DDG(label=label or "mutation", dg_holo_kj=dg_h, dg_apo_kj=dg_a,
              pose_id=pose_id, partition=partition, warnings=w1 + w2)
    if dg_h is None or dg_a is None:
        res.verdict = "unknown"
        return res
    res.ddg_kj = dg_h - dg_a
    res.err_kj = _combine_error(err_h, err_a)
    res.verdict = classify(res.ddg_kcal, res.err_kcal, threshold)
    return res


def aggregate_poses(per_pose: list[DDG],
                    threshold: float = DEFAULT_THRESHOLD_KCAL) -> dict:
    """포즈 앙상블의 ΔΔG 를 묶고 부호 일관성을 판정한다.

    부호가 포즈마다 뒤집히면 결론으로 쓰지 않는다 — 그 사실 자체를 보고한다.
    """
    vals = [d.ddg_kcal for d in per_pose if d.ddg_kcal is not None]
    if not vals:
        return {"n_poses": 0, "usable": False,
                "reason": "ΔΔG 가 계산된 포즈가 없습니다"}
    from statistics import mean, pstdev
    sign_ok = all(v > 0 for v in vals) or all(v < 0 for v in vals)
    m = mean(vals)
    sd = pstdev(vals) if len(vals) > 1 else 0.0
    verdicts = {d.pose_id or d.label: d.verdict for d in per_pose}
    return {
        "n_poses": len(vals),
        "mean_kcal": m, "sd_kcal": sd, "min_kcal": min(vals), "max_kcal": max(vals),
        "sign_consistent": sign_ok,
        "consensus_verdict": classify(m, sd, threshold) if sign_ok else "pose_dependent",
        "per_pose_verdict": verdicts,
        "usable": bool(sign_ok),
        "reason": ("" if sign_ok else
                   "포즈마다 부호가 뒤집힙니다 — 이 변이는 결론으로 쓰지 말고 "
                   "포즈 의존성 자체를 보고하십시오"),
    }


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holo", type=Path, nargs="+", required=True,
                   help="holo 다리 결과 json (포즈별로 여러 개 가능)")
    p.add_argument("--apo", type=Path, nargs="+", required=True,
                   help="apo 다리 결과 json (holo 와 같은 개수·순서)")
    p.add_argument("--pose-ids", nargs="*", default=None)
    p.add_argument("--label", default="mutation")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_KCAL,
                   help="kcal/mol. 이보다 작으면 '구별 불가'")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if len(args.holo) != len(args.apo):
        logger.error("holo %d개 vs apo %d개 — 개수가 같아야 합니다",
                     len(args.holo), len(args.apo))
        return 1
    ids = args.pose_ids or [f"pose_{i+1:03d}" for i in range(len(args.holo))]

    results = [compute(h, a, args.label, args.threshold, pid)
               for h, a, pid in zip(args.holo, args.apo, ids)]
    for r in results:
        print(f"  {r.pose_id}: {r}")
        for w in r.warnings:
            logger.warning("  %s", w)

    agg = aggregate_poses(results, args.threshold)
    payload = {"label": args.label, "threshold_kcal": args.threshold,
               "per_pose": [asdict(r) for r in results], "aggregate": agg}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                           encoding="utf-8")

    if agg.get("n_poses"):
        logger.info("포즈 %d개 종합: 평균 %+.2f ± %.2f kcal/mol -> %s",
                    agg["n_poses"], agg["mean_kcal"], agg["sd_kcal"],
                    agg["consensus_verdict"])
    if not agg.get("usable", False) and agg.get("reason"):
        logger.warning(agg["reason"])
    logger.info("저장: %s", args.output)
    logger.info("보고 시: 절대값이 아니라 분류·순위로 쓰고, 포즈 일관성을 함께 적으십시오")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
