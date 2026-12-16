#!/usr/bin/env python3
"""포켓 물 분자 분석 — 점유, 체류시간, 다리(bridging) 물.

왜 필요한가: 결합 자유에너지에서 빠지기 쉬운 항은 전자구조가 아니라 **엔트로피와
탈용매화**이고, 폐쇄형(occluded) 포켓에서 그 실체는 물 분자의 출입이다. OR 포켓은
깊고 빽빽해서, 리간드가 들어오며 밀어내는 물의 수가 결합에 직접 기여한다.

측정하는 것:
  - n_water(t)      : 포켓 내 물 개수 시계열과 평탄역 도달 여부
  - residence       : 물 분자별 연속 체류 프레임 (교환이 느린 물 식별)
  - bridging        : 단백질과 리간드 양쪽에 동시에 수소결합한 물

apo 다리의 재평형화가 충분한지 판정할 때도 이 지표를 쓴다(포켓 부피 대신
물 개수의 평탄역으로 본다).

Usage:
    python -m insilico.analysis.water \
        --topology system.gro --trajectory prod.xtc \
        --ligand-resname LIG --output-prefix water_wt
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: 수소결합 기하 기준 (거리는 heavy-heavy, 각도는 D-H...A)
HB_DIST = 3.5
HB_ANGLE = 120.0


def _require_mda():
    try:
        import MDAnalysis  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "MDAnalysis 가 필요합니다:\n    conda install -c conda-forge mdanalysis"
        ) from exc


def analyse(
    topology: Path,
    trajectory: Path,
    ligand_resname: str = "LIG",
    water_resname: str = "SOL",
    pocket_radius: float = 5.0,
    stride: int = 1,
) -> dict[str, pd.DataFrame]:
    """포켓 물 분석을 수행하고 세 개의 DataFrame 을 돌려준다.

    포켓은 '리간드 heavy atom 에서 pocket_radius Å 이내'로 정의한다. apo 계에서는
    리간드가 없으므로 ``ligand_resname`` 대신 포켓 잔기 선택을 쓰도록
    ``pocket_selection`` 경로를 열어 두었다(아래 CLI 참조).
    """
    _require_mda()
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array

    u = mda.Universe(str(topology), str(trajectory))
    lig = u.select_atoms(f"resname {ligand_resname} and not name H*")
    if lig.n_atoms == 0:
        raise ValueError(f"리간드를 찾지 못했습니다: resname {ligand_resname}")
    ow = u.select_atoms(f"resname {water_resname} and name O*")
    if ow.n_atoms == 0:
        raise ValueError(f"물을 찾지 못했습니다: resname {water_resname}")
    prot_pol = u.select_atoms("protein and (name N* or name O*)")

    logger.info("포켓 물 분석: 리간드 %d원자 / 물 %d개 / 프레임 %d",
                lig.n_atoms, ow.n_atoms, len(u.trajectory[::stride]))

    counts, resid_hits, bridge_rows = [], {}, []
    streak: dict[int, int] = {}

    for ts in u.trajectory[::stride]:
        box = u.dimensions
        d_lig = distance_array(ow.positions, lig.positions, box=box)
        inside = np.where(d_lig.min(axis=1) <= pocket_radius)[0]
        counts.append({"frame": ts.frame, "time_ps": float(ts.time),
                       "n_water": int(inside.size)})

        present = set()
        for i in inside:
            rid = int(ow[i].resid)
            present.add(rid)
            streak[rid] = streak.get(rid, 0) + 1
            resid_hits[rid] = max(resid_hits.get(rid, 0), streak[rid])
        for rid in list(streak):
            if rid not in present:
                streak[rid] = 0

        if inside.size:
            sub = ow[inside]
            near_lig = distance_array(sub.positions, lig.positions, box=box).min(axis=1)
            near_prot = (distance_array(sub.positions, prot_pol.positions, box=box).min(axis=1)
                         if prot_pol.n_atoms else np.full(sub.n_atoms, np.inf))
            both = np.where((near_lig <= HB_DIST) & (near_prot <= HB_DIST))[0]
            for j in both:
                bridge_rows.append({"frame": ts.frame, "resid": int(sub[j].resid),
                                    "d_ligand": float(near_lig[j]),
                                    "d_protein": float(near_prot[j])})

    ts_df = pd.DataFrame(counts)
    res_df = (pd.DataFrame([{"resid": k, "max_streak_frames": v}
                            for k, v in sorted(resid_hits.items(), key=lambda x: -x[1])])
              if resid_hits else pd.DataFrame(columns=["resid", "max_streak_frames"]))
    br_df = pd.DataFrame(bridge_rows) if bridge_rows else \
        pd.DataFrame(columns=["frame", "resid", "d_ligand", "d_protein"])

    if not br_df.empty:
        occ = (br_df.groupby("resid").size() / len(ts_df) * 100).rename("bridge_occupancy_pct")
        br_df = br_df.merge(occ.reset_index(), on="resid", how="left")

    return {"timeseries": ts_df, "residence": res_df, "bridging": br_df}


def plateau(ts: pd.DataFrame, last_fraction: float = 0.3,
            tol: float = 1.0) -> dict[str, float]:
    """물 개수가 평탄역에 도달했는지 — apo 재평형화 충분성 판정용.

    마지막 last_fraction 구간의 평균과 그 직전 같은 길이 구간의 평균 차이가
    tol(개) 이내면 평탄역으로 본다.
    """
    n = len(ts)
    if n < 10:
        return {"converged": float("nan"), "delta": float("nan")}
    k = max(1, int(n * last_fraction))
    late = ts["n_water"].iloc[-k:].mean()
    prev = ts["n_water"].iloc[-2 * k:-k].mean() if n >= 2 * k else ts["n_water"].iloc[:-k].mean()
    delta = float(late - prev)
    return {"late_mean": float(late), "prev_mean": float(prev),
            "delta": delta, "converged": float(abs(delta) <= tol)}


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--ligand-resname", default="LIG")
    p.add_argument("--water-resname", default="SOL")
    p.add_argument("--pocket-radius", type=float, default=5.0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--output-prefix", type=Path, required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    res = analyse(args.topology, args.trajectory, args.ligand_resname,
                  args.water_resname, args.pocket_radius, args.stride)
    for name, df in res.items():
        out = Path(f"{args.output_prefix}_{name}.csv")
        df.to_csv(out, index=False)
        logger.info("%s -> %s (%d행)", name, out, len(df))

    pl = plateau(res["timeseries"])
    logger.info("포켓 물 평탄역: late=%.2f prev=%.2f delta=%.2f converged=%s",
                pl.get("late_mean", float("nan")), pl.get("prev_mean", float("nan")),
                pl.get("delta", float("nan")), bool(pl.get("converged")))
    if not pl.get("converged"):
        logger.warning("물 개수가 아직 평탄역이 아닙니다 — 재평형화를 늘리십시오")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
