#!/usr/bin/env python3
"""상호작용 지문(interaction fingerprint, IFP) — ProLIF 래핑.

변이 효과를 보고할 때 도킹 점수 차이(Δscore)가 아니라 **어떤 접촉이 사라지고
어떤 접촉이 새로 생겼는가**를 1차 지표로 쓴다. 스코어링 함수는 하나의 수용체에
여러 리간드를 순위 매기도록 보정된 것이라, 하나의 리간드를 여러 변이체에
비교하는 용도에는 보정 범위 밖이기 때문이다.

Usage:
    # 궤적에서 IFP 계산
    python -m insilico.analysis.fingerprint \
        --topology system.gro --trajectory prod.xtc \
        --ligand-resname LIG --output ifp_wt.csv

    # WT 대 변이체 비교
    python -m insilico.analysis.fingerprint compare \
        --wt ifp_wt.csv --mutant ifp_t205a.csv --output delta_t205a.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

#: ProLIF 기본 상호작용. 소수성 접촉이 지배적인 냄새물질 포켓을 염두에 두고
#: Hydrophobic 을 반드시 포함시킨다.
DEFAULT_INTERACTIONS = (
    "Hydrophobic", "HBDonor", "HBAcceptor", "PiStacking",
    "Anionic", "Cationic", "CationPi", "PiCation", "VdWContact",
)


def _require_prolif():
    try:
        import prolif  # noqa: F401
        import MDAnalysis  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "prolif 와 MDAnalysis 가 필요합니다:\n"
            "    conda install -c conda-forge prolif mdanalysis"
        ) from exc


def fingerprint(
    topology: Path,
    trajectory: Optional[Path] = None,
    ligand_resname: str = "LIG",
    protein_selection: str = "protein",
    interactions: tuple[str, ...] = DEFAULT_INTERACTIONS,
    stride: int = 1,
) -> pd.DataFrame:
    """궤적(또는 단일 구조)에서 IFP 를 계산해 프레임×상호작용 DataFrame 을 돌려준다.

    trajectory 가 None 이면 topology 를 단일 프레임으로 읽는다(도킹 포즈 평가용).
    """
    _require_prolif()
    import MDAnalysis as mda
    import prolif as plf

    u = mda.Universe(str(topology)) if trajectory is None \
        else mda.Universe(str(topology), str(trajectory))

    lig = u.select_atoms(f"resname {ligand_resname}")
    if lig.n_atoms == 0:
        raise ValueError(f"리간드를 찾지 못했습니다: resname {ligand_resname}")
    prot = u.select_atoms(protein_selection)
    if prot.n_atoms == 0:
        raise ValueError(f"단백질을 찾지 못했습니다: {protein_selection!r}")

    logger.info("IFP: 리간드 %d원자 / 단백질 %d원자 / 프레임 %d (stride %d)",
                lig.n_atoms, prot.n_atoms, len(u.trajectory), stride)

    fp = plf.Fingerprint(list(interactions))
    fp.run(u.trajectory[::stride], plf.Molecule.from_mda(lig), plf.Molecule.from_mda(prot))
    return fp.to_dataframe()


def occupancy(df: pd.DataFrame) -> pd.DataFrame:
    """각 (잔기, 상호작용) 쌍이 전체 프레임 중 몇 %에서 성립했는지.

    단일 프레임이면 0 또는 100 이 된다.
    """
    occ = df.mean(axis=0).mul(100.0).rename("occupancy_pct").reset_index()
    cols = [c for c in ("ligand", "protein", "interaction") if c in occ.columns]
    occ = occ.sort_values("occupancy_pct", ascending=False).reset_index(drop=True)
    return occ[cols + ["occupancy_pct"]] if cols else occ


def compare(wt: pd.DataFrame, mutant: pd.DataFrame,
            threshold: float = 20.0) -> pd.DataFrame:
    """WT 와 변이체의 점유율을 접촉 단위로 비교한다.

    threshold: 이 %p 이상 변한 접촉만 lost/gained 로 분류한다. 기본 20%p 는
    프레임 수가 적을 때 잡음을 거르기 위한 보수적 기준이다.
    """
    a = occupancy(wt).set_index([c for c in ("protein", "interaction")
                                 if c in occupancy(wt).columns])
    b = occupancy(mutant).set_index([c for c in ("protein", "interaction")
                                     if c in occupancy(mutant).columns])
    merged = a[["occupancy_pct"]].join(
        b[["occupancy_pct"]], how="outer", lsuffix="_wt", rsuffix="_mut").fillna(0.0)
    merged["delta_pp"] = merged["occupancy_pct_mut"] - merged["occupancy_pct_wt"]

    def _verdict(d: float) -> str:
        if d <= -threshold:
            return "lost"
        if d >= threshold:
            return "gained"
        return "unchanged"

    merged["verdict"] = merged["delta_pp"].map(_verdict)
    return merged.sort_values("delta_pp").reset_index()


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    run = sub.add_parser("run", help="궤적/구조에서 IFP 계산 (기본)")
    run.add_argument("--topology", type=Path, required=True)
    run.add_argument("--trajectory", type=Path, default=None)
    run.add_argument("--ligand-resname", default="LIG")
    run.add_argument("--protein-selection", default="protein")
    run.add_argument("--stride", type=int, default=1)
    run.add_argument("--output", type=Path, required=True)

    cmp_ = sub.add_parser("compare", help="WT 대 변이체 점유율 비교")
    cmp_.add_argument("--wt", type=Path, required=True)
    cmp_.add_argument("--mutant", type=Path, required=True)
    cmp_.add_argument("--threshold", type=float, default=20.0)
    cmp_.add_argument("--output", type=Path, required=True)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "compare":
        out = compare(pd.read_csv(args.wt, header=[0, 1, 2], index_col=0),
                      pd.read_csv(args.mutant, header=[0, 1, 2], index_col=0),
                      threshold=args.threshold)
        out.to_csv(args.output, index=False)
        n_lost = int((out["verdict"] == "lost").sum())
        n_gain = int((out["verdict"] == "gained").sum())
        logger.info("비교 완료: lost %d / gained %d -> %s", n_lost, n_gain, args.output)
    else:
        if args.cmd is None:
            p.error("하위 명령이 필요합니다: run 또는 compare")
        df = fingerprint(args.topology, args.trajectory, args.ligand_resname,
                         args.protein_selection, stride=args.stride)
        df.to_csv(args.output)
        logger.info("IFP 저장: %s (접촉 %d종)", args.output, df.shape[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
