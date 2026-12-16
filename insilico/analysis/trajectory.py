#!/usr/bin/env python3
"""MD 궤적에서 선행 문헌이 공통으로 보고하는 지표를 낸다.

어떤 지표를 넣을지는 문헌에서 정했다. OR1A1 작용제 연구
(Liu 2025, 10.1021/acs.jmedchem.5c00282) 가 EC50 측정값을 놓고 돌린 분석이
이 파이프라인의 목적과 거의 같아 기준으로 삼았다: 수용체 골격 RMSD,
Cα RMSF 를 **TM 나선별로 묶어** 보기, 리간드-잔기 접촉 빈도 heatmap,
그리고 MM-GBSA 잔기별 분해. 접촉 빈도와 잔기별 에너지를 나란히 놓아
서로를 교차 검증한 점이 특히 참고할 만하다.

여기서 리간드 RMSD 는 **수용체로 겹친 뒤 제자리**로 잰다
(``structure.superpose``). 리간드만 따로 겹치면 포켓을 벗어난 이동이
상쇄되어 '안정' 으로 보고된다 — 1·2단계에서 이미 고친 것과 같은 함정이다.

Usage:
    python -m insilico.analysis.trajectory --topology md.gro --trajectory md.xtc \
        --ligand-resname LIG --receptor-json receptor.json --output traj.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

#: BW 기준 TM 나선 경계. RMSF 를 나선별로 묶을 때 쓴다. 나선의 가장 보존된
#: 자리가 n.50 이므로, 그 둘레 ±14 를 그 나선으로 본다 (통상적인 폭).
TM_SPAN = 14


def _load(topology: Path, trajectory: Optional[Path]):
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        import MDAnalysis as mda
        return mda.Universe(str(topology), str(trajectory)) if trajectory \
            else mda.Universe(str(topology))


def _ligand(u, resname: Optional[str], peptide_chain: Optional[str]):
    if peptide_chain:
        g = u.select_atoms(f"protein and segid {peptide_chain}")
        if len(g) == 0:
            g = u.select_atoms(f"protein and chainID {peptide_chain}")
        return g, f"peptide chain {peptide_chain}"
    g = u.select_atoms(f"resname {resname}")
    return g, f"resname {resname}"


def analyse(topology: Path, trajectory: Optional[Path], *,
            ligand_resname: str = "LIG", peptide_chain: Optional[str] = None,
            receptor_selection: str = "protein",
            contact_cutoff: float = 4.0, stride: int = 1,
            receptor=None, save_dir: Optional[Path] = None,
            save_coordinates: bool = True) -> Dict[str, Any]:
    from ..structure.superpose import NotComparable, inplace_rmsd

    u = _load(topology, trajectory)
    lig, lig_desc = _ligand(u, ligand_resname, peptide_chain)
    if len(lig) == 0:
        raise ValueError(f"리간드를 찾지 못했습니다 ({lig_desc}). "
                         f"비단백 resname: {sorted(set(u.select_atoms('not protein').resnames))}")
    rec_sel = receptor_selection
    if peptide_chain:
        rec_sel = f"{receptor_selection} and not index {' '.join(map(str, lig.indices))}"
    rec = u.select_atoms(rec_sel)
    rec_ca = rec.select_atoms("name CA")
    lig_heavy = lig.select_atoms("not name H* and not type H")
    rec_heavy = rec.select_atoms("not name H* and not type H")
    if len(rec_ca) == 0:
        raise ValueError(f"수용체 CA 가 없습니다 (선택: {rec_sel})")

    frames = list(u.trajectory[::stride]) if trajectory else [u.trajectory.ts]
    n_frames = len(frames)
    if n_frames == 0:
        raise ValueError("궤적에 프레임이 없습니다")

    # 기준 프레임 = 첫 프레임
    u.trajectory[0]
    ref_frame = {int(r): p.copy() for r, p in zip(rec_ca.resids, rec_ca.positions)}
    ref_lig = {(int(r), str(n)): p.copy() for r, n, p in
               zip(lig_heavy.resids, lig_heavy.names, lig_heavy.positions)}
    ref_ca_pos = rec_ca.positions.copy()

    backbone_rmsd: List[float] = []
    ligand_inplace: List[Optional[float]] = []
    rgyr: List[float] = []
    ca_coords: List[np.ndarray] = []
    contact_counts = np.zeros((len(rec_heavy.residues), len(lig_heavy)), dtype=np.int64)
    rec_resids = [int(r.resid) for r in rec_heavy.residues]
    res_index = {rid: i for i, rid in enumerate(rec_resids)}
    # 잔기별 접촉을 프레임마다 남긴다. 빈도로 접으면 '언제 닿았는가' 가 사라져
    # 사후에 구간을 잘라 보거나 접촉의 시간 변화를 볼 수 없다.
    contact_per_frame: List[np.ndarray] = []
    not_comparable = 0

    for _ in u.trajectory[::stride]:
        cur = rec_ca.positions
        # 골격 RMSD: 겹친 뒤 (superpose 의 공유 구현)
        from ..structure.superpose import kabsch, apply_transform
        R, mc, rc = kabsch(cur, ref_ca_pos)
        moved = apply_transform(cur, R, mc, rc)
        backbone_rmsd.append(float(np.sqrt(((moved - ref_ca_pos) ** 2).sum(axis=1).mean())))
        rgyr.append(float(rec.radius_of_gyration()))
        ca_coords.append(cur.copy())

        cur_frame = {int(r): p.copy() for r, p in zip(rec_ca.resids, cur)}
        cur_lig = {(int(r), str(n)): p.copy() for r, n, p in
                   zip(lig_heavy.resids, lig_heavy.names, lig_heavy.positions)}
        try:
            ligand_inplace.append(inplace_rmsd(ref_frame, cur_frame,
                                               ref_lig, cur_lig).rmsd)
        except NotComparable:
            ligand_inplace.append(None)
            not_comparable += 1

        d = np.linalg.norm(rec_heavy.positions[:, None, :]
                           - lig_heavy.positions[None, :, :], axis=2)
        hit = d <= contact_cutoff
        frame_res = np.zeros(len(rec_resids), dtype=bool)
        for ai, rid in enumerate(rec_heavy.resids):
            row = res_index.get(int(rid))
            if row is not None and hit[ai].any():
                contact_counts[row] += hit[ai]
                frame_res[row] = True
        contact_per_frame.append(frame_res)

    # RMSF: 겹친 좌표의 시간 평균 둘레 요동
    stack = np.stack(ca_coords)                       # (frames, atoms, 3)
    mean = stack.mean(axis=0)
    rmsf = np.sqrt(((stack - mean) ** 2).sum(axis=2).mean(axis=0))
    ca_resids = [int(r) for r in rec_ca.resids]

    # 접촉 빈도: 잔기가 어느 리간드 원자와든 닿은 프레임의 비율.
    # 잔기별 집계는 읽기용이고, 잔기 x 리간드원자 행렬 전체는 아래에서 파일로 남긴다.
    cpf = np.stack(contact_per_frame) if contact_per_frame else np.zeros((0, len(rec_resids)), bool)
    freq = {}
    for i, rid in enumerate(rec_resids):
        f = float(cpf[:, i].sum()) / n_frames if cpf.size else 0.0
        if f > 0:
            freq[str(rid)] = round(min(f, 1.0), 4)

    res: Dict[str, Any] = {
        "topology": str(topology), "trajectory": str(trajectory) if trajectory else None,
        "ligand": lig_desc, "n_frames": n_frames, "stride": stride,
        "contact_cutoff": contact_cutoff,
        "receptor_backbone_rmsd": {
            "mean": round(float(np.mean(backbone_rmsd)), 4),
            "max": round(float(np.max(backbone_rmsd)), 4),
            "final": round(float(backbone_rmsd[-1]), 4),
            "series": [round(v, 4) for v in backbone_rmsd],
        },
        "radius_of_gyration": {"mean": round(float(np.mean(rgyr)), 4),
                               "series": [round(v, 4) for v in rgyr]},
        "ligand_inplace_rmsd": {
            "metric": "수용체로 겹친 뒤 리간드 제자리 RMSD",
            "n_not_comparable": not_comparable,
            "mean": (round(float(np.mean([v for v in ligand_inplace if v is not None])), 4)
                     if any(v is not None for v in ligand_inplace) else None),
            "max": (round(float(np.max([v for v in ligand_inplace if v is not None])), 4)
                    if any(v is not None for v in ligand_inplace) else None),
            "series": [None if v is None else round(v, 4) for v in ligand_inplace],
        },
        "rmsf_per_residue": {str(r): round(float(v), 4) for r, v in zip(ca_resids, rmsf)},
        "contact_frequency": freq,
    }

    # ---- 프레임별 원자료를 파일로 남긴다 -------------------------------
    # 요약 JSON 만 남기면 사후 분석의 재료가 사라진다. 구간을 다시 잘라 RMSF 를
    # 재거나, 접촉을 리간드 원자 단위로 보거나, 다른 기준 프레임으로 다시
    # 겹치려면 좌표와 행렬이 있어야 한다.
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "backbone_rmsd": np.asarray(backbone_rmsd, dtype=np.float32),
            "ligand_inplace_rmsd": np.asarray(
                [np.nan if v is None else v for v in ligand_inplace], dtype=np.float32),
            "radius_of_gyration": np.asarray(rgyr, dtype=np.float32),
            "rmsf": np.asarray(rmsf, dtype=np.float32),
            "ca_resids": np.asarray(ca_resids, dtype=np.int32),
            "receptor_resids": np.asarray(rec_resids, dtype=np.int32),
            "ligand_atom_names": np.asarray([str(n) for n in lig_heavy.names]),
            "ligand_atom_resids": np.asarray([int(r) for r in lig_heavy.resids], dtype=np.int32),
            "contact_counts": contact_counts.astype(np.int32),
            "contact_per_frame": cpf,
        }
        n_coord_mb = stack.nbytes / 4 / 1e6      # float32 로 저장할 크기
        if save_coordinates:
            arrays["ca_coordinates"] = stack.astype(np.float32)
        npz = save_dir / "frames.npz"
        np.savez_compressed(npz, **arrays)

        # 잔기 x 리간드원자 접촉 빈도 — Liu 2025 의 heatmap 을 그릴 수 있는 형태
        import csv as _csv
        cm = save_dir / "contact_matrix.csv"
        with cm.open("w", newline="", encoding="utf-8") as fh:
            w = _csv.writer(fh)
            w.writerow(["resid"] + [f"{n}_{r}" for n, r in
                                    zip(lig_heavy.names, lig_heavy.resids)])
            for i, rid in enumerate(rec_resids):
                w.writerow([rid] + [round(float(c) / n_frames, 4)
                                    for c in contact_counts[i]])
        res_saved = {
            "frames_npz": str(npz),
            "contact_matrix_csv": str(cm),
            "contents": sorted(arrays),
            "ca_coordinates_saved": bool(save_coordinates),
            "note": ("프레임별 원자료입니다. ligand_inplace_rmsd 의 NaN 은 그 프레임을 "
                     "비교하지 못했다는 뜻이며 0 이 아닙니다. contact_per_frame 은 "
                     "(프레임 x 잔기) 불리언, contact_counts 는 (잔기 x 리간드원자) "
                     "누적 횟수입니다"),
        }
        if not save_coordinates:
            res_saved["ca_coordinates_note"] = (
                f"CA 좌표({n_coord_mb:.0f} MB)를 저장하지 않았습니다 — "
                "구간을 다시 잘라 RMSF 를 재려면 --save-coordinates 로 켜십시오")
        res["saved_arrays"] = res_saved

    # TM 나선별 RMSF — Liu 2025 가 이렇게 묶어 보고했다
    if receptor is not None:
        per_helix: Dict[str, Any] = {}
        for tm in range(1, 8):
            try:
                anchor = receptor.resid_of(f"{tm}.50")
            except (KeyError, ValueError):
                per_helix[f"TM{tm}"] = None
                continue
            lo, hi = anchor - TM_SPAN, anchor + TM_SPAN
            vals = [float(v) for r, v in zip(ca_resids, rmsf) if lo <= r <= hi]
            per_helix[f"TM{tm}"] = {
                "resid_range": [lo, hi], "n_residues": len(vals),
                "mean_rmsf": round(float(np.mean(vals)), 4) if vals else None,
                "max_rmsf": round(float(np.max(vals)), 4) if vals else None,
            } if vals else None
        res["rmsf_per_helix"] = per_helix
        res["rmsf_per_helix_note"] = (
            f"n.50 자리 기준 ±{TM_SPAN} 잔기를 그 나선으로 보았습니다. "
            "정확한 나선 경계가 필요하면 GPCRdb 의 구간을 쓰십시오")
    return res


def hydrogen_bonds(topology: Path, trajectory: Optional[Path], *,
                   ligand_resname: str = "LIG",
                   peptide_chain: Optional[str] = None,
                   distance: float = 3.5, angle: float = 150.0,
                   stride: int = 1) -> Dict[str, Any]:
    """리간드-수용체 수소결합 점유율.

    수소가 없는 구조에서는 계산되지 않는다. 그때 0 을 돌려주면 '수소결합 없음'
    으로 읽히므로 ``not_evaluated`` 를 돌려준다.
    """
    u = _load(topology, trajectory)
    if len(u.select_atoms("name H* or type H")) == 0:
        return {"status": "not_evaluated",
                "reason": "구조에 수소가 없습니다 — 수소결합을 셀 수 없습니다. "
                          "MD 궤적은 보통 수소를 포함하므로, 수소 없는 PDB 를 "
                          "주신 것은 아닌지 확인하십시오"}
    try:
        from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis as HBA
    except ImportError as exc:
        return {"status": "not_evaluated", "reason": f"MDAnalysis HBA 없음: {exc}"}

    lig_sel = (f"protein and segid {peptide_chain}" if peptide_chain
               else f"resname {ligand_resname}")
    try:
        hba = HBA(universe=u, between=[lig_sel, "protein"],
                  d_a_cutoff=distance, d_h_a_angle_cutoff=angle)
        hba.run(step=stride)
    except Exception as exc:                                   # noqa: BLE001
        return {"status": "not_evaluated", "reason": f"{type(exc).__name__}: {exc}"}

    counts = hba.count_by_ids()
    n_frames = len(hba.times) if len(hba.times) else 1
    rows = [{"donor_resid": int(r[0]), "hydrogen": int(r[1]), "acceptor": int(r[2]),
             "occupancy": round(float(r[3]) / n_frames, 4)} for r in counts] \
        if len(counts) else []
    rows.sort(key=lambda x: -x["occupancy"])
    return {"status": "ok", "n_frames": n_frames, "distance": distance,
            "angle": angle, "n_bonds": len(rows), "bonds": rows[:50],
            "all_bonds": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="MD 궤적 공통 지표")
    p.add_argument("--topology", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, default=None)
    p.add_argument("--ligand-resname", default="LIG")
    p.add_argument("--peptide-chain", default=None)
    p.add_argument("--receptor-json", type=Path, default=None,
                   help="주면 RMSF 를 TM 나선별로 묶는다")
    p.add_argument("--contact-cutoff", type=float, default=4.0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--skip-hbonds", action="store_true")
    p.add_argument("--no-save-coordinates", action="store_true",
                   help="CA 좌표를 frames.npz 에 넣지 않는다 (긴 궤적에서 용량 절약). "
                        "넣지 않으면 구간을 다시 잘라 RMSF 를 재계산할 수 없다")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    receptor = None
    if a.receptor_json:
        from ..receptor import load as load_receptor
        receptor = load_receptor(a.receptor_json)

    res = analyse(a.topology, a.trajectory, ligand_resname=a.ligand_resname,
                  peptide_chain=a.peptide_chain, contact_cutoff=a.contact_cutoff,
                  stride=a.stride, receptor=receptor,
                  save_dir=a.output.parent,
                  save_coordinates=not a.no_save_coordinates)
    if not a.skip_hbonds:
        hb = hydrogen_bonds(a.topology, a.trajectory, ligand_resname=a.ligand_resname,
                            peptide_chain=a.peptide_chain, stride=a.stride)
        # JSON 에는 상위 50개만 싣되, 전체는 파일로 남긴다 (잘린 목록만 남기면
        # 사후에 낮은 점유율의 결합을 볼 수 없다).
        if hb.get("status") == "ok" and hb.get("all_bonds"):
            import csv as _csv
            f = a.output.parent / "hbonds.csv"
            with f.open("w", newline="", encoding="utf-8") as fh:
                w = _csv.writer(fh)
                w.writerow(["donor_resid", "hydrogen", "acceptor", "occupancy"])
                for b in hb["all_bonds"]:
                    w.writerow([b["donor_resid"], b["hydrogen"], b["acceptor"],
                                b["occupancy"]])
            hb["csv"] = str(f)
            hb["n_bonds_in_json"] = len(hb["bonds"])
            del hb["all_bonds"]
        res["hydrogen_bonds"] = hb

    logger.info("프레임 %d개", res["n_frames"])
    logger.info("수용체 골격 RMSD  평균 %.2f / 최대 %.2f Å",
                res["receptor_backbone_rmsd"]["mean"], res["receptor_backbone_rmsd"]["max"])
    li = res["ligand_inplace_rmsd"]
    logger.info("리간드 제자리 RMSD 평균 %s / 최대 %s Å", li["mean"], li["max"])
    if li["n_not_comparable"]:
        logger.warning("  %d 프레임은 비교하지 못했습니다 (0 으로 세지 않음)",
                       li["n_not_comparable"])
    top = sorted(res["contact_frequency"].items(), key=lambda kv: -kv[1])[:10]
    logger.info("접촉 빈도 상위: %s", ", ".join(f"{r}({f:.2f})" for r, f in top) or "없음")
    hb = res.get("hydrogen_bonds", {})
    if hb.get("status") == "ok":
        logger.info("수소결합 %d개, 최고 점유율 %s", hb["n_bonds"],
                    hb["bonds"][0]["occupancy"] if hb["bonds"] else "n/a")
    elif hb:
        logger.warning("수소결합: %s", hb.get("reason"))

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("-> %s", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
