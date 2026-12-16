#!/usr/bin/env python3
"""여러 리간드·변이의 3단계 결과를 모아 효능 데이터와 대조한다.

이 파이프라인의 목적이 여기서 끝난다: 실험 효능을 **설명하는 구조적 특징**을
찾고, 그 특징을 바꾸는 변이를 고르는 것. 그래서 두 축을 본다.

1. **계 전체 지표** (ΔG_bind, 접촉 수, RMSD, ΔRRCS …) 대 효능
2. **잔기별 지표** (접촉 빈도, MM-GBSA 잔기 기여) 대 효능 — 어느 잔기의
   접촉·기여가 효능을 따라가는가. 구조적 특징을 짚으려면 이쪽이다.

**EC50 은 친화도가 아니라 역가다.** MM-GBSA 는 결합 친화도를 추정한다.
작용제의 EC50 에는 결합 친화도와 효능(수용체 활성화·커플링 효율)이 함께 들어가
있으므로, ΔG_calc 와 pEC50 의 상관은 '역가가 친화도를 따라간다' 는 가정 위에
선다. 작용제에서 그 가정은 보장되지 않는다. 그래서 기본은 **순위 상관**이고,
절대값 비교는 ΔG 실험값(``delta_g_exp``)을 줄 때만 한다. 이 구분이야말로
효능을 설명하려는 연구에서 핵심이므로 결과에 늘 적는다.

**다중 검정을 감춘다면 이 모듈은 쓸모가 없다.** 리간드 5~10개에 지표 수십 개를
대조하면 우연한 상관이 반드시 나온다. 그래서 (a) 검정한 지표 수를 세고,
(b) 순열 검정으로 p 를 내고(리간드가 적으면 전수 순열), (c) Benjamini-Hochberg
로 보정한 값을 함께 보고한다. 보정 전 p 만 보고 결론 내리지 말 것.

Usage:
    python -m insilico.analysis.aggregate --run propionate=runs/prop acetate=runs/ace \
        --experimental efficacy.json --output aggregate.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from itertools import permutations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MAX_EXACT_PERM = 40320          # 8! — 이보다 많으면 표본 순열


# ------------------------------------------------------------------ 통계
def _ranks(x: np.ndarray) -> np.ndarray:
    """평균 순위 (동점은 평균). argsort 두 번은 동점을 틀리게 매긴다."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    # 동점 처리
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    for g in np.where(counts > 1)[0]:
        m = inv == g
        r[m] = r[m].mean()
    return r


def _pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def correlate(x: np.ndarray, y: np.ndarray, *, n_perm: int = 20000,
              seed: int = 0) -> Dict[str, Any]:
    """Pearson·Spearman 과 순열 p. 표본이 작으므로 정규 근사 p 를 쓰지 않는다."""
    n = len(x)
    out: Dict[str, Any] = {"n": n}
    if n < 3:
        return {**out, "status": "not_evaluated",
                "reason": f"표본이 {n}개뿐입니다 (최소 3)"}
    if np.std(x) == 0 or np.std(y) == 0:
        return {**out, "status": "not_evaluated",
                "reason": "한쪽 값이 전부 같아 상관을 낼 수 없습니다"}
    rx, ry = _ranks(x), _ranks(y)
    r = _pearson(x, y)
    rho = _pearson(rx, ry)

    # 순열 검정: y 를 섞어 |rho| 가 관측값 이상 나올 확률
    rng = np.random.default_rng(seed)
    obs = abs(rho)
    if math.factorial(n) <= MAX_EXACT_PERM:
        perms = list(permutations(range(n)))
        stats = np.array([abs(_pearson(rx, ry[list(p)]) or 0.0) for p in perms])
        p_val = float((stats >= obs - 1e-12).mean())
        mode = f"exact ({len(perms)} 순열)"
    else:
        cnt = 0
        for _ in range(n_perm):
            if abs(_pearson(rx, rng.permutation(ry)) or 0.0) >= obs - 1e-12:
                cnt += 1
        p_val = (cnt + 1) / (n_perm + 1)
        mode = f"sampled ({n_perm} 순열)"
    return {**out, "status": "ok", "pearson_r": round(r, 4),
            "spearman_rho": round(rho, 4),
            "p_permutation": round(p_val, 5), "p_mode": mode}


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    """BH 보정. 다중 검정을 감추지 않기 위한 최소한의 장치."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        val = pvals[i] * m / (m - rank + 1)
        prev = min(prev, val)
        adj[i] = min(prev, 1.0)
    return [round(float(v), 5) for v in adj]


# ------------------------------------------------------------- 결과 수집
def _read(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def collect_run(run_dir: Path) -> Dict[str, Any]:
    """한 리간드의 실행 디렉터리에서 지표를 모은다.

    없는 값은 **0 이 아니라 None** 이다. 0 으로 채우면 계산되지 않은 리간드가
    '기여 없음' 으로 상관에 들어간다.
    """
    run_dir = Path(run_dir)
    feats: Dict[str, Optional[float]] = {}
    per_res_contact: Dict[str, float] = {}
    per_res_energy: Dict[str, float] = {}
    sources: Dict[str, Any] = {}
    poses: Dict[str, Dict[str, Any]] = {}

    # --- MM-GBSA (포즈별) ---
    dgs, terms_acc = [], {}
    for f in sorted(run_dir.glob("mmgbsa/*/mmgbsa.json")):
        j = _read(f)
        if not j:
            continue
        pid = f.parent.name
        rr = j.get("results") or {}
        if rr.get("status") == "ok":
            dg = rr.get("delta_g_bind")
            if dg is not None:
                dgs.append(float(dg))
                poses.setdefault(pid, {})["delta_g_bind"] = float(dg)
            for name, v in (rr.get("terms") or {}).items():
                terms_acc.setdefault(name, []).append(float(v["average"]))
        dec = j.get("decomposition") or {}
        if dec.get("status") == "ok":
            for h in dec.get("hotspots", []):
                per_res_energy.setdefault(str(h["resid"]), []).append(h["total"]) \
                    if isinstance(per_res_energy.get(str(h["resid"])), list) else None
    sources["mmgbsa_poses"] = len(dgs)
    feats["delta_g_bind"] = float(np.mean(dgs)) if dgs else None
    feats["delta_g_bind_spread"] = (round(float(np.max(dgs) - np.min(dgs)), 3)
                                    if len(dgs) > 1 else None)
    for name, vals in terms_acc.items():
        feats[f"term_{name}"] = round(float(np.mean(vals)), 4)

    # 잔기별 에너지는 포즈 평균으로 (리스트로 모은 뒤 평균)
    acc: Dict[str, List[float]] = {}
    for f in sorted(run_dir.glob("mmgbsa/*/mmgbsa.json")):
        j = _read(f) or {}
        dec = j.get("decomposition") or {}
        if dec.get("status") == "ok":
            for h in dec.get("hotspots", []):
                acc.setdefault(str(h["resid"]), []).append(float(h["total"]))
    per_res_energy = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}

    # --- 궤적 ---
    li, brm, ncon, nhb, maxhb = [], [], [], [], []
    contact_acc: Dict[str, List[float]] = {}
    for f in sorted(run_dir.glob("traj/*/trajectory.json")):
        j = _read(f)
        if not j:
            continue
        pid = f.parent.name
        v = (j.get("ligand_inplace_rmsd") or {}).get("mean")
        if v is not None:
            li.append(float(v)); poses.setdefault(pid, {})["ligand_inplace_rmsd"] = float(v)
        b = (j.get("receptor_backbone_rmsd") or {}).get("mean")
        if b is not None:
            brm.append(float(b))
        cf = j.get("contact_frequency") or {}
        ncon.append(len(cf))
        for rid, fr in cf.items():
            contact_acc.setdefault(str(rid), []).append(float(fr))
        hb = j.get("hydrogen_bonds") or {}
        if hb.get("status") == "ok":
            nhb.append(float(hb.get("n_bonds", 0)))
            if hb.get("bonds"):
                maxhb.append(float(hb["bonds"][0]["occupancy"]))
    sources["traj_poses"] = len(li)
    feats["ligand_inplace_rmsd"] = round(float(np.mean(li)), 4) if li else None
    feats["backbone_rmsd"] = round(float(np.mean(brm)), 4) if brm else None
    feats["n_contact_residues"] = round(float(np.mean(ncon)), 2) if ncon else None
    feats["n_hbonds"] = round(float(np.mean(nhb)), 2) if nhb else None
    feats["max_hbond_occupancy"] = round(float(np.mean(maxhb)), 4) if maxhb else None
    per_res_contact = {k: round(float(np.mean(v)), 4) for k, v in contact_acc.items()}

    # --- RRCS ---
    sums, abss, nch = [], [], []
    for f in sorted(run_dir.glob("rrcs/*/rrcs.json")):
        j = _read(f)
        d = (j or {}).get("delta") or {}
        if d.get("sum_delta") is not None:
            sums.append(float(d["sum_delta"]))
            abss.append(float(d["sum_abs_delta"]))
            nch.append(float(d["n_changed"]))
    sources["rrcs_poses"] = len(sums)
    feats["rrcs_sum_delta"] = round(float(np.mean(sums)), 4) if sums else None
    feats["rrcs_sum_abs_delta"] = round(float(np.mean(abss)), 4) if abss else None
    feats["rrcs_n_changed"] = round(float(np.mean(nch)), 2) if nch else None

    # --- 포즈 타당성 ---
    verdicts = [( _read(f) or {}).get("verdict") for f in
                sorted(run_dir.glob("pose_check/*/pose_validity.json"))]
    verdicts = [v for v in verdicts if v]
    sources["pose_check"] = verdicts
    feats["n_poses_pass"] = float(sum(1 for v in verdicts if v == "pass")) if verdicts else None

    return {"run_dir": str(run_dir), "features": feats,
            "per_residue_contact": per_res_contact,
            "per_residue_energy": per_res_energy,
            "per_pose": poses, "sources": sources}


# ------------------------------------------------------------------ 집계
def aggregate(runs: Dict[str, Path], experimental: Dict[str, Any], *,
              exp_kind: str = "pec50", min_n: int = 3,
              min_ligands_per_residue: int = 3) -> Dict[str, Any]:
    collected = {name: collect_run(d) for name, d in runs.items()}
    names = sorted(collected)

    # 효능 축
    exp_vals = {k: float(v) for k, v in experimental.items() if v is not None}
    shared = [n for n in names if n in exp_vals]
    missing_exp = [n for n in names if n not in exp_vals]
    missing_run = [k for k in exp_vals if k not in collected]

    res: Dict[str, Any] = {
        "n_runs": len(names), "ligands": names,
        "experimental_kind": exp_kind,
        "n_with_experimental": len(shared),
        "without_experimental": missing_exp,
        "experimental_without_run": missing_run,
        "per_ligand": collected,
        "potency_vs_affinity_note": (
            "EC50 은 역가이지 친화도가 아닙니다. 작용제의 EC50 에는 결합 친화도와 "
            "효능(활성화·커플링)이 함께 들어가므로, MM-GBSA 의 ΔG 와의 상관은 "
            "'역가가 친화도를 따라간다' 는 가정 위에 섭니다. 그래서 기본 판정은 "
            "순위 상관이며, 절대값 비교는 실험 ΔG 를 주실 때만 의미가 있습니다"
            if exp_kind == "pec50" else
            "실험 ΔG 와 대조하므로 절대값 비교가 가능합니다"),
    }
    if len(shared) < min_n:
        res["status"] = "not_evaluated"
        res["reason"] = (f"효능값이 있는 리간드가 {len(shared)}개뿐입니다 "
                         f"(최소 {min_n}). 상관을 내지 않습니다")
        return res

    y = np.array([exp_vals[n] for n in shared], dtype=float)

    # --- 계 전체 지표 ---
    feature_names = sorted({k for n in shared for k in collected[n]["features"]})
    sys_rows: List[Dict[str, Any]] = []
    for fname in feature_names:
        vals = [collected[n]["features"].get(fname) for n in shared]
        ok = [(v, t) for v, t in zip(vals, y) if v is not None]
        if len(ok) < min_n:
            sys_rows.append({"feature": fname, "status": "not_evaluated",
                             "reason": f"값이 있는 리간드 {len(ok)}개 (최소 {min_n})",
                             "n": len(ok)})
            continue
        x = np.array([v for v, _ in ok], dtype=float)
        yy = np.array([t for _, t in ok], dtype=float)
        sys_rows.append({"feature": fname, **correlate(x, yy),
                         "values": {n: collected[n]["features"].get(fname) for n in shared}})

    # --- 잔기별 지표: 어느 잔기가 효능을 따라가는가 ---
    def per_residue_block(key: str) -> List[Dict[str, Any]]:
        resids = sorted({r for n in shared for r in collected[n][key]},
                        key=lambda s: int(s) if s.isdigit() else 0)
        rows = []
        for rid in resids:
            vals = [collected[n][key].get(rid) for n in shared]
            ok = [(v, t) for v, t in zip(vals, y) if v is not None]
            if len(ok) < min_ligands_per_residue:
                continue
            x = np.array([v for v, _ in ok], dtype=float)
            yy = np.array([t for _, t in ok], dtype=float)
            c = correlate(x, yy)
            if c.get("status") == "ok":
                rows.append({"resid": int(rid), **c,
                             "values": {n: collected[n][key].get(rid) for n in shared}})
        return rows

    contact_rows = per_residue_block("per_residue_contact")
    energy_rows = per_residue_block("per_residue_energy")

    # --- 다중 검정 보정 ---
    blocks = [("system_features", sys_rows), ("per_residue_contact", contact_rows),
              ("per_residue_energy", energy_rows)]
    all_tested = [(bname, row) for bname, rows in blocks for row in rows
                  if row.get("status") == "ok"]
    pvals = [row["p_permutation"] for _, row in all_tested]
    adj = benjamini_hochberg(pvals)
    for (bname, row), q in zip(all_tested, adj):
        row["q_bh"] = q

    for bname, rows in blocks:
        rows.sort(key=lambda r: (r.get("status") != "ok",
                                 r.get("p_permutation", 1.0),
                                 -abs(r.get("spearman_rho") or 0.0)))
    res["system_features"] = sys_rows
    res["per_residue_contact"] = contact_rows
    res["per_residue_energy"] = energy_rows
    res["multiple_testing"] = {
        "n_tests": len(all_tested),
        "method": "Benjamini-Hochberg (q_bh)",
        "note": (f"지표 {len(all_tested)}개를 리간드 {len(shared)}개에 대조했습니다. "
                 "표본이 이렇게 작으면 보정 전 p 로는 우연한 상관을 가려낼 수 "
                 "없습니다. q_bh 를 보고 판단하시고, 보정 후에도 남는 것이 없다면 "
                 "'상관이 없다' 가 아니라 '이 표본으로는 가려낼 수 없다' 입니다"),
        "n_q_below_0.1": sum(1 for _, r in all_tested if r.get("q_bh", 1) < 0.1),
    }
    res["status"] = "ok"
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="여러 리간드의 3단계 결과를 효능과 대조")
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                   help="리간드 이름과 실행 디렉터리. 반복 가능")
    p.add_argument("--experimental", type=Path, required=True,
                   help='{"리간드": 값} JSON. 기본은 pEC50 (= -log10 EC50[M])')
    p.add_argument("--exp-kind", default="pec50", choices=("pec50", "delta_g_exp"),
                   help="효능값의 종류. pec50 은 역가, delta_g_exp 는 실험 결합 자유에너지")
    p.add_argument("--min-n", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    runs: Dict[str, Path] = {}
    for item in a.run:
        if "=" not in item:
            p.error(f"--run 은 NAME=DIR 형식입니다: {item}")
        name, d = item.split("=", 1)
        runs[name] = Path(d)
    exp = json.loads(a.experimental.read_text(encoding="utf-8"))

    res = aggregate(runs, exp, exp_kind=a.exp_kind, min_n=a.min_n)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("리간드 %d개, 효능값 있는 것 %d개", res["n_runs"],
                res.get("n_with_experimental", 0))
    if res.get("without_experimental"):
        logger.warning("효능값이 없는 리간드: %s", ", ".join(res["without_experimental"]))
    if res.get("experimental_without_run"):
        logger.warning("실행 결과가 없는 효능값: %s",
                       ", ".join(res["experimental_without_run"]))
    if res.get("status") != "ok":
        logger.error("%s", res.get("reason"))
        logger.info("-> %s", a.output)
        return 1

    mt = res["multiple_testing"]
    logger.info("검정 %d개, q<0.1 인 것 %d개", mt["n_tests"], mt["n_q_below_0.1"])
    for title, key in (("계 전체 지표", "system_features"),
                       ("잔기별 접촉 빈도", "per_residue_contact"),
                       ("잔기별 에너지 기여", "per_residue_energy")):
        rows = [r for r in res[key] if r.get("status") == "ok"][:8]
        if not rows:
            continue
        logger.info("")
        logger.info("%s — 상위 %d개", title, len(rows))
        for r in rows:
            label = r.get("feature") or f"resid {r.get('resid')}"
            logger.info("  %-26s rho=%+.3f  p=%.4f  q=%.3f  (n=%d)",
                        label, r["spearman_rho"], r["p_permutation"],
                        r.get("q_bh", float("nan")), r["n"])
    logger.warning("%s", mt["note"])
    if res["experimental_kind"] == "pec50":
        logger.warning("%s", res["potency_vs_affinity_note"])
    logger.info("-> %s", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
