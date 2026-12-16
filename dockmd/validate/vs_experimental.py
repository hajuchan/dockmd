#!/usr/bin/env python3
"""예측 구조를 실험 구조와 대조한다 — 있을 때의 유일한 참값.

``validate/structure_compare`` 가 실제 계산을 한다 — 서열 정렬로 잔기 오프셋,
C-alpha 정렬과 골격 RMSD, 그리고 리간드가 있을 때는 결합부위·리간드 RMSD.
이 모듈은 그것을 **관문**으로 만든다: 포즈마다 돌리고, 기준을 넘으면 거부하고,
실험 구조와의 일치도로 포즈 순위를 매긴다.

``analysis/exp_vs_pred`` 에 의존하지 않는다. 그 모듈은 OR51E2 등 5개 수용체의
하드코딩 표와 de March 2024 핵심 잔기 분석이 섞여 있어 다른 타깃에 쓸 수 없었고,
2026-12-16 삭제했다.

실험 구조가 있을 때와 없을 때
-----------------------------
    있음   실험 구조와의 RMSD 가 신뢰도다. 앙상블 분산은 참고.
    없음   앙상블 분산만 남는다. 모델들이 일치한다는 것은 **같은 답을 냈다는** 뜻이지
           **맞았다는** 뜻이 아니다 — 같은 학습 데이터에서 같이 틀릴 수 있다.
두 경우를 같은 말로 보고하면 안 되므로 판정에 ``reference`` 를 함께 싣는다.

    python -m dockmd.validate.vs_experimental \\
        --experimental 8f76.pdb --predicted pose_select/af3_best.pdb \\
        --ligand-resname PRP --output vs_exp.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: 기본 기준값. 포즈를 버릴지 말지의 경계이므로 설정에서 덮어쓸 수 있게 한다.
DEFAULTS = {
    "backbone_rmsd": 3.0,       # Å, 전역 C-alpha
    "binding_site_rmsd": 2.5,   # Å, 리간드 5 Å 이내 잔기
    "ligand_rmsd": 2.0,         # Å, 포즈 판정의 통상 기준
    "peptide_rmsd": 2.0,        # Å, 수용체로 겹친 뒤 펩타이드 제자리 RMSD
    "sequence_identity": 95.0,  # %, 이보다 낮으면 다른 단백질을 비교하는 것
}


def _has_ligand(pdb: Path, resname: str) -> bool:
    """구조에 그 리간드가 들어 있는가. PDB 를 직접 읽는다(MDAnalysis 불필요)."""
    try:
        for ln in Path(pdb).read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == resname.strip():
                return True
    except OSError:
        pass
    return False


def _peptide_inplace_rmsd(experimental: Path, predicted: Path, *,
                          exp_chain: str, pred_chain: str,
                          exp_peptide_chain: str, pred_peptide_chain: str,
                          offset: int) -> dict:
    """수용체로 겹친 뒤 펩타이드의 제자리 RMSD.

    펩타이드는 표준 아미노산 잔기로 이루어진 단백질 사슬이라 ``resname`` 으로
    찾을 수 없다. 그래서 체인으로 찾는다. 이것을 하지 않으면 리간드 지표가 모두
    '해당 없음' 이 되고, judge 가 그 항목을 기준에서 빼므로 **펩타이드가 어디
    앉았는지 한 번도 보지 않고 골격만으로 '통과'** 가 나온다.

    잔기 번호는 ``pred_resid = exp_resid + offset`` 규약으로 맞춘다. 이것을
    빼먹으면 공통 잔기가 0 개가 되어 조용히 비교 불가가 된다.
    """
    import warnings as _w

    from ..structure.superpose import NotComparable, inplace_rmsd
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        import MDAnalysis as mda
        ue = mda.Universe(str(experimental))
        up = mda.Universe(str(predicted))

    def pick(u, chain):
        g = u.select_atoms(f"protein and segid {chain}")
        if len(g) == 0:
            g = u.select_atoms(f"protein and chainID {chain}")
        return g

    rec_e, rec_p = pick(ue, exp_chain), pick(up, pred_chain)
    pep_e, pep_p = pick(ue, exp_peptide_chain), pick(up, pred_peptide_chain)
    found = {"exp_receptor": len(rec_e), "pred_receptor": len(rec_p),
             "exp_peptide": len(pep_e), "pred_peptide": len(pep_p)}
    if min(found.values()) == 0:
        return {"comparable": False, "reason": f"체인을 찾지 못했습니다: {found}",
                "atoms_found": found}

    ca_e = rec_e.select_atoms("name CA")
    ca_p = rec_p.select_atoms("name CA")
    frame_e = {int(r) + offset: q for r, q in zip(ca_e.resids, ca_e.positions)}
    frame_p = {int(r): q for r, q in zip(ca_p.resids, ca_p.positions)}
    tgt_e = {(int(r) + offset, str(n)): q
             for r, n, q in zip(pep_e.resids, pep_e.names, pep_e.positions)}
    tgt_p = {(int(r), str(n)): q
             for r, n, q in zip(pep_p.resids, pep_p.names, pep_p.positions)}
    try:
        got = inplace_rmsd(frame_e, frame_p, tgt_e, tgt_p)
    except NotComparable as exc:
        return {"comparable": False, "reason": str(exc), "atoms_found": found,
                "offset_applied": offset}
    out = {"comparable": True, "peptide_rmsd": round(got.rmsd, 3),
           "receptor_fit_rmsd": round(got.frame_fit, 3),
           "n_receptor_ca": got.n_frame, "n_peptide_atoms": got.n_target,
           "offset_applied": offset}
    if got.warning:
        out["warning"] = got.warning
    return out


def compare(predicted: Path, experimental: Path, *, ligand_resname: str = "LIG",
            exp_chain: str = "A", pred_chain: str = "A",
            peptide_chain: Optional[str] = None,
            exp_peptide_chain: Optional[str] = None,
            or_class: str = "I", name: str = "target") -> dict:
    """예측 구조와 실험 구조를 대조한다.

    삭제된 ``exp_vs_pred.compare_structures`` 를 그대로 옮겨 오지 않았다. 그 함수는
    ``analyze_key_residues`` 를 **무조건** 호출하는데, 그것은 de March 2024 의
    OR51E2/propionate 핵심 잔기(R6x59)를 보는 단계이고 수용체별 하드코딩 표를
    참조한다. 일반 타깃에서는 의미가 없거나 터진다. 그래서 일반적인 함수만 쓴다.

    항상 계산           서열 오프셋·동일성, 골격 C-alpha RMSD
    리간드가 양쪽에 있을 때만   결합부위 RMSD, 리간드 RMSD
    리간드 없이 골격만 접은 1단계에서는 뒤의 둘이 계산되지 않는 것이 **정상**이다.
    """
    from dockmd.validate.structure_compare import (
        calculate_sequence_offset, align_structures,
        calculate_binding_site_rmsd, calculate_ligand_rmsd)

    res: dict = {"receptor": name, "exp_pdb": str(experimental),
                 "pred_pdb": str(predicted), "ligand_resname": ligand_resname}

    offset, identity, _ = calculate_sequence_offset(
        str(experimental), str(predicted), exp_chain, pred_chain)
    res["sequence_offset"] = offset
    res["sequence_identity"] = identity

    exp, pred, backbone_rmsd = align_structures(
        str(experimental), str(predicted), exp_chain, pred_chain)
    res["backbone_rmsd"] = backbone_rmsd

    lig_exp = _has_ligand(experimental, ligand_resname)
    lig_pred = _has_ligand(predicted, ligand_resname)
    res["ligand_present"] = {"experimental": lig_exp, "predicted": lig_pred}
    if lig_exp and lig_pred:
        res["ligand_metrics"] = calculate_ligand_rmsd(exp, pred, ligand_resname)
        res["binding_site_metrics"] = calculate_binding_site_rmsd(
            exp, pred, ligand_resname, offset, exp_chain, pred_chain, cutoff=5.0)
    else:
        res["ligand_metrics_skipped"] = (
            f"리간드 {ligand_resname} 가 "
            + ("예측 구조에 " if not lig_pred else "")
            + ("실험 구조에 " if not lig_exp else "")
            + "없어 리간드·결합부위 RMSD 를 계산하지 않았습니다 "
              "(리간드 없이 골격만 접었다면 정상입니다)")

    # 펩타이드는 체인으로 찾는다 (resname 으로는 안 걸린다)
    if peptide_chain:
        pep = _peptide_inplace_rmsd(
            experimental, predicted, exp_chain=exp_chain, pred_chain=pred_chain,
            exp_peptide_chain=exp_peptide_chain or peptide_chain,
            pred_peptide_chain=peptide_chain, offset=offset)
        res["peptide_metrics"] = pep
        res["peptide_present"] = pep.get("comparable", False)
    return res


def _metric(res: dict, key: str) -> Optional[float]:
    """결과 dict 에서 수치를 꺼낸다. 중첩되어 있을 수 있어 평탄화해서 찾는다."""
    if key in res and isinstance(res[key], (int, float)):
        return float(res[key])
    for v in res.values():
        if isinstance(v, dict):
            got = _metric(v, key)
            if got is not None:
                return got
    return None


#: 리간드가 양쪽 구조에 있을 때만 의미가 있는 항목.
LIGAND_METRICS = ("ligand_rmsd", "binding_site_rmsd")

#: 펩타이드 체인을 지정했고 양쪽에서 찾았을 때만 의미가 있는 항목.
PEPTIDE_METRICS = ("peptide_rmsd",)


def judge(res: dict, cutoffs: dict = None) -> dict:
    """기준과 대조해 통과/거부를 판정한다.

    수치가 없는 항목은 **통과로 치지 않는다.** 없는 것과 좋은 것은 다르고,
    리간드 RMSD 가 계산되지 않았는데 'pass' 로 보고하면 조용히 틀린다.
    """
    cut = dict(DEFAULTS)
    cut.update(cutoffs or {})
    peptide_comparable = bool(res.get("peptide_present"))
    if not peptide_comparable:
        for k in PEPTIDE_METRICS:
            cut.pop(k, None)
    lp = res.get("ligand_present", {})
    ligand_comparable = bool(lp.get("experimental") and lp.get("predicted"))
    if not ligand_comparable:
        # 리간드가 없으면 그 지표는 '미측정' 이 아니라 **해당 없음** 이다.
        # 미측정으로 두면 골격만 비교한 1단계가 영원히 incomplete 가 된다.
        for k in LIGAND_METRICS:
            cut.pop(k, None)
    checks, missing = {}, []
    for key, limit in cut.items():
        val = _metric(res, key)
        if val is None:
            missing.append(key)
            continue
        ok = val >= limit if key == "sequence_identity" else val <= limit
        checks[key] = {"value": round(val, 3), "cutoff": limit, "pass": bool(ok)}
    failed = [k for k, v in checks.items() if not v["pass"]]
    verdict = ("fail" if failed else ("incomplete" if missing else "pass"))
    return {
        "verdict": verdict, "reference": "experimental_structure",
        "scope": ("backbone+peptide" if peptide_comparable else
                  "backbone+ligand" if ligand_comparable else "backbone_only"),
        "checks": checks, "failed": failed, "not_measured": missing,
        "note": ("기준 초과: " + ", ".join(failed)) if failed else
                ("측정되지 않은 항목이 있어 통과로 보지 않습니다: " + ", ".join(missing))
                if missing else "모든 기준 통과",
    }


def rank(results: dict) -> list[tuple[str, Optional[float]]]:
    """리간드 RMSD 로 포즈 순위. 없으면 결합부위 RMSD, 그것도 없으면 백본."""
    out = []
    for pose, res in results.items():
        v = (_metric(res, "peptide_rmsd") or _metric(res, "ligand_rmsd")
             or _metric(res, "binding_site_rmsd") or _metric(res, "backbone_rmsd"))
        out.append((pose, v))
    return sorted(out, key=lambda x: (x[1] is None, x[1]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dockmd.validate.vs_experimental",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experimental", type=Path, required=True)
    p.add_argument("--predicted", type=Path, action="append", required=True,
                   help="예측 구조. 여러 번 주면 포즈마다 비교한다")
    p.add_argument("--ligand-resname", default="LIG")
    p.add_argument("--peptide-chain", default=None,
                   help="예측 구조의 펩타이드 체인. 주면 수용체로 겹친 뒤 "
                        "펩타이드 제자리 RMSD 를 재어 기준에 포함한다")
    p.add_argument("--exp-peptide-chain", default=None,
                   help="실험 구조의 펩타이드 체인 (다를 때만. 기본은 --peptide-chain)")
    p.add_argument("--exp-chain", default="A")
    p.add_argument("--pred-chain", default="A")
    p.add_argument("--or-class", default="I")
    p.add_argument("--name", default="target")
    p.add_argument("--output", type=Path, default=Path("vs_experimental.json"))
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k.replace('_', '-')}-cutoff", type=float, default=v)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    if not a.experimental.exists():
        print(f"\n실험 구조를 찾을 수 없습니다: {a.experimental}\n", file=sys.stderr)
        return 2
    cutoffs = {k: getattr(a, f"{k}_cutoff") for k in DEFAULTS}

    results, verdicts = {}, {}
    for pred in a.predicted:
        key = pred.stem
        if not pred.exists():
            logger.warning("예측 구조 없음, 건너뜁니다: %s", pred)
            continue
        try:
            res = compare(pred, a.experimental, ligand_resname=a.ligand_resname,
                          exp_chain=a.exp_chain, pred_chain=a.pred_chain,
                          peptide_chain=a.peptide_chain,
                          exp_peptide_chain=a.exp_peptide_chain,
                          or_class=a.or_class, name=a.name)
        except Exception as exc:                                  # noqa: BLE001
            logger.error("%s 비교 실패: %s: %s", key, type(exc).__name__, exc)
            results[key] = {"error": f"{type(exc).__name__}: {exc}"}
            verdicts[key] = {"verdict": "error", "reference": "experimental_structure"}
            continue
        results[key] = res
        verdicts[key] = judge(res, cutoffs)

    ranked = rank({k: v for k, v in results.items() if "error" not in v})
    payload = {"experimental": str(a.experimental), "cutoffs": cutoffs,
               "results": results, "verdicts": verdicts,
               "ranking": [{"pose": k, "score": v} for k, v in ranked]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    print(f"\n실험 구조 대조: {a.experimental.name}")
    print(f"{'포즈':<22}{'판정':<12}{'리간드 RMSD':<14}{'결합부위':<12}{'백본'}")
    print("-" * 74)
    for pose, _ in ranked:
        v = verdicts[pose]
        g = lambda k: (f"{_metric(results[pose], k):.2f} Å"                 # noqa: E731
                       if _metric(results[pose], k) is not None else "-")
        print(f"{pose:<22}{v['verdict']:<12}{g('ligand_rmsd'):<14}"
              f"{g('binding_site_rmsd'):<12}{g('backbone_rmsd')}")
    for pose, v in verdicts.items():
        if v.get("verdict") in ("fail", "incomplete"):
            print(f"  {pose}: {v.get('note', '')}")
    print(f"\n결과: {a.output}\n")
    return 0 if any(v.get("verdict") == "pass" for v in verdicts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
