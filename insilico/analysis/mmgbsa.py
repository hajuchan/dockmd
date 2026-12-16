#!/usr/bin/env python3
"""MM-GBSA / MM-PBSA 결합 자유에너지 — gmx_MMPBSA 래퍼.

도구는 gmx_MMPBSA (Valdés-Tresanco 2021, 10.1021/acs.jctc.1c00645).
GROMACS 궤적을 그대로 받으므로 이 파이프라인에 맞는다.

**문헌에서 정한 기본값과 그 근거:**

- **GB 를 기본으로 한다.** 막단백질을 포함한 벤치마크에서 MM/GBSA 가 정확도·
  강건성·계산량 모두에서 권고됐고, MM/PB(GB)SA 의 정확도는 FEP 에 필적하며
  도킹보다 확실히 낫다 (Wang 2022, 10.3389/fphar.2022.1018351).
- **막 유전상수는 7.0.** Amber 매뉴얼 권고값이고, 벤치마크에서도 3 보다 큰 값이
  대부분의 막단백질 계에서 성능에 기여했다 (Wang 2022). 포켓이 지질과 잔기에
  둘러싸이므로 막 유전상수와 내부 유전상수가 둘 다 중요하다. 불균일 유전
  암시적 막 모델도 따로 제안되어 있다 (Greene 2019, 10.1021/acs.jcim.9b00363,
  전문 미독).
- **엔트로피는 꺼 둔다.** 분해항에 엔트로피를 더했더니 실험값과의 상관이 오히려
  **떨어졌다** — 근사 엔트로피 추정이 수렴이 나쁘고 궤적 의존성이 커서 통계적
  잡음을 들여온다 (Sevim 2026, 10.64898/2026.06.24.734195, **프리프린트**).
  필요하면 ``--entropy`` 로 켤 수 있지만, 켠 사실이 결과에 남는다.

**분해항을 독립으로 읽지 말 것.** 같은 프리프린트가 단일 궤적 프로토콜에서
항들의 다중공선성을 보였다: 정전기 ↔ 극성 용매화, 반데르발스 ↔ 비극성 용매화가
강하게 상관하고(둘 다 결국 계면 매몰 정도를 반영한다), PC1 하나가 분산의
약 71% 를 설명한다. 즉 네 항을 독립된 기여로 나란히 보고하면 실제보다 많은
정보를 주장하는 셈이다. 그래서 이 모듈은 항을 보고하되 상관 구조를 함께 적고,
**잔기별 분해**를 더 정보량 있는 축으로 둔다 (Liu 2025 의 OR1A1 연구도 잔기별
분해와 접촉 빈도를 나란히 놓아 교차 검증했다).

Usage:
    python -m insilico.analysis.mmgbsa --topology topol.top --trajectory md.xtc \
        --index index.ndx --receptor-group 1 --ligand-group 13 --output mmgbsa.json
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

#: 보고되는 항. 이름은 gmx_MMPBSA/MMPBSA.py 의 표기를 따른다.
TERMS = ("VDWAALS", "EEL", "EGB", "ESURF", "EPB", "ENPOLAR", "EDISPER",
         "GGAS", "GSOLV", "TOTAL")

#: 프리프린트가 보고한 공선성 쌍. 결과에 그대로 실어 해석을 돕는다.
COLLINEARITY_NOTE = {
    "source": "Sevim 2026 (preprint, 10.64898/2026.06.24.734195)",
    "pairs": [
        {"terms": ["EEL", "EGB/EPB"], "relation": "강한 상관 (정전기 ↔ 극성 용매화)"},
        {"terms": ["VDWAALS", "ESURF/ENPOLAR"],
         "relation": "강한 상관 — 둘 다 계면 매몰 정도를 반영"},
    ],
    "pc1_variance": "PC1 이 분산의 약 71% (MM-GBSA 70.8%, MM-PBSA 71.5%)",
    "implication": "네 항을 독립 기여로 읽지 말 것. 잔기별 분해가 더 정보량 있는 축",
}


def build_input_file(dest: Path, *, igb: int = 5, salt: float = 0.15,
                     start: int = 1, end: int = 9999, interval: int = 1,
                     membrane: bool = True, emem: float = 7.0,
                     intdiel: float = 1.0, use_pb: bool = False,
                     entropy: bool = False, decomp: bool = True,
                     decomp_residues: Optional[str] = None) -> Path:
    """gmx_MMPBSA 입력 파일을 쓴다.

    막 모드에서는 PB 가 필요하다 (GB 에는 암시적 막이 없다). 그래서 membrane 을
    켜면 PB 블록을 쓰고, 끄면 GB 를 쓴다 — 이 선택이 결과에 남는다.
    """
    lines: List[str] = ["&general"]
    lines += [f'  startframe = {start}', f'  endframe = {end}',
              f'  interval = {interval}', f'  verbose = 2',
              f'  temperature = 298.15']
    if entropy:
        lines += ['  qh_entropy = 1',
                  '  # 주의: 엔트로피를 더하면 실험값과의 상관이 떨어졌다는 보고가 있다']
    lines += ['/']
    if membrane or use_pb:
        lines += ['&pb', f'  istrng = {salt}', f'  indi = {intdiel}',
                  '  inp = 2', '  radiopt = 0']
        if membrane:
            lines += ['  memopt = 1', f'  emem = {emem}',
                      '  mthick = 40.0', '  mctrdz = 0.0',
                      '  # emem 7.0 은 Amber 매뉴얼 권고값 (Wang 2022 에서도 >3 이 유리)']
        lines += ['/']
    else:
        lines += ['&gb', f'  igb = {igb}', f'  saltcon = {salt}',
                  f'  intdiel = {intdiel}', '/']
    if decomp:
        lines += ['&decomp', '  idecomp = 2', '  dec_verbose = 0']
        if decomp_residues:
            lines += [f'  print_res = "{decomp_residues}"']
        lines += ['/']
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def build_command(*, input_file: Path, topology: Path, trajectory: Path,
                  index: Path, receptor_group: int, ligand_group: int,
                  structure: Optional[Path] = None, out_dir: Path = Path("."),
                  exe: str = "gmx_MMPBSA", np_: int = 1) -> List[str]:
    cmd: List[str] = []
    if np_ > 1:
        cmd += ["mpirun", "-np", str(np_)]
    cmd += [exe, "-O", "-i", str(input_file),
            "-cs", str(structure or topology),
            "-ci", str(index), "-cg", str(receptor_group), str(ligand_group),
            "-ct", str(trajectory), "-cp", str(topology),
            "-o", str(out_dir / "FINAL_RESULTS_MMPBSA.dat"),
            "-eo", str(out_dir / "FINAL_RESULTS_MMPBSA.csv")]
    return cmd


def parse_results(csv_path: Path) -> Dict[str, Any]:
    """gmx_MMPBSA 의 CSV 에서 항별 값을 찾는다.

    열 위치를 가정하지 않고 **이름으로 찾는다.** 판마다 열 구성이 바뀌므로,
    위치로 읽으면 조용히 엉뚱한 숫자를 집는다. 찾지 못하면 ``not_evaluated``
    로 두고 원본 파일 경로를 남긴다 — 검증하지 못한 파서로 숫자를 지어내는 것보다
    모른다고 말하는 편이 낫다.
    """
    if not csv_path.exists():
        return {"status": "not_evaluated", "reason": f"결과 파일이 없습니다: {csv_path}"}
    text = csv_path.read_text(encoding="utf-8", errors="replace")
    rows = list(csv.reader(text.splitlines()))
    found: Dict[str, Dict[str, Optional[float]]] = {}
    num = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")
    for row in rows:
        if not row:
            continue
        name = row[0].strip().strip('"')
        if name.upper() in TERMS:
            vals = [float(c) for c in row[1:] if num.match(c.strip())]
            if vals:
                found[name.upper()] = {
                    "average": vals[0],
                    "sd": vals[1] if len(vals) > 1 else None,
                    "sem": vals[2] if len(vals) > 2 else None,
                }
    if not found:
        return {"status": "not_evaluated",
                "reason": f"CSV 에서 항 이름({', '.join(TERMS[:4])} …)을 찾지 못했습니다. "
                          "gmx_MMPBSA 의 출력 형식이 예상과 다릅니다",
                "csv": str(csv_path)}
    return {"status": "ok", "csv": str(csv_path), "terms": found,
            "delta_g_bind": found.get("TOTAL", {}).get("average"),
            "collinearity": COLLINEARITY_NOTE}


def parse_decomposition(csv_path: Path, *, top: int = 20) -> Dict[str, Any]:
    """잔기별 분해에서 기여가 큰 잔기를 뽑는다."""
    if not csv_path.exists():
        return {"status": "not_evaluated", "reason": f"파일 없음: {csv_path}"}
    rows = list(csv.reader(csv_path.read_text(encoding="utf-8",
                                              errors="replace").splitlines()))
    num = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")
    res: List[Dict[str, Any]] = []
    pat = re.compile(r"^([A-Z]{3})\s*:?\s*([A-Z]?)\s*:?\s*(\d+)$")
    for row in rows:
        if len(row) < 2:
            continue
        label = row[0].strip().strip('"')
        m = pat.match(label.replace(" ", ""))
        if not m:
            continue
        vals = [float(c) for c in row[1:] if num.match(c.strip())]
        if vals:
            res.append({"residue": label, "resname": m.group(1),
                        "resid": int(m.group(3)), "total": vals[-1]})
    if not res:
        return {"status": "not_evaluated",
                "reason": "잔기별 분해 행을 찾지 못했습니다", "csv": str(csv_path)}
    res.sort(key=lambda r: r["total"])
    return {"status": "ok", "csv": str(csv_path), "n_residues": len(res),
            "hotspots": res[:top],
            "truncated_in_json": len(res) > top,
            "all_residues_in": str(csv_path),
            "note": "total 이 음수일수록 결합에 유리한 기여. 접촉 빈도와 나란히 "
                    "놓고 서로를 교차 검증할 것 (Liu 2025 의 방식)"}


def parse_per_frame(csv_path: Path, save_dir: Optional[Path] = None) -> Dict[str, Any]:
    """-eo 로 나온 프레임별 에너지를 읽어 배열로 남긴다.

    평균만 남기면 수렴을 볼 수 없다. 사후에 앞 구간을 버리거나 블록 평균으로
    오차를 다시 보려면 프레임별 값이 있어야 한다.
    """
    if not csv_path.exists():
        return {"status": "not_evaluated", "reason": f"파일 없음: {csv_path}"}
    import numpy as np
    rows = list(csv.reader(csv_path.read_text(encoding="utf-8",
                                              errors="replace").splitlines()))
    num = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")
    header: Optional[List[str]] = None
    data: List[List[float]] = []
    for row in rows:
        cells = [c.strip().strip('"') for c in row]
        if not cells or not any(cells):
            continue
        upper = [c.upper() for c in cells]
        if header is None and any(t in upper for t in TERMS):
            header = cells
            continue
        if header and len(cells) >= len(header) - 1:
            vals = [c for c in cells if num.match(c)]
            if len(vals) >= 2:
                data.append([float(v) for v in vals])
    if not header or not data:
        return {"status": "not_evaluated",
                "reason": "프레임별 표를 찾지 못했습니다 (-eo 출력 형식이 예상과 다름)",
                "csv": str(csv_path)}
    arr = np.array(data, dtype=np.float32)
    out: Dict[str, Any] = {"status": "ok", "csv": str(csv_path),
                           "n_frames": int(arr.shape[0]),
                           "columns": header}
    if save_dir is not None:
        save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
        npz = save_dir / "mmgbsa_per_frame.npz"
        np.savez_compressed(npz, values=arr,
                            columns=np.asarray([str(h) for h in header]))
        out["npz"] = str(npz)
        out["note"] = ("프레임별 에너지입니다. 앞 구간을 버리고 다시 평균하거나 "
                       "블록 평균으로 오차를 보려면 이 배열을 쓰십시오")
    return out


def correlate_with_experiment(predicted: Dict[str, float],
                              experimental: Dict[str, float]) -> Dict[str, Any]:
    """예측 ΔG 와 실험값의 상관. 문헌이 보고하는 평가 지표는 Pearson R 과 MAE 다.

    키가 양쪽에 다 있는 리간드만 쓴다. 한쪽에만 있는 것을 0 으로 채우면
    상관이 가짜로 좋아지거나 나빠진다.
    """
    import numpy as np
    shared = sorted(set(predicted) & set(experimental))
    if len(shared) < 3:
        return {"status": "not_evaluated",
                "reason": f"공통 리간드가 {len(shared)}개뿐입니다 (최소 3)",
                "shared": shared}
    x = np.array([predicted[k] for k in shared], dtype=float)
    y = np.array([experimental[k] for k in shared], dtype=float)
    r = float(np.corrcoef(x, y)[0, 1])
    # Spearman (순위 상관) 도 함께. 효능 설명에서는 순위가 더 중요할 때가 많다.
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return {"status": "ok", "n": len(shared), "ligands": shared,
            "pearson_r": round(r, 4), "spearman_rho": round(rho, 4),
            "mae": round(float(np.abs(x - y).mean()), 4),
            "note": "MM-GBSA 의 절대값은 보통 실험값과 어긋나므로, 순위 상관"
                    "(Spearman)이 효능 설명에는 더 쓸모 있을 때가 많습니다"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="MM-GBSA/PBSA (gmx_MMPBSA 래퍼)")
    p.add_argument("--topology", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--structure", type=Path, default=None)
    p.add_argument("--receptor-group", type=int, required=True)
    p.add_argument("--ligand-group", type=int, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("mmgbsa"))
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=9999)
    p.add_argument("--interval", type=int, default=1)
    p.add_argument("--igb", type=int, default=5)
    p.add_argument("--salt", type=float, default=0.15)
    p.add_argument("--intdiel", type=float, default=1.0)
    p.add_argument("--no-membrane", action="store_true",
                   help="암시적 막을 끈다 (GB 로 계산). GPCR 에서는 권하지 않는다")
    p.add_argument("--emem", type=float, default=7.0,
                   help="막 유전상수. Amber 매뉴얼 권고 7.0")
    p.add_argument("--entropy", action="store_true",
                   help="엔트로피를 더한다. 실험값과의 상관이 떨어졌다는 보고가 있다")
    p.add_argument("--no-decomp", action="store_true")
    p.add_argument("--decomp-top", type=int, default=20,
                   help="JSON 에 실을 상위 잔기 수. 전체는 항상 CSV 에 남는다")
    p.add_argument("--print-res", default=None,
                   help='잔기별 분해 대상, 예: "within 5"')
    p.add_argument("--exe", default="gmx_MMPBSA")
    p.add_argument("--np", type=int, default=1, dest="np_")
    p.add_argument("--experimental", type=Path, default=None,
                   help="리간드 -> 실험 ΔG(또는 pEC50 변환값) JSON. 주면 상관을 낸다")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    a.output_dir.mkdir(parents=True, exist_ok=True)
    membrane = not a.no_membrane
    inp = build_input_file(a.output_dir / "mmpbsa.in", igb=a.igb, salt=a.salt,
                           start=a.start, end=a.end, interval=a.interval,
                           membrane=membrane, emem=a.emem, intdiel=a.intdiel,
                           entropy=a.entropy, decomp=not a.no_decomp,
                           decomp_residues=a.print_res)
    cmd = build_command(input_file=inp, topology=a.topology,
                        trajectory=a.trajectory, index=a.index,
                        receptor_group=a.receptor_group,
                        ligand_group=a.ligand_group, structure=a.structure,
                        out_dir=a.output_dir, exe=a.exe, np_=a.np_)
    logger.info("입력 파일: %s", inp)
    logger.info("명령: %s", " ".join(cmd))
    if membrane:
        logger.info("암시적 막 켬 (emem=%.1f, PB). GB 에는 암시적 막이 없어 PB 로 갑니다",
                    a.emem)
    else:
        logger.warning("암시적 막이 꺼져 있습니다. GPCR 포켓은 지질에 둘러싸이므로 "
                       "막 유전상수가 결과에 영향을 줍니다")
    if a.entropy:
        logger.warning("엔트로피를 켰습니다. 분해항에 엔트로피를 더했더니 실험값과의 "
                       "상관이 떨어졌다는 보고가 있습니다 (Sevim 2026, 프리프린트)")

    res: Dict[str, Any] = {"input_file": str(inp), "command": cmd,
                           "settings": {"membrane": membrane, "emem": a.emem,
                                        "intdiel": a.intdiel, "igb": a.igb,
                                        "salt": a.salt, "entropy": a.entropy,
                                        "decomp": not a.no_decomp},
                           "collinearity": COLLINEARITY_NOTE}
    if a.dry_run:
        res["status"] = "dry_run"
    elif not shutil.which(a.exe) and a.np_ == 1:
        res["status"] = "not_run"
        res["reason"] = f"{a.exe} 를 PATH 에서 찾지 못했습니다"
        logger.error("%s", res["reason"])
    else:
        rc = subprocess.run(cmd, cwd=a.output_dir).returncode
        res["returncode"] = rc
        res["status"] = "ok" if rc == 0 else "failed"
        res["results"] = parse_results(a.output_dir / "FINAL_RESULTS_MMPBSA.csv")
        res["per_frame"] = parse_per_frame(
            a.output_dir / "FINAL_RESULTS_MMPBSA.csv", a.output_dir)
        if not a.no_decomp:
            res["decomposition"] = parse_decomposition(
                a.output_dir / "FINAL_DECOMP_MMPBSA.csv", top=a.decomp_top)
        r = res["results"]
        if r.get("status") == "ok":
            logger.info("ΔG_bind = %s kcal/mol", r.get("delta_g_bind"))
            for name, v in r["terms"].items():
                logger.info("  %-10s %10.3f", name, v["average"])
            logger.warning("분해항을 독립 기여로 읽지 마십시오: 정전기↔극성 용매화, "
                           "반데르발스↔비극성 용매화가 강하게 상관합니다 "
                           "(PC1 이 분산의 약 71%%)")
        else:
            logger.warning("결과를 읽지 못했습니다: %s", r.get("reason"))

    if a.experimental and a.experimental.exists():
        exp = json.loads(a.experimental.read_text(encoding="utf-8"))
        pred = {k: v for k, v in (res.get("predicted_per_ligand") or {}).items()}
        res["correlation"] = correlate_with_experiment(pred, exp) if pred else {
            "status": "not_evaluated",
            "reason": "이 실행은 리간드 하나만 계산합니다. 여러 리간드의 ΔG 를 모아 "
                      "predicted_per_ligand 로 넘겨야 상관을 낼 수 있습니다"}

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("-> %s", a.output)
    return 0 if res.get("status") in ("ok", "dry_run") else 1


if __name__ == "__main__":
    raise SystemExit(main())
