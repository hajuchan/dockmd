#!/usr/bin/env python3
"""저분자 유사체 상대 결합 자유에너지(RBFE) — PyAutoFEP 래핑.

역할 분담:
  * 수용체 잔기 변이, 펩타이드 잔기 변이  -> ``insilico.fep.pmx_protein`` (pmx)
  * **저분자 유사체 시리즈**              -> 이 모듈 (PyAutoFEP)

PyAutoFEP 은 GROMACS 용 FEP 를 자동화한다 — 섭동 맵(perturbation map) 생성,
dual topology 구성, 시스템 빌드와 MD, 분석까지. 직접 구현하지 않는 이유가 이것이다.

전제:
  * 유사체들이 **공통 골격(congeneric series)** 을 공유해야 한다. 골격이 다르면
    원자 매핑이 성립하지 않아 RBFE 자체가 성립하지 않는다.
  * 출발 포즈는 기준 리간드의 포즈에 **최대공통부분구조(MCS) 제약**으로 맞춰 생성한다.
  * 포즈 앙상블을 쓰는 경우 포즈마다 독립적으로 돌리고 ΔΔG 분산을 함께 보고한다.

PyAutoFEP 의 진입 스크립트 이름은 설치 버전에 따라 다를 수 있으므로
``--map-exe`` / ``--prepare-exe`` / ``--analyze-exe`` 로 주입할 수 있게 해 두었다.
설치본에서 먼저 확인할 것.

Usage:
    python -m insilico.fep.ligand_rbfe \
        --ligand-dir ligands/ --reference lig_ref.mol2 \
        --receptor holo_equil.pdb --output-dir rbfe_pose001 \
        --pose-id pose_001
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, asdict, field
from pathlib import Path
from statistics import mean, pstdev
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_MAP_EXE = "generate_perturbation_map.py"
DEFAULT_PREPARE_EXE = "prepare_perturbation_map.py"
DEFAULT_ANALYZE_EXE = "analyze_results.py"


@dataclass
class Edge:
    """섭동 맵의 한 변 (리간드 A -> 리간드 B)."""
    ligand_a: str
    ligand_b: str
    ddg_kj: Optional[float] = None
    error_kj: Optional[float] = None
    pose_id: Optional[str] = None

    @property
    def ddg_kcal(self) -> Optional[float]:
        return None if self.ddg_kj is None else self.ddg_kj / 4.184


@dataclass
class RBFEResult:
    pose_id: Optional[str] = None
    edges: list[Edge] = field(default_factory=list)
    output_dir: Optional[str] = None
    note: str = ""


def _resolve(exe: str) -> str:
    found = shutil.which(exe)
    if found is None:  # pragma: no cover
        raise SystemExit(
            f"{exe} 를 찾지 못했습니다. PyAutoFEP 설치 후 PATH 에 넣거나\n"
            f"--map-exe / --prepare-exe / --analyze-exe 로 실제 경로를 주십시오.\n"
            f"    https://github.com/luancarvalhomartins/PyAutoFEP"
        )
    return found


def _run(cmd: list[str], cwd: Path, logname: str) -> subprocess.CompletedProcess:
    logger.info("실행: %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    (cwd / logname).write_text((proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""),
                               encoding="utf-8")
    if proc.returncode != 0:
        logger.error("실패 (rc=%d) — 로그: %s", proc.returncode, cwd / logname)
    return proc


def generate_map(ligand_dir: Path, output_dir: Path, reference: Optional[Path] = None,
                 map_exe: str = DEFAULT_MAP_EXE, extra: Optional[list[str]] = None) -> Path:
    """섭동 맵을 생성한다. 반환값은 맵 파일 경로."""
    exe = _resolve(map_exe)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_map = output_dir / "perturbation_map.out"
    cmd = [exe, "--input_ligands", str(ligand_dir), "--output", str(out_map)]
    if reference is not None:
        cmd += ["--reference_ligand", str(reference)]
    cmd += list(extra or [])
    _run(cmd, output_dir, "generate_map.log")
    if not out_map.exists():
        logger.warning("맵 파일이 생성되지 않았습니다: %s", out_map)
    return out_map


def prepare(perturbation_map: Path, receptor: Path, output_dir: Path,
            prepare_exe: str = DEFAULT_PREPARE_EXE,
            extra: Optional[list[str]] = None) -> Path:
    """dual topology 와 MD 입력 일습을 준비한다."""
    exe = _resolve(prepare_exe)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "--perturbation_map", str(perturbation_map),
           "--structure", str(receptor), "--output_dir", str(output_dir)]
    cmd += list(extra or [])
    _run(cmd, output_dir, "prepare.log")
    return output_dir


def analyse(run_dir: Path, pose_id: Optional[str] = None,
            analyze_exe: str = DEFAULT_ANALYZE_EXE,
            extra: Optional[list[str]] = None) -> RBFEResult:
    """결과를 수집해 변별 ΔΔG 를 모은다."""
    res = RBFEResult(pose_id=pose_id, output_dir=str(run_dir),
                     note="congeneric series 전제 — 골격이 다른 쌍은 신뢰하지 말 것")
    try:
        exe = _resolve(analyze_exe)
    except SystemExit:
        logger.warning("분석 스크립트를 찾지 못해 기존 출력만 파싱합니다")
        exe = None
    if exe:
        _run([exe, "--input", str(run_dir)] + list(extra or []), run_dir, "analyze.log")

    # PyAutoFEP 이 남기는 요약(json 우선, 없으면 로그의 표)을 읽는다
    for cand in sorted(run_dir.glob("**/*.json")):
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and any(k in data for k in ("edges", "ddG", "results")):
            items = data.get("edges") or data.get("results") or []
            for it in items if isinstance(items, list) else []:
                if not isinstance(it, dict):
                    continue
                res.edges.append(Edge(
                    ligand_a=str(it.get("ligand_a") or it.get("A") or "?"),
                    ligand_b=str(it.get("ligand_b") or it.get("B") or "?"),
                    ddg_kj=_as_float(it.get("ddG") or it.get("ddg_kj")),
                    error_kj=_as_float(it.get("error") or it.get("stderr")),
                    pose_id=pose_id))
            if res.edges:
                logger.info("요약 파싱: %s (%d변)", cand, len(res.edges))
                break
    if not res.edges:
        logger.warning("ΔΔG 를 파싱하지 못했습니다 — %s 의 출력 형식을 확인하십시오", run_dir)
    return res


def _as_float(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pose_spread(results: list[RBFEResult]) -> dict[str, dict[str, float]]:
    """같은 변(edge)에 대해 포즈 간 ΔΔG 분산을 낸다.

    포즈 불확실성이 결론을 뒤집는지 보는 지표. 부호가 포즈마다 달라지면
    그 변은 결론으로 쓰지 않는다.
    """
    bucket: dict[str, list[float]] = {}
    for r in results:
        for e in r.edges:
            if e.ddg_kcal is None:
                continue
            bucket.setdefault(f"{e.ligand_a}->{e.ligand_b}", []).append(e.ddg_kcal)
    out = {}
    for key, vals in bucket.items():
        out[key] = {
            "n_poses": len(vals),
            "mean_kcal": mean(vals),
            "sd_kcal": pstdev(vals) if len(vals) > 1 else 0.0,
            "sign_consistent": float(all(v > 0 for v in vals) or all(v < 0 for v in vals)),
        }
    return out


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ligand-dir", type=Path, required=True)
    p.add_argument("--receptor", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=None,
                   help="MCS 제약의 기준이 되는 리간드")
    p.add_argument("--pose-id", default=None)
    p.add_argument("--map-exe", default=DEFAULT_MAP_EXE)
    p.add_argument("--prepare-exe", default=DEFAULT_PREPARE_EXE)
    p.add_argument("--analyze-exe", default=DEFAULT_ANALYZE_EXE)
    p.add_argument("--skip-prepare", action="store_true",
                   help="맵만 만들고 멈춘다(맵을 눈으로 확인할 때)")
    p.add_argument("--analyse-only", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.analyse_only:
        res = analyse(args.output_dir, args.pose_id, args.analyze_exe)
    else:
        m = generate_map(args.ligand_dir, args.output_dir, args.reference, args.map_exe)
        if args.skip_prepare:
            logger.info("맵 생성까지 완료: %s", m)
            return 0
        prepare(m, args.receptor, args.output_dir, args.prepare_exe)
        logger.info("MD 실행은 클러스터에 제출한 뒤 --analyse-only 로 돌아오십시오")
        return 0

    out = args.output_dir / "rbfe_summary.json"
    out.write_text(json.dumps(asdict(res), indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("저장: %s (%d변)", out, len(res.edges))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
