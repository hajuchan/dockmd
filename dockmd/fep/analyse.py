#!/usr/bin/env python3
"""비평형 일(work) 값 분석 — BAR/Crooks, 수렴 진단, 포즈 분산.

``pmx analyse`` 를 호출해 순/역방향 dgdl.xvg 에서 ΔG 를 뽑고, 그 위에
다음 진단을 얹는다:

  * **일 분포 겹침**: 순방향과 역방향 분포가 겹치지 않으면 전이가 너무 빨랐다는
    뜻이다. 겹침이 없으면 ΔG 를 신뢰하지 말고 전이 길이를 늘려야 한다.
  * **반복 간 표준오차**: 각 평형 시뮬레이션과 거기서 나온 비평형 궤적을
    독립 계산으로 보고 표준오차를 낸다.
  * **포즈 간 분산**: 포즈 앙상블에서 ΔΔG 의 부호가 포즈마다 뒤집히면 그 변이는
    결론으로 쓰지 않는다.

Usage:
    python -m dockmd.fep.analyse \
        --forward "holo/repeat_*/forward/frame*/dgdl.xvg" \
        --reverse "holo/repeat_*/reverse/frame*/dgdl.xvg" \
        --temperature 310 --output holo_dg.json
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, asdict, field
from pathlib import Path
from statistics import mean, pstdev
from typing import Optional

logger = logging.getLogger(__name__)

KJ_PER_KCAL = 4.184


@dataclass
class WorkStats:
    n_forward: int = 0
    n_reverse: int = 0
    mean_forward_kj: Optional[float] = None
    mean_reverse_kj: Optional[float] = None
    sd_forward_kj: Optional[float] = None
    sd_reverse_kj: Optional[float] = None
    overlap: Optional[float] = None       # 0~1, 분포 겹침 지표
    overlap_ok: Optional[bool] = None


@dataclass
class DeltaG:
    label: str = ""
    dg_kj: Optional[float] = None
    err_kj: Optional[float] = None
    method: str = "bar"
    temperature: float = 298.15
    work: WorkStats = field(default_factory=WorkStats)
    repeats: dict = field(default_factory=dict)   # 반복별 통계 (미측정이면 note 만)
    note: str = ""

    @property
    def dg_kcal(self) -> Optional[float]:
        return None if self.dg_kj is None else self.dg_kj / KJ_PER_KCAL


def read_work_values(xvg_files: list[Path]) -> list[float]:
    """dgdl.xvg 들에서 적분된 일(work) 값을 얻는다.

    pmx 는 dgdl 궤적을 적분해 일을 구한다. 여기서는 사다리꼴 적분을 직접 한다
    (pmx analyse 를 못 쓸 때의 대비책 겸 분포 진단용).
    """
    works: list[float] = []
    for f in xvg_files:
        xs: list[float] = []
        ys: list[float] = []
        try:
            for line in Path(f).read_text(encoding="utf-8", errors="replace").splitlines():
                st = line.strip()
                if not st or st.startswith(("#", "@", "&")):
                    continue
                cols = st.split()
                if len(cols) >= 2:
                    try:
                        xs.append(float(cols[0]))
                        ys.append(float(cols[1]))
                    except ValueError:
                        continue
        except OSError:
            continue
        if len(xs) < 2:
            continue
        w = 0.0
        for i in range(1, len(xs)):
            w += 0.5 * (ys[i] + ys[i - 1]) * (xs[i] - xs[i - 1])
        works.append(w)
    return works


def overlap_index(fwd: list[float], rev: list[float]) -> Optional[float]:
    """순방향 일과 (역방향 일의 부호 반전) 분포의 겹침 비율.

    Crooks 정리에서 두 분포는 ΔG 에서 교차한다. 겹치는 구간이 없으면
    전이가 비가역적이어서 ΔG 추정이 편향된다.
    """
    if not fwd or not rev:
        return None
    r = [-x for x in rev]
    lo = max(min(fwd), min(r))
    hi = min(max(fwd), max(r))
    if hi <= lo:
        return 0.0
    span = max(max(fwd), max(r)) - min(min(fwd), min(r))
    return 0.0 if span <= 0 else float((hi - lo) / span)


def work_stats(fwd: list[float], rev: list[float],
               overlap_threshold: float = 0.05) -> WorkStats:
    ov = overlap_index(fwd, rev)
    return WorkStats(
        n_forward=len(fwd), n_reverse=len(rev),
        mean_forward_kj=mean(fwd) if fwd else None,
        mean_reverse_kj=mean(rev) if rev else None,
        sd_forward_kj=pstdev(fwd) if len(fwd) > 1 else None,
        sd_reverse_kj=pstdev(rev) if len(rev) > 1 else None,
        overlap=ov,
        overlap_ok=None if ov is None else bool(ov >= overlap_threshold),
    )


def run_pmx_analyse(fwd: list[Path], rev: list[Path], temperature: float,
                    method: str = "bar", workdir: Optional[Path] = None
                    ) -> tuple[Optional[float], Optional[float]]:
    """pmx analyse 를 호출해 (ΔG, 오차) 를 kJ/mol 로 돌려준다."""
    exe = shutil.which("pmx")
    if exe is None:
        logger.warning("pmx 를 찾지 못해 사다리꼴 적분 기반 추정만 제공합니다")
        return None, None
    cmd = [exe, "analyse", "-fA", *[str(f) for f in fwd],
           "-fB", *[str(f) for f in rev], "-t", str(temperature), "-m", method]
    wd = workdir or Path(".")
    proc = subprocess.run(cmd, cwd=wd, capture_output=True, text=True)
    (wd / "pmx_analyse.log").write_text((proc.stdout or "") + "\n--- stderr ---\n"
                                        + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        logger.error("pmx analyse 실패 — 로그: %s", wd / "pmx_analyse.log")
        return None, None
    out = proc.stdout or ""
    dg = err = None
    m = re.search(r"BAR.*?dG\s*=\s*(-?\d+\.?\d*)", out, re.IGNORECASE | re.DOTALL)
    if not m:
        m = re.search(r"dG\s*=\s*(-?\d+\.?\d*)", out)
    if m:
        dg = float(m.group(1))
    m2 = re.search(r"(?:std|error|err)\s*[:=]?\s*(-?\d+\.?\d*)", out, re.IGNORECASE)
    if m2:
        err = float(m2.group(1))
    return dg, err


#: 경로 조각에서 반복을 알아보는 패턴 (repeat_1, repeat-02, REPEAT3 …)
REPEAT_RE = re.compile(r"repeat[_-]?([A-Za-z0-9]+)", re.IGNORECASE)


def _repeat_key(path: Path) -> Optional[str]:
    """경로 조각에서 반복 식별자를 찾는다. 없으면 None (0 이 아니라 '모름')."""
    for part in path.parts:
        m = REPEAT_RE.search(part)
        if m:
            return m.group(1)
    return None


def _analyse_files(fwd: list[Path], rev: list[Path], temperature: float,
                   method: str, label: str, overlap_threshold: float,
                   workdir: Optional[Path]) -> DeltaG:
    logger.info("%s: 순방향 %d개 / 역방향 %d개", label or "(무명)", len(fwd), len(rev))
    if not fwd or not rev:
        return DeltaG(label=label, temperature=temperature, method=method,
                      note="dgdl.xvg 를 찾지 못했습니다 — glob 을 확인하십시오")

    w_f, w_r = read_work_values(fwd), read_work_values(rev)
    st = work_stats(w_f, w_r, overlap_threshold)
    dg, err = run_pmx_analyse(fwd, rev, temperature, method, workdir)

    res = DeltaG(label=label, dg_kj=dg, err_kj=err, method=method,
                 temperature=temperature, work=st)
    if st.overlap_ok is False:
        res.note = ("순/역 일 분포가 겹치지 않습니다 — 전이가 너무 빠릅니다. "
                    "transition_ps 를 늘리십시오")
        logger.warning(res.note)
    return res


def analyse(forward_glob: str, reverse_glob: str, temperature: float = 298.15,
            method: str = "bar", label: str = "", overlap_threshold: float = 0.05,
            workdir: Optional[Path] = None) -> DeltaG:
    """glob 으로 받은 모든 파일을 한 번에 넘긴다 (합산 추정)."""
    fwd = [Path(q) for q in sorted(glob.glob(forward_glob))]
    rev = [Path(q) for q in sorted(glob.glob(reverse_glob))]
    return _analyse_files(fwd, rev, temperature, method, label,
                          overlap_threshold, workdir)


def analyse_with_repeats(forward_glob: str, reverse_glob: str, *,
                         temperature: float = 298.15, method: str = "bar",
                         label: str = "", overlap_threshold: float = 0.05,
                         workdir: Optional[Path] = None) -> DeltaG:
    """합산 추정에 **반복별 추정을 더한다.**

    보고되는 ``dg_kj`` / ``err_kj`` 는 지금까지와 같은 합산값이다 — 방법을
    조용히 바꾸지 않는다. ``repeats`` 에 각 반복을 독립 계산으로 본 평균과
    표준오차를 따로 적는다. FEP 에서는 반복 간 산포가 반복 내 오차보다 큰 것이
    보통이라, 두 값이 다르면 넓은 쪽을 신뢰구간으로 쓴다. 어느 쪽이 넓은지는
    ``repeats['wider']`` 에 적는다.

    경로에서 ``repeat_*`` 를 두 개 이상 찾지 못하면 계산하지 않고 그 사실을
    적는다 — **미측정이지 0 이 아니다.**
    """
    fwd = [Path(q) for q in sorted(glob.glob(forward_glob))]
    rev = [Path(q) for q in sorted(glob.glob(reverse_glob))]
    res = _analyse_files(fwd, rev, temperature, method, label,
                         overlap_threshold, workdir)

    groups: dict[str, dict[str, list[Path]]] = {}
    for role, files in (("fwd", fwd), ("rev", rev)):
        for f in files:
            k = _repeat_key(f)
            if k is None:
                continue
            groups.setdefault(k, {"fwd": [], "rev": []})[role].append(f)
    usable = {k: v for k, v in groups.items() if v["fwd"] and v["rev"]}

    if len(usable) < 2:
        res.repeats = {
            "n": len(usable),
            "note": ("경로에서 반복(repeat_*) 을 2개 이상 찾지 못해 반복 간 오차를 "
                     "계산하지 않았습니다 — 미측정이며 0 이 아닙니다"),
        }
        return res

    per: dict[str, Optional[float]] = {}
    for k in sorted(usable):
        wd = None
        if workdir is not None:
            wd = Path(workdir) / f"repeat_{k}"
            wd.mkdir(parents=True, exist_ok=True)
        r = _analyse_files(usable[k]["fwd"], usable[k]["rev"], temperature, method,
                           f"{label}:repeat_{k}" if label else f"repeat_{k}",
                           overlap_threshold, wd)
        per[k] = r.dg_kj                      # pmx 가 없으면 None — 평균에서 빠진다

    vals = [v for v in per.values() if v is not None]
    stats = combine_repeats(vals)
    res.repeats = {
        "per_repeat_kj": per,
        "n_found": len(per),
        "n_with_dg": len(vals),
        "statistic": "반복별 ΔG 의 평균과 표준오차 (각 반복 = 독립 계산)",
        **stats,
    }
    if len(vals) < len(per):
        res.repeats["note"] = (f"{len(per) - len(vals)}개 반복은 ΔG 를 얻지 못해 "
                               "평균에서 제외했습니다 (0 으로 채우지 않았습니다)")
    if stats and res.err_kj is not None:
        res.repeats["pooled_err_kj"] = res.err_kj
        res.repeats["wider"] = "sem" if stats["sem"] > res.err_kj else "pooled_err"
    return res


def combine_repeats(values: list[float]) -> dict[str, float]:
    """반복 계산들의 평균과 표준오차 (각 반복을 독립 계산으로 본다)."""
    if not values:
        return {}
    n = len(values)
    m = mean(values)
    sd = pstdev(values) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "sem": (sd / (n ** 0.5)) if n else 0.0}


def pose_spread(per_pose: dict[str, float]) -> dict[str, float]:
    """포즈별 ΔΔG 의 분산과 부호 일관성.

    부호가 포즈마다 뒤집히면 그 변이는 결론으로 쓰지 않는다.
    """
    vals = [v for v in per_pose.values() if v is not None]
    if not vals:
        return {}
    return {
        "n_poses": len(vals),
        "mean": mean(vals),
        "sd": pstdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals), "max": max(vals),
        "sign_consistent": float(all(v > 0 for v in vals) or all(v < 0 for v in vals)),
    }


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forward", required=True, help="순방향 dgdl.xvg glob")
    p.add_argument("--reverse", required=True, help="역방향 dgdl.xvg glob")
    p.add_argument("--temperature", type=float, default=298.15)
    p.add_argument("--method", default="bar", choices=["bar", "jarz", "crooks"])
    p.add_argument("--label", default="")
    p.add_argument("--overlap-threshold", type=float, default=0.05)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # pmx 로그와 반복별 하위 디렉터리가 이 아래에 쓰이므로 분석 '전에' 만든다
    args.output.parent.mkdir(parents=True, exist_ok=True)
    res = analyse_with_repeats(args.forward, args.reverse,
                               temperature=args.temperature, method=args.method,
                               label=args.label,
                               overlap_threshold=args.overlap_threshold,
                               workdir=args.output.parent)
    args.output.write_text(json.dumps(asdict(res), indent=2, ensure_ascii=False),
                           encoding="utf-8")
    if res.dg_kj is not None:
        logger.info("ΔG = %.2f kJ/mol (%.2f kcal/mol)", res.dg_kj, res.dg_kcal)
    rp = res.repeats or {}
    if "sem" in rp:
        logger.info("반복 %d개: 평균 %.2f ± %.2f kJ/mol (반복 간 표준오차) / "
                    "합산 오차 %s — 넓은 쪽 %s",
                    rp["n"], rp["mean"], rp["sem"],
                    "n/a" if res.err_kj is None else f"{res.err_kj:.2f}",
                    rp.get("wider", "n/a"))
    elif rp.get("note"):
        logger.info("반복 간 오차: %s", rp["note"])
    logger.info("일 분포 겹침 = %s (기준 %.2f)",
                "n/a" if res.work.overlap is None else f"{res.work.overlap:.3f}",
                args.overlap_threshold)
    logger.info("저장: %s", args.output)
    return 0 if res.dg_kj is not None else 1


if __name__ == "__main__":
    raise SystemExit(_main())
