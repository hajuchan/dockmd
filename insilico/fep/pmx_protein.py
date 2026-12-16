#!/usr/bin/env python3
"""단백질·펩타이드 잔기 변이 비평형 FEP 드라이버.

변이당 필요한 계산 (참조 프로토콜 기준):
    평형 시뮬레이션 4다리 × N반복  +  비평형 전이 2방향 × 2상태 × M개

4다리 = {holo, apo} × {λ=0 (WT), λ=1 (변이체)}. 하나의 하이브리드 토폴로지가
두 끝점을 모두 담으므로 **구조는 2개(holo/apo), 평형 상태는 4개**다.

이 모듈은 **디렉터리·mdp·작업 스크립트를 생성**한다. 실제 MD 는 GPU 서버나
클러스터에서 돌아야 하므로 여기서 수백 개 시뮬레이션을 직접 실행하지 않는다.
``--run-local`` 은 소규모 점검용이다.

mdp 의 결정적 항목:
    sc-coul = yes       쿨롱에도 soft-core — 없으면 끝점 특이점으로 일 값이 발산
    nstdhdl = 1         매 스텝 dhdl 기록
    delta-lambda        전이 길이에서 역산 (역방향은 부호 반전)
스냅샷은 반드시 **.trr** 에서 뽑는다 (.xtc 에는 속도가 없어 평형 앙상블을
대표하지 못한다).

Usage:
    python -m insilico.fep.pmx_protein setup \
        --config config/example.yaml \
        --holo-structure holo_equil.gro --holo-topology topol.top \
        --apo-structure apo/apo.gro   --apo-topology apo/topol_apo.top \
        --mutations mutations.txt --output-dir fep/T205A
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LEGS = ("holo", "apo")
STATES = {"stateA": 0, "stateB": 1}          # λ 끝점
DIRECTIONS = {"forward": +1, "reverse": -1}  # A->B / B->A

EQUIL_MDP = """\
; 평형 — 끝점에 고정 (delta-lambda = 0)
integrator      = md
dt              = 0.002
nsteps          = {nsteps}
nstxout-compressed = 5000
nstxout         = {nstxout}        ; .trr — 비평형 출발점에 속도가 필요하다
nstvout         = {nstxout}
constraints     = h-bonds
cutoff-scheme   = Verlet
coulombtype     = PME
rcoulomb        = 1.2
rvdw            = 1.2
vdwtype         = cutoff
vdw-modifier    = force-switch
rvdw-switch     = 1.0
tcoupl          = v-rescale
tc-grps         = {tc_grps}
tau-t           = {tau_t}
ref-t           = {ref_t}
pcoupl          = C-rescale
pcoupltype      = semiisotropic      ; 막 계
tau-p           = 5.0
compressibility = 4.5e-5 4.5e-5
ref-p           = 1.0 1.0
free-energy     = yes
init-lambda     = {init_lambda}
delta-lambda    = 0
sc-coul         = yes
sc-alpha        = 0.3
sc-sigma        = 0.25
sc-power        = 1
nstdhdl         = 0
"""

NEQ_MDP = """\
; 비평형 전이 — {direction}
integrator      = md
dt              = 0.002
nsteps          = {nsteps}
nstxout-compressed = 0
constraints     = h-bonds
cutoff-scheme   = Verlet
coulombtype     = PME
rcoulomb        = 1.2
rvdw            = 1.2
vdwtype         = cutoff
vdw-modifier    = force-switch
rvdw-switch     = 1.0
tcoupl          = v-rescale
tc-grps         = {tc_grps}
tau-t           = {tau_t}
ref-t           = {ref_t}
pcoupl          = C-rescale
pcoupltype      = semiisotropic
tau-p           = 5.0
compressibility = 4.5e-5 4.5e-5
ref-p           = 1.0 1.0
free-energy     = yes
init-lambda     = {init_lambda}
delta-lambda    = {delta_lambda}
sc-coul         = yes
sc-alpha        = 0.3
sc-sigma        = 0.25
sc-power        = 1
nstdhdl         = 1
"""

JOB_TEMPLATE = """#!/bin/bash
# insilico.fep.pmx_protein 이 생성. 클러스터 제출 스크립트로 감싸 쓰십시오.
set -euo pipefail
GMX="${{GMX:-{gmx}}}"
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"

# 1) 평형 (4다리 × {repeats} 반복)
for leg in {legs}; do
  for state in stateA stateB; do
    for r in $(seq 1 {repeats}); do
      d="$ROOT/$leg/$state/repeat_$r"
      [ -f "$d/equil.gro" ] && continue
      $GMX grompp -f "$ROOT/$leg/$state/equil.mdp" -c "$ROOT/$leg/start.gro" \\
                  -p "$ROOT/$leg/topol.top" -o "$d/equil.tpr" -maxwarn 2
      $GMX mdrun -s "$d/equil.tpr" -deffnm "$d/equil"
    done
  done
done

# 2) 스냅샷 추출 — 반드시 .trr (속도 필요)
for leg in {legs}; do
  for state in stateA stateB; do
    for r in $(seq 1 {repeats}); do
      d="$ROOT/$leg/$state/repeat_$r"
      echo System | $GMX trjconv -f "$d/equil.trr" -s "$d/equil.tpr" \\
                    -sep -b {skip_ps} -o "$d/frame_.gro"
      i=0; for f in "$d"/frame_*.gro; do
        n=$((i+1)); mkdir -p "$d/neq/frame$n"; mv "$f" "$d/neq/frame$n/frame.gro"; i=$n
      done
    done
  done
done

# 3) 비평형 전이 (stateA->forward, stateB->reverse)
for leg in {legs}; do
  for r in $(seq 1 {repeats}); do
    for pair in "stateA forward" "stateB reverse"; do
      set -- $pair; state=$1; dir=$2
      for fd in "$ROOT/$leg/$state/repeat_$r/neq"/frame*; do
        [ -d "$fd" ] || continue
        [ -f "$fd/dgdl.xvg" ] && continue
        $GMX grompp -f "$ROOT/$leg/neq_$dir.mdp" -c "$fd/frame.gro" \\
                    -p "$ROOT/$leg/topol.top" -o "$fd/neq.tpr" -maxwarn 2
        $GMX mdrun -s "$fd/neq.tpr" -deffnm "$fd/neq" -dhdl "$fd/dgdl.xvg"
      done
    done
  done
done
echo "완료. 다음: python -m insilico.fep.analyse 로 각 다리를 분석하십시오"
"""


@dataclass
class SetupPlan:
    output_dir: str = ""
    legs: list[str] = field(default_factory=list)
    repeats: int = 5
    n_transitions: int = 150
    transition_ps: float = 80.0
    equil_ns: float = 20.0
    temperature: float = 310.0
    n_equilibrium_runs: int = 0
    n_transition_runs: int = 0
    job_script: Optional[str] = None
    note: str = ""


def _mdp_numbers(transition_ps: float, dt: float = 0.002) -> tuple[int, float]:
    """전이 길이(ps) -> (스텝 수, delta-lambda)."""
    nsteps = int(round(transition_ps / dt))
    return nsteps, 1.0 / nsteps


def write_mdps(leg_dir: Path, temperature: float, equil_ns: float,
               transition_ps: float, n_transitions: int,
               tc_grps: str = "System", dt: float = 0.002) -> None:
    """한 다리(holo 또는 apo)의 mdp 일습을 쓴다."""
    equil_steps = int(round(equil_ns * 1000 / dt))
    # 전이 개수만큼 프레임을 뽑도록 저장 간격을 정한다
    nstxout = max(1, equil_steps // max(1, n_transitions))
    groups = tc_grps.split()
    tau = " ".join(["1.0"] * len(groups))
    ref = " ".join([f"{temperature}"] * len(groups))

    for state, lam in STATES.items():
        d = leg_dir / state
        d.mkdir(parents=True, exist_ok=True)
        (d / "equil.mdp").write_text(EQUIL_MDP.format(
            nsteps=equil_steps, nstxout=nstxout, init_lambda=lam,
            tc_grps=tc_grps, tau_t=tau, ref_t=ref), encoding="utf-8")

    nsteps, dlam = _mdp_numbers(transition_ps, dt)
    for direction, sign in DIRECTIONS.items():
        init = 0 if sign > 0 else 1
        (leg_dir / f"neq_{direction}.mdp").write_text(NEQ_MDP.format(
            direction=direction, nsteps=nsteps, init_lambda=init,
            delta_lambda=f"{sign * dlam:.3e}",
            tc_grps=tc_grps, tau_t=tau, ref_t=ref), encoding="utf-8")


def setup(output_dir: Path, holo_structure: Path, holo_topology: Path,
          apo_structure: Path, apo_topology: Path,
          repeats: int = 5, n_transitions: int = 150, transition_ps: float = 80.0,
          equil_ns: float = 20.0, temperature: float = 310.0,
          tc_grps: str = "System", gmx: str = "gmx") -> SetupPlan:
    """두 다리의 디렉터리·mdp·작업 스크립트를 만든다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = SetupPlan(output_dir=str(output_dir), legs=list(LEGS), repeats=repeats,
                     n_transitions=n_transitions, transition_ps=transition_ps,
                     equil_ns=equil_ns, temperature=temperature)

    for leg, struct, top in (("holo", holo_structure, holo_topology),
                             ("apo", apo_structure, apo_topology)):
        d = output_dir / leg
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(struct, d / f"start{struct.suffix or '.gro'}")
        if (d / f"start{struct.suffix}").name != "start.gro":
            shutil.copy(struct, d / "start.gro")
        shutil.copy(top, d / "topol.top")
        write_mdps(d, temperature, equil_ns, transition_ps, n_transitions, tc_grps)
        for state in STATES:
            for r in range(1, repeats + 1):
                (d / state / f"repeat_{r}").mkdir(parents=True, exist_ok=True)

    plan.n_equilibrium_runs = len(LEGS) * len(STATES) * repeats
    plan.n_transition_runs = len(LEGS) * len(DIRECTIONS) * n_transitions
    skip_ps = max(1.0, equil_ns * 1000 * 0.1)      # 앞 10% 는 버린다
    job = output_dir / "run_fep.sh"
    job.write_text(JOB_TEMPLATE.format(
        gmx=gmx, legs=" ".join(LEGS), repeats=repeats, skip_ps=int(skip_ps)),
        encoding="utf-8")
    job.chmod(0o755)
    plan.job_script = str(job)
    plan.note = ("실제 MD 는 클러스터에서 돌리십시오. 완료 후 "
                 "insilico.fep.analyse -> insilico.fep.cycle 순으로 분석합니다")
    return plan


def analyse_commands(output_dir: Path, temperature: float = 310.0) -> dict[str, str]:
    """각 다리의 분석 명령을 만들어 준다."""
    cmds = {}
    for leg in LEGS:
        cmds[leg] = (
            f"python -m insilico.fep.analyse "
            f"--forward '{output_dir}/{leg}/stateA/repeat_*/neq/frame*/dgdl.xvg' "
            f"--reverse '{output_dir}/{leg}/stateB/repeat_*/neq/frame*/dgdl.xvg' "
            f"--temperature {temperature} --label {leg} "
            f"--output {output_dir}/{leg}_dg.json")
    cmds["cycle"] = (f"python -m insilico.fep.cycle "
                     f"--holo {output_dir}/holo_dg.json "
                     f"--apo {output_dir}/apo_dg.json "
                     f"--output {output_dir}/ddg.json")
    return cmds


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="디렉터리·mdp·작업 스크립트 생성")
    s.add_argument("--config", type=Path, default=None)
    s.add_argument("--holo-structure", type=Path, required=True)
    s.add_argument("--holo-topology", type=Path, required=True)
    s.add_argument("--apo-structure", type=Path, required=True)
    s.add_argument("--apo-topology", type=Path, required=True)
    s.add_argument("--output-dir", type=Path, required=True)
    s.add_argument("--repeats", type=int, default=None)
    s.add_argument("--n-transitions", type=int, default=None)
    s.add_argument("--transition-ps", type=float, default=None)
    s.add_argument("--equil-ns", type=float, default=20.0)
    s.add_argument("--temperature", type=float, default=310.0)
    s.add_argument("--tc-grps", default="System")
    s.add_argument("--gmx", default="gmx")
    s.add_argument("--run-local", action="store_true",
                   help="생성 후 바로 실행 (소규모 점검용)")

    c = sub.add_parser("commands", help="분석 명령 출력")
    c.add_argument("--output-dir", type=Path, required=True)
    c.add_argument("--temperature", type=float, default=310.0)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "commands":
        for k, v in analyse_commands(args.output_dir, args.temperature).items():
            print(f"# {k}\n{v}\n")
        return 0

    rep, ntr, tps = args.repeats, args.n_transitions, args.transition_ps
    if args.config:
        from insilico.config import load
        f = load(args.config).get("fep", {})
        rep = rep if rep is not None else f.get("repeats", 5)
        ntr = ntr if ntr is not None else f.get("n_transitions", 150)
        tps = tps if tps is not None else f.get("transition_ps", 80)
    rep, ntr, tps = rep or 5, ntr or 150, tps or 80.0

    plan = setup(args.output_dir, args.holo_structure, args.holo_topology,
                 args.apo_structure, args.apo_topology, rep, ntr, tps,
                 args.equil_ns, args.temperature, args.tc_grps, args.gmx)
    (args.output_dir / "plan.json").write_text(
        json.dumps(asdict(plan), indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("평형 %d회 + 비평형 %d회 (변이 1개 기준)",
                plan.n_equilibrium_runs, plan.n_transition_runs)
    logger.info("작업 스크립트: %s", plan.job_script)
    logger.info("%s", plan.note)
    if args.run_local:
        logger.warning("로컬 실행 — 소규모가 아니면 매우 오래 걸립니다")
        return subprocess.run(["bash", str(plan.job_script)]).returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
