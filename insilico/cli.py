#!/usr/bin/env python3
"""insilico 파이프라인 진입점 — 단계 순서를 이 파일 한 곳에서만 정의한다.

하위 명령:
    insilico plan     --config cfg.yaml     실행될 워크플로 출력 (실행 안 함)
    insilico run      --config cfg.yaml     구조 생성 → 막 MD → 향상 샘플링
    insilico analyse  --config cfg.yaml     IFP / 포켓 물 분석
    insilico fep      --config cfg.yaml     변이 자유에너지 준비

포즈 앙상블:
    단일 포즈를 주장하지 않는다. 매몰 포켓에서는 MD 안정성이 약한 검증이므로
    (틀린 포즈도 갇힌다) 앙상블을 끌고 가며 단계마다 줄인다.
        cofold n_cofold → refine n_refine → md n_md → fep n_fep
    포즈별 단계는 ``<stage>/<pose_id>/`` 아래에서 독립적으로 돈다.

설계 메모:
  * ``cofold`` 와 ``refine_redock`` 은 모듈 내부에서 conda 환경을 직접 다룬다.
    CLI 에서 다시 감싸면 이중 래핑이므로 하지 않는다. ``envs:`` 는
    ``uses_env`` 가 지정된 단계에만 적용된다.
  * CHARMM-GUI 막 삽입은 **수동 단계**다. 포즈마다 한 번씩 필요하다.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from insilico.config import load

logger = logging.getLogger("insilico")


# ---------------------------------------------------------------- 상태
@dataclass
class Context:
    cfg: dict
    output_dir: Path
    structure: Optional[Path] = None                  # 포즈 비사용 단계용
    pose_structures: dict[str, Path] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)
    dry_run: bool = False

    @property
    def ligand_type(self) -> str:
        return self.cfg.get("ligand", {}).get("type", "small_molecule")

    @property
    def is_ternary(self) -> bool:
        """G단백질 서열이 하나라도 지정되면 삼성분 실행."""
        p = (self.cfg.get("complex", {}) or {}).get("partners", {}) or {}
        return any(v and str(v).strip() for v in p.values())

    @property
    def poses(self) -> list[str]:
        return sorted(self.pose_structures)

    def stage_dir(self, name: str, pose: Optional[str] = None) -> Path:
        d = self.output_dir / name
        return d / pose if pose else d

    def input_for(self, pose: Optional[str]) -> Optional[Path]:
        if pose is None:
            return self.structure
        return self.pose_structures.get(pose, self.structure)


@dataclass
class Stage:
    name: str
    module: str
    build: Callable[["Context", Optional[str]], list[str]]
    expected_names: tuple[str, ...] = ()
    resolver: Optional[Callable[["Context", Optional[str]], Optional[Path]]] = None
    ligand_types: tuple[str, ...] = ("small_molecule", "peptide")
    optional: bool = False
    per_pose: bool = False
    requires_ligand: bool = False
    filters_poses: bool = False   # 실패한 포즈를 떨구되 실행은 이어간다
    pose_source: bool = False
    uses_env: Optional[str] = None
    note: str = ""

    def skip_reason(self, ctx: Context) -> Optional[str]:
        """건너뛸 이유. 없으면 None.

        이유를 정확히 적는 것이 중요하다. 실험 구조가 없어 건너뛴 단계에
        "ligand.type 때문" 이라고 쓰면 사용자가 엉뚱한 곳을 고치게 된다.
        """
        if self.name == "vs_exp" and not ctx.cfg.get("target", {}).get(
                "experimental_structure"):
            return "실험 구조 없음 — 앙상블 분산으로 평가"
        if ctx.ligand_type not in self.ligand_types:
            return f"해당 없음 (ligand.type={ctx.ligand_type})"
        return None

    def applies(self, ctx: Context) -> bool:
        return self.skip_reason(ctx) is None

    def output(self, ctx: Context, pose: Optional[str]) -> Optional[Path]:
        if self.resolver is not None:
            return self.resolver(ctx, pose)
        if not self.expected_names:
            return None
        d = ctx.stage_dir(self.name, pose)
        for n in self.expected_names:
            if (d / n).exists():
                return d / n
        return d / self.expected_names[0] if ctx.dry_run else None


# ---------------------------------------------------------------- 인자 구성
def _lig(c: Context, key: str, default=None):
    return c.cfg.get("ligand", {}).get(key, default)



#: 파트너 역할 -> cofold 플래그. 역할 이름은 receptor.py 의 ROLES 와 같다.
_PARTNER_FLAGS = {"g_alpha": "--g-alpha", "g_beta": "--g-beta",
                  "g_gamma": "--g-gamma", "mini_gas": "--mini-gas",
                  "nanobody": "--nb35"}


def _inputs_dir(c: Context) -> Path:
    return c.output_dir / "inputs"


def _receptor_fasta(c: Context) -> Path:
    """target.sequence 를 FASTA 로. 붙여 넣은 문자열도 경로도 받는다.

    cofold 의 ``--sequence`` 는 type=Path 이므로 문자열은 파일로 만들어 줘야 한다.
    정리·검증은 insilico.sequences 가 한다 (위치 번호 제거, 핵산 거부 등).
    """
    from insilico import sequences as S
    spec = c.cfg.get("target", {}).get("sequence")
    name = str(c.cfg.get("target", {}).get("name", "receptor"))
    dest = _inputs_dir(c) / f"{name}.fasta"
    if c.dry_run and not dest.exists():
        S.resolve(spec, label="target.sequence")   # 검증만 (상위에서 깔끔히 보고)
        return dest
    path, seq = S.materialise(spec, dest, role=name)
    logger.info("[inputs] %s: %d 잔기 -> %s", name, len(seq), path.name)
    return path


def _partner_fasta(c: Context, role: str, spec) -> Path:
    from insilico import sequences as S
    dest = _inputs_dir(c) / f"{role}.fasta"
    if c.dry_run and not dest.exists():
        S.resolve(spec, label=f"complex.partners.{role}")
        return dest
    path, seq = S.materialise(spec, dest, role=role)
    logger.info("[inputs] %s: %d 잔기 -> %s", role, len(seq), path.name)
    return path



def _peptide_fasta(c: Context) -> Path:
    """펩타이드 리간드 서열을 FASTA 로. 수용체·파트너와 같은 정리·검증을 거친다.

    cofold 의 ``--peptide`` 는 문자열도 받지만, 붙여 넣은 서열이 정리 없이 들어가면
    길이가 틀어진 채로 모델링된다. 수용체만 검증하고 펩타이드는 그냥 넘기는 것은
    같은 오류를 한쪽에서만 막는 셈이라 일관되게 같은 경로로 보낸다.
    """
    from insilico import sequences as S
    spec = _lig(c, "sequence")
    dest = _inputs_dir(c) / "peptide.fasta"
    if c.dry_run and not dest.exists():
        S.resolve(spec, label="ligand.sequence")
        return dest
    path, seq = S.materialise(spec, dest, role="peptide")
    logger.info("[inputs] peptide: %d 잔기 -> %s", len(seq), path.name)
    return path


def _b_cofold(c: Context, pose: Optional[str]) -> list[str]:
    tgt = c.cfg.get("target", {})
    a = ["--sequence", str(_receptor_fasta(c)),
         "--output-dir", str(c.stage_dir("cofold")), "--binding-aware"]
    # 소분자는 기본적으로 cofold 에 넣지 않는다. Golf 가 수용체를 holo 로 고정하므로
    # 포켓은 리간드 없이도 열려 있고, 리간드마다 수용체를 새로 예측하면 리간드 간
    # 비교에 수용체 예측의 차이가 섞인다. 포즈는 도킹이 만든다.
    if _lig(c, "smiles") and (c.cfg.get("cofold", {}).get("include_ligand")
                              or c.ligand_type == "peptide"):
        from insilico.sequences import check_smiles
        a += ["--ligand", check_smiles(_lig(c, "smiles"))]
    if c.ligand_type == "peptide" and _lig(c, "sequence"):
        a += ["--peptide", str(_peptide_fasta(c))]
    if tgt.get("pdb_id"):
        a += ["--pdb-id", str(tgt["pdb_id"])]
    for role, flag in _PARTNER_FLAGS.items():
        v = (c.cfg.get("complex", {}) or {}).get("partners", {}).get(role)
        if v and str(v).strip():
            a += [flag, str(_partner_fasta(c, role, v))]
    cf = c.cfg.get("cofold", {})
    for key, flag in (("skip_af3", "--skip-af3"), ("skip_boltz2", "--skip-boltz2"),
                      ("skip_chai1", "--skip-chai1"), ("skip_rfaa", "--skip-rfaa")):
        if cf.get(key):
            a.append(flag)
    if cf.get("smart_residue_selection", True):
        a.append("--use-smart-residue-selection")
    return a


def _b_pose_select(c: Context, pose: Optional[str]) -> list[str]:
    a = ["--cofold-dir", str(c.stage_dir("cofold")),
         "--output-dir", str(c.stage_dir("pose_select"))]
    if c.ligand_type == "peptide":
        a += ["--peptide-chain", str(_lig(c, "chain", "B"))]
    a += ["--max-poses-per-model",
          str((c.cfg.get("poses", {}) or {}).get("per_model", 5)),
          # validation.pose_rmsd_cutoff 를 실제로 집행하는 곳
          "--pose-rmsd-cutoff",
          str((c.cfg.get("validation", {}) or {}).get("pose_rmsd_cutoff", 2.0))]
    cons = c.stage_dir("cofold") / "BEST_ensemble.pdb"
    if cons.exists():
        a += ["--protein-pdb", str(cons)]
    return a


def _b_sqm(c: Context, pose: Optional[str]) -> list[str]:
    s = c.cfg.get("validation_extra", {}).get("sqm_rescore", {})
    return ["--complex", str(c.input_for(pose)),
            "--ligand-resname", str(_lig(c, "resname", "LIG")),
            "--radius", str(s.get("radius", 6.0)),
            "--solvent", str(s.get("solvent", "water")),
            "--gfn", str(s.get("gfn", 2)),
            "--output", str(c.stage_dir("sqm_score", pose) / "sqm.json")]



def _b_vs_exp(c: Context, pose: Optional[str]) -> list[str]:
    tgt = c.cfg.get("target", {})
    a = ["--experimental", str(tgt.get("experimental_structure")),
         "--ligand-resname", str(_lig(c, "resname", "LIG")),
         "--or-class", str(tgt.get("or_class", "I")),
         "--name", str(tgt.get("name", "target")),
         "--output", str(c.stage_dir("vs_exp") / "vs_experimental.json")]
    if c.ligand_type == "peptide":
        # 펩타이드는 resname 으로 안 걸리므로 체인을 넘겨야 한다. 넘기지 않으면
        # 펩타이드 배치를 보지 않고 골격만으로 통과가 나온다.
        a += ["--peptide-chain", str(_lig(c, "chain", "B"))]
        if _lig(c, "exp_chain"):
            a += ["--exp-peptide-chain", str(_lig(c, "exp_chain"))]
    for pid in (c.poses or []):
        a += ["--predicted", str(c.pose_structures[pid])]
    if not c.poses and c.structure:
        a += ["--predicted", str(c.structure)]
    for k, v in (c.cfg.get("validation", {}).get("exp_cutoffs", {}) or {}).items():
        a += [f"--{k.replace('_', '-')}-cutoff", str(v)]
    return a


def _b_fix(c: Context, pose: Optional[str]) -> list[str]:
    return ["--input-pdb", str(c.input_for(pose)),
            "--output-dir", str(c.stage_dir("fix", pose)),
            "--ph", str(c.cfg.get("structure", {}).get("ph", 7.4))]



def _b_dock(c: Context, pose: Optional[str]) -> list[str]:
    d = c.cfg.get("docking", {}) or {}
    tgt = c.cfg.get("target", {})
    a = ["--receptor", str(c.input_for(pose)),
         "--smiles", str(_lig(c, "smiles", "")),
         "--ligand-resname", str(_lig(c, "resname", "LIG")),
         "--output-dir", str(c.stage_dir("dock", pose)),
         "--n-poses", str(d.get("n_poses", 10)),
         "--n-conformers", str(d.get("n_conformers", 8)),
         "--box", str(d.get("box", 22.0)),
         "--exhaustiveness", str(d.get("exhaustiveness", 16)),
         "--exe", str(d.get("exe", "smina"))]
    if d.get("scoring"):
        a += ["--scoring", str(d["scoring"])]
    if d.get("cpu"):
        a += ["--cpu", str(d["cpu"])]
    # 박스 중심: 명시 좌표 > 실험 구조 리간드 > BW 포켓 잔기 (dock.py 의 우선순위)
    if d.get("center"):
        a += ["--center"] + [str(v) for v in d["center"]]
    if d.get("reference_resname"):
        a += ["--reference-resname", str(d["reference_resname"])]
    if str(d.get("receptor_source", "cofold")) == "experimental":
        exp = tgt.get("experimental_structure")
        if not exp:
            raise ValueError(
                "docking.receptor_source=experimental 인데 "
                "target.experimental_structure 가 없습니다")
        strip = d.get("strip_resname") or d.get("reference_resname")
        if not strip:
            raise ValueError(
                "docking.receptor_source=experimental 에는 docking.strip_resname 이 "
                "필요합니다 — 실험 구조에 결합해 있는 리간드의 resname 입니다 "
                "(도킹할 리간드의 resname 과 다릅니다)")
        # 수용체를 실험 구조로 바꾼다. 예측 골격 앙상블은 쓰이지 않는다.
        a[a.index("--receptor") + 1] = str(exp)
        a += ["--strip-resname", str(strip)]
    elif tgt.get("experimental_structure"):
        a += ["--reference", str(tgt["experimental_structure"])]
    if d.get("pocket_bw"):
        for bw in d["pocket_bw"]:
            a += ["--pocket-bw", str(bw)]
    if c.cfg.get("receptor_json"):
        a += ["--receptor-json", str(c.cfg["receptor_json"])]
    return a


def _b_redock(c: Context, pose: Optional[str]) -> list[str]:
    return ["--input", str(c.input_for(pose)),
            "--output", str(c.stage_dir("refine_redock", pose)),
            "--ligand-resname", str(_lig(c, "resname", "LIG")),
            "--n-poses", str(c.cfg.get("poses", {}).get("n_refine", 5))]


def _md_files(c: Context, pose: Optional[str]):
    """membrane_md 가 낸 궤적·토폴로지를 찾는다. 경로를 지어내지 않는다."""
    d = c.stage_dir("membrane_md", pose)
    xtc = sorted(d.glob("*.xtc"))
    tpr = sorted(d.glob("*.tpr"))
    return (xtc[0] if xtc else None), (tpr[0] if tpr else None)


def _b_mmgbsa(c: Context, pose: Optional[str]) -> list[str]:
    g = c.cfg.get("mmgbsa", {}) or {}
    xtc, tpr = _md_files(c, pose)
    charmm = (c.cfg.get("membrane", {}) or {}).get("charmm_dir_per_pose", {}) or {}
    ndx = g.get("index") or (f"{charmm.get(pose or 'pose_001', '')}/index.ndx"
                             if charmm else "index.ndx")
    a = ["--topology", str(g.get("topology") or (tpr or "topol.top")),
         "--trajectory", str(xtc or "md.xtc"),
         "--index", str(ndx),
         "--receptor-group", str(g.get("receptor_group", 1)),
         "--ligand-group", str(g.get("ligand_group", 13)),
         "--output-dir", str(c.stage_dir("mmgbsa", pose)),
         "--output", str(c.stage_dir("mmgbsa", pose) / "mmgbsa.json"),
         "--emem", str(g.get("emem", 7.0)),
         "--intdiel", str(g.get("intdiel", 1.0)),
         "--salt", str(g.get("salt", 0.15)),
         "--interval", str(g.get("interval", 1))]
    if tpr:
        a += ["--structure", str(tpr)]
    if g.get("no_membrane"):
        a += ["--no-membrane"]
    if g.get("entropy"):
        a += ["--entropy"]
    if g.get("print_res"):
        a += ["--print-res", str(g["print_res"])]
    if g.get("np", 1) and int(g.get("np", 1)) > 1:
        a += ["--np", str(g["np"])]
    return a


def _b_traj(c: Context, pose: Optional[str]) -> list[str]:
    t = c.cfg.get("trajectory", {}) or {}
    xtc, tpr = _md_files(c, pose)
    a = ["--topology", str(tpr or c.input_for(pose)),
         "--output", str(c.stage_dir("traj", pose) / "trajectory.json"),
         "--contact-cutoff", str(t.get("contact_cutoff", 4.0)),
         "--stride", str(t.get("stride", 1))]
    if xtc:
        a += ["--trajectory", str(xtc)]
    if c.ligand_type == "peptide":
        a += ["--peptide-chain", str(_lig(c, "chain", "B"))]
    else:
        a += ["--ligand-resname", str(_lig(c, "resname", "LIG"))]
    if c.cfg.get("receptor_json"):
        a += ["--receptor-json", str(c.cfg["receptor_json"])]
    return a


def _b_rrcs(c: Context, pose: Optional[str]) -> list[str]:
    r = c.cfg.get("rrcs", {}) or {}
    a = ["--structure", str(c.input_for(pose)),
         "--receptor-json", str(c.cfg.get("receptor_json", "receptor.json")),
         "--output", str(c.stage_dir("rrcs", pose) / "rrcs.json"),
         "--threshold", str(r.get("threshold", 0.2))]
    if r.get("reference"):
        a += ["--reference", str(r["reference"])]
    if r.get("chain"):
        a += ["--chain", str(r["chain"])]
    if r.get("d_full"):
        a += ["--d-full", str(r["d_full"])]
    if r.get("d_zero"):
        a += ["--d-zero", str(r["d_zero"])]
    if r.get("contact_score_verified"):
        a += ["--contact-score-verified"]
    return a


def _b_pose_check(c: Context, pose: Optional[str]) -> list[str]:
    v = c.cfg.get("validation", {}) or {}
    req = v.get("require_posebusters", "all")
    if isinstance(req, (list, tuple)):
        req = ",".join(str(x) for x in req)
    a = ["--complex", str(c.input_for(pose)),
         "--output", str(c.stage_dir("pose_check", pose) / "pose_validity.json"),
         "--require", str(req), "--fail-on-invalid"]
    if c.ligand_type == "peptide":
        a += ["--peptide-chain", str(_lig(c, "chain", "B")),
              "--engine", str(v.get("molprobity_engine", "auto"))]
    else:
        a += ["--ligand-resname", str(_lig(c, "resname", "LIG"))]
    # 같은 리간드의 실험 구조가 있으면 redock 구성이 되어 RMSD 항목이 붙는다.
    # 교차 도킹(다른 리간드가 결합해 있던 구조)에서는 정답이 없으므로 주지 않는다.
    ref = (c.cfg.get("validation", {}) or {}).get("reference_ligand_sdf")
    if ref:
        a += ["--reference", str(ref)]
    return a


def _b_relax(c: Context, pose: Optional[str]) -> list[str]:
    a = ["--input-pdb", str(c.input_for(pose)),
         "--output-dir", str(c.stage_dir("refine_relax", pose)),
         "--pocket-radius", str(c.cfg.get("structure", {}).get("pocket_radius", 8.0))]
    if c.ligand_type == "peptide":
        # 펩타이드는 단백질이라 이 모듈도 체인을 받아야 리간드로 인식한다
        a += ["--peptide-chain", str(_lig(c, "chain", "B"))]
    elif _lig(c, "smiles"):
        # Rosetta 는 비표준 리간드의 params 가 필요하다
        a += ["--ligand-smiles", str(_lig(c, "smiles"))]
    return a


def _b_mlip(c: Context, pose: Optional[str]) -> list[str]:
    m = c.cfg.get("mlip", {})
    extra: list[str] = []
    if c.ligand_type == "peptide":
        # 펩타이드는 단백질이므로 "not protein" 으로 잡히지 않는다. 체인을 넘기지 않으면
        # 이 단계가 리간드를 못 찾고 거부한다.
        extra += ["--peptide-chain", str(_lig(c, "chain", "B"))]
    else:
        extra += ["--ligand-resname", str(_lig(c, "resname", "LIG"))]
    return extra + ["--input-pdb", str(c.input_for(pose)),
            "--output-dir", str(c.stage_dir("refine_mlip", pose)),
            "--constrain-mode", str(m.get("constrain_mode", "pocket_sidechain")),
            "--mini-pilot", "--n-trials", str(m.get("n_trials", 5)),
            "--max-steps", str(m.get("max_steps", 500)),
            "--solvent", "--solvent-dielectric", str(m.get("solvent_dielectric", 20))]


def _charmm(c: Context, pose: Optional[str]) -> Path:
    """포즈별 CHARMM-GUI 디렉터리. 설정에 포즈별 맵이 있으면 그걸 쓴다."""
    mem = c.cfg.get("membrane", {}) or {}
    per = mem.get("charmm_dir_per_pose") or {}
    if pose and pose in per:
        return Path(str(per[pose]))
    return Path(str(mem.get("charmm_dir") or ""))


def _b_membrane_md(c: Context, pose: Optional[str]) -> list[str]:
    md = c.cfg.get("md", {})
    mem = c.cfg.get("membrane", {}) or {}
    ch = _charmm(c, pose)
    top = mem.get("topology") or (ch / "topol.top")
    return ["--structure", str(c.input_for(pose)),
            "--topology", str(top), "--charmm_dir", str(ch),
            "--output", str(c.stage_dir("membrane_md", pose)),
            "--system_name", str(c.cfg.get("target", {}).get("name", "system")),
            "--resume", "--production_ns", str(md.get("prod_ns", 20)),
            "--gmx_cmd", str(md.get("gmx_cmd", "gmx"))]



def _resolve_membrane_md(c: Context, pose: Optional[str]) -> Optional[Path]:
    """membrane_md 의 최종 구조. **고정 파일명이 없다.**

    각 단계는 자기 디렉터리에 ``{safe_name}.gro`` 를 쓰고(step6_1_equilibration ...
    step7_production_late), 끝에 ``membrane_md_summary.json`` 의 ``final_structure`` 에
    마지막 구조의 경로를 남긴다. 단계 구성이 CHARMM-GUI 디렉터리의 mdp 에 따라 달라지므로
    이름을 고정해 두면(예전의 'equilibrated.gro') 존재하지 않는 경로가 만들어지고,
    rest2 가 ``if not equilibrated_gro.exists(): return False`` 로 조용히 실패한다.
    """
    d = c.stage_dir("membrane_md", pose)
    summary = d / "membrane_md_summary.json"
    if summary.exists():
        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
            fs = data.get("final_structure")
            if fs and Path(fs).exists():
                return Path(fs)
            if fs:
                logger.warning("[membrane_md] 요약이 가리키는 구조가 없습니다: %s", fs)
        except Exception as exc:                                   # noqa: BLE001
            logger.warning("[membrane_md] 요약을 읽지 못했습니다 (%s)", exc)
    gros = sorted(d.glob("**/step7_production*.gro")) or sorted(d.glob("**/step6*.gro"))
    if gros:
        logger.info("[membrane_md] 요약이 없어 마지막 .gro 를 씁니다: %s", gros[-1].name)
        return gros[-1]
    if c.dry_run:
        return d / "<membrane_md_summary.json 의 final_structure>"
    return None


def _b_qc(c: Context, pose: Optional[str]) -> list[str]:
    # 주의: 이 모듈은 밑줄 표기다 (--equilibration_dir). argparse 는 하이픈/밑줄을
    # 동일하게 보지 않으므로 하이픈으로 보내면 매번 실패한다.
    return ["--equilibration_dir", str(c.stage_dir("membrane_md", pose))]


def _b_rest2(c: Context, pose: Optional[str]) -> list[str]:
    r = c.cfg.get("rest2", {})
    mem = c.cfg.get("membrane", {}) or {}
    a = ["--input-pdb", str(c.input_for(pose)),
         "--output-dir", str(c.stage_dir("rest2", pose)),
         "--n-replicas", str(r.get("n_replicas", 12)),
         "--max-temp", str(r.get("max_temp", 700.0)),
         "--time-ns", str(r.get("time_ns", 50)),
         "--pocket-radius", str(r.get("pocket_radius", 8.0)),
         "--ligand-rmsd-radius", str(r.get("ligand_rmsd_radius", 2.5))]
    gro = _resolve_membrane_md(c, pose)
    if gro is not None:
        a += ["--equilibrated-gro", str(gro)]
        ch = _charmm(c, pose)
        if str(ch):
            a += ["--topology", str(mem.get("topology") or ch / "topol.top"),
                  "--charmm-dir", str(ch)]
    if mem.get("ligand_itp"):
        a += ["--ligand-itp", str(mem["ligand_itp"])]
    return a


#: 실제 실행 순서. phase 번호가 아니라 기능 이름으로 정의한다.
STAGES: list[Stage] = [
    Stage("cofold", "insilico.structure.cofold", _b_cofold,
          ("BEST_ensemble.pdb",),
          note="AF3 / Boltz-2 / Chai-1 / RFAA 다중 모델 예측"),
    Stage("pose_select", "insilico.structure.pose_select", _b_pose_select,
          ("BEST_native_pose.pdb",),   # BEST.pdb 대체 이름은 이 모듈이 쓰지 않아 제거
          pose_source=True,
          note="모델별 구조 추출·평가 → 수용체 앙상블"),
    Stage("vs_exp", "insilico.validate.vs_experimental", _b_vs_exp,
          note="실험 구조 대조 — target.experimental_structure 가 있을 때만"),
    Stage("fix", "insilico.structure.fix", _b_fix, ("BEST_fixed.pdb",),
          per_pose=True, note="PDBFixer, 이황화 결합, 양성자화"),
    Stage("dock", "insilico.structure.dock", _b_dock,
          ligand_types=("small_molecule",), per_pose=True, pose_source=True,
          note="smina 도킹 — 리간드를 포켓에 넣고 포즈 생성 (깔때기 1단)"),
    Stage("pose_check", "insilico.validate.pose_validity", _b_pose_check,
          per_pose=True, requires_ligand=True, filters_poses=True,
          note="포즈 타당성 — 소분자는 PoseBusters 전 항목, 펩타이드는 기하·충돌"),
    Stage("refine_redock", "insilico.structure.refine_redock", _b_redock,
          ("refined_complex.pdb",), ligand_types=("small_molecule",),
          optional=True, per_pose=True, requires_ligand=True,
          note="SurfDock 재도킹 — 비교군"),
    Stage("refine_relax", "insilico.structure.refine_relax", _b_relax,
          ("relaxed.pdb",), optional=True, per_pose=True, requires_ligand=True,
          note="Rosetta FastRelax — 충돌 해소 (깔때기 2단)"),
    Stage("refine_mlip", "insilico.structure.refine_mlip", _b_mlip,
          ("BEST_full_aimnet2.pdb",), per_pose=True, uses_env="mlip",
          requires_ligand=True,
          note="AIMNet2 포켓 정밀화 — 막 삽입 '전' (깔때기 3단)"),
    Stage("sqm_score", "insilico.validate.sqm_score", _b_sqm,
          optional=True, per_pose=True, uses_env="fep", requires_ligand=True,
          note="xtb 재채점 — 포즈 순위 (깔때기 4단)"),
    Stage("membrane_md", "insilico.dynamics.membrane_md", _b_membrane_md,
          resolver=_resolve_membrane_md, per_pose=True, uses_env="md",
          requires_ligand=True,
          note="CHARMM-GUI 막 시스템 평형화 + 생산 MD"),
    Stage("qc", "insilico.dynamics.qc", _b_qc, per_pose=True, uses_env="md",
          note="평형화 품질 점검"),
    Stage("mmgbsa", "insilico.analysis.mmgbsa", _b_mmgbsa,
          per_pose=True, requires_ligand=True, optional=True,
          note="MM-GBSA/PBSA 결합 자유에너지 — 항별·잔기별 분해 (3단계)"),
    Stage("traj", "insilico.analysis.trajectory", _b_traj,
          per_pose=True, requires_ligand=True, optional=True,
          note="궤적 공통 지표 — RMSD / RMSF / 접촉 빈도 / 수소결합 (3단계)"),
    Stage("rrcs", "insilico.analysis.rrcs", _b_rrcs,
          per_pose=True, optional=True,
          note="RRCS — 보존된 활성화 경로 34쌍으로 활성형 정도를 정량화 (3단계)"),
    Stage("rest2", "insilico.dynamics.rest2", _b_rest2, per_pose=True, uses_env="md",
          note="REST2 REMD 향상 샘플링"),
]

MEMBRANE_GATE_BEFORE = "membrane_md"

#: 어느 단계가 끝난 뒤 포즈를 몇 개로 줄일지.
#: ``n_refine`` 은 "정밀화 단계에 들어갈 포즈 수" 라서 두 곳에서 쓰인다 —
#: pose_select 뒤에서는 **수용체 모델**을, dock 뒤에서는 **도킹 포즈 풀**을 자른다.
#: 자르지 않으면 풀이 (수용체 모델 수 x 포즈 수) 로 늘어난다.
REDUCTIONS = {"pose_select": "n_refine", "dock": "n_refine", "refine_mlip": "n_md"}


# ---------------------------------------------------------------- 포즈
def discover_poses(ctx: Context) -> dict[str, Path]:
    """pose_select 산출물에서 포즈 앙상블을 회수한다.

    **중요** — pose_select 는 앙상블 발신자가 아니라 **선택자**다. PDB 는
    ``BEST_native_pose.pdb`` 하나만 쓴다. 그러나 ``native_poses.json`` 에 평가한 후보를
    전부(모델 이름 -> pdb_path + 점수) 남기므로, 앙상블은 거기서 회수한다.

    그래서 앙상블의 크기는 **cofolding 모델 수**(af3 / boltz2 / chai1 / rfaa)이지
    ``poses.n_cofold`` 가 아니다. 모델당 포즈 하나다. 설정값보다 적으면 경고한다 —
    조용히 1개로 줄어드는 것이 이 배선에서 가장 위험한 실패다(돌아는 가는데 앙상블이 없다).
    """
    d = ctx.stage_dir("pose_select")

    # 1) pose_select 의 실제 산출물
    native = d / "native_poses.json"
    if native.exists():
        try:
            data = json.loads(native.read_text(encoding="utf-8"))
            out = {}
            for model, info in data.items():
                pp = info.get("pdb_path") if isinstance(info, dict) else info
                if pp:
                    out[str(model)] = Path(str(pp))
            if out:
                logger.info("[pose_select] native_poses.json 에서 후보 %d개 회수: %s",
                            len(out), sorted(out))
                return out
        except Exception as exc:                                   # noqa: BLE001
            logger.warning("native_poses.json 파싱 실패 (%s)", exc)

    # 2) 직접 만든 매니페스트가 있으면
    manifest = d / "poses.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            items = data.get("poses", data) if isinstance(data, dict) else data
            out = {}
            for i, it in enumerate(items, 1):
                if isinstance(it, dict):
                    out[str(it.get("pose_id") or f"pose_{i:03d}")] = Path(str(it.get("path")))
                else:
                    out[f"pose_{i:03d}"] = Path(str(it))
            if out:
                return out
        except Exception as exc:                                   # noqa: BLE001
            logger.warning("poses.json 파싱 실패 (%s)", exc)

    # 3) 포즈별 파일을 따로 깔아 둔 경우
    globbed = sorted(d.glob("pose_*.pdb"))
    if globbed:
        return {f"pose_{i:03d}": p for i, p in enumerate(globbed, 1)}

    # 4) 단일 포즈 — 앙상블이 아님을 분명히 알린다
    best = d / "BEST_native_pose.pdb"
    if best.exists():
        logger.warning(
            "[pose_select] 후보 목록을 찾지 못해 BEST_native_pose.pdb 하나로 진행합니다. "
            "앙상블이 아니라 단일 포즈이므로 포즈 간 분산을 볼 수 없습니다")
        return {"pose_001": best}
    if ctx.dry_run:
        n = int(ctx.cfg.get("poses", {}).get("n_cofold", 16))
        return {f"pose_{i:03d}": d / f"pose_{i:03d}.pdb" for i in range(1, n + 1)}
    return {}



def discover_dock_poses(ctx: Context) -> dict[str, Path]:
    """도킹 산출물에서 포즈 앙상블을 다시 짠다.

    소분자에서는 포즈의 출발점이 ``pose_select`` 가 아니라 **여기**다. pose_select 가
    주는 것은 리간드 없는 **수용체 모델들**이고, 리간드 포즈는 그 각각에 도킹해서
    생긴다. 그래서 풀이 (수용체 모델 수 x 포즈 수) 로 늘어나고, 포즈 ID 에 어느
    수용체에서 나왔는지를 남긴다 — 나중에 포즈 간 차이가 리간드 때문인지 수용체
    때문인지 구별해야 하기 때문이다.
    """
    out: dict[str, Path] = {}
    for rec_pose in list(ctx.poses) or [None]:
        d = ctx.stage_dir("dock", rec_pose)
        manifest = d / "poses.json"
        if manifest.exists():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                for item in data.get("poses", []):
                    path = item.get("path")
                    if path and Path(path).exists():
                        pid = f"{rec_pose}__{item['pose_id']}" if rec_pose else item["pose_id"]
                        out[pid] = Path(path)
            except Exception as exc:                               # noqa: BLE001
                logger.warning("[dock] %s 파싱 실패 (%s)", manifest, exc)
        else:
            for pdb in sorted(d.glob("dock_*.pdb")):
                pid = f"{rec_pose}__{pdb.stem}" if rec_pose else pdb.stem
                out[pid] = pdb
    if not out and ctx.dry_run:
        n = int((ctx.cfg.get("docking", {}) or {}).get("n_poses", 10))
        for rec_pose in list(ctx.poses) or ["pose_001"]:
            for k in range(1, n + 1):
                pid = f"{rec_pose}__dock_{k:03d}"
                out[pid] = ctx.stage_dir("dock", rec_pose) / f"dock_{k:03d}.pdb"
    return out


def _rank_poses(ctx: Context) -> list[str]:
    """SQM 점수가 있으면 그 순서로, 없으면 포즈 ID 순서로."""
    scored: list[tuple[str, float]] = []
    for pid in ctx.poses:
        j = ctx.stage_dir("sqm_score", pid) / "sqm.json"
        if not j.exists():
            continue
        try:
            data = json.loads(j.read_text(encoding="utf-8"))
            vals = [s.get("e_int_kcal") for s in data.get("scores", [])
                    if s.get("e_int_kcal") is not None]
            if vals:
                scored.append((pid, min(vals)))
        except Exception:
            continue
    if scored:
        ordered = [p for p, _ in sorted(scored, key=lambda x: x[1])]
        rest = [p for p in ctx.poses if p not in ordered]
        logger.info("SQM 점수로 포즈 정렬: %s", ordered)
        return ordered + rest

    # 도킹 점수 (smina affinity, 낮을수록 좋음)
    aff: list[tuple[str, float]] = []
    for pid in ctx.poses:
        rec, _, dock_id = pid.partition("__")
        manifest = ctx.stage_dir("dock", rec if dock_id else None) / "poses.json"
        if not manifest.exists():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for item in data.get("poses", []):
                if item.get("pose_id") == (dock_id or item.get("pose_id")) \
                        and item.get("affinity") is not None:
                    aff.append((pid, float(item["affinity"])))
                    break
        except Exception:
            continue
    if aff:
        ordered = [p for p, _ in sorted(aff, key=lambda x: x[1])]
        rest = [p for p in ctx.poses if p not in ordered]
        logger.info("도킹 점수로 포즈 정렬: %s", ordered[:6])
        return ordered + rest

    # pose_select 가 매긴 순위 (comparison CSV 의 행 순서가 곧 순위)
    csv = ctx.stage_dir("pose_select") / "native_pose_comparison.csv"
    if csv.exists():
        try:
            rows = [r for r in csv.read_text(encoding="utf-8").splitlines() if r.strip()]
            if len(rows) > 1:
                head = [h.strip() for h in rows[0].split(",")]
                mi = head.index("model") if "model" in head else 0
                ranked = [r.split(",")[mi].strip() for r in rows[1:]]
                ordered = [p for p in ranked if p in ctx.pose_structures]
                rest = [p for p in ctx.poses if p not in ordered]
                if ordered:
                    logger.info("pose_select 순위로 포즈 정렬: %s", ordered)
                    return ordered + rest
        except Exception as exc:                                   # noqa: BLE001
            logger.warning("native_pose_comparison.csv 를 읽지 못했습니다 (%s)", exc)
    return ctx.poses


def _stratify(ranked: list[str], n: int) -> list[str]:
    """수용체 모델별로 돌아가며 뽑는다.

    순위 상위 N 개를 그냥 자르면 한 수용체 모델에서 나온 포즈가 전부를 차지할 수 있다.
    그러면 수용체 앙상블을 끌고 온 이유 — 결론이 수용체 선택에 흔들리는지 보는 것 —
    가 조용히 사라진다. 그래서 모델마다 최소 하나는 남긴 뒤 남은 자리를 순위로 채운다.
    포즈 ID 가 출처를 담고 있을 때만 층화한다. 두 가지 형식이 있다.
        ``<수용체>__<도킹포즈>``   소분자 — dock 이 수용체 모델마다 포즈를 낸다
        ``<모델>#<번호>``          펩타이드 — pose_select 가 모델마다 포즈를 낸다
    어느 쪽도 아니면(출처가 없으면) 순위 그대로 자른다.
    """
    groups: dict[str, list[str]] = {}
    for pid in ranked:
        key = pid
        for sep in ("__", "#"):
            if sep in pid:
                key = pid.split(sep, 1)[0]
                break
        groups.setdefault(key, []).append(pid)
    if len(groups) <= 1:
        return ranked[:n]
    keep: list[str] = []
    while len(keep) < n:
        added = False
        for rec in list(groups):
            if not groups[rec]:
                continue
            keep.append(groups[rec].pop(0))
            added = True
            if len(keep) >= n:
                break
        if not added:
            break
    return keep


def reduce_poses(ctx: Context, after_stage: str) -> None:
    key = REDUCTIONS.get(after_stage)
    if not key:
        return
    n = int(ctx.cfg.get("poses", {}).get(key, len(ctx.poses)))
    if n >= len(ctx.pose_structures):
        return
    keep = _stratify(_rank_poses(ctx), n)
    dropped = [p for p in ctx.poses if p not in keep]
    ctx.pose_structures = {p: ctx.pose_structures[p] for p in keep}
    logger.info("[%s 이후] 포즈 축소 %s → %d개 (유지 %s / 제외 %s)",
                after_stage, key, n, keep, dropped)


# ---------------------------------------------------------------- 실행
#: 저장소 루트. 하위 프로세스는 cwd 가 출력 디렉터리라 여기를 PYTHONPATH 로 받아야
#: ``-m insilico.…`` 가 import 된다. pip install -e . 를 하지 않은 상태에서도 돌아야 한다.
REPO_ROOT = Path(__file__).resolve().parent.parent


def _subprocess_env(cfg: dict) -> dict:
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    parts = [str(REPO_ROOT)] + ([pp] if pp else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env



def _check_ligand_present(ctx: Context, st: Stage, pose: Optional[str]) -> bool:
    """이 단계의 입력 구조에 리간드가 실제로 들어 있는가.

    소분자는 cofold 에 넣지 않으므로(Golf 가 포켓을 열어 둔다) 1단계 산출물에는
    리간드가 없다. 도킹 단계가 그것을 채워 넣어야 하는데, 도킹을 건너뛰면 리간드가
    없는 채로 다음 단계가 **경고만 내고 통과한다** — refine_mlip 은 "No ligand
    detected" 를 찍고 진행하고, membrane_md 는 리간드 없는 계를 그대로 평형화한다.
    몇 시간 뒤에야 리간드가 없다는 것을 알게 되므로 여기서 멈춘다.

    펩타이드는 cofold 에 함께 들어가므로 이 점검을 하지 않는다.
    """
    if not st.requires_ligand or ctx.ligand_type != "small_molecule":
        return True
    src = ctx.input_for(pose)
    if src is None:
        return True
    if ctx.dry_run and not Path(src).exists():
        return True
    from insilico.mutate.spec import has_residue
    resname = str(_lig(ctx, "resname", "LIG"))
    if has_residue(src, resname):
        return True
    logger.error(
        "[%s%s] 입력 구조에 리간드 %s 가 없습니다: %s\n"
        "        소분자는 cofold 에 넣지 않으므로(cofold.include_ligand=false) "
        "도킹 단계가 리간드를 넣어야 합니다.\n"
        "        다음 중 하나를 하십시오:\n"
        "          - 도킹 단계를 켜십시오:  --enable refine_redock\n"
        "          - 리간드를 cofold 에 넣으십시오:  --set cofold.include_ligand=true\n"
        "          - ligand.resname 이 구조의 표기와 맞는지 확인하십시오 (현재 %s)",
        st.name, f"/{pose}" if pose else "", resname, src, resname)
    return False


def _python_for(stage: Stage, cfg: dict) -> list[str]:
    if stage.uses_env:
        env = cfg.get("envs", {}).get(stage.uses_env)
        if env and shutil.which("conda"):
            return ["conda", "run", "-n", str(env), "--no-capture-output", "python3"]
    return [sys.executable or "python3"]


def _select(names: list[str], start: Optional[str], stop: Optional[str],
            skip: set[str]) -> list[str]:
    out = names
    if start:
        if start not in names:
            raise SystemExit(f"--from 단계명이 올바르지 않습니다: {start}\n  가능: {', '.join(names)}")
        out = out[names.index(start):]
    if stop:
        if stop not in names:
            raise SystemExit(f"--to 단계명이 올바르지 않습니다: {stop}\n  가능: {', '.join(names)}")
        if stop in out:
            out = out[:out.index(stop) + 1]
    return [n for n in out if n not in skip]



#: 설정이 비어 있을 때 켜 둘 선택 단계. 예측 포켓에 도킹하면 포즈가 수용체와 충돌하는데,
#: 그 충돌을 풀지 않으면 깔때기의 다음 단이 틀린 포즈를 받는다.
#: 3단계(mmgbsa, traj, rrcs)는 기본으로 켠다 — 이것이 3단계의 목적이다.
#: gmx_MMPBSA 가 없으면 mmgbsa 가 이유를 적고 실패한다. MM-GBSA 를 요청해 놓고
#: 도구가 없는 것은 조용히 넘길 일이 아니므로 멈추는 쪽이 맞다.
DEFAULT_ENABLED = {
    "small_molecule": ("refine_relax", "sqm_score", "mmgbsa", "traj", "rrcs"),
    "peptide": ("refine_relax", "mmgbsa", "traj", "rrcs"),
}


def resolve_enabled(ctx: Context, cli_enable) -> set[str]:
    """켤 선택 단계.

    ``stages.enable`` 을 설정에 적으면 그것이 전부다(명시한 의도를 존중). ``--enable`` 은
    거기에 **더한다** — 비교군 하나를 켜려다 깔때기의 다른 단이 조용히 꺼지면 안 된다.
    """
    cfg_enable = (ctx.cfg.get("stages", {}) or {}).get("enable")
    base = set(cfg_enable) if cfg_enable is not None else set(
        DEFAULT_ENABLED.get(ctx.ligand_type, ()))
    return base | set(cli_enable or [])


def plan(ctx: Context, selected: list[str], enable: set[str]) -> list[tuple[Stage, str]]:
    rows = []
    for st in STAGES:
        if st.name not in selected:
            rows.append((st, "건너뜀 (--skip / --from / --to)"))
        elif (reason := st.skip_reason(ctx)) is not None:
            rows.append((st, reason))
        elif st.optional and st.name not in enable:
            rows.append((st, "선택 단계 — 꺼짐"))
        else:
            rows.append((st, "실행"))
    return rows


def run_one(ctx: Context, st: Stage, pose: Optional[str]) -> int:
    """종료코드를 돌려준다. 0 = 성공, -1 = 실행 전 거부, 그 밖은 모듈의 종료코드.

    불리언이 아닌 이유: 포즈를 거르는 단계가 '검사가 아니라고 했다'(1) 와
    '판정을 못 했다'(3) 를 구분해야 하기 때문이다. 둘을 같게 다루면 측정하지
    못한 포즈를 탈락시키거나, 반대로 충돌하는 포즈를 통과시킨다.
    """
    if not _check_ligand_present(ctx, st, pose):
        return -1
    d = ctx.stage_dir(st.name, pose)
    if not ctx.dry_run:       # 계획만 보는 실행이 디스크를 건드리면 안 된다
        d.mkdir(parents=True, exist_ok=True)
    argv = _python_for(st, ctx.cfg) + ["-m", st.module] + st.build(ctx, pose)
    tag = f"{st.name}/{pose}" if pose else st.name
    logger.info("[%s] %s", tag, " ".join(argv))
    if not ctx.dry_run:
        rc = subprocess.run(argv, cwd=ctx.output_dir,
                            env=_subprocess_env(ctx.cfg)).returncode
        if rc != 0:
            if not st.filters_poses:
                logger.error("[%s] 실패", tag)
            return rc
    out = st.output(ctx, pose)
    if out is not None:
        if pose:
            ctx.pose_structures[pose] = out
        else:
            ctx.structure = out
        ctx.artifacts[tag] = out
    return 0


def _run_filter_stage(ctx: Context, st: Stage) -> bool:
    """포즈를 거르는 단계 — 탈락한 포즈를 떨구고 실행은 이어간다.

    포즈 하나가 실패했다고 전체를 멈추면 앙상블의 의미가 없다. 반대로 전부
    탈락하면 멈춘다: 이어갈 유효한 포즈가 없는데 진행하면 그 뒤 수치가 모두
    탈락한 포즈 위에 얹힌다.
    """
    dropped, unjudged = [], []
    for pid in list(ctx.poses):
        rc = run_one(ctx, st, pid)
        if rc < 0:
            return False                 # 실행 전 거부 = 설정 문제
        if rc == 3:
            unjudged.append(pid)         # 판정 못 함 — 떨구지도, 눈감지도 않는다
        elif rc != 0:
            dropped.append(pid)
    for pid in dropped:
        ctx.pose_structures.pop(pid, None)
    logger.info("[%s] 유지 %d개 / 탈락 %d개%s", st.name, len(ctx.poses), len(dropped),
                f" / 판정 불가 {len(unjudged)}개" if unjudged else "")
    if dropped:
        logger.warning("[%s] 타당성 검사 탈락: %s", st.name, ", ".join(dropped))
    if unjudged:
        logger.warning("[%s] 판정하지 못해 그대로 둔 포즈: %s — 해당 단계 디렉터리의 "
                       "pose_validity.json 에 무엇이 미평가인지 적혀 있습니다",
                       st.name, ", ".join(unjudged))
    if not ctx.pose_structures:
        logger.error("[%s] 모든 포즈가 타당성 검사에서 탈락했습니다. 도킹 상자 중심과 "
                     "수용체 구조를 확인하십시오 — 각 포즈의 pose_validity.json 에 "
                     "어떤 항목이 실패했는지 있습니다", st.name)
        return False
    return True


def run_stage(ctx: Context, st: Stage) -> bool:
    if not st.per_pose:
        ok = run_one(ctx, st, None) == 0
        if ok and st.pose_source:
            ctx.pose_structures = discover_poses(ctx)
            n_found = len(ctx.pose_structures)
            want = int(ctx.cfg.get("poses", {}).get("n_cofold", n_found))
            logger.info("[pose_select] 포즈 %d개 발견: %s", n_found, ctx.poses)
            if n_found < want:
                logger.warning(
                    "설정은 poses.n_cofold=%d 인데 실제 앙상블은 %d개입니다. "
                    "pose_select 는 cofolding 모델당 포즈 1개만 남기므로 앙상블 크기는 "
                    "모델 수가 상한입니다 — 더 늘리려면 모델별 다중 시드(af3_pose_i)를 "
                    "pose_select 가 보존하도록 고쳐야 합니다", want, n_found)
            if n_found <= 1:
                logger.warning("포즈가 %d개뿐이라 포즈 간 분산 비교가 불가능합니다", n_found)
            # 수렴 판정을 돌아온 사람이 볼 수 있게 올린다
            cj = ctx.stage_dir("pose_select") / "pose_consensus.json"
            if cj.exists():
                try:
                    conv = json.loads(cj.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    conv = None
                if conv:
                    v = conv.get("verdict")
                    msg = ("[앙상블] %s — 최대 쌍거리 %s Å / 기준 %s Å"
                           % (v, conv.get("max_pairwise_rmsd", "n/a"),
                              conv.get("cutoff", "n/a")))
                    (logger.info if v == "converged" else logger.warning)(msg)
        return ok
    if not ctx.pose_structures:
        logger.error("[%s] 포즈가 없습니다 — pose_select 를 먼저 돌리거나 "
                     "--structure 로 단일 구조를 주십시오", st.name)
        return False
    if st.filters_poses:
        return _run_filter_stage(ctx, st)
    for pid in list(ctx.poses):
        if run_one(ctx, st, pid) != 0:
            return False
    if st.pose_source:
        rebuilt = discover_dock_poses(ctx) if st.name == "dock" else {}
        if rebuilt:
            ctx.pose_structures = rebuilt
            logger.info("[%s] 포즈 %d개로 재구성: %s", st.name, len(rebuilt),
                        list(rebuilt)[:6] + (["..."] if len(rebuilt) > 6 else []))
        elif not ctx.dry_run:
            logger.error("[%s] 포즈를 하나도 찾지 못했습니다 — 산출물을 확인하십시오",
                         st.name)
            return False
    return True


def cmd_run(args) -> int:
    cfg = load(args.config, overrides=args.set or [])
    ctx = Context(cfg=cfg, output_dir=Path(args.output_dir), dry_run=args.dry_run,
                  structure=args.structure)
    if not ctx.dry_run:
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
    if args.structure and args.pose_id:
        ctx.pose_structures = {args.pose_id: args.structure}
    elif args.structure:
        ctx.pose_structures = {"pose_001": args.structure}

    names = [s.name for s in STAGES]
    selected = _select(names, args.from_, args.to, set(args.skip or []))
    enable = resolve_enabled(ctx, args.enable)

    for st, verdict in plan(ctx, selected, enable):
        if verdict != "실행":
            logger.info("[%s] %s", st.name, verdict)
            continue
        if st.name == MEMBRANE_GATE_BEFORE and not _membrane_ready(ctx):
            print(_membrane_gate_message(ctx))
            return 2
        if not run_stage(ctx, st):
            return 1
        reduce_poses(ctx, st.name)

    logger.info("완료. 포즈 %d개: %s", len(ctx.pose_structures),
                {k: str(v) for k, v in ctx.pose_structures.items()} or ctx.structure)
    return 0


def _membrane_ready(ctx: Context) -> bool:
    mem = ctx.cfg.get("membrane", {}) or {}
    if mem.get("charmm_dir"):
        return True
    per = mem.get("charmm_dir_per_pose") or {}
    return bool(ctx.poses) and all(p in per for p in ctx.poses)


def _membrane_gate_message(ctx: Context) -> str:
    md = ctx.cfg.get("md", {})
    lines = ["", "=" * 70,
             "[수동 단계] CHARMM-GUI 막 삽입이 필요합니다", "=" * 70,
             f"  지질: {md.get('lipid', 'POPC')} / force field: "
             f"{md.get('forcefield', 'charmm36')}", "",
             "  다음 구조를 각각 Membrane Builder 에 올리십시오:"]
    if ctx.poses:
        for pid in ctx.poses:
            lines.append(f"    {pid}: {ctx.pose_structures[pid]}")
        lines += ["", "  내려받은 디렉터리를 설정에 적으십시오 (포즈별):",
                  "    membrane:",
                  "      charmm_dir_per_pose:"]
        lines += [f"        {pid}: /path/to/charmm_gui_{pid}" for pid in ctx.poses]
    else:
        lines.append(f"    {ctx.structure}")
        lines += ["", "  membrane.charmm_dir 에 디렉터리를 적으십시오."]
    lines += ["", "  그런 다음 이어서:",
              "    insilico run --config <cfg> --from membrane_md", "=" * 70, ""]
    return "\n".join(lines)


def cmd_plan(args) -> int:
    cfg = load(args.config, overrides=args.set or [])
    ctx = Context(cfg=cfg, output_dir=Path(args.output_dir), dry_run=True)
    names = [s.name for s in STAGES]
    selected = _select(names, args.from_, args.to, set(args.skip or []))
    enable = resolve_enabled(ctx, args.enable)
    pc = cfg.get("poses", {})
    print(f"\nligand.type = {ctx.ligand_type}   target = "
          f"{cfg.get('target', {}).get('name', '?')}")
    print(f"포즈 축소    = cofold {pc.get('n_cofold')} → refine {pc.get('n_refine')} "
          f"→ md {pc.get('n_md')} → fep {pc.get('n_fep')}")
    _p = (cfg.get("complex", {}) or {}).get("partners", {}) or {}
    g = {k: v for k, v in _p.items() if v and str(v).strip()}
    _pre = (cfg.get("complex", {}) or {}).get("preset")
    print(f"계 구성      = {'수용체+' + '+'.join(sorted(g)) if g else '수용체 단독'}"
          + (f"   (프리셋 {_pre})" if _pre else ""))
    _exp = cfg.get("target", {}).get("experimental_structure")
    print(f"구조 신뢰도  = {'실험 구조 대조 (' + Path(str(_exp)).name + ')' if _exp else '앙상블 분산 (실험 구조 없음)'}")
    print(f"output_dir  = {ctx.output_dir}\n")
    if g:
        print("  ※ decompose 로 G단백질을 떼려면 빌드 후 receptor.json 의 chains 에")
        print("     segid 와 원자수를 선언해야 합니다 (chains.resolve_roles(record=True))\n")
    print(f"{'단계':<16}{'포즈':<6}{'상태':<22} 설명")
    print("-" * 100)
    for st, verdict in plan(ctx, selected, enable):
        mark = "▶" if verdict == "실행" else " "
        scope = "포즈별" if st.per_pose else "단일"
        print(f"{mark} {st.name:<14}{scope:<6}{verdict:<22} {st.note}")
        if st.name in REDUCTIONS and verdict == "실행":
            print(f"  {'':20}→ 포즈 축소: {REDUCTIONS[st.name]} = "
                  f"{pc.get(REDUCTIONS[st.name])}")
        if st.name == MEMBRANE_GATE_BEFORE and not (cfg.get("membrane") or {}).get("charmm_dir"):
            print(f"  {'':20}★ 수동 게이트: CHARMM-GUI 막 삽입 (포즈마다 1회)")
    print()
    return 0


def cmd_analyse(args) -> int:
    cfg = load(args.config, overrides=args.set or [])
    out = Path(args.output_dir)
    lig = cfg.get("ligand", {}).get("resname", "LIG")
    rc = 0
    targets = {"fingerprint": "insilico.analysis.fingerprint",
               "water": "insilico.analysis.water"}
    for name, module in targets.items():
        if args.only and name not in args.only:
            continue
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        if name == "fingerprint":
            argv = [sys.executable, "-m", module, "run",
                    "--topology", args.topology, "--ligand-resname", lig,
                    "--output", str(d / "ifp.csv"),
                    "--stride", str(cfg["analysis"]["fingerprint"].get("stride", 1))]
            if args.trajectory:
                argv += ["--trajectory", args.trajectory]
        else:
            if not args.trajectory:
                logger.warning("[water] 궤적이 필요합니다 — 건너뜁니다")
                continue
            w = cfg["analysis"]["water"]
            argv = [sys.executable, "-m", module,
                    "--topology", args.topology, "--trajectory", args.trajectory,
                    "--ligand-resname", lig,
                    "--water-resname", str(w.get("water_resname", "SOL")),
                    "--pocket-radius", str(w.get("pocket_radius", 5.0)),
                    "--output-prefix", str(d / name)]
        logger.info("[%s] %s", name, " ".join(argv))
        if not args.dry_run and subprocess.run(
                argv, env=_subprocess_env(cfg)).returncode != 0:
            rc = 1
    return rc


def cmd_fep(args) -> int:
    cfg = load(args.config, overrides=args.set or [])
    f = cfg.get("fep", {})
    m = cfg.get("mutations", {})
    out = Path(args.output_dir)
    print(f"\nfep.route = {f.get('route')}   변이 {len(m.get('list', []))}개   "
          f"반복 {f.get('repeats')}   전이 {f.get('n_transitions')}×{f.get('transition_ps')}ps")
    n_eq = 2 * 2 * int(f.get("repeats", 5))
    n_neq = 2 * 2 * int(f.get("n_transitions", 150))
    print(f"변이 1개당: 평형 {n_eq}회 + 비평형 {n_neq}회\n")
    print("순서:")
    steps = [
        ("1. 변이 명세", "python -m insilico.mutate.spec --config <cfg> "
                      "--structure holo.pdb --output mutations.txt"),
        ("2. 하이브리드", "python -m insilico.mutate.hybrid --input protein.pdb "
                      "--mutations mutations.txt --output-dir hybrid/"),
        ("3. topology 교체", "python -m insilico.fep.topology_splice --parent-top "
                          "membrane/topol.top --hybrid-itp hybrid/*chain_A.itp "
                          "--output topol_hybrid.top"),
        ("4. apo 다리", "python -m insilico.fep.apo_builder --structure holo_equil.gro "
                     "--topology topol_hybrid.top --output-dir apo/"),
        ("5. FEP 준비", f"python -m insilico.fep.pmx_protein setup --config <cfg> "
                     f"--holo-structure holo_equil.gro --holo-topology topol_hybrid.top "
                     f"--apo-structure apo/apo.gro --apo-topology apo/topol_apo.top "
                     f"--output-dir {out}/<mut>"),
        ("6. 클러스터 실행", f"bash {out}/<mut>/run_fep.sh"),
        ("7. 분석", f"python -m insilico.fep.pmx_protein commands --output-dir {out}/<mut>"),
    ]
    for k, v in steps:
        print(f"  {k}\n      {v}")
    if f.get("route") == "ligand_rbfe":
        print("\n  저분자 유사체 경로: python -m insilico.fep.ligand_rbfe --help")
    print("\n  선별 먼저: python -m insilico.fep.endpoint --help (MM-GBSA 로 거른 뒤 FEP)\n")
    return 0


def cmd_receptor(args) -> int:
    from insilico.receptor import main as receptor_main
    return receptor_main(args.rest)


def cmd_aggregate(args) -> int:
    """여러 리간드·변이의 실행 결과를 효능 데이터와 대조한다.

    단계가 아니라 별도 명령인 이유: 집계는 실행 하나가 아니라 여러 실행을
    가로질러야 하므로 포즈별 단계에 넣을 수 없다.

    인자를 REMAINDER 로 넘기지 않는다. argparse 의 REMAINDER 는 `--` 로 시작하는
    인자를 받지 못해서(`receptor` 는 `build` 라는 위치 인자가 먼저 와서 동작한다)
    `--run` 이 그대로 통과해 버린다.
    """
    from insilico.analysis.aggregate import main as agg_main
    argv = []
    for item in args.run:
        argv += ["--run", item]
    argv += ["--experimental", str(args.experimental),
             "--exp-kind", args.exp_kind,
             "--min-n", str(args.min_n),
             "--output", str(args.output)]
    return agg_main(argv)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="insilico", description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def _common(sp):
        sp.add_argument("--config", type=Path, required=True)
        sp.add_argument("--output-dir", default="./run")
        sp.add_argument("--set", action="append", metavar="KEY=VAL",
                        help="설정 오버라이드 (예: --set md.prod_ns=500)")
        sp.add_argument("--dry-run", action="store_true")

    for name, fn, helptext in (("plan", cmd_plan, "실행될 워크플로 출력"),
                               ("run", cmd_run, "파이프라인 실행")):
        sp = sub.add_parser(name, help=helptext)
        _common(sp)
        sp.add_argument("--from", dest="from_", default=None)
        sp.add_argument("--to", default=None)
        sp.add_argument("--skip", action="append", default=None)
        sp.add_argument("--enable", action="append", default=None,
                        help="선택 단계 켜기 (sqm_score, refine_redock, refine_relax)")
        sp.add_argument("--structure", type=Path, default=None,
                        help="중간 진입 시의 입력 구조")
        sp.add_argument("--pose-id", default=None,
                        help="--structure 에 붙일 포즈 ID")
        sp.set_defaults(func=fn)

    sp = sub.add_parser("analyse", help="IFP / 포켓 물 분석")
    _common(sp)
    sp.add_argument("--topology", required=True)
    sp.add_argument("--trajectory", default=None)
    sp.add_argument("--only", action="append", default=None)
    sp.set_defaults(func=cmd_analyse)

    sp = sub.add_parser("receptor", help="receptor.json 만들기/보기 (GPCRdb 조회)")
    sp.add_argument("rest", nargs=argparse.REMAINDER,
                    help="insilico.receptor 로 그대로 전달 (build / show)")
    sp.set_defaults(func=cmd_receptor)

    sp = sub.add_parser("aggregate",
                        help="여러 리간드·변이 결과를 효능 데이터와 대조 (3단계 집계)")
    sp.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                    help="리간드 이름과 실행 디렉터리. 반복 가능")
    sp.add_argument("--experimental", type=Path, required=True,
                    help='{"리간드": 값} JSON. 기본은 pEC50')
    sp.add_argument("--exp-kind", default="pec50",
                    choices=("pec50", "delta_g_exp"))
    sp.add_argument("--min-n", type=int, default=3)
    sp.add_argument("--output", type=Path, required=True)
    sp.set_defaults(func=cmd_aggregate)

    sp = sub.add_parser("fep", help="변이 자유에너지 준비 절차 출력")
    _common(sp)
    sp.set_defaults(func=cmd_fep)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    # 설정·서열 오류는 사용자 입력 문제이지 버그가 아니다. 트레이스백 대신
    # 무엇을 고쳐야 하는지만 보여 준다.
    from insilico.sequences import SequenceError
    try:
        return args.func(args)
    except (SequenceError, ValueError, KeyError) as exc:
        msg = str(exc).strip("'\"")
        print(f"\n설정 오류: {msg}\n", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"\n파일을 찾을 수 없습니다: {exc}\n", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
