#!/usr/bin/env python3
"""포즈 타당성 검사 — 이 포즈를 받아들여도 되는가.

소분자는 PoseBusters 전 항목, 펩타이드는 PoseBusters 가 다루지 않으므로
기하·충돌 검사를 따로 둔다.

**세 가지 상태를 구분한다: 통과 / 실패 / 미평가.** 미평가를 통과로 세면
검사하지 않은 것이 검사를 통과한 것으로 보고된다. 이 저장소가 이름 붙인
'자기 증명 가드' 결함이고, 설정에 ``require_posebusters: "all"`` 만 있고
구현이 없던 것이 바로 그 상태였다.

또 하나: PoseBusters 는 numpy 불리언을 돌려주므로 ``value is False`` 로
판정하면 **모든 실패가 통과로 집계된다** (``np.False_ is False`` 는 거짓).
실제로 이 모듈을 만들며 그 함정을 한 번 밟았다. ``_tristate`` 만 쓸 것.

교차 도킹에서 특히 중요하다: 다른 리간드가 결합해 있던 실험 구조에서
리간드를 떼고 도킹하면, 곁사슬이 '그 다른 리간드' 모양으로 굳어 있으므로
충돌이 바로 그 예상 실패다. ``minimum_distance_to_protein`` 과
``volume_overlap_with_protein`` 이 그것을 본다.

Usage:
    python -m insilico.validate.pose_validity \
        --ligand-sdf dock/poses.sdf --receptor receptor.pdb --output pb.json
    python -m insilico.validate.pose_validity \
        --complex refined.pdb --peptide-chain B --output pb.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PASS, FAIL, NA = "pass", "fail", "not_evaluated"

# 중원자 반데르발스 반지름 (Å). 충돌 판정에만 쓰므로 통상값으로 충분하다.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
       "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90}
CLASH_FACTOR = 0.75      # vdW 합의 이 비율보다 가까우면 충돌로 본다
CONTACT_CUTOFF = 5.0     # 이보다 멀면 수용체에 닿지 않은 포즈


def _tristate(value) -> str:
    """numpy·pandas 값을 통과/실패/미평가로 바꾼다.

    ``is True`` / ``is False`` 로 판정하면 numpy 불리언이 전부 빠져나간다.
    NaN·None 은 '검사하지 않음' 이며 통과가 아니다.
    """
    if value is None:
        return NA
    try:
        if isinstance(value, float) and math.isnan(value):
            return NA
        if value != value:          # NaN (numpy·pandas)
            return NA
    except (TypeError, ValueError):
        return NA
    try:
        return PASS if bool(value) else FAIL
    except (TypeError, ValueError):
        return NA


def _summary(checks: Dict[str, str]) -> Dict[str, Any]:
    failed = sorted(k for k, v in checks.items() if v == FAIL)
    na = sorted(k for k, v in checks.items() if v == NA)
    return {
        "n_checks": len(checks),
        "n_pass": sum(1 for v in checks.values() if v == PASS),
        "n_fail": len(failed),
        "n_not_evaluated": len(na),
        "failed": failed,
        "not_evaluated": na,
    }


# ----------------------------------------------------------------- 소분자
def evaluate_small_molecule(ligand: Path, receptor: Path, *,
                            reference: Optional[Path] = None) -> Dict[str, Any]:
    """PoseBusters 로 소분자 포즈를 본다.

    `reference` 가 있으면 redock 구성이 되어 RMSD <= 2 A 항목이 더해진다.
    같은 리간드의 실험 구조가 있을 때만 해당한다. 교차 도킹(다른 리간드가
    결합해 있던 구조)에서는 정답이 없으므로 reference 를 주지 않는다.
    """
    from posebusters import PoseBusters

    ligand, receptor = Path(ligand), Path(receptor)
    if not ligand.exists():
        raise FileNotFoundError(f"리간드 파일이 없습니다: {ligand}")
    if not receptor.exists():
        raise FileNotFoundError(f"수용체 파일이 없습니다: {receptor}")

    notes: List[str] = []
    if ligand.suffix.lower() not in (".sdf", ".mol", ".mol2"):
        notes.append(
            f"리간드를 {ligand.suffix} 로 받았습니다. PDB 에는 결합 차수가 없어 "
            "RDKit 이 근접·전하로 추정하므로, 방향족 고리나 특이 작용기에서는 "
            "화학·기하 항목이 틀릴 수 있습니다. 가능하면 도킹이 낸 SDF 를 주십시오")

    config = "redock" if reference else "dock"
    df = PoseBusters(config).bust([str(ligand)], str(reference) if reference else None,
                                 str(receptor))

    poses = []
    for i in range(len(df)):
        row = df.iloc[i]
        checks = {c: _tristate(row[c]) for c in df.columns}
        poses.append({"index": i, "checks": checks, **_summary(checks)})
    return {"kind": "small_molecule", "config": config,
            "ligand": str(ligand), "receptor": str(receptor),
            "reference": str(reference) if reference else None,
            "n_poses": len(poses), "poses": poses, "notes": notes}


def split_complex(complex_pdb: Path, ligand_resname: str, out_dir: Path):
    """복합체 PDB 를 리간드 SDF 와 수용체 PDB 로 가른다.

    깔때기 어느 지점에서나 검사할 수 있게 하려는 것이다. relax·mlip 이후에는
    복합체 PDB 밖에 남지 않으므로 SDF 를 요구하면 그 지점에서 검사가 불가능해진다.

    PDB 에는 결합 차수가 없어 RDKit 이 근접·전하로 추정한다. 단순한 분자는
    복구되지만(프로피온산에서 확인) 방향족 고리나 특이 작용기는 틀릴 수 있다.
    도킹이 낸 SDF 가 있으면 그쪽을 쓰는 편이 낫다.
    """
    import warnings as _w

    from rdkit import Chem
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        import MDAnalysis as mda
        u = mda.Universe(str(complex_pdb))

    lig = u.select_atoms(f"resname {ligand_resname}")
    if len(lig) == 0:
        raise ValueError(
            f"복합체에서 리간드 '{ligand_resname}' 를 찾지 못했습니다: {complex_pdb}. "
            f"있는 비단백 resname: "
            f"{sorted(set(u.select_atoms('not protein').resnames))}")
    rec = u.select_atoms("protein")
    if len(rec) == 0:
        raise ValueError(f"복합체에 단백질이 없습니다: {complex_pdb}")

    out_dir.mkdir(parents=True, exist_ok=True)
    lig_pdb = out_dir / "ligand.pdb"
    rec_pdb = out_dir / "receptor.pdb"
    lig.write(str(lig_pdb))
    rec.write(str(rec_pdb))

    mol = Chem.MolFromPDBFile(str(lig_pdb), removeHs=False, sanitize=True)
    if mol is None:
        mol = Chem.MolFromPDBFile(str(lig_pdb), removeHs=False, sanitize=False)
        if mol is None:
            raise ValueError(
                f"리간드를 RDKit 으로 읽지 못했습니다 ({lig_pdb}). "
                "도킹이 낸 SDF 를 --ligand-sdf 로 주십시오")
    lig_sdf = out_dir / "ligand.sdf"
    Chem.MolToMolFile(mol, str(lig_sdf))
    return lig_sdf, rec_pdb, int(len(lig)), int(len(rec))


# --------------------------------------------------------------- 펩타이드
def _heavy(atomgroup):
    return atomgroup.select_atoms("not name H* and not type H")


def _radii(names, elements):
    out = []
    for nm, el in zip(names, elements):
        key = (el or nm[:1]).upper()
        out.append(VDW.get(key, VDW.get(key[:1], 1.70)))
    return out


def evaluate_peptide(complex_pdb: Path, peptide_chain: str, *,
                     clash_factor: float = CLASH_FACTOR,
                     contact_cutoff: float = CONTACT_CUTOFF,
                     engine: str = "auto",
                     molprobity_dir: Optional[Path] = None) -> Dict[str, Any]:
    """펩타이드 포즈의 기하와 충돌을 본다.

    PoseBusters 는 소분자용이라 펩타이드에 쓸 수 없다. 펩타이드는 단백질이므로
    검사할 것이 다르다: 사슬이 끊겼는가, 자기 자신과 겹치는가, 수용체와
    겹치는가, 그리고 애초에 수용체에 닿기는 했는가.
    """
    import warnings as _w

    import numpy as np
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        import MDAnalysis as mda
        u = mda.Universe(str(complex_pdb))

    checks: Dict[str, str] = {}
    details: Dict[str, Any] = {}

    pep = u.select_atoms(f"protein and segid {peptide_chain}")
    if len(pep) == 0:
        pep = u.select_atoms(f"protein and chainID {peptide_chain}")
    if len(pep) == 0:
        raise ValueError(
            f"체인 '{peptide_chain}' 에서 펩타이드를 찾지 못했습니다. "
            f"있는 segid: {sorted(set(u.atoms.segids))}, "
            f"chainID: {sorted(set(getattr(u.atoms, 'chainIDs', [])))}")
    rec = u.select_atoms(f"protein and not index {' '.join(map(str, pep.indices))}") \
        if len(pep) < len(u.select_atoms("protein")) else None

    details["n_peptide_atoms"] = int(len(pep))
    details["n_peptide_residues"] = int(len(pep.residues))

    # 1) 사슬 연속성 — CA-CA 는 trans 에서 3.80 A
    ca = pep.select_atoms("name CA")
    if len(ca) >= 2:
        d = np.linalg.norm(np.diff(ca.positions, axis=0), axis=1)
        details["ca_ca_min"], details["ca_ca_max"] = float(d.min()), float(d.max())
        breaks = int(((d < 3.4) | (d > 4.2)).sum())
        details["ca_ca_outliers"] = breaks
        checks["chain_continuity"] = PASS if breaks == 0 else FAIL
    else:
        checks["chain_continuity"] = NA

    # 2) 펩타이드 결합 길이 — C(i)-N(i+1) 는 1.33 A
    c_at = {r.resid: r.atoms.select_atoms("name C") for r in pep.residues}
    n_at = {r.resid: r.atoms.select_atoms("name N") for r in pep.residues}
    bonds = []
    for r in sorted(c_at):
        if r + 1 in n_at and len(c_at[r]) and len(n_at[r + 1]):
            bonds.append(float(np.linalg.norm(
                c_at[r].positions[0] - n_at[r + 1].positions[0])))
    if bonds:
        details["peptide_bond_min"], details["peptide_bond_max"] = min(bonds), max(bonds)
        bad = sum(1 for b in bonds if not 1.20 <= b <= 1.50)
        details["peptide_bond_outliers"] = bad
        checks["peptide_bond_lengths"] = PASS if bad == 0 else FAIL
    else:
        checks["peptide_bond_lengths"] = NA     # 골격만 있는 구조

    # 3) 펩타이드 내부 충돌 — 잔기 번호가 2 이상 떨어진 중원자끼리
    ph = _heavy(pep)
    if len(ph) >= 2:
        pos, rid = ph.positions, ph.resids
        rad = np.array(_radii(ph.names, getattr(ph, "types", ph.names)))
        dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        limit = clash_factor * (rad[:, None] + rad[None, :])
        far_in_seq = np.abs(rid[:, None] - rid[None, :]) >= 2
        hit = np.triu((dist < limit) & far_in_seq, k=1)
        details["internal_clashes"] = int(hit.sum())
        if hit.any():
            details["internal_clash_min_distance"] = float(dist[hit].min())
        checks["no_internal_clash"] = PASS if not hit.any() else FAIL
    else:
        checks["no_internal_clash"] = NA

    # 4) 수용체와의 충돌 — 교차 도킹의 예상 실패 지점
    # 5) 수용체와 닿기는 하는가 — 포켓 밖에 뜬 포즈는 의미가 없다
    if rec is None or len(rec) == 0:
        checks["no_receptor_clash"] = NA
        checks["contacts_receptor"] = NA
        details["receptor_note"] = "복합체에 수용체 사슬이 없어 계면 검사를 하지 못했습니다"
    else:
        rh = _heavy(rec)
        details["n_receptor_atoms"] = int(len(rh))
        pr = np.array(_radii(ph.names, getattr(ph, "types", ph.names)))
        rr = np.array(_radii(rh.names, getattr(rh, "types", rh.names)))
        dist = np.linalg.norm(ph.positions[:, None, :] - rh.positions[None, :, :], axis=2)
        details["min_distance_to_receptor"] = float(dist.min())
        limit = clash_factor * (pr[:, None] + rr[None, :])
        n_clash = int((dist < limit).sum())
        details["receptor_clashes"] = n_clash
        checks["no_receptor_clash"] = PASS if n_clash == 0 else FAIL
        checks["contacts_receptor"] = PASS if dist.min() <= contact_cutoff else FAIL

    # ---- MolProbity ----------------------------------------------------
    # 기하는 MolProbity 가 낫다 (수소를 붙여 전원자 접촉으로 잰다). 다만 전역
    # clashscore 는 수용체 내부의 원래 충돌과 계면 충돌을 섞으므로 '이 포즈가
    # 충돌하는가' 의 답이 아니다. 그래서 전역 수치는 참고로 적고, 포즈 판정은
    # 계면 충돌(위의 no_receptor_clash)로 한다.
    engine_used = "builtin"
    if engine in ("auto", "molprobity"):
        avail = molprobity_available()
        have = [k for k, v in avail.items() if v]
        if have:
            engine_used = "molprobity"
            mp_dir = Path(molprobity_dir or Path(complex_pdb).parent / "molprobity")
            mp = run_molprobity(Path(complex_pdb), mp_dir,
                                programs=["clashscore", "ramachandran",
                                          "rotamer", "cis_peptide"])
            details["molprobity"] = {k: {kk: vv for kk, vv in v.items()
                                         if kk != "json"} for k, v in mp.items()}
            details["molprobity_json_files"] = {
                k: v.get("json_file") for k, v in mp.items() if v.get("json_file")}
            cs = mp.get("clashscore", {})
            if cs.get("status") == "ok" and cs.get("clashscore") is not None:
                # 참고 수치일 뿐 게이트가 아니다. 전역 clashscore 는 수용체 내부의
                # 원래 충돌과 계면 충돌을 섞으므로 '이 포즈가 충돌하는가' 의 답이
                # 아니다. 포즈별 충돌을 MolProbity 로 판정하려면 clashscore JSON 의
                # 충돌 목록에서 펩타이드 원자가 낀 것만 걸러야 한다 (위 TODO 와 함께).
                details["clashscore_global"] = cs["clashscore"]
                details["clashscore_note"] = (
                    "전역 수치입니다. 포즈 판정은 계면 충돌(no_receptor_clash)로 합니다")
            # TODO(MolProbity JSON 스키마): 여기서 각 프로그램의 JSON 을 읽어
            # ramachandran / rotamer / cis_peptide 를 PASS·FAIL 로 판정해야 한다.
            # 아직 미평가(NA)로 두는 이유는 스키마를 확인하지 못해서다 — 설치
            # 형태(Phenix / conda cctbx-base)와 판마다 키가 다르고, 추측한 파서는
            # 조용히 틀린다. 실제 JSON 은 run_molprobity 가
            # details["molprobity_json_files"] 의 경로에 남겨 두므로, MolProbity 가
            # 도는 기계에서 그 파일을 열어 키를 보고 아래 루프를 판정 코드로 바꿀 것.
            # 판정 기준(권고): outlier 비율이 0 이 아니면 FAIL. 단 cis_peptide 는
            # Pro 의 cis 가 정상이므로 non-Pro cis 와 twisted 만 FAIL.
            for key, label in (("ramachandran", "molprobity_ramachandran"),
                               ("rotamer", "molprobity_rotamer"),
                               ("cis_peptide", "molprobity_cis_peptide")):
                r = mp.get(key, {})
                checks[label] = NA
                details.setdefault("molprobity_pending", []).append(
                    f"{label}: {'JSON 을 받았으나 스키마 확인 전' if r.get('status') == 'ok' else r.get('reason', '실행 실패')}")
        elif engine == "molprobity":
            raise ValueError(
                "engine=molprobity 를 요청했는데 MolProbity 를 찾지 못했습니다. "
                "후보: " + "; ".join(f"{k}={'/'.join(v)}"
                                     for k, v in MOLPROBITY_PROGRAMS.items()))

    details["engine"] = engine_used
    if engine_used == "builtin":
        # 거친 근사로 통과한 것이 정식 검증을 통과한 것으로 보이면 안 된다.
        details["engine_note"] = (
            "중원자 vdW 근사로 판정했습니다. MolProbity 는 수소를 붙여 전원자 접촉으로 "
            "재므로 더 민감합니다 (clashscore 가 wwPDB 표준인 이유). Phenix 가 있으면 "
            "phenix.clashscore 등이 PATH 에 오도록 환경을 설정하십시오")

    return {"kind": "peptide", "complex": str(complex_pdb),
            "peptide_chain": peptide_chain, "engine": engine_used,
            "checks": checks, "details": details, **_summary(checks)}


# ------------------------------------------------------------ MolProbity
# 직접 만든 기하 검사보다 MolProbity 가 낫다. 충돌을 수소까지 붙여 전원자 접촉으로
# 재기 때문이고, 그래서 clashscore 가 wwPDB 의 표준 지표다. 다만 MolProbity 는
# '포켓 안에 있는가' 를 묻지 않는다 — 수용체에서 20 Å 떨어져 완벽한 기하로 떠 있는
# 펩타이드에 만점을 준다. 그래서 접촉·포켓 검사는 여기 남겨 둔다.
#
# 프로그램마다 따로 돌린다. 참조 분포(rotamer/Ramachandran)나 monomer library 가
# 없으면 그 프로그램만 미평가가 되고, 충돌 검사는 살아남는다. 하나로 묶어 돌리면
# 데이터 하나가 없을 때 전부 날아간다 (molprobity.molprobity 가 그렇다).
# 후보를 순서대로 찾는다. Phenix 설치본이 먼저인 이유는 참조 분포(rotamer·
# Ramachandran)와 probe 바이너리를 함께 갖고 있어서다. conda 의 cctbx-base 는
# 코드만 들어오므로 clashscore2(= 파이썬 probe2) 와 monomer library 설정이 필요하다.
# 실측: cctbx-base 2025.11 단독으로는 molprobity.molprobity 가 참조 분포 없음으로,
# molprobity.clashscore 가 probe 없음으로, clashscore2 가 monomer library 없음으로 멈춘다.
MOLPROBITY_PROGRAMS = {
    "clashscore":   ["phenix.clashscore", "molprobity.clashscore2",
                     "molprobity.clashscore"],
    "ramachandran": ["phenix.ramalyze", "molprobity.ramalyze"],
    "rotamer":      ["phenix.rotalyze", "molprobity.rotalyze"],
    "cis_peptide":  ["phenix.omegalyze", "molprobity.omegalyze"],
    "cbeta":        ["phenix.cbetadev", "molprobity.cbetadev"],
}


def molprobity_available() -> Dict[str, Optional[str]]:
    """검사별로 PATH 에서 처음 찾은 프로그램. 없으면 None."""
    import shutil
    out: Dict[str, Optional[str]] = {}
    for key, cands in MOLPROBITY_PROGRAMS.items():
        out[key] = next((c for c in cands if shutil.which(c)), None)
    return out


def run_molprobity(pdb: Path, out_dir: Path, *,
                   programs: Optional[List[str]] = None,
                   timeout: int = 900) -> Dict[str, Any]:
    """각 MolProbity 프로그램을 --json 으로 돌리고 결과를 모은다.

    텍스트를 파싱하지 않는다. `--json` / `--json-filename` 은 clashscore2,
    ramalyze, rotalyze, omegalyze, cbetadev 모두가 지원한다 (2025.11 에서 확인).
    텍스트 출력 형식은 판마다 바뀌지만 JSON 은 구조가 있다.
    """
    import subprocess

    out_dir.mkdir(parents=True, exist_ok=True)
    avail = molprobity_available()
    want = programs or list(MOLPROBITY_PROGRAMS)
    results: Dict[str, Any] = {}
    for name in want:
        exe = avail.get(name)
        if not exe:
            results[name] = {"status": NA,
                             "reason": "PATH 에 없음: "
                                       + ", ".join(MOLPROBITY_PROGRAMS[name])}
            continue
        jf = out_dir / f"{name}.json"
        try:
            proc = subprocess.run(
                [exe, str(pdb), "--json", "--json-filename", str(jf), "--overwrite"],
                capture_output=True, text=True, timeout=timeout)
        except Exception as exc:                      # noqa: BLE001
            results[name] = {"status": NA, "reason": f"{type(exc).__name__}: {exc}"}
            continue
        if jf.exists():
            try:
                results[name] = {"status": "ok", "json": json.loads(jf.read_text()),
                                 "json_file": str(jf)}
                continue
            except Exception as exc:                  # noqa: BLE001
                results[name] = {"status": NA,
                                 "reason": f"JSON 을 읽지 못함: {exc}",
                                 "json_file": str(jf)}
                continue
        # JSON 이 안 나왔다. --json 미지원 판일 수도, 참조 분포나 monomer
        # library 가 없을 수도 있다. clashscore 만은 출력이 숫자 하나라 글로 읽어도
        # 위험이 낮으므로 거기까지만 물러선다. 나머지는 미평가로 둔다 —
        # 검증하지 못한 파서를 넣는 것보다 모른다고 말하는 편이 낫다.
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if name == "clashscore":
            import re as _re
            m = _re.search(r"clashscore\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", text, _re.I)
            if m:
                results[name] = {"status": "ok", "text_parsed": True,
                                 "clashscore": float(m.group(1)),
                                 "stdout_tail": text.strip()[-400:]}
                continue
        tail = (text.strip().splitlines() or [""])[-1]
        results[name] = {"status": NA, "returncode": proc.returncode,
                         "exe": exe, "reason": tail[:300],
                         "stdout_tail": text.strip()[-600:]}
    return results


# ------------------------------------------------------------------ 판정
def judge(result: Dict[str, Any], *, require: Any = "all") -> Dict[str, Any]:
    """설정의 ``validation.require_posebusters`` 를 실제로 적용한다.

    require:
        "all"   전 항목 통과해야 한다 (기본)
        "none"  보고만 하고 막지 않는다
        [...]   지정한 항목만 필수

    미평가 항목은 통과로 세지 않는다. 'all' 에서 미평가가 있으면 그 포즈는
    통과가 아니라 ``incomplete`` 이며, 무엇이 미평가인지 함께 돌려준다.
    """
    per_pose = result.get("poses") or [result]
    verdicts = []
    for p in per_pose:
        checks: Dict[str, str] = p["checks"]
        if require == "none":
            v = "reported_only"
            blocking: List[str] = []
        else:
            required = list(checks) if require == "all" else [c for c in checks if c in require]
            missing = [c for c in (require if isinstance(require, (list, tuple)) else [])
                       if c not in checks]
            blocking = [c for c in required if checks[c] == FAIL]
            unmeasured = [c for c in required if checks[c] == NA]
            if blocking:
                v = "fail"
            elif unmeasured or missing:
                v = "incomplete"
            else:
                v = "pass"
            p = {**p, "unmeasured_required": unmeasured, "unknown_required": missing}
        verdicts.append({**p, "verdict": v, "blocking": blocking})

    overall = ("pass" if all(v["verdict"] == "pass" for v in verdicts)
               else "reported_only" if all(v["verdict"] == "reported_only" for v in verdicts)
               else "fail" if any(v["verdict"] == "fail" for v in verdicts)
               else "incomplete")
    return {**result, "require": require, "verdict": overall,
            "poses": verdicts if result.get("poses") else None,
            "per_pose": verdicts}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="포즈 타당성 검사 (PoseBusters / 펩타이드 기하)")
    p.add_argument("--ligand-sdf", type=Path, help="소분자 포즈 (SDF 권장)")
    p.add_argument("--receptor", type=Path, help="수용체 PDB (소분자일 때)")
    p.add_argument("--reference", type=Path, default=None,
                   help="같은 리간드의 실험 구조 SDF — 주면 redock 구성(RMSD 항목 추가)")
    p.add_argument("--complex", type=Path, help="펩타이드 복합체 PDB")
    p.add_argument("--peptide-chain", help="펩타이드 체인 (복합체일 때)")
    p.add_argument("--ligand-resname", default=None,
                   help="소분자 복합체에서 리간드를 갈라낼 resname")
    p.add_argument("--engine", default="auto", choices=("auto", "molprobity", "builtin"),
                   help="펩타이드 기하 검사 엔진. auto 는 MolProbity 가 있으면 쓰고 "
                        "없으면 내장 근사로 물러서며, 어느 쪽인지 결과에 남긴다")
    p.add_argument("--require", default="all", help='"all" | "none" | 쉼표로 구분한 항목')
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fail-on-invalid", action="store_true",
                   help="게이트용 종료코드: fail 이면 1, incomplete 이면 3, 통과면 0. "
                        "호출자가 둘을 구분해야 한다 — 'fail' 은 검사가 아니라고 말한 것이고 "
                        "'incomplete' 는 모르는 것이다")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if a.ligand_sdf and a.complex:
        p.error("--ligand-sdf 와 --complex 는 함께 쓸 수 없습니다")
    if a.ligand_sdf:
        if not a.receptor:
            p.error("--ligand-sdf 에는 --receptor 가 필요합니다")
        res = evaluate_small_molecule(a.ligand_sdf, a.receptor, reference=a.reference)
    elif a.complex and a.peptide_chain:
        res = evaluate_peptide(a.complex, a.peptide_chain, engine=a.engine)
    elif a.complex:
        if not a.ligand_resname:
            p.error("--complex 에는 --peptide-chain (펩타이드) 또는 "
                    "--ligand-resname (소분자) 가 필요합니다")
        work = a.output.parent / f"{a.output.stem}_split"
        lig_sdf, rec_pdb, n_lig, n_rec = split_complex(
            a.complex, a.ligand_resname, work)
        res = evaluate_small_molecule(lig_sdf, rec_pdb, reference=a.reference)
        res["split_from_complex"] = {
            "complex": str(a.complex), "ligand_resname": a.ligand_resname,
            "n_ligand_atoms": n_lig, "n_receptor_atoms": n_rec}
        res.setdefault("notes", []).append(
            "복합체 PDB 에서 갈라낸 리간드입니다. 결합 차수는 RDKit 추정이므로 "
            "도킹이 낸 SDF 가 있으면 --ligand-sdf 로 주는 편이 정확합니다")
    else:
        p.error("--ligand-sdf 또는 --complex 중 하나가 필요합니다")

    require: Any = a.require
    if require not in ("all", "none"):
        require = [s.strip() for s in require.split(",") if s.strip()]
    out = judge(res, require=require)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    for note in res.get("notes", []):
        logger.warning("%s", note)
    for v in out["per_pose"]:
        tag = f"포즈 {v['index']}" if "index" in v else "포즈"
        logger.info("%s: %s (통과 %d / 실패 %d / 미평가 %d)", tag, v["verdict"],
                    v["n_pass"], v["n_fail"], v["n_not_evaluated"])
        if v["blocking"]:
            logger.warning("  실패 항목: %s", ", ".join(v["blocking"]))
        if v.get("unmeasured_required"):
            logger.warning("  미평가(통과로 세지 않음): %s",
                           ", ".join(v["unmeasured_required"]))
    logger.info("전체 판정: %s  ->  %s", out["verdict"], a.output)
    if not a.fail_on_invalid:
        return 0
    # 1 과 3 을 가른다. 떨어뜨릴 근거가 있는 것과 판정을 못 한 것은 다르다.
    return {"fail": 1, "incomplete": 3}.get(out["verdict"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
