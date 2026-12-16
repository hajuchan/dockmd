"""YAML 설정 로딩 + CLI 오버라이드.

사용:
    from insilico.config import load
    cfg = load("config/example.yaml", overrides=["poses.n_md=5", "md.prod_ns=500"])
    cfg["poses"]["n_md"]  # -> 5
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Iterable

import yaml

logger = logging.getLogger(__name__)

#: 함께 접을 수 있는 파트너 역할. receptor.py 의 ROLES 와 같은 이름을 쓴다.
COMPLEX_ROLES = ("g_alpha", "g_beta", "g_gamma", "nanobody", "mini_gas")

#: 프리셋 모음. 설정 파일과 같은 디렉터리의 complexes.yaml 을 먼저 본다.
PRESET_FILENAME = "complexes.yaml"


def load_presets(config_path=None) -> dict:
    """complexes.yaml 을 읽는다. 없으면 빈 dict."""
    import yaml
    cands = []
    if config_path:
        cands.append(Path(config_path).parent / PRESET_FILENAME)
    cands.append(Path(__file__).resolve().parent.parent / "config" / PRESET_FILENAME)
    for c in cands:
        if c.exists():
            return yaml.safe_load(c.read_text(encoding="utf-8")) or {}
    return {}


def apply_preset(cfg: dict, config_path=None) -> dict:
    """complex.preset 을 partners 로 펼친다. 직접 적은 partners 가 우선한다."""
    cx = cfg.setdefault("complex", {})
    cx.setdefault("partners", {})
    name = cx.get("preset")
    # OR 이면 golf 를 기본으로 (명시적으로 none 을 적으면 적용하지 않는다)
    if name is None and str(cfg.get("target", {}).get("kind", "")).lower() in (
            "or", "olfactory_receptor", "odorant_receptor"):
        name = "golf"
        cx["preset"] = name
        logger.info("target.kind 가 OR 이므로 complex.preset=golf 를 적용합니다")
    if not name or str(name).lower() == "none":
        return cfg
    presets = load_presets(config_path)
    if name not in presets:
        raise ValueError(
            f"complex.preset '{name}' 을 complexes.yaml 에서 찾을 수 없습니다 "
            f"(있는 프리셋: {sorted(presets) or '없음'})")
    block = presets[name] or {}
    for role, seq in (block.get("partners") or {}).items():
        if role not in cx["partners"] or not cx["partners"].get(role):
            if seq and str(seq).strip():
                cx["partners"][role] = seq
    filled = [r for r, v in cx["partners"].items() if v and str(v).strip()]
    if not filled:
        raise ValueError(
            f"프리셋 '{name}' 의 서열이 비어 있습니다. config/complexes.yaml 의 "
            f"'{name}' 블록에 UniProt 서열을 붙여 넣으십시오 "
            f"(역할: {', '.join((block.get('partners') or {}).keys())})")
    return cfg


_DEFAULTS: dict[str, Any] = {
    "poses": {"per_model": 5, "n_cofold": 16, "n_refine": 5, "n_md": 3, "n_fep": 2, "cluster_rmsd": 2.0},
    "validation": {"pose_rmsd_cutoff": 2.0, "require_posebusters": "all",
                   # auto: MolProbity 가 PATH 에 있으면 쓰고 없으면 내장 근사.
                   # 어느 쪽으로 판정했는지는 늘 결과에 남는다.
                   "molprobity_engine": "auto",
                   "pocket_definition": "orthosteric",
                   # 실험 구조가 있을 때의 기준. vs_experimental.DEFAULTS 와 같은 이름.
                   "exp_cutoffs": {"backbone_rmsd": 3.0, "binding_site_rmsd": 2.5,
                                   "ligand_rmsd": 2.0, "sequence_identity": 95.0}},
    "md": {"lipid": "POPC", "forcefield": "charmm36", "equil_ns": 100,
           "prod_ns": 200, "apo_equil_ns": 200},
    "fep": {"route": "pmx_protein", "repeats": 5, "n_transitions": 150,
            "transition_ps": 80},
    "cofold": {"include_ligand": False},
    # 깔때기의 어느 단을 켤지. 비워 두면 리간드 종류에 따라 기본값이 적용된다
    # (소분자: 충돌 해소 + 재채점. 예측 포켓에서는 충돌 해소가 문헌상 가장 근거가 두텁다).
    "stages": {"enable": None},
    "docking": {"exe": "smina", "n_poses": 10, "n_conformers": 8, "box": 22.0,
                "exhaustiveness": 16, "scoring": None, "cpu": None,
                "center": None, "pocket_bw": [],
                # cofold: 예측 골격 앙상블에 도킹 (기본)
                # experimental: 실험 구조를 수용체로 쓰고, 거기 결합해 있던
                #   리간드를 strip_resname 으로 떼어낸다 = 교차 도킹
                "receptor_source": "cofold", "strip_resname": None,
                "reference_resname": None},
    "complex": {"preset": None, "partners": {}},
    # 3단계 — 문헌에서 정한 기본값. 근거는 각 모듈 docstring 에 있다.
    "mmgbsa": {"receptor_group": 1, "ligand_group": 13, "index": None,
               "topology": None, "emem": 7.0, "intdiel": 1.0, "salt": 0.15,
               "interval": 1, "no_membrane": False, "entropy": False,
               "print_res": "within 5", "np": 1},
    "trajectory": {"contact_cutoff": 4.0, "stride": 1},
    "rrcs": {"threshold": 0.2, "reference": None, "chain": None,
             "d_full": None, "d_zero": None, "contact_score_verified": False},
    "mutations": {"notation": "bw", "list": [], "charge_changing": "auto",
                  "route": "both"},
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def _apply_override(cfg: dict, expr: str) -> None:
    """'a.b.c=value' 형태를 적용한다."""
    if "=" not in expr:
        raise ValueError(f"오버라이드 형식이 'key.path=value' 가 아닙니다: {expr!r}")
    path, _, raw = expr.partition("=")
    keys = path.strip().split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"'{path}' 경로가 설정 구조와 맞지 않습니다")
    node[keys[-1]] = _coerce(raw.strip())


def load(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    """설정 파일을 읽고 기본값과 병합한 뒤 CLI 오버라이드를 적용한다."""
    with open(path, encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    cfg = _deep_merge(_DEFAULTS, user)
    for expr in overrides or []:
        _apply_override(cfg, expr)
    apply_preset(cfg, path)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    """실행 전에 치명적인 설정 오류만 잡는다."""
    import logging as _lg
    _d = cfg.get("docking", {}) or {}
    if str(_d.get("receptor_source", "cofold")) == "experimental":
        _lg.getLogger(__name__).warning(
            "docking.receptor_source=experimental 이므로 수용체는 실험 구조 하나입니다. "
            "cofold 포즈 앙상블은 수용체로 쓰이지 않으므로, 포즈마다 같은 도킹이 반복됩니다 — "
            "--structure 로 단일 구조를 주거나 --from dock 으로 한 번만 도는 편이 낫습니다. "
            "또 곁사슬이 원래 리간드 모양으로 굳어 있는 교차 도킹이므로 "
            "pose_check 의 충돌 항목이 주된 판별 수단입니다")
    lig = cfg.get("ligand", {})
    ltype = lig.get("type")
    if ltype not in {"small_molecule", "peptide"}:
        raise ValueError("ligand.type 은 'small_molecule' 또는 'peptide' 여야 합니다")
    # 소분자는 cofold 에 넣지 않는 것이 기본이다 (Golf 가 포켓을 열어 두고, 포즈는
    # 도킹이 만든다). 그래도 도킹·FEP 에는 SMILES 가 필요하므로, 없으면 경고만 한다.
    if ltype == "small_molecule" and not lig.get("smiles"):
        logger.warning(
            "ligand.smiles 가 비어 있습니다 — 골격만 만드는 단계까지는 진행되지만 "
            "도킹(refine_redock)과 FEP 에는 SMILES 가 필요합니다")
    if cfg.get("cofold", {}).get("include_ligand") and ltype == "small_molecule" \
            and not lig.get("smiles"):
        raise ValueError(
            "cofold.include_ligand=true 인데 ligand.smiles 가 없습니다")
    if ltype == "peptide" and not lig.get("sequence"):
        raise ValueError("ligand.type=peptide 에는 ligand.sequence 가 필요합니다")

    p = cfg["poses"]
    chain = ["n_cofold", "n_refine", "n_md", "n_fep"]
    for a, b in zip(chain, chain[1:]):
        if p[a] < p[b]:
            raise ValueError(f"poses.{a}({p[a]}) 가 poses.{b}({p[b]}) 보다 작습니다 — 앙상블은 단계마다 줄어야 합니다")

    exp = cfg.get("target", {}).get("experimental_structure")
    if exp and not Path(str(exp)).exists():
        raise ValueError(
            f"target.experimental_structure 파일이 없습니다: {exp} — "
            "실험 구조가 없으시면 이 항목을 비워 두십시오 (앙상블 분산으로 평가합니다)")

    cx = cfg.get("complex", {}) or {}
    partners = cx.get("partners") or {}
    if cx.get("preset") and not isinstance(cx["preset"], str):
        raise ValueError("complex.preset 은 프리셋 이름(문자열)이어야 합니다")
    unknown = sorted(set(partners) - set(COMPLEX_ROLES))
    if unknown:
        raise ValueError(
            f"complex.partners 에 알 수 없는 역할이 있습니다: {unknown} "
            f"(허용: {', '.join(COMPLEX_ROLES)}). 역할 이름은 receptor.json 의 "
            "chains 와 같아야 decompose 가 같은 이름으로 체인을 지목합니다")
    if partners.get("g_alpha") and partners.get("mini_gas"):
        raise ValueError(
            "g_alpha 와 mini_gas 가 둘 다 있습니다 — 어느 Gα 를 쓸지 모호합니다")
    for sub in ("g_beta", "g_gamma"):
        if partners.get(sub) and not partners.get("g_alpha"):
            raise ValueError(
                f"complex.partners.{sub} 가 있는데 g_alpha 가 없습니다 — "
                "이형삼량체가 불완전합니다")

    if cfg["mutations"]["notation"] == "bw" and cfg["mutations"]["list"] and not cfg["mutations"].get("chain"):
        raise ValueError("mutations.notation=bw 일 때는 mutations.chain 이 필요합니다 (pmx --keep_resid 요구사항)")
