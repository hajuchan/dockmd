#!/usr/bin/env python3
"""YAML 에 붙여 넣은 서열을 정리·검증하고 FASTA 로 쓴다.

왜 정리가 필요한가
------------------
UniProt 웹에서 복사한 서열에는 위치 번호, 공백, 줄바꿈이 섞여 들어온다.

    10         20         30
    MDSSHSTLVQ FLLLGLSHRP HLERILFVLV

그대로 cofold 에 넘기면 숫자가 아미노산으로 해석되거나(대부분 거부되지만) 길이가 틀어진다.
길이가 틀어지면 BW 번호 매기기가 어긋나고, 그러면 **변이가 엉뚱한 잔기에 들어가고 엉뚱한
체인이 삭제된다.** 조용히 틀리는 경로라서 입력 지점에서 막는다.

받아들이는 형태
---------------
    문자열          붙여 넣은 서열 (공백·숫자·소문자·FASTA 헤더 허용)
    경로            기존 .fasta / .fa / .seq 파일
둘을 구별하는 기준은 "파일로 존재하는가" 가 아니라 **아미노산처럼 보이는가** 다.
존재하지 않는 경로를 서열로 오해하면 쓰레기 FASTA 가 만들어지므로, 경로처럼 생겼는데
파일이 없으면 거부한다.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

#: 표준 20종 + 비표준 허용분. U=셀레노시스테인, O=피롤리신, X=미확정.
AA = set("ACDEFGHIKLMNPQRSTVWYUOX")
_STOP = "*"

#: 역할별로 선생님 기존 arm 에서 측정된 길이. 다르면 경고만 한다(거부하지 않음).
#: 출처: papers/or51e2_temporal/ahd_wobble_efficacy.py
#:   "All five Golf-bound arms carry FULL-LENGTH Ga (381 residues, segid seg_1_PROB)
#:    - not mini-G"
KNOWN_LENGTHS = {"g_alpha": (381, "기존 Golf arm 의 full-length Gα (mini-G 가 아님)")}

_PATHISH = re.compile(r"[/\\]|\.(fa|fasta|seq|txt)$", re.IGNORECASE)


class SequenceError(ValueError):
    """서열을 읽을 수 없거나 아미노산이 아닌 문자가 있을 때."""


def clean(raw: str, *, label: str = "sequence") -> str:
    """붙여 넣은 서열에서 아미노산만 남긴다. 읽을 수 없으면 예외."""
    if raw is None:
        raise SequenceError(f"{label}: 서열이 비어 있습니다")
    text = str(raw)
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith((">", ";"))]
    body = "".join(lines)
    body = re.sub(r"[\s0-9]", "", body)          # 공백·줄바꿈·위치 번호 제거
    body = body.rstrip(_STOP).upper()            # 끝의 종결 기호 제거
    if not body:
        raise SequenceError(
            f"{label}: 아미노산이 하나도 남지 않았습니다 — 붙여 넣은 내용을 확인하십시오")

    # 종결 기호를 먼저 본다. 아래 문자 검사에 맡기면 '아미노산이 아닌 문자' 로 뭉뚱그려져
    # "두 서열이 이어 붙었다" 는 실제 원인을 못 알려 준다.
    if _STOP in body:
        raise SequenceError(
            f"{label}: 서열 중간 (위치 {body.index(_STOP) + 1}) 에 종결 기호 '*' 가 "
            "있습니다 — 두 서열이 이어 붙은 것 같습니다")

    bad = sorted(set(body) - AA)
    if bad:
        where = {c: body.index(c) + 1 for c in bad[:5]}
        raise SequenceError(
            f"{label}: 아미노산이 아닌 문자가 있습니다 {bad[:5]} "
            f"(대략 위치 {where}). 표가 섞여 들어갔거나 다른 형식을 붙여 넣으셨을 수 있습니다")

    # 핵산 검사. A T G C U N 은 전부 아미노산 기호이기도 해서(Ala Thr Gly Cys ...)
    # 문자 검사만으로는 CDS 가 그대로 통과한다. 단백질이 이 여섯 글자만으로 30잔기
    # 넘게 이어질 확률은 사실상 없으므로 길이와 조합해 거른다.
    if len(body) > 30 and not (set(body) - set("ATGCUN")):
        raise SequenceError(
            f"{label}: 핵산 서열로 보입니다 (길이 {len(body)}, A/T/G/C/U/N 만 사용). "
            "단백질 아미노산 서열을 붙여 넣으십시오 — UniProt 의 Sequence 항목입니다")
    return body


def resolve(spec, *, label: str = "sequence") -> str:
    """문자열이든 경로든 받아서 정리된 서열 하나로."""
    if spec is None:
        raise SequenceError(f"{label}: 값이 없습니다")
    if isinstance(spec, Path) or (isinstance(spec, str) and _PATHISH.search(spec.strip())
                                  and "\n" not in spec.strip()):
        p = Path(str(spec).strip())
        if not p.exists():
            raise SequenceError(
                f"{label}: 경로처럼 보이는데 파일이 없습니다: {p}. "
                "서열을 직접 붙여 넣으시려면 경로 문자가 섞이지 않게 하십시오")
        return clean(p.read_text(encoding="utf-8"), label=f"{label} ({p.name})")
    return clean(spec, label=label)


def check_length(role: str, seq: str) -> None:
    exp = KNOWN_LENGTHS.get(role)
    if not exp:
        return
    n, why = exp
    if abs(len(seq) - n) > max(10, n // 20):
        logger.warning(
            "%s: 길이가 %d 잔기입니다. %s 는 %d 잔기였습니다 — "
            "다른 구성체(mini-G 등)를 붙여 넣으셨는지 확인하십시오",
            role, len(seq), why, n)


def write_fasta(seq: str, dest: Path, *, name: str = "seq", width: int = 60) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(seq[i:i + width] for i in range(0, len(seq), width))
    dest.write_text(f">{name}\n{body}\n", encoding="utf-8")
    return dest


def materialise(spec, dest: Path, *, role: str = "seq") -> tuple[Path, str]:
    """서열(문자열 또는 경로) -> FASTA 파일. (경로, 서열) 반환."""
    seq = resolve(spec, label=role)
    check_length(role, seq)
    return write_fasta(seq, dest, name=role), seq


# ---------------------------------------------------------------- SMILES
#: SMILES 에 나올 수 있는 문자. 유기 부분집합 + 고리 번호 + 입체 + 전하 + 괄호.
_SMILES_OK = set("BCNOPSFIHbcnops" "lrR" "0123456789" "()[]{}@+-=#$:/\\.*%")


def check_smiles(smiles: str, *, label: str = "ligand.smiles") -> str:
    """SMILES 를 싸게 점검한다. rdkit 이 있으면 실제로 파싱한다.

    cofold 는 몇 시간을 돌고 나서야 리간드 오류를 만날 수 있으므로, 명백한 것은
    입구에서 거른다. 여기서 통과한다고 화학적으로 타당하다는 뜻은 아니다.
    """
    s = str(smiles).strip()
    if not s:
        raise SequenceError(f"{label}: 비어 있습니다")
    if any(ch.isspace() for ch in s):
        raise SequenceError(
            f"{label}: 공백이 들어 있습니다 — SMILES 는 공백 없는 한 덩어리여야 합니다")
    bad = sorted(set(s) - _SMILES_OK)
    if bad:
        raise SequenceError(f"{label}: SMILES 에 쓰이지 않는 문자 {bad[:5]} 가 있습니다")
    for open_c, close_c in (("(", ")"), ("[", "]")):
        if s.count(open_c) != s.count(close_c):
            raise SequenceError(
                f"{label}: 괄호 '{open_c}{close_c}' 짝이 맞지 않습니다 "
                f"({s.count(open_c)} 대 {s.count(close_c)})")
    # 아미노산 서열을 SMILES 칸에 붙여 넣은 경우 (대문자만 20자 이상, 고리·결합 기호 없음)
    if len(s) > 20 and s.isalpha() and s.isupper() and not (set(s) - AA):
        raise SequenceError(
            f"{label}: 아미노산 서열로 보입니다 — 펩타이드라면 ligand.type 을 "
            "'peptide' 로 하고 ligand.sequence 에 넣으십시오")
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        if Chem.MolFromSmiles(s) is None:
            raise SequenceError(f"{label}: rdkit 이 파싱하지 못했습니다: {s}")
    except ImportError:
        logger.debug("rdkit 이 없어 SMILES 문자 점검만 했습니다")
    return s
