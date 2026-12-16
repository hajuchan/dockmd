"""수용체로 겹친 뒤 제자리에서 RMSD 를 재는 단 하나의 구현.

`pose_select` 와 `cofold` 가 같은 일을 각자 구현하면 회전 규약을 한쪽에서만
틀리고, 겹침이 전혀 되지 않은 채로 그럴듯한 숫자가 나온다. 실제로 한 번
그렇게 틀렸으므로(적용을 ``@ R`` 로 했다) 여기 한 곳에만 둔다.
"""
from __future__ import annotations

from typing import Dict, Hashable, NamedTuple, Optional, Tuple

import numpy as np

__all__ = ["kabsch", "superpose_rmsd", "inplace_rmsd", "InPlace", "NotComparable"]


class NotComparable(Exception):
    """두 구조에 공통 원자가 모자라 비교 자체가 불가능할 때."""


def kabsch(mobile: np.ndarray, reference: np.ndarray):
    """`mobile` 을 `reference` 에 가장 잘 포개는 회전과 두 중심.

    적용 규약은 틀리기 쉬우므로 못박아 둔다::

        aligned = (points - mobile_centroid) @ R.T + reference_centroid

    ``R`` 이 아니라 ``R.T`` 다. ``R`` 을 쓰면 겹침이 전혀 되지 않으면서도
    그럴듯한 숫자가 나오므로, 아래 함수들이 맞춤 품질을 되재어 확인한다.
    """
    mobile = np.asarray(mobile, dtype=float)
    reference = np.asarray(reference, dtype=float)
    mc = mobile.mean(axis=0)
    rc = reference.mean(axis=0)
    H = (mobile - mc).T @ (reference - rc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, mc, rc


def apply_transform(points: np.ndarray, R: np.ndarray,
                    mc: np.ndarray, rc: np.ndarray) -> np.ndarray:
    """`kabsch` 가 돌려준 변환을 규약대로 적용한다."""
    return (np.asarray(points, dtype=float) - mc) @ R.T + rc


def _matched(a: Dict[Hashable, np.ndarray], b: Dict[Hashable, np.ndarray]):
    """두 좌표 사전에서 같은 키끼리만, 정해진 순서로 뽑는다.

    인덱스 순서로 앞에서부터 짝지으면 잔기 수가 하나만 달라도 사슬 전체가
    한 칸씩 밀려 무관한 원자끼리 짝지어진다.
    """
    shared = sorted(set(a) & set(b), key=repr)
    if not shared:
        return shared, np.empty((0, 3)), np.empty((0, 3))
    return (shared,
            np.array([a[k] for k in shared], dtype=float),
            np.array([b[k] for k in shared], dtype=float))


def superpose_rmsd(a: Dict[Hashable, np.ndarray], b: Dict[Hashable, np.ndarray],
                   *, min_atoms: int = 20) -> Tuple[float, int]:
    """공통 키로 짝지어 겹친 뒤의 RMSD 와 사용한 원자 수.

    겹침 자체의 RMSD 이므로 골격 비교에 쓴다.
    """
    shared, ref, mob = _matched(a, b)
    if len(shared) < min_atoms:
        raise NotComparable(f"공통 원자 {len(shared)}개 (최소 {min_atoms})")
    R, mc, rc = kabsch(mob, ref)
    moved = apply_transform(mob, R, mc, rc)
    return float(np.sqrt(((moved - ref) ** 2).sum(axis=1).mean())), len(shared)


def inplace_rmsd(frame_a: Dict[Hashable, np.ndarray],
                 frame_b: Dict[Hashable, np.ndarray],
                 target_a: Dict[Hashable, np.ndarray],
                 target_b: Dict[Hashable, np.ndarray],
                 *, min_frame_atoms: int = 20, min_target_atoms: int = 3,
                 poor_fit_warn: float = 5.0) -> "InPlace":
    """`frame` 으로 겹친 뒤 `target` 을 제자리에서 비교한다.

    수용체(frame)를 포갠 좌표계에서 리간드·펩타이드(target)가 같은 자리에
    놓였는지 보는 것이므로, target 을 그 자체로 겹쳐서 재는 형태 비교와 다르다.

    맞춤 오차(fit)를 값으로 돌려주므로 호출자가 기록하고 스스로 판단할 수 있다.
    참고로 회전 규약을 뒤집으면 fit 은 15 Å 수준으로 튀고, 골격이 1.3 배
    늘어난 정도는 3.4 Å 에 그친다. 즉 기본 임계값 5 Å 은 규약 사고를 잡되
    골격의 실제 차이를 과잉 경고하지 않는 선이다.
    """
    shared_f, ref_f, mob_f = _matched(frame_a, frame_b)
    if len(shared_f) < min_frame_atoms:
        raise NotComparable(f"공통 frame 원자 {len(shared_f)}개 (최소 {min_frame_atoms})")
    shared_t, ref_t, mob_t = _matched(target_a, target_b)
    if len(shared_t) < min_target_atoms:
        raise NotComparable(f"공통 target 원자 {len(shared_t)}개 (최소 {min_target_atoms})")

    R, mc, rc = kabsch(mob_f, ref_f)
    # 맞춤 품질을 되잰다. 규약을 뒤집으면 여기서 드러난다.
    fit = float(np.sqrt(((apply_transform(mob_f, R, mc, rc) - ref_f) ** 2).sum(axis=1).mean()))
    warn = None
    if fit > poor_fit_warn:
        warn = (f"frame 겹침이 {fit:.2f} Å ({len(shared_f)} 원자) — "
                f"골격이 서로 다르므로 제자리 RMSD 를 신뢰할 수 없음")

    moved_t = apply_transform(mob_t, R, mc, rc)
    rmsd = float(np.sqrt(((moved_t - ref_t) ** 2).sum(axis=1).mean()))
    return InPlace(rmsd, fit, len(shared_f), len(shared_t), warn)


class InPlace(NamedTuple):
    """`inplace_rmsd` 의 결과."""
    rmsd: float          # frame 으로 겹친 뒤 target 의 제자리 RMSD
    frame_fit: float     # frame 끼리의 겹침 오차. 크면 rmsd 를 믿을 수 없다
    n_frame: int
    n_target: int
    warning: Optional[str]
