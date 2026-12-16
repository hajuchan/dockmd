#!/usr/bin/env python3
"""Shared TM6 rigid-body geometry kernel (extracted 2026-09-10).

WHY THIS FILE EXISTS.  tm6_rotation.py computes TM6 twist / tilt / per-residue Ca displacement
inline inside a driver loop that, on import, immediately opens the 25 five-arm production
trajectories.  The umbrella-sampling conditional analysis needs THE SAME math on a different
frame source, so the arithmetic is lifted here VERBATIM (character-for-character from the
tm6_rotation.py loop) and tm6_rotation.py now calls it.  No number changes: verified by
tm6_geometry_selftest() which re-runs the original inline expression on random input and
asserts bit-identical output.

Method (Choi 2023 reproduction, unchanged):
  * superpose on the TM core with TM6 EXCLUDED, so TM6 motion is measured relative to the rest
    of the bundle instead of being absorbed into the fit;
  * twist = component of the reference->frame rotation vector along the reference TM6 helix axis;
  * tilt  = the perpendicular component;
  * disp  = per-residue Ca displacement vs the reference (a pivot = a minimum in this profile).
"""
import numpy as np
from MDAnalysis.analysis import align


def helix_axis(P):
    """First principal axis of a helix's Ca coordinates, **SIGN-PINNED to EC -> IC**.

    PATCH 2026-11-03 — 부호 고정.  이전 구현은 `np.linalg.svd(...)[2][0]` 를 그대로 반환했고
    SVD 특이벡터의 부호는 임의다(±v 가 모두 유효; LAPACK 이 입력에 따라 하나를 고른다).
    실증: 잡음 0.25 A 로만 다른 참조 12 개 중 **4 개**에서 축 부호가 뒤집히고, 축을 뒤집으면
    같은 프레임의 twist 가 정확히 부호만 반대가 된다(+3.8677 -> -3.8677).
    그 결과 같은 (아암, 복제) 20 쌍에서 두 산출물이 **Spearman rho = -0.850** 으로 역상관했다
    (`twist_pmGolf_raw.json` +10.8~+34.1 deg vs `gate_cv_perrep.csv` -19.4~-6.6 deg).

    규약은 **새로 만들지 않고** 프로젝트가 이미 쓰던 것을 그대로 가져온다 —
    `stage1_drivability/exp_reference.signed_axis` 의 **EC -> IC** (6.60 -> 6.35).
    그 함수는 `a * np.sign(np.dot(a, tm6_xyz[0] - tm6_xyz[-1]))` 이고, 여기서 같은 식을 적용하므로
    `signed_axis` 는 **멱등(no-op) 래퍼가 되어 동작이 바뀌지 않는다**.

    ⚠ 이전에 커널을 안 건드린 이유는 "published numbers must not move" (ma_tm6_rotation.py:19)
      였다.  이 패치는 그 결정을 **의도적으로 뒤집는다**: `helix_axis` 를 직접 부르던 3 개
      호출부(tm6_rotation.py:85 · us_conditional.py:107 · ahd_tm6tip_lag.py:90-91)가
      `signed_axis` 를 우회하고 있어 **비교 불가능한 부호**로 산출돼 왔다.
    ⚠ **부호 있는 twist 를 쓰는 기존 산출물은 부호가 뒤집힐 수 있다.**  부호-불변량
      (SD / 폭비 / |Δ| / 거리)은 바뀌지 않는다.  P[0] 이 IC 쪽, P[-1] 이 EC 쪽이라는
      **원자 순서 가정**은 호출부 책임이며, 어긴 경우 부호가 뒤집힌다(이전엔 임의였다).
    """
    c = P - P.mean(0)
    a = np.linalg.svd(c, full_matrices=False)[2][0]
    ec_to_ic = np.asarray(P)[0] - np.asarray(P)[-1]          # 첫 BW = IC(6.35), 마지막 = EC(6.60)
    d = float(np.dot(a, ec_to_ic))
    return a * (1.0 if d >= 0.0 else -1.0)


def tm6_frame_metrics(core_pos, tm6_pos, ref):
    """(twist_deg, tilt_deg, per_residue_disp_A, aligned_TM6_coords) for one frame.

    `ref` = dict(core=<mean-centred core CA of the reference>, tm6=<reference TM6 CA in that
    same centred frame>, axis=helix_axis(ref['tm6'])).  Atom ORDER must match between frame and
    reference; the caller is responsible for that (see us_conditional.py for the cross-arm
    residue-matched selections).
    """
    cmv = core_pos.mean(0)
    cm = core_pos - cmv
    R, _ = align.rotation_matrix(cm, ref['core'])
    T = (tm6_pos - cmv) @ R.T
    Rt, _ = align.rotation_matrix(T - T.mean(0), ref['tm6'] - ref['tm6'].mean(0))
    ang = np.arccos(np.clip((np.trace(Rt) - 1) / 2, -1, 1))
    if ang > 1e-9:
        ax = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]]) / (2 * np.sin(ang))
    else:
        ax = ref['axis']
    v = np.degrees(ang) * ax
    tw = float(np.dot(v, ref['axis']))
    ti = float(np.linalg.norm(v - np.dot(v, ref['axis']) * ref['axis']))
    disp = np.linalg.norm(T - ref['tm6'], axis=1)
    return tw, ti, disp, T


def tm6_geometry_selftest(seed=0, n_core=200, n_tm6=30):
    """Assert the extracted kernel reproduces the original inline expression exactly."""
    rng = np.random.default_rng(seed)
    refcore = rng.normal(size=(n_core, 3)) * 10.0; refcore -= refcore.mean(0)
    reftm6 = rng.normal(size=(n_tm6, 3)) * 5.0
    ref = dict(core=refcore, tm6=reftm6, axis=helix_axis(reftm6))
    core_pos = refcore + rng.normal(size=(n_core, 3)) * 0.3 + np.array([3., -2., 1.])
    tm6_pos = reftm6 + rng.normal(size=(n_tm6, 3)) * 0.4 + np.array([3., -2., 1.])
    # ---- original inline block, copied from tm6_rotation.py ----
    cm = core_pos - core_pos.mean(0)
    R, _ = align.rotation_matrix(cm, ref['core'])
    T = (tm6_pos - core_pos.mean(0)) @ R.T
    Rt, _ = align.rotation_matrix(T - T.mean(0), ref['tm6'] - ref['tm6'].mean(0))
    ang = np.arccos(np.clip((np.trace(Rt) - 1) / 2, -1, 1))
    if ang > 1e-9:
        ax = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]]) / (2 * np.sin(ang))
    else:
        ax = ref['axis']
    v = np.degrees(ang) * ax
    tw0 = float(np.dot(v, ref['axis']))
    ti0 = float(np.linalg.norm(v - np.dot(v, ref['axis']) * ref['axis']))
    disp0 = np.linalg.norm(T - ref['tm6'], axis=1)
    # ---- extracted kernel ----
    tw1, ti1, disp1, T1 = tm6_frame_metrics(core_pos, tm6_pos, ref)
    assert tw0 == tw1 and ti0 == ti1, (tw0, tw1, ti0, ti1)
    assert np.array_equal(disp0, disp1) and np.array_equal(T, T1)
    return dict(twist=tw1, tilt=ti1, disp_mean=float(disp1.mean()), identical=True)


if __name__ == '__main__':
    print('tm6_geometry selftest:', tm6_geometry_selftest())
