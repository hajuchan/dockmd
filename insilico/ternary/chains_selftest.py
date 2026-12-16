#!/usr/bin/env python3
"""체인 식별 가드가 실제로 발화함을 증명한다.

``fep/strip/strip_chains_selftest.py`` 와 같은 취지. 발화를 보이지 못한 가드는 가드가
아니므로, 모든 거부 분기를 여기서 한 번씩 실제로 터뜨린다. MDAnalysis 없이 돌도록
쓰는 API 만 흉내 내는 모조 Universe 를 쓴다 — 가드의 논리를 시험하는 것이지
MDAnalysis 를 시험하는 것이 아니다.

    python -m insilico.ternary.chains_selftest
"""
from __future__ import annotations

import sys

from insilico.receptor import Receptor, ChainSpec
from insilico.ternary import chains as C


# ----------------------------------------------------------------- 모조 객체
class _Res:
    def __init__(self, resid, resname, n_atoms=8):
        self.resid, self.resname = resid, resname
        self.atoms = [object()] * n_atoms


class _AG:
    """원자그룹. resid->resname 으로 정의하고 select_atoms 를 흉내 낸다."""
    def __init__(self, segid, residues, n_atoms=None):
        self._segid = segid
        self._res = list(residues)
        self._n = n_atoms if n_atoms is not None else sum(len(r.atoms) for r in self._res)

    def __len__(self):
        return self._n

    @property
    def n_residues(self):
        return len(self._res)

    @property
    def residues(self):
        class _Rs(list):
            @property
            def resnames(self):
                return [r.resname for r in self]
        return _Rs(self._res)

    @property
    def segments(self):
        return [type("S", (), {"segid": self._segid})()]

    def select_atoms(self, sel):
        if sel == "protein":
            return self
        parts = sel.split()
        if parts[0] == "resid" and "name" in sel and sel.endswith("CA"):
            want = int(parts[1])
            hit = [r for r in self._res if r.resid == want]
            return _AG(self._segid, hit, n_atoms=len(hit))
        raise AssertionError(f"모조 객체가 모르는 선택: {sel}")


class _Seg:
    def __init__(self, segid, residues, n_atoms=None):
        self.segid = segid
        self.atoms = _AG(segid, residues, n_atoms)


class _U:
    def __init__(self, *segs):
        self.segments = list(segs)


def _receptor_seg(segid="PROA", resid=124, resname="ARG", n_atoms=5137):
    return _Seg(segid, [_Res(resid, resname), _Res(86, "ASP"), _Res(310, "TYR")], n_atoms)


def _plain_seg(segid, n_atoms, resid=900, resname="GLY"):
    return _Seg(segid, [_Res(resid, resname)], n_atoms)


def _or51e2(**chains) -> Receptor:
    return Receptor(name="OR51E2", sequence="RDYY",
                    bw={124: "3.50x50", 86: "2.50x50", 310: "7.53x53", 219: "5.58x58"},
                    chains=chains)


# ----------------------------------------------------------------- 검사
def _expect_raise(label, fn):
    try:
        fn()
    except RuntimeError as e:
        print(f"  OK   {label}\n         -> {str(e).splitlines()[0][:110]}")
        return 1
    except Exception as e:                               # noqa: BLE001
        print(f"  FAIL {label}: RuntimeError 가 아니라 {type(e).__name__}: {e}")
        return 0
    print(f"  FAIL {label}: 예외가 나지 않았습니다 — 가드가 발화하지 않습니다")
    return 0


def main() -> int:
    ok = total = 0

    print("[가드가 발화하는가]")
    for label, fn in [
        ("수용체 0개 (앵커 자리에 보존 잔기 없음)",
         lambda: C.find_receptor(_U(_plain_seg("PROA", 5137)), _or51e2())),
        ("수용체 2개 (동종이량체 — 첫 번째를 조용히 집으면 안 됨)",
         lambda: C.find_receptor(_U(_receptor_seg("PROA"), _receptor_seg("PROC")), _or51e2())),
        ("선언된 segid 가 계에 없음",
         lambda: C.resolve_roles(_U(_receptor_seg(), _plain_seg("OTHER", 6204)),
                                 _or51e2(g_alpha=ChainSpec("g_alpha", segid="seg_1_PROB")))),
        ("Gα 로 선언된 체인이 수용체 앵커에도 답함",
         lambda: C.resolve_roles(_U(_receptor_seg(), _receptor_seg("seg_1_PROB", n_atoms=6204)),
                                 _or51e2(g_alpha=ChainSpec("g_alpha", segid="seg_1_PROB")))),
        ("Gα 원자수 불일치 (다른 부모)",
         lambda: C.resolve_roles(_U(_receptor_seg(), _plain_seg("seg_1_PROB", 5999)),
                                 _or51e2(g_alpha=ChainSpec("g_alpha", segid="seg_1_PROB",
                                                           n_protein_atoms=6204)))),
        ("선언되지 않은 단백질 체인이 남음",
         lambda: C.resolve_roles(_U(_receptor_seg(), _plain_seg("seg_1_PROB", 6204),
                                    _plain_seg("PROD", 1234)),
                                 _or51e2(g_alpha=ChainSpec("g_alpha", segid="seg_1_PROB")))),
        ("역할은 선언됐는데 segid 가 비어 있음",
         lambda: C.resolve_roles(_U(_receptor_seg(), _plain_seg("seg_1_PROB", 6204)),
                                 _or51e2(g_alpha=ChainSpec("g_alpha")))),
        ("지질 잔기 원자수 불균일 (쪼개진 지질)",
         lambda: C.atoms_per_residue(_AG("MEMB", [_Res(1, "POPC", 134), _Res(2, "POPC", 130)]),
                                     "POPC")),
    ]:
        total += 1
        ok += _expect_raise(label, fn)

    print("\n[정상 경로]")
    total += 1
    r = _or51e2(g_alpha=ChainSpec("g_alpha", segid="seg_1_PROB", n_protein_atoms=6204))
    rc = C.resolve_roles(_U(_receptor_seg(), _plain_seg("seg_1_PROB", 6204)), r)
    if rc.roles == ["g_alpha", "receptor"] and rc.counts["g_alpha"] == 6204 \
            and rc.anchor == (124, "ARG") and rc.segids["receptor"] == "PROA":
        print(f"  OK   2체인 Golf 결합 부모 — {rc.segids}, 앵커 {rc.anchor}")
        ok += 1
    else:
        print(f"  FAIL 2체인 정상 경로: {rc.roles} {rc.counts} {rc.anchor}")

    total += 1
    r4 = _or51e2(g_alpha=ChainSpec("g_alpha", segid="PROB", n_protein_atoms=6204),
                 g_beta=ChainSpec("g_beta", segid="PROC", n_protein_atoms=2700),
                 g_gamma=ChainSpec("g_gamma", segid="PROD", n_protein_atoms=540),
                 nanobody=ChainSpec("nanobody", segid="PROE", n_protein_atoms=1800))
    u4 = _U(_receptor_seg(), _plain_seg("PROB", 6204), _plain_seg("PROC", 2700),
            _plain_seg("PROD", 540), _plain_seg("PROE", 1800))
    rc4 = C.resolve_roles(u4, r4)
    if rc4.roles == ["g_alpha", "g_beta", "g_gamma", "nanobody", "receptor"]:
        print(f"  OK   5체인 Gαβγ+나노바디 — 원본이 거부하던 구성: {rc4.roles}")
        ok += 1
    else:
        print(f"  FAIL 5체인: {rc4.roles}")

    total += 1
    r_rec = _or51e2(g_alpha=ChainSpec("g_alpha", segid="seg_1_PROB"))
    C.resolve_roles(_U(_receptor_seg(), _plain_seg("seg_1_PROB", 6204)), r_rec, record=True)
    if r_rec.chains["g_alpha"].n_protein_atoms == 6204:
        print("  OK   record=True 가 부모에서 원자수를 기록 (이후 실행의 단언 근거)")
        ok += 1
    else:
        print(f"  FAIL record: {r_rec.chains['g_alpha'].n_protein_atoms}")

    total += 1
    n_res, n_per = C.atoms_per_residue(
        _AG("MEMB", [_Res(i, "POPC", 134) for i in range(1, 201)]), "POPC")
    if (n_res, n_per) == (200, 134):
        print("  OK   균일한 지질 -> 200잔기 x 134원자 (하드코딩 없이 유도)")
        ok += 1
    else:
        print(f"  FAIL atoms_per_residue: {n_res} x {n_per}")

    print(f"\n{ok}/{total} 통과")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
