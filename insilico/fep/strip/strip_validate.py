#!/usr/bin/env python3
"""Acceptance validation for ONE stripped (Golf-free) arm build.   2026-09-14

★ WHY THIS FILE EXISTS AND WHY IT DOES NOT READ THE BUILD JSONs FOR ITS VERDICTS.
The repair phase's SIXTH DEFECT was a provenance JSON that reported
`"net_charge_after_neutralisation_e": 1.9e-05` for a box that was actually at -6 e.  A build
record is an assertion by the builder, not evidence.  Every check below is therefore re-derived
from the SHIPPED artefacts -- build/em.tpr (charges, masses, residue identities),
build/neutral.gro (composition, box) and build/index.ndx (groups) -- and the build JSON is read
only to CROSS-EXAMINE them: where the two disagree the check FAILS and both numbers are printed.

Checks (pre-equilibration; the membrane/production ones live in golffree_strip_membrane_qc.py):
  [1] net charge      |sum(q) over em.tpr| < 1e-4  AND agrees with neutralise.json
  [2] reconciliation  n(parent) - n(Ga) + 3*kept - 2*n_CLA_added == n(em.tpr), exactly
  [3] BW lookup       3.40/3.50/5.58/6.30/6.37/6.40/6.44/6.48/7.53 resolved BY LOOKUP,
                      resname asserted, and each must be a DIFFERENT resid
  [4] index.ndx       the three THERMOSTAT/COM-removal groups SOLU/MEMB/SOLV are contiguous,
                      disjoint, and tile every atom in the box.  ⚠ SCOPE CORRECTED 2026-09-14:
                      the first draft required EVERY group contiguous and so failed all six
                      C2/C4 builds on `POCKET` -- a 13-atom flat-bottom restraint group drawn
                      from 13 different pocket residues, which is non-contiguous BY DEFINITION
                      and is not a thermostat group.  Only the tiling groups carry the -6,204
                      index-shift hazard this check exists for.  The exemption is a WHITELIST
                      ({LIGGRP, POCKET}), so a new group appearing in a future index.ndx still
                      fails until someone classifies it.  LIGGRP is additionally required to be
                      exactly the LIG atoms and to sit inside SOLU, and an arm with no ligand
                      must carry neither pull group.
  [5] HMR             every SOLUTE hydrogen (protein, LIG, POPC, CHL1) is 3.024 amu, and water
                      hydrogens are 1.008.  ⚠ SCOPE CORRECTED 2026-09-14: the first draft
                      required 3.024 of EVERY hydrogen and so failed all nine builds on the
                      124,894-124,908 TIP3 hydrogens.  CHARMM-GUI does not repartition water --
                      TIP3 is rigid under SETTLE, there is no water hydrogen to slow down -- so
                      1.008 there is correct and 3.024 there would be the defect.  The check
                      that matters is the LIG one: the C7 arm carries 1.008 ligand hydrogens
                      while every other arm carries 3.024, a per-arm INTEGRATOR difference
                      masquerading as chemistry.  Measured here: LIG H = 3.024 in C2 and C4.
  [6] box             the build box must be BIT-IDENTICAL to the parent's 180 ns frame box (the
                      strip must not touch the box vectors) and its volume must lie inside the
                      parent replica's OWN 50-200 ns observed range.  ⚠ SCOPE CORRECTED
                      2026-09-14: the first draft applied the campaign's [parent_mean - 4.0,
                      +1.0] nm^3 window to the BUILD frame and failed 5 of 9.  That window is an
                      acceptance test on the equilibrated stripped ENSEMBLE MEAN; a single frame
                      of the parent has SD 2.85 nm^3 and a 50-200 ns range of ~25 nm^3, so
                      applying it to one frame tests the parent's thermal noise, not the build.
                      The mean-volume window is emitted as `deferred_to_production`.
                      ⚠ box_x and area-per-lipid are NOT acceptance metrics at any stage: at
                      constant volume the x/z shape is a slow soft mode already present in the
                      parent (box_x spans 10.845-10.913 nm across these 9 parents alone).
  [7] composition     POPC/CHL1/POT/LIG counts equal the parent's; CLA == parent + n_added;
                      exactly ONE protein segment survives

usage: golffree_strip_validate.py <out.json> <armdir> [<armdir> ...]
       ARMDIR is e.g. .../golffree_strip/C2_p1 and must contain build/.
"""
import sys, json, os
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import MDAnalysis as mda

BOXREF = '/workspace/datasets/OR51E2_ago_antag_MD/golffree_strip/ref/parent_box_reference_3arms.json'
R = {'3.40': 114, '3.50': 124, '5.58': 220, '6.30': 236, '6.37': 243, '6.40': 246,
     '6.44': 250, '6.48': 254, '7.53': 294}
EXPECT = {'3.40': ('SER',), '3.50': ('ARG',), '5.58': ('TYR',), '6.30': ('ARG',),
          '6.37': ('CYS',), '6.40': ('HIS', 'HSD', 'HSE', 'HSP'), '6.44': ('VAL',),
          '6.48': ('TYR',), '7.53': ('TYR',)}
HMR_AMU, HMR_TOL = 3.024, 1e-3
# TEST HOOK, same pattern as golffree_strip_build.py's GOLFFREE_REC_RESID / GOLFFREE_GA_ATOMS:
# shifts every BW->resid by N so the SHIPPED file can be driven onto the register error this
# project has actually made (bw_maps 8w77 6.33 241->239, 6.36 244->242) and the guard shown to
# fire.  Unset in every real run; its value is recorded in the output when it is set.
_BW_SHIFT = int(os.environ.get('GOLFFREE_VALIDATE_BW_SHIFT', '0'))
VOL_LO, VOL_HI = -4.0, 1.0        # production-ensemble window, NOT a build-frame window
NONCONTIG_OK = {'LIGGRP', 'POCKET'}   # whitelist: pull/restraint groups, not thermostat groups
TILE = ('SOLU', 'MEMB', 'SOLV')
WATER_H_AMU = 1.008


def read_ndx(path):
    groups, cur = {}, None
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith('['):
            cur = line.strip('[] ').strip(); groups[cur] = []
        elif cur is not None:
            groups[cur].extend(int(x) for x in line.split())
    return {k: np.array(v, dtype=np.int64) for k, v in groups.items()}


def validate(armdir):
    B = os.path.join(armdir, 'build')
    name = os.path.basename(armdir.rstrip('/'))
    out = {'arm_dir': armdir, 'name': name, 'checks': {}}
    ck = out['checks']

    def rec(tag, ok, **kw):
        ck[tag] = dict(pass_=bool(ok), **kw)

    nu = json.load(open(os.path.join(B, 'neutralise.json')))
    sp = json.load(open(os.path.join(B, 'strip_provenance.json')))
    fv = json.load(open(os.path.join(B, 'fillvoid.json')))
    out['parent_tpr'] = sp['tpr']

    u = mda.Universe(os.path.join(B, 'em.tpr'), os.path.join(B, 'neutral.gro'))

    # ---- [1] net charge, re-summed from the shipped tpr -------------------------------------
    q = float(u.atoms.charges.sum())
    q_json = float(nu['net_charge_after_neutralisation_e'])
    rec('net_charge', abs(q) < 1e-4 and abs(q - q_json) < 1e-3,
        tpr_sum_e=round(q, 8), build_json_e=round(q_json, 8), threshold=1e-4)

    # ---- [2] atom-count reconciliation -------------------------------------------------------
    n_par, n_ga = int(sp['n_atoms_before']), int(sp['deleted_atoms'])
    kept, nadd = int(fv['kept_in_void']), int(nu['n_CLA_added'])
    expect = n_par - n_ga + 3 * kept - 2 * nadd
    rec('atom_reconciliation', expect == len(u.atoms),
        formula='n_parent - n_Galpha + 3*kept_waters - 2*n_CLA_added',
        n_parent=n_par, n_Galpha=n_ga, kept_waters=kept, n_CLA_added=nadd,
        expected=expect, tpr_n_atoms=int(len(u.atoms)))

    # ---- [3] BW lookup ------------------------------------------------------------------------
    prot = u.select_atoms('protein')
    segs = sorted({s for s in prot.segments.segids})
    bw, ok_bw, seen = {}, True, {}
    for k, rid0 in R.items():
        rid = rid0 + _BW_SHIFT
        g = prot.select_atoms(f'resid {rid}')
        rn = g.residues[0].resname if len(g.residues) == 1 else None
        good = rn in EXPECT[k]
        bw[k] = dict(resid=rid, resname=rn, expected=list(EXPECT[k]), ok=bool(good),
                     n_atoms=int(len(g)))
        ok_bw &= good and rid not in seen
        seen[rid] = k
    rec('bw_lookup', ok_bw, positions=bw, n_distinct_resids=len(seen),
        bw_resid_shift_applied=_BW_SHIFT)

    # ---- [4] index.ndx ------------------------------------------------------------------------
    ndx = read_ndx(os.path.join(B, 'index.ndx'))
    gi, bad_contig = {}, []
    for nm, idx in ndx.items():
        contig = bool(len(idx) > 0 and (np.diff(np.sort(idx)) == 1).all())
        gi[nm] = dict(n=int(len(idx)), first=int(idx.min()), last=int(idx.max()),
                      contiguous=contig, contiguity_required=nm not in NONCONTIG_OK)
        if not contig and nm not in NONCONTIG_OK:
            bad_contig.append(nm)
    tile = [nm for nm in TILE if nm in ndx]
    disjoint = covers = False
    union = set()
    if len(tile) == 3:
        s3 = [set(ndx[nm].tolist()) for nm in tile]
        disjoint = not (s3[0] & s3[1] or s3[0] & s3[2] or s3[1] & s3[2])
        union = s3[0] | s3[1] | s3[2]
        covers = (len(union) == len(u.atoms) and min(union) == 1
                  and max(union) == len(u.atoms))
    # ligand-group consistency: LIGGRP == the LIG atoms and inside SOLU; no ligand => no pull groups
    lig = u.select_atoms('resname LIG')
    lig_idx = set((lig.indices + 1).tolist())
    if len(lig):
        lig_ok = ('LIGGRP' in ndx and set(ndx['LIGGRP'].tolist()) == lig_idx
                  and lig_idx <= set(ndx['SOLU'].tolist()) and 'POCKET' in ndx)
    else:
        lig_ok = ('LIGGRP' not in ndx and 'POCKET' not in ndx)
    rec('index_ndx', not bad_contig and disjoint and covers and lig_ok,
        groups=gi, tile_groups=tile, noncontiguous_but_required=bad_contig,
        disjoint=bool(disjoint), covers_box=bool(covers), n_union=len(union),
        n_atoms=int(len(u.atoms)), n_LIG_atoms=int(len(lig)), lig_group_ok=bool(lig_ok),
        noncontiguity_whitelist=sorted(NONCONTIG_OK))

    # ---- [5] HMR -------------------------------------------------------------------------------
    m = u.atoms.masses
    h = u.atoms[(m > 0.5) & (m < 4.5)]        # every hydrogen, before knowing its value
    is_wat = np.isin(h.resnames, ['TIP3', 'SOL', 'HOH'])
    sol_h, wat_h = h[~is_wat], h[is_wat]
    bad_sol = sol_h[np.abs(sol_h.masses - HMR_AMU) > HMR_TOL]
    bad_wat = wat_h[np.abs(wat_h.masses - WATER_H_AMU) > HMR_TOL]
    lig_h = sol_h[sol_h.resnames == 'LIG']
    lig_masses = sorted({round(float(x), 4) for x in lig_h.masses})
    lig_ok = (len(lig_h) == 0) or lig_masses == [HMR_AMU]
    rec('hmr', len(bad_sol) == 0 and len(bad_wat) == 0 and lig_ok,
        n_solute_H=int(len(sol_h)), n_water_H=int(len(wat_h)),
        solute_H_masses=[float(x) for x in np.unique(np.round(sol_h.masses, 4))],
        water_H_masses=[float(x) for x in np.unique(np.round(wat_h.masses, 4))],
        expected_solute_amu=HMR_AMU, expected_water_amu=WATER_H_AMU,
        n_solute_off_spec=int(len(bad_sol)), n_water_off_spec=int(len(bad_wat)),
        off_spec_examples=sorted({f'{a.resname}:{round(float(a.mass), 3)}'
                                  for a in list(bad_sol) + list(bad_wat)})[:12],
        n_LIG_H=int(len(lig_h)), LIG_H_masses=lig_masses, LIG_hmr_ok=bool(lig_ok))

    # ---- [6] box ---------------------------------------------------------------------------------
    bx, by, bz = u.dimensions[:3] / 10.0
    vol = float(bx * by * bz)
    pf = mda.Universe(os.path.join(B, 'frame180ns.gro'))
    same_box = bool(np.allclose(u.dimensions[:6], pf.dimensions[:6], rtol=0, atol=1e-4))
    ref = json.load(open(BOXREF)).get(name)
    if ref:
        v = ref['volume_nm3']
        inside = bool(v['lo'] <= vol <= v['hi'])
        rec('box', same_box and inside,
            build_volume_nm3=round(vol, 3), box_identical_to_parent_frame=same_box,
            parent_observed_range_nm3=[v['lo'], v['hi']], inside_parent_range=inside,
            parent_mean_nm3=v['mean'], parent_frame_sd_nm3=v['sd'],
            box_x_nm=round(float(bx), 4), box_z_nm=round(float(bz), 4),
            deferred_to_production={
                'test': 'stripped production-ensemble mean volume in [parent_mean-4.0, +1.0] nm^3',
                'window_nm3': [round(v['mean'] + VOL_LO, 3), round(v['mean'] + VOL_HI, 3)],
                'why_not_here': 'a single build frame has the parent thermal SD of '
                                f"{v['sd']} nm^3; this window is an ensemble-mean test'"},
            note='box_x/APL deliberately NOT acceptance metrics (slow soft mode in the parent)')
    else:
        rec('box', False, error=f'no parent reference for {name} in {BOXREF}')

    # ---- [7] composition -----------------------------------------------------------------------
    def nres(rn):
        return int(len(u.select_atoms(f'resname {rn}').residues))
    comp = {rn: nres(rn) for rn in ('POPC', 'CHL1', 'POT', 'CLA', 'TIP3', 'LIG')}
    pc = {s[0]: s[1] for s in sp['segments_after']}
    n_prot_seg = len({s for s in prot.segments.segids if len(prot.select_atoms(f'segid {s}'))})
    par_cla = int(nu.get('n_CLA_parent', nu['n_CLA_after'] - nadd))
    ok7 = (comp['POPC'] == 332 and comp['CHL1'] == 83 and comp['POT'] == 166
           and comp['CLA'] == par_cla + nadd and n_prot_seg == 1
           and comp['TIP3'] == int(nu['n_TIP3_after']))
    rec('composition', ok7, counts=comp, n_protein_segments=n_prot_seg,
        protein_segids=segs, CLA_parent=par_cla, CLA_added=nadd,
        deleted_segid=sp['deleted_segid'], deleted_atoms=n_ga)

    out['all_pass'] = all(v['pass_'] for v in ck.values())
    out['n_pass'] = sum(v['pass_'] for v in ck.values())
    out['n_checks'] = len(ck)
    return out


if __name__ == '__main__':
    outp, dirs = sys.argv[1], sys.argv[2:]
    res = []
    for d in dirs:
        try:
            res.append(validate(d))
        except Exception as e:
            res.append({'arm_dir': d, 'name': os.path.basename(d.rstrip('/')),
                        'all_pass': False, 'error': f'{type(e).__name__}: {e}'})
    json.dump(res, open(outp, 'w'), indent=1)
    for r in res:
        if 'error' in r and 'checks' not in r:
            print(f"{r['name']:8s} ERROR  {r['error']}")
            continue
        flags = ' '.join(('' if v['pass_'] else 'FAIL:') + k
                         for k, v in r['checks'].items() if not v['pass_']) or 'all pass'
        print(f"{r['name']:8s} {r['n_pass']}/{r['n_checks']}  {flags}")
