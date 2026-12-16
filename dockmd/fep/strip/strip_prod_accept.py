#!/usr/bin/env python3
"""Post-production acceptance + anchor read-out for ONE stripped (Golf-free) parent.  2026-09-14

Companion to golffree_strip_validate.py (which covers the BUILD, pre-equilibration).  Nothing
here is a new metric: the CV series come from golffree_relaxation_cvs.py and the membrane
numbers from golffree_strip_membrane_qc.py, both run as SUBPROCESSES by the caller, exactly as
the C3 pilot ran them.  This file only applies the pilot's thresholds and cuts the windows.

★ ONE WINDOW FOR EVERY PARENT.  The C3 pilot ran 100 ns and read its plateau over 60-100 ns; the
campaign parents run 60 ns.  Mixing those two windows would make the pilot and the new parents
non-comparable in exactly the observable the phase exists to decide, so the primary window here
is 40-60 ns for EVERY parent INCLUDING a re-cut C3, and 30-60 ns is reported beside it as a
window-sensitivity control.  The pilot's own stationarity finding licenses 40 ns as a start:
anchor t_block_stationary = 20 ns, tau = 25.2 +- 4.7 ns.

ACCEPTANCE (thresholds from the C3 pilot; every one is reported with its measured value, and a
threshold with no measurement is reported as `unmeasured`, never as a pass):
  volume_mean   stripped production mean volume in [parent_mean - 4.0, +1.0] nm^3
  surften       |mean #Surf*SurfTen| < 30 bar*nm      (from the stripped production edr)
  core_water    core_water_lipid_facing mean <= 5
  thickness     P-P thickness within parent mean +- 0.10 nm
⚠ box_x and area-per-lipid are NOT acceptance metrics at any stage -- at constant volume the
x/z shape is a slow soft mode present in the parent itself.

usage: golffree_strip_prod_accept.py <out.json> <armdir> [<armdir> ...]
"""
import sys, json, os, glob
import numpy as np

S = '/workspace/datasets/OR51E2_ago_antag_MD/golffree_strip'
BOXREF = f'{S}/ref/parent_box_reference_3arms.json'
MEMBREF = f'{S}/ref/parent_membrane'
# C3 is the pilot: its parent is B_lig_gs prod_rep1, whose references live under their own
# names from the pilot run.  Aliased rather than recomputed.
ALIAS_BOX = {'C3': f'{S}/ref/parent_box_reference.json'}
ALIAS_MEMB = {'C3': f'{S}/ref/parent_membrane_qc.json'}
W_PRIMARY = (40.0, 60.0)
W_CONTROL = (30.0, 60.0)
CVS = ['anchor_H640_Y558_SCMIN', 'anchor_H640_Y558_SCCEN', 'gate_R350_R630_CACA',
       'cv_R350_C637_CACA', 'ms_R350_Y558_SCMIN', 'ms_R350_Y558_SCCEN',
       's_activation', 'strutang_H640_Y558_SCCEN_deg', 'rmsd_TMcore_CA_to_t0_A']
# the independent Golf-free / Golf-bound reference bands, from C3/relaxation_final_100ns.json
REF_BANDS = {
    'anchor_H640_Y558_SCMIN': dict(A_lig_only_golf_free=[3.572, 3.484, 3.576, 3.540, 3.551],
                                   B_lig_gs_golf_bound=[3.610, 3.707, 3.653, 3.712, 3.898]),
}
THRESH = dict(volume_lo=-4.0, volume_hi=1.0, surften_abs=30.0,
              core_water_lipid_facing=5.0, thickness_pm=0.10)


def wmean(t, v, w):
    m = (t >= w[0]) & (t <= w[1])
    if m.sum() < 5:
        return None
    x = v[m]
    # 5-ns block SD, so the quoted error is not an n-frames-independent-samples fiction
    blocks = []
    for a in np.arange(w[0], w[1] - 1e-9, 5.0):
        bm = (t >= a) & (t < a + 5.0)
        if bm.sum() >= 2:
            blocks.append(v[bm].mean())
    return dict(mean=round(float(x.mean()), 4), frame_sd=round(float(x.std(ddof=1)), 4),
                n_frames=int(m.sum()), n_blocks5ns=len(blocks),
                block5ns_sd=round(float(np.std(blocks, ddof=1)), 4) if len(blocks) > 2 else None,
                window_ns=list(w))


def surften(armdir):
    """|mean #Surf*SurfTen| over the production, term selected BY NAME (the apo mdp has no
    pull, so every numeric edr term index above 10 shifts by -1 relative to C2/C4)."""
    import subprocess, tempfile
    edr = os.path.join(armdir, 'prod', 'relax_rep1.edr')
    if not os.path.exists(edr):
        return None
    with tempfile.TemporaryDirectory() as td:
        x = os.path.join(td, 's.xvg')
        p = subprocess.run(['/usr/local/gromacs-gpu/bin/gmx', 'energy', '-f', edr, '-o', x],
                           input='#Surf*SurfTen\n0\n', capture_output=True, text=True)
        if not os.path.exists(x):
            return dict(error='gmx energy failed', stderr=p.stderr[-400:])
        leg = [l.split('"')[1] for l in open(x) if l.startswith('@ s') and 'legend' in l]
        if leg != ['#Surf*SurfTen']:
            return dict(error=f'wrong term resolved: {leg}')
        d = np.array([l.split() for l in open(x) if l[0] not in '#@'], float)
    t, v = d[:, 0] / 1000., d[:, 1]
    blk = [v[(t >= a) & (t < a + 10)].mean() for a in np.arange(t.min(), t.max() - 1e-9, 10)
           if ((t >= a) & (t < a + 10)).sum() >= 2]
    return dict(mean=round(float(v.mean()), 3), frame_sd=round(float(v.std(ddof=1)), 1),
                block10ns_sd=round(float(np.std(blk, ddof=1)), 3) if len(blk) > 2 else None,
                n_blocks=len(blk), t_range_ns=[round(float(t.min()), 2), round(float(t.max()), 2)])


def one(armdir):
    name = os.path.basename(armdir.rstrip('/'))
    out = {'name': name, 'arm_dir': armdir, 'accept': {}, 'cv': {}}
    # prefer the FINAL (longest) CV export when one exists -- C3 has both a 60 ns working
    # snapshot and a 100 ns final; reading the shorter one silently truncated the pilot.
    cvf = next((f for f in (os.path.join(armdir, 'strip_cvs_final.json'),
                            os.path.join(armdir, 'strip_cvs.json')) if os.path.exists(f)), None)
    if cvf is None:
        out['error'] = 'no strip_cvs*.json -- run golffree_relaxation_cvs.py first'
        return out
    cvd = json.load(open(cvf))
    out['cv_source'] = os.path.basename(cvf)
    tags = sorted(cvd)
    out['cv_tags'] = tags
    # ⚠ MULTIPLE TAGS ARE VELOCITY SEEDS OFF ONE STRIPPED STRUCTURE, NOT PARENTS.  They are
    # averaged into one value for this parent and their spread is reported separately; the
    # pilot's whole caveat is that they do not substitute for parents.
    t = np.array(cvd[tags[0]]['series']['t_ns'], float)
    out['t_max_ns'] = round(float(max(max(cvd[g]['series']['t_ns']) for g in tags)), 3)
    out['n_frames'] = sum(len(cvd[g]['series']['t_ns']) for g in tags)
    for k in CVS:
        per = {}
        for g in tags:
            ser = cvd[g]['series']
            if k not in ser:
                continue
            tt = np.array(ser['t_ns'], float); vv = np.array(ser[k], float)
            per[g] = dict(primary=wmean(tt, vv, W_PRIMARY), control=wmean(tt, vv, W_CONTROL),
                          t0=round(float(vv[0]), 4), full_mean=round(float(vv.mean()), 4))
        if not per:
            continue
        pm = [v['primary']['mean'] for v in per.values() if v['primary']]
        cm = [v['control']['mean'] for v in per.values() if v['control']]
        rec_ = dict(per_series=per, n_series=len(per),
                    primary=dict(mean=round(float(np.mean(pm)), 4),
                                 across_series_spread=round(float(np.ptp(pm)), 4) if len(pm) > 1 else 0.0,
                                 block5ns_sd=per[tags[0]]['primary'].get('block5ns_sd') if per[tags[0]]['primary'] else None,
                                 n_series=len(pm), window_ns=list(W_PRIMARY)) if pm else None,
                    control=dict(mean=round(float(np.mean(cm)), 4)) if cm else None,
                    t0=per[tags[0]]['t0'],
                    series_are='VELOCITY SEEDS off one stripped structure, not parents'
                               if len(per) > 1 else 'single production replica')
        if k in REF_BANDS:
            rec_['reference'] = {
                b: dict(per_rep=r, mean=round(float(np.mean(r)), 4),
                        sd=round(float(np.std(r, ddof=1)), 4),
                        lo=min(r), hi=max(r)) for b, r in REF_BANDS[k].items()}
        out['cv'][k] = rec_

    def acc(tag_, ok, **kw):
        out['accept'][tag_] = dict(pass_=None if ok is None else bool(ok), **kw)

    # --- volume + thickness + core water, from the production membrane QC ---------------------
    mqf = os.path.join(armdir, 'membrane_qc_after.json')
    if name in ALIAS_BOX and os.path.exists(ALIAS_BOX[name]):
        boxref = json.load(open(ALIAS_BOX[name]))
    else:
        boxref = json.load(open(BOXREF)).get(name)
    mref_f = ALIAS_MEMB.get(name, os.path.join(MEMBREF, name + '.json'))
    mref = json.load(open(mref_f))[0] if os.path.exists(mref_f) else None
    if os.path.exists(mqf):
        mq = json.load(open(mqf))[0]
        out['membrane_after'] = {k: mq[k] for k in
                                 ('tag', 'n_frames', 't_range_ns', 'volume_nm3',
                                  'thickness_PP_nm', 'core_water_all',
                                  'core_water_lipid_facing', 'receptor_tilt_deg',
                                  'box_x_nm', 'box_z_nm') if k in mq}
        v = mq['volume_nm3']['mean']
        if boxref:
            pm = boxref['volume_nm3']['mean']
            acc('volume_mean', pm + THRESH['volume_lo'] <= v <= pm + THRESH['volume_hi'],
                after_nm3=v, parent_mean_nm3=pm,
                window_nm3=[round(pm + THRESH['volume_lo'], 3), round(pm + THRESH['volume_hi'], 3)])
        else:
            acc('volume_mean', None, unmeasured='no parent box reference')
        cw = mq['core_water_lipid_facing']['mean']
        pcw = mref['core_water_lipid_facing']['mean'] if mref else None
        # ⚠ apo_p3's PARENT already sits at 8.37 lipid-facing core waters, above this very
        # threshold.  A stripped box inheriting that is not a strip defect, and calling it one
        # would fail a parent for its own physiology, so the parent value is carried on the
        # record and the inherited case is labelled instead of silently failed.
        inherited = bool(pcw is not None and pcw > THRESH['core_water_lipid_facing'])
        acc('core_water', cw <= THRESH['core_water_lipid_facing']
            or (inherited and cw <= pcw + 1.0),
            after=cw, threshold=THRESH['core_water_lipid_facing'], parent=pcw,
            parent_already_exceeds_threshold=inherited,
            rule='<= 5 lipid-facing; if the PARENT itself exceeds 5, the test becomes '
                 '<= parent + 1.0 and the inheritance is flagged',
            note='lipid-facing only; the receptor own internal waters (core_water_all) are '
                 'present in the parent too and are not a defect')
        if mref:
            th, pth = mq['thickness_PP_nm']['mean'], mref['thickness_PP_nm']['mean']
            acc('thickness', abs(th - pth) <= THRESH['thickness_pm'], after_nm=th,
                parent_nm=pth, delta_nm=round(th - pth, 4), tol_nm=THRESH['thickness_pm'])
        else:
            acc('thickness', None, unmeasured=f'no parent membrane reference at {mref_f}')
    else:
        for k in ('volume_mean', 'core_water', 'thickness'):
            acc(k, None, unmeasured='no membrane_qc_after.json')

    st = surften(armdir)
    out['surften'] = st
    if st and 'mean' in st:
        acc('surften', abs(st['mean']) < THRESH['surften_abs'], mean_bar_nm=st['mean'],
            threshold=THRESH['surften_abs'], block10ns_sd=st.get('block10ns_sd'),
            note='the parent replicas own means span -17.8..+25.4 bar*nm with 10-ns block SD '
                 '34-64, so this test is weak by construction; the measured value is the point')
    else:
        acc('surften', None, unmeasured='no production edr')

    dec = [v['pass_'] for v in out['accept'].values() if v['pass_'] is not None]
    out['n_pass'] = int(sum(dec))
    out['n_decided'] = len(dec)
    out['n_unmeasured'] = len(out['accept']) - len(dec)
    out['all_decided_pass'] = bool(dec) and all(dec)
    return out


if __name__ == '__main__':
    outp, dirs = sys.argv[1], sys.argv[2:]
    res = [one(d) for d in dirs]
    json.dump(res, open(outp, 'w'), indent=1)
    for r in res:
        if 'error' in r:
            print(f"{r['name']:8s} {r['error']}")
            continue
        a = r['cv'].get('anchor_H640_Y558_SCMIN', {}).get('primary')
        am = f"{a['mean']:.3f}" if a else '  n/a'
        bad = ' '.join(k for k, v in r['accept'].items() if v['pass_'] is False)
        unm = ' '.join(k for k, v in r['accept'].items() if v['pass_'] is None)
        print(f"{r['name']:8s} t={r['t_max_ns']:6.1f}ns  anchor40-60={am}  "
              f"accept {r['n_pass']}/{r['n_decided']}"
              + (f"  FAIL[{bad}]" if bad else '') + (f"  UNMEASURED[{unm}]" if unm else ''))
