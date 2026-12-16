#!/usr/bin/env python3
"""Direct test: does the SWING ANGLE about the Y6.48 hinge increase with efficacy?

Fixes the two defects of tm6_rotation.py:
  (1) reference was apo rep1's first frame, so "displacement" partly restated "differs from apo".
      Here the reference is the GRAND MEAN over all 25 replicas - condition-neutral by construction.
  (2) twist/tilt came from a global rotation matrix centred on the TM6 centroid, which is not
      aligned with the hinge. Here the rotation is taken about the PIVOT ATOM (Y6.48 CA) and
      decomposed in the TM6 helical frame:
          swing  = |rotation component perpendicular to the TM6 axis|   <- the hinge motion
          twist  =  rotation component along the TM6 axis               <- screw / register
          pivot_shift = translation of the Y6.48 CA itself              <- must stay small
Frame alignment excludes TM6 (resid 6-235 + 266-311 CA) so TM6 motion is not absorbed.
OR51E2 sim numbering: 6.30=236 6.40=246 6.47=253 6.48=254 6.59=265.
"""
import json, sys, warnings; warnings.filterwarnings('ignore')
from itertools import combinations
from pathlib import Path
import numpy as np, MDAnalysis as mda
from MDAnalysis.analysis import align
from scipy.stats import spearmanr

sys.path.insert(0, '/workspace/code/holo_alternative')
from golf_md_traj_metrics import SETS

# ---------------------------------------------------------------------------------------
# PATCH 2026-09-10 (five-arm TM6-rotation audit).  WHAT CHANGED AND WHY - metric definitions
# above are UNTOUCHED, so every stored number stays reproducible.
#  (1) ORDER BUG.  The trend test ran on TRIO = ['apo','C4','C3'] with EMAX['apo'] = 0.0.
#      apo is UNOCCUPIED, not an Emax-0 ligand (OR51E2 is high-basal, so imputing 0 is wrong),
#      and C2 - the ISO-EFFICACY arm that separates efficacy from chain length - was excluded
#      entirely.  That JT therefore tests holo-vs-apo / occupancy, NOT efficacy.  It is kept
#      verbatim as JT_p_LEGACY_apo_C4_C3 and the efficacy test is now JT on the ONLY measured
#      order MEAS = C4 (Emax 2.85) < C2 (4.35) < C3 (4.52).
#  (2) TWO-SIDED BUG.  `p = min(jt_p(inc), jt_p(-inc))` is the minimum of two ONE-sided tests
#      reported as two-sided - anti-conservative by ~2x.  New tests use min(1, 2*min(...)).
#  (3) DISCRIMINATING PAIR added: C3_vs_C4 = the genuine efficacy contrast (4.52 vs 2.85, a
#      metric that reads efficacy MUST separate them) and C2_vs_C3 = iso-efficacy (4.35 vs
#      4.52, a metric that reads efficacy MUST be NULL).  exact permutation p (252 partitions,
#      floor 2/252 = 0.0079), Hedges g, noncentral-t CI, MDE80 - all IMPORTED from
#      c7_efficacy_ladder_stats so rotation metrics are judged by the SAME statistics as the
#      Golf/ICL2 ladder.  C7 is reported but never enters a primary test (imposed t=0 pose,
#      different seed series, no HMR, unmeasured Emax).
#  (4) PER-REPLICA DUMP.  The stored JSON kept only mean and SD, which made every one of these
#      checks impossible without a re-run.  Now written to tm6_hinge_perrep.csv.
# ---------------------------------------------------------------------------------------
from c7_efficacy_ladder_stats import cohen_d, hedges_g, nct_ci, min_detectable_diff, bh_fdr
MEAS = ['C4', 'C2', 'C3']; EMAX_MEAS = {'C4': 2.85, 'C2': 4.35, 'C3': 4.52}

def two_sided_jt(groups):
    """JT with an honest two-sided p (see patch note 2)."""
    return min(1.0, 2 * min(jt_p(groups), jt_p([-g for g in groups])))

def contrast(a, b):
    """pre-declared pairwise contrast, identical statistics to the Golf/ICL2 efficacy ladder"""
    d = cohen_d(a, b); lo, hi = nct_ci(d, len(a), len(b))
    return dict(delta=float(np.mean(a) - np.mean(b)), d=float(d),
                g=float(hedges_g(d, len(a), len(b))), CI_low=float(lo), CI_high=float(hi),
                CI_excludes_0=bool(lo * hi > 0), exact_p=float(ex_p(a, b)),
                n_partitions_enumerated=252, MDE80=float(min_detectable_diff(a, b)))
OUT = Path('/workspace/datasets/results/paper1/figure4/data/golf_interface')

COND = ['apo', 'C7', 'C4', 'C2', 'C3']; TRIO = ['apo', 'C4', 'C3']
EMAX = {'apo': 0.0, 'C4': 2.85, 'C3': 4.52}
PIVOT = 254; IC_HALF = (236, 253); TM6 = (236, 265)
CORE = '(protein and name CA and resid 6-235) or (protein and name CA and resid 266-311)'
STRIDE = 5

# ---- pass 1: collect TM6 coordinates in the core-aligned frame ----
raw, refcore = {}, None
for c in COND:
    for rep in (1, 2, 3, 4, 5):
        u = mda.Universe(str(SETS[c][0]).format(r=rep), str(SETS[c][1]).format(r=rep))
        rec = [s for s in u.segments if 'PROA' in s.segid][0].atoms
        core = rec.select_atoms(CORE)
        tm6 = rec.select_atoms(f'name CA and resid {TM6[0]}-{TM6[1]}')
        frames = []
        for ts in u.trajectory[::STRIDE]:
            if ts.time/1000.0 < 20: continue
            cm = core.positions - core.positions.mean(0)
            if refcore is None: refcore = cm.copy()
            R, _ = align.rotation_matrix(cm, refcore)
            frames.append(((tm6.positions - core.positions.mean(0)) @ R.T).astype(np.float32))
        raw[(c, rep)] = np.array(frames)
        print(f'  {c} rep{rep}: {len(frames)} frames', flush=True)

rid = list(range(TM6[0], TM6[1]+1))
pi = rid.index(PIVOT)
ic = [rid.index(r) for r in range(IC_HALF[0], IC_HALF[1]+1)]

# ---- condition-neutral reference: grand mean of the 25 replica means ----
REF = np.mean([raw[k].mean(0) for k in raw], axis=0)
axis = np.linalg.svd(REF - REF.mean(0), full_matrices=False)[2][0]      # TM6 helical axis
ref_ic = REF[ic] - REF[pi]                                              # IC half, pivot at origin

res = {}
for k, F in raw.items():
    sw, tw, ps = [], [], []
    for P in F:
        mov = P[ic] - P[pi]
        R, _ = align.rotation_matrix(mov, ref_ic)
        ang = np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))
        if ang > 1e-9:
            ax = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*np.sin(ang))
        else:
            ax = axis
        v = np.degrees(ang)*ax
        tw.append(float(np.dot(v, axis)))
        sw.append(float(np.linalg.norm(v - np.dot(v, axis)*axis)))
        ps.append(float(np.linalg.norm(P[pi] - REF[pi])))
    res[k] = dict(swing=float(np.mean(sw)), swing_sd=float(np.std(sw)),
                  twist=float(np.mean(tw)), twist_abs=float(np.mean(np.abs(tw))),
                  pivot_shift=float(np.mean(ps)),
                  disp_630=float(np.linalg.norm(F.mean(0)[rid.index(236)] - REF[rid.index(236)])),
                  disp_640=float(np.linalg.norm(F.mean(0)[rid.index(246)] - REF[rid.index(246)])))
    piv = F[:, pi, :]; piv_mu = piv.mean(0)      # patch note 4: split the unsigned norm
    res[k].update(pivot_bias=float(np.linalg.norm(piv_mu - REF[pi])),
                  pivot_disp=float(np.mean(np.linalg.norm(piv - piv_mu, axis=1))),
                  pivot_shift_sd=float(np.std(ps)), twist_sd=float(np.std(tw)))

def jt_p(gs, n=50000, seed=0):
    f = lambda g: sum((np.asarray(g[j])[:,None] > np.asarray(g[i])[None,:]).sum()
                      + .5*(np.asarray(g[j])[:,None] == np.asarray(g[i])[None,:]).sum()
                      for i in range(len(g)) for j in range(i+1, len(g)))
    o = f(gs); pool = np.concatenate(gs); sz = [len(g) for g in gs]
    rng = np.random.default_rng(seed); c = 0
    for _ in range(n):
        p = rng.permutation(pool); q = 0; g2 = []
        for s in sz: g2.append(p[q:q+s]); q += s
        c += f(g2) >= o
    return (c+1)/(n+1)
def ex_p(a, b):
    a, b = np.asarray(a), np.asarray(b); o = abs(a.mean()-b.mean()); v = np.r_[a,b]; n = len(a); c = t = 0
    for i in combinations(range(len(v)), n):
        m = np.zeros(len(v), bool); m[list(i)] = True
        c += abs(v[m].mean()-v[~m].mean()) >= o-1e-12; t += 1
    return c/t

M = ['swing', 'swing_sd', 'twist', 'twist_abs', 'pivot_shift', 'disp_630', 'disp_640']
M_AUX = ['pivot_bias', 'pivot_disp', 'pivot_shift_sd', 'twist_sd']   # patch note 4
MALL = M + M_AUX
per = {c: {m: np.array([res[(c, r)][m] for r in (1,2,3,4,5)]) for m in MALL} for c in COND}
print(f'\n=== hinge decomposition about Y6.48, condition-neutral reference ===')
print(f'{"metric":12s}' + ''.join(f'{c:>15s}' for c in COND) + f'{"JT p(3pt)":>11s}{"rho(Emax)":>11s}{"C3vApo p":>10s}')
outj = {}
for m in MALL:
    line = f'{m:12s}'
    for c in COND: line += f'{per[c][m].mean():10.3f}±{per[c][m].std(ddof=1):4.3f}'
    inc = [per[c][m] for c in TRIO]
    p = min(jt_p(inc), jt_p([-x for x in inc]))
    rho = spearmanr([per[c][m].mean() for c in TRIO], [EMAX[c] for c in TRIO])[0]
    pe = ex_p(per['C3'][m], per['apo'][m])
    outj[m] = dict(means={c: [float(per[c][m].mean()), float(per[c][m].std(ddof=1))] for c in COND},
                   JT_p=p, rho_Emax=float(rho), C3_vs_apo_p=pe,
                   JT_p_LEGACY_apo_C4_C3=float(p),
                   JT_p_LEGACY_note='one-sided min (anti-conservative ~2x); order apo<C4<C3 with apo '
                                    'IMPUTED Emax=0 and C2 excluded -> tests the occupancy axis, NOT efficacy',
                   rho_Emax_note='Spearman on n=3 arm means; the only attainable values are +-1.0 and '
                                 '+-0.5 and the minimum attainable exact p is 0.333 -> descriptive only')
    print(line + f'{p:11.4f}{rho:+11.2f}{pe:10.3f}')
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.empty(n); prev = 1.0
    for r, i in enumerate(reversed(o), 1): prev = min(prev, p[i]*n/(n-r+1)); q[i] = prev
    return q
qs = bh([outj[m]['JT_p'] for m in M])
print('\n  BH over the 7 hinge metrics: ' + ', '.join(f'{m}={q:.3f}' for m, q in zip(M, qs)))
for m, q in zip(M, qs): outj[m]['q_BH'] = float(q)

# ---- per-replica dump (patch note 4) ----
with open(OUT / 'tm6_hinge_perrep.csv', 'w') as fh:
    fh.write('metric,condition,replicate,rep_mean_prod_20-end\n')
    for m in MALL:
        for c in COND:
            for i, r in enumerate((1, 2, 3, 4, 5)):
                fh.write(f'{m},{c},{r},{per[c][m][i]!r}\n')
print(f'\nSaved per-replica values -> {OUT}/tm6_hinge_perrep.csv')

# ---- the discriminating design (patch note 3) ----
print('\n=== DISCRIMINATING TEST: C3vC4 = efficacy (must separate) | C2vC3 = iso-efficacy (must be null) ===')
print(f'{"metric":14s}{"JT_meas p":>10s}{"C3vC4 p":>9s}{"g":>7s}{"MDE80":>8s}{"C2vC3 p":>10s}{"g":>7s}{"MDE80":>8s}   verdict')
for m in MALL:
    j = two_sided_jt([per[c][m] for c in MEAS])
    c34 = contrast(per['C3'][m], per['C4'][m]); c23 = contrast(per['C2'][m], per['C3'][m])
    eff, iso = c34['exact_p'] < 0.05, c23['exact_p'] < 0.05
    v = ('reads EFFICACY' if eff and not iso else
         'reads CHAIN-LENGTH/occupancy' if iso and not eff else
         'AMBIGUOUS (both sig)' if eff else 'NULL both (bounded)')
    outj[m].update(JT_measured_C4_C2_C3=float(j), C3_vs_C4=c34, C2_vs_C3=c23, verdict=v)
    print(f'{m:14s}{j:10.4f}{c34["exact_p"]:9.4f}{c34["g"]:+7.2f}{c34["MDE80"]:8.3f}'
          f'{c23["exact_p"]:10.4f}{c23["g"]:+7.2f}{c23["MDE80"]:8.3f}   {v}')

# ---- BH within PRE-DECLARED families (patch note 3); the C2vC3 family asserts a NULL -> uncorrected
for fam, key in (('TREND_JT_measured', 'JT_measured_C4_C2_C3'), ('EFFICACY_C3vC4', 'C3_vs_C4')):
    ps = [outj[m][key] if key.startswith('JT') else outj[m][key]['exact_p'] for m in M]
    qs = bh_fdr(ps)
    print(f'  BH family {fam} (n={len(M)}): ' + ', '.join(f'{m}={q:.3f}' for m, q in zip(M, qs)))
    for m, q in zip(M, qs): outj[m][f'q_BH_{fam}'] = float(q)
outj['_families'] = dict(TREND_JT_measured=M, EFFICACY_C3vC4=M,
                         ISO_C2vC3='UNCORRECTED - this family asserts a NULL',
                         C7='reported, never in a primary test (imposed t=0 pose, no HMR, Emax n.r.)')

(OUT/'tm6_hinge.json').write_text(json.dumps(outj, indent=2, default=str))
print(f'\nSaved {OUT}/tm6_hinge.json')

