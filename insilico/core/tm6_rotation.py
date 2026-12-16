#!/usr/bin/env python3
"""Does TM6 ROTATE with efficacy?  A blind spot our distance metrics cannot see.

Choi 2023 (OR52 family) reports that TM6 does not translate wholesale on activation - it ROTATES
about Y254(6.48) of the FYxP/FYG motif as a pivot.  Every intracellular marker this project has
used so far is a DISTANCE (R3.50-R6.30 Ca-Ca, H6.40-Y5.58 sidechain centroids, ...), and a rotation
about a pivot can leave those distances nearly unchanged.  So "the IC is ligand-blind" may be
metric-blind rather than receptor-blind.  This script measures the rotation directly.

  frame alignment : TM core EXCLUDING TM6 (resid 6-311 minus 236-265) - so TM6 motion is measured
                    relative to the rest of the bundle, not absorbed into it
  twist           : rotation of TM6 about its own helical axis, vs a fixed reference structure
  tilt            : the component perpendicular to that axis
  pivot profile   : per-residue Ca displacement along TM6 - a pivot shows up as a minimum
OR51E2 sim numbering: 6.30=236(R) 6.40=246(H) 6.47=253(F) 6.48=254(Y) 6.49=255(V) 6.59=265(R)
"""
import json, sys, warnings; warnings.filterwarnings('ignore')
from itertools import combinations
from pathlib import Path
import numpy as np, MDAnalysis as mda
from MDAnalysis.analysis import align
from scipy.stats import spearmanr

sys.path.insert(0, '/workspace/code/holo_alternative')
from golf_md_traj_metrics import SETS
from insilico.core.tm6 import helix_axis, tm6_frame_metrics   # PATCH 2026-09-10: shared kernel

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
#      checks impossible without a re-run.  Now written to tm6_rotation_perrep.csv.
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
TM6 = (236, 265); PIVOT = 254; CORE = 'protein and name CA and resid 6-235 or (protein and name CA and resid 266-311)'
STRIDE = 5

# helix_axis() moved to tm6_geometry.py (imported above); definition unchanged.

ref = None; res = {}
for c in COND:
    for rep in (1, 2, 3, 4, 5):
        u = mda.Universe(str(SETS[c][0]).format(r=rep), str(SETS[c][1]).format(r=rep))
        rec = [s for s in u.segments if 'PROA' in s.segid][0].atoms
        core = rec.select_atoms(CORE); tm6 = rec.select_atoms(f'name CA and resid {TM6[0]}-{TM6[1]}')
        rid = tm6.residues.resids
        tw, ti, disp = [], [], []
        for ts in u.trajectory[::STRIDE]:
            if ts.time/1000.0 < 20: continue
            cm = core.positions - core.positions.mean(0)
            if ref is None:
                ref = dict(core=cm.copy(), tm6=(tm6.positions - core.positions.mean(0)).copy())
                ref['axis'] = helix_axis(ref['tm6'])
                # patch note 5 (this file only): the reference is the FIRST frame encountered,
                # i.e. apo rep1 - so the apo arm is measured against a frame drawn from ITSELF and
                # its displacements are biased DOWN.  tm6_hinge.py supersedes this with a
                # condition-neutral grand-mean reference; recorded here so the bias is visible.
                ref['prov'] = f'{c} rep{rep} t={ts.time/1000.0:.1f} ns'
            # PATCH 2026-09-10 (patch note 6): the inline twist/tilt/disp arithmetic that used
            # to sit here is now tm6_geometry.tm6_frame_metrics(), so the umbrella-sampling
            # conditional analysis measures TM6 with the SAME kernel instead of a second copy.
            # The math is character-identical (tm6_geometry.tm6_geometry_selftest() asserts the
            # extracted function reproduces this block bit-for-bit), so every stored number in
            # tm6_rotation.json is unchanged.
            tw_, ti_, disp_, T = tm6_frame_metrics(core.positions, tm6.positions, ref)
            tw.append(tw_)                                                 # twist about the TM6 axis
            ti.append(ti_)                                                 # tilt
            disp.append(disp_)
        disp = np.array(disp)
        res[(c, rep)] = dict(twist=float(np.mean(tw)), twist_sd=float(np.std(tw)),
                             tilt=float(np.mean(ti)),
                             disp=disp.mean(0), rid=rid,
                             disp_630=float(disp.mean(0)[list(rid).index(236)]),
                             disp_640=float(disp.mean(0)[list(rid).index(246)]),
                             disp_648=float(disp.mean(0)[list(rid).index(PIVOT)]))
        print(f'  {c} rep{rep}: twist {res[(c,rep)]["twist"]:+6.2f} deg  tilt {res[(c,rep)]["tilt"]:5.2f}  '
              f'disp 6.30 {res[(c,rep)]["disp_630"]:.2f} / 6.48 {res[(c,rep)]["disp_648"]:.2f} A', flush=True)

def jt_p(gs, n=50000, seed=0):
    f = lambda g: sum((np.asarray(g[j])[:,None] > np.asarray(g[i])[None,:]).sum()
                      + .5*(np.asarray(g[j])[:,None] == np.asarray(g[i])[None,:]).sum()
                      for i in range(len(g)) for j in range(i+1, len(g)))
    obs = f(gs); pool = np.concatenate(gs); sz = [len(g) for g in gs]
    rng = np.random.default_rng(seed); k = 0
    for _ in range(n):
        p = rng.permutation(pool); q = 0; g2 = []
        for s in sz: g2.append(p[q:q+s]); q += s
        k += f(g2) >= obs
    return (k+1)/(n+1)
def ex_p(a, b):
    a, b = np.asarray(a), np.asarray(b); o = abs(a.mean()-b.mean()); v = np.r_[a,b]; n = len(a); k = t = 0
    for i in combinations(range(len(v)), n):
        m = np.zeros(len(v), bool); m[list(i)] = True
        k += abs(v[m].mean()-v[~m].mean()) >= o-1e-12; t += 1
    return k/t

M = ['twist', 'twist_sd', 'tilt', 'disp_630', 'disp_640', 'disp_648']
MALL = M
per = {c: {m: np.array([res[(c, r)][m] for r in (1,2,3,4,5)]) for m in MALL} for c in COND}
print(f'\n*** REFERENCE PROVENANCE (patch note 5): {ref["prov"]} -- NOT condition-neutral ***')
print(f'\n=== TM6 rotation vs efficacy ===')
print(f'{"metric":10s}' + ''.join(f'{c:>15s}' for c in COND) + f'{"JT p(3pt)":>11s}{"rho(Emax)":>11s}{"C3vApo p":>10s}')
outj = {}
for m in MALL:
    line = f'{m:10s}'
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
                   rho_Emax_note='Spearman on n=3 arm means; min attainable exact p = 0.333 -> descriptive only')
    print(line + f'{p:11.4f}{rho:+11.2f}{pe:10.3f}')

print(f'\n=== pivot profile: per-residue TM6 Ca displacement vs the reference (A) ===')
rid = res[('C3',1)]['rid']
print('  resid ' + ' '.join(f'{r:5d}' for r in rid[::3]))
for c in COND:
    d = np.mean([res[(c, r)]['disp'] for r in (1,2,3,4,5)], axis=0)
    print(f'  {c:5s} ' + ' '.join(f'{v:5.2f}' for v in d[::3]))
    outj.setdefault('pivot_profile', {})[c] = dict(zip([int(x) for x in rid], [float(v) for v in d]))
mn = {c: int(rid[np.argmin(np.mean([res[(c,r)]['disp'] for r in (1,2,3,4,5)], axis=0))]) for c in COND}
print(f'\n  minimum-displacement residue per condition (the empirical pivot): {mn}')
print(f'  Choi 2023 predicts the pivot at 6.48 = sim {PIVOT}')

# ---- per-replica dump (patch note 4) ----
with open(OUT / 'tm6_rotation_perrep.csv', 'w') as fh:
    fh.write('metric,condition,replicate,rep_mean_prod_20-end\n')
    for m in MALL:
        for c in COND:
            for i, r in enumerate((1, 2, 3, 4, 5)):
                fh.write(f'{m},{c},{r},{per[c][m][i]!r}\n')
print(f'\nSaved per-replica values -> {OUT}/tm6_rotation_perrep.csv')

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
outj['_reference'] = dict(frame=ref['prov'], caveat='first frame encountered = apo rep1; apo is '
                          'measured against itself -> apo displacements biased DOWN. Use tm6_hinge.py '
                          '(grand-mean reference) for any condition comparison.')
(OUT/'tm6_rotation.json').write_text(json.dumps(outj, indent=2, default=str))
print(f'\nSaved {OUT}/tm6_rotation.json')

