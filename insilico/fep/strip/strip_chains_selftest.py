#!/usr/bin/env python3
"""PROVE THE GOLF-STRIP GUARDS CAN FAIL.   (2026-09-14)

A guard that has not been shown to fire is not a guard -- this project has now shipped four
tautological asserts, so every guard added on 2026-09-14 is exercised here in BOTH directions:

  PASS side: the real, validated C3 build inputs must go through untouched.
  FAIL side: a deliberately wrong input must raise, and the test FAILS if it does not.

★ PATCH 2026-09-14b -- SECTION [4] ADDED, and it is the one that closes the hole.
  Sections [1]-[3] exercise golffree_strip_chains.py directly, but for build.py, fillvoid.py
  and neutralise.py they test RE-IMPLEMENTED COPIES of those scripts' asserts
  (`_rec_first_check`, `_nkeep_guard`, `_nion_from`).  A COPY OF A GUARD IS EXACTLY WHAT
  DRIFTED LAST TIME -- the same six lines in four files is why golffree_strip_chains.py had to
  be written at all -- so a copy passing proves the LOGIC can fire, not that the SHIPPED FILE
  fires.  Section [4] runs the real scripts as subprocesses on deliberately wrong input and
  FAILS unless the process exits non-zero with the expected message; it also runs
  golffree_strip_build.py for real and requires the output to be BYTE-IDENTICAL to the
  validated C3 box.

usage: golffree_strip_chains_selftest.py            (no arguments; ~35 s measured, 0 GPU)
       GOLFFREE_SELFTEST_SKIP_SUBPROCESS=1 ...      (sections 1-3 only, ~30 s)
"""
import sys, os
import numpy as np
import MDAnalysis as mda

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from insilico.fep.strip.strip_chains import (find_receptor, find_ga, find_receptor_and_ga,
                                   atoms_per_residue, GA_EXPECTED_ATOMS)

STRIP = '/workspace/datasets/OR51E2_ago_antag_MD/golffree_strip'
PTPR = '/workspace/datasets/MD2_two_switch/charmm_gui_raw/B_lig_gs/gromacs/prod_rep1.tpr'
PGRO = f'{STRIP}/C3/build/frame180ns.gro'
STRIPPED = f'{STRIP}/C3/build/stripped_raw.gro'
NEUTRAL = f'{STRIP}/C3/build/neutral.gro'

n_pass = n_fail = 0


def ok(name, msg=''):
    global n_pass
    n_pass += 1
    print(f'  PASS  {name}' + (f'   [{msg}]' if msg else ''))


def bad(name, msg):
    global n_fail
    n_fail += 1
    print(f'  FAIL  {name}   {msg}')


def must_raise(name, fn, expect_substr):
    """The FAIL side: fn() must raise, and the message must name the real cause."""
    try:
        fn()
    except Exception as e:
        if expect_substr.lower() in str(e).lower():
            ok(name, f'raised: {str(e)[:110]}')
        else:
            bad(name, f'raised the WRONG error: {e}')
        return
    bad(name, 'DID NOT RAISE -- this guard cannot fail and is worthless')


def must_pass(name, fn, check=None):
    try:
        v = fn()
    except Exception as e:
        bad(name, f'raised on VALID input: {type(e).__name__}: {e}')
        return None
    if check is not None and not check(v):
        bad(name, f'valid input gave the wrong answer: {v}')
        return v
    ok(name, str(v)[:110])
    return v


def synthetic(seg_specs):
    """Tiny in-memory universe. seg_specs = [(segid, n_residues, resname_of_resid124)].

    Each segment gets `n_residues` ALA residues with one CA each, resid 1..n; the residue at
    resid 124 is renamed to the given resname (None -> leave it ALA, so the R3.50 lookup fails).
    """
    n_res = sum(n for _, n, _ in seg_specs)
    rsi = np.concatenate([[i] * n for i, (_, n, _) in enumerate(seg_specs)]).astype(int)
    u = mda.Universe.empty(n_atoms=n_res, n_residues=n_res, n_segments=len(seg_specs),
                           atom_resindex=np.arange(n_res), residue_segindex=rsi,
                           trajectory=True)
    u.add_TopologyAttr('name', ['CA'] * n_res)
    u.add_TopologyAttr('type', ['C'] * n_res)
    u.add_TopologyAttr('resname', ['ALA'] * n_res)
    u.add_TopologyAttr('resid', np.zeros(n_res, dtype=int))
    u.add_TopologyAttr('segid', [sid for sid, _, _ in seg_specs])
    off = 0
    for i, (_, n, rn124) in enumerate(seg_specs):
        u.residues[off:off + n].resids = np.arange(1, n + 1)
        if rn124 is not None:
            u.residues[off + 123].resname = rn124
        off += n
    u.atoms.positions = np.zeros((n_res, 3))
    return u


print(__doc__.splitlines()[0])
print()

# =====================================================================================
print('[1] REAL DATA MUST STILL PASS  (the validated C3 build)')
par = mda.Universe(PTPR, PGRO)
rec, ga = must_pass('find_receptor_and_ga(parent 244,402-atom box)',
                    lambda: find_receptor_and_ga(par),
                    lambda rg: (rg[0].segments[0].segid == 'seg_0_PROA'
                                and rg[1].segments[0].segid == 'seg_1_PROB'
                                and len(rg[0]) == 5137 and len(rg[1]) == 6204)) or (None, None)
must_pass('receptor is the first contiguous block, entirely before Galpha',
          lambda: (int(rec.indices[0]), bool((np.diff(rec.indices) == 1).all()),
                   int(rec.indices[-1]) < int(ga.indices[0])),
          lambda v: v == (0, True, True))
q_resid = float(par.atoms.charges.sum()) - float(ga.charges.sum())
must_pass('NION computed from charges (was hardcoded 6)',
          lambda: (round(float(par.atoms.charges.sum()), 4), round(float(ga.charges.sum()), 4),
                   round(q_resid, 4), int(round(q_resid))),
          lambda v: v[3] == 6 and abs(v[2] - 6.0) < 1e-3)
must_pass('fillvoid nkeep == len(parent) - len(Galpha)',
          lambda: len(par.atoms) - len(ga), lambda v: v == 238198)
neu = mda.Universe(NEUTRAL)
must_pass('atoms_per_residue(POPC) derived (was hardcoded 134)',
          lambda: atoms_per_residue(neu.select_atoms('resname POPC'), 'POPC'),
          lambda v: v == (332, 134))
must_pass('atoms_per_residue(CHL1) derived (was hardcoded 74)',
          lambda: atoms_per_residue(neu.select_atoms('resname CHL1'), 'CHL1'),
          lambda v: v == (83, 74))

# =====================================================================================
print()
print('[2] GUARDS MUST FIRE ON DELIBERATELY WRONG INPUT')

# --- receptor lookup: ZERO matches (real file, wrong residue number) ---
must_raise('find_receptor: 0 segments answer the lookup (resid 9999)',
           lambda: find_receptor(par, resid=9999), '0 of 2 protein segment')
must_raise('find_receptor: 0 segments answer the lookup (resid 124 is not LYS)',
           lambda: find_receptor(par, resname='LYS'), '0 of 2 protein segment')

# --- receptor lookup: TWO matches (homodimer-shaped box) ---
homodimer = synthetic([('A', 330, 'ARG'), ('B', 330, 'ARG')])
must_raise('find_receptor: 2 segments answer the lookup (homodimer) -- the old code took '
           'the first',
           lambda: find_receptor(homodimer), '2 of 2 protein segment')

# --- Galpha: ZERO other protein segments (the REAL stripped box) ---
stripped = mda.Universe(STRIPPED)
must_raise('find_ga: no second protein chain (real stripped_raw.gro, 238,198 atoms)',
           lambda: find_ga(stripped, find_receptor(stripped)),
           '0 protein segment(s) other than the receptor')

# --- Galpha: TWO other protein segments (three-chain box) ---
threechain = synthetic([('A', 330, 'ARG'), ('B', 400, None), ('C', 400, None)])
must_raise('find_ga: three protein chains -- the old code silently kept the LAST one',
           lambda: find_receptor_and_ga(threechain, expected_ga_atoms=None),
           '2 protein segment(s) other than the receptor')

# --- Galpha: WRONG SIZE (real parent, expectation off by one atom) ---
must_raise('find_ga: Galpha atom count != 6204 (the count that was never asserted)',
           lambda: find_ga(par, rec, expected_atoms=GA_EXPECTED_ATOMS - 1),
           'atom-count mismatch')

# --- Galpha: the chain handed in as "Galpha" also answers the receptor lookup ---
must_raise('find_ga: the candidate Galpha ALSO answers ARG@124 (ambiguous chains)',
           lambda: find_ga(homodimer, homodimer.segments[0].atoms),
           'also answers')

# --- atoms_per_residue: a broken/truncated lipid, two independent ways ---
#  (a) a residue with the WRONG NUMBER OF ATOMS in the topology itself (a truncated .gro):
#      3 "POPC" residues holding 2, 1 and 1 atoms
def _ragged():
    u = mda.Universe.empty(n_atoms=4, n_residues=3, n_segments=1,
                           atom_resindex=np.array([0, 0, 1, 2]), trajectory=True)
    u.add_TopologyAttr('name', ['C'] * 4)
    u.add_TopologyAttr('resname', ['POPC'] * 3)
    u.add_TopologyAttr('resid', np.arange(1, 4))
    u.atoms.positions = np.zeros((4, 3))
    return u.select_atoms('resname POPC')

must_raise('atoms_per_residue: residues of one resname have DIFFERENT atom counts '
           '(truncated topology)',
           lambda: atoms_per_residue(_ragged(), 'POPC'),
           'do not have a uniform atom count')
#  (b) one atom missing from an otherwise-uniform set -- a hardcoded len(popc)/134 would
#      have returned int(44487/134) = 331 and reported one lipid too few, silently
broken = mda.Universe(NEUTRAL)
_p = broken.select_atoms('resname POPC')
must_raise('atoms_per_residue: one POPC atom missing (hardcoded /134 would have silently '
           'reported 331 lipids)',
           lambda: atoms_per_residue(_p - _p.residues[0].atoms[0], 'POPC'),
           '332 residues x 134 atoms != 44487 atoms')

# --- build.py check (c): receptor NOT the first block ---
def _rec_first_check(u):
    r, g = find_receptor_and_ga(u, expected_ga_atoms=None)
    ri, gi = r.indices, g.indices
    assert ri[0] == 0 and (np.diff(ri) == 1).all() and ri[-1] < gi[0], (
        f'receptor block is atoms {ri[0]}-{ri[-1]} and Galpha starts at {gi[0]}: the '
        f'receptor is NOT the first contiguous block of the file')

must_pass('build check (c) on the real parent (PROA first)', lambda: _rec_first_check(par) or 'ok')
ga_first = synthetic([('B', 400, None), ('A', 330, 'ARG')])
must_raise('build check (c): Galpha ordered FIRST -- the -6,204 index shift would be wrong',
           lambda: _rec_first_check(ga_first), 'NOT the first contiguous block')

# --- neutralise: residual charge of the wrong sign (delete the RECEPTOR instead) ---
def _nion_from(deleted):
    q = float(par.atoms.charges.sum()) - float(deleted.charges.sum())
    n = int(round(q))
    assert abs(q - n) < 1e-3, f'residual charge {q:+.6f} e is not integral'
    assert n > 0, (f'residual charge is {n:+d} e; this script only substitutes TIP3 -> CLA '
                   f'and cannot neutralise a negative residual')
    return n

def _nion_integral(q):
    n = int(round(q))
    assert abs(q - n) < 1e-3, (f'residual charge {q:+.6f} e is not integral -- refusing to '
                               f'guess an ion count')
    return n


must_pass('neutralise: integrality accepts the measured +6.000019 e',
          lambda: _nion_integral(6.000019), lambda v: v == 6)
must_raise('neutralise: integrality rejects a fractional residual (+5.6 e)   [LOGIC LEVEL ONLY '
           '-- no fractional-charge topology exists on disk to drive the shipped file with]',
           lambda: _nion_integral(5.6), 'not integral')
must_pass('neutralise: NION from deleting Galpha', lambda: _nion_from(ga), lambda v: v == 6)
must_raise('neutralise: wrong chain deleted (receptor instead of Galpha) -> residual -8 e',
           lambda: _nion_from(rec), 'only substitutes TIP3 -> CLA')

# --- fillvoid: the index split guard ---
def _nkeep_guard(nkeep):
    n_strip = len(par.atoms) - len(ga)
    assert nkeep == n_strip, (f'n_kept_atoms={nkeep} but the strip has {n_strip} atoms')

must_pass('fillvoid: nkeep guard accepts 238198', lambda: _nkeep_guard(238198) or 'ok')
must_raise('fillvoid: nkeep guard rejects 238201 (one WHOLE WATER too many -- MEASURED: the '
           'pre-patch script exits 0 on this and writes a 243,508-atom box)',
           lambda: _nkeep_guard(238201), 'but the strip has 238198')

# =====================================================================================
print()
print('[3] THE REMOVED ASSERT WAS TAUTOLOGICAL -- old code vs new code, SAME wrong input')
# A three-protein-chain box: receptor A, plus B and C. Only one chain may be deleted.
tri = synthetic([('A', 330, 'ARG'), ('B', 400, None), ('C', 400, None)])


def old_build_identification(u):
    """golffree_strip_build.py as it stood before 2026-09-14, verbatim."""
    rec = ga = None
    for seg in u.segments:
        ag = seg.atoms.select_atoms('protein')
        if len(ag) == 0:
            continue
        ca = ag.select_atoms('resid 124 and name CA')
        if len(ca) == 1 and ca.residues.resnames[0] == 'ARG' and rec is None:
            rec = seg
        else:
            ga = seg
    assert rec is not None and ga is not None, 'chain identification failed'
    assert rec.segid != ga.segid                      # <- the tautology
    return rec.segid, ga.segid


try:
    r, g = old_build_identification(tri)
    left_behind = [sg.segid for sg in tri.segments if sg.segid not in (r, g)]
    ok('OLD code accepts the 3-chain box and picks the LAST non-receptor chain',
       f'rec={r} ga={g}; `rec.segid != ga.segid` passed; chain(s) {left_behind} would be '
       f'left in the "Golf-free" box')
except AssertionError as e:
    bad('OLD code on the 3-chain box', f'unexpectedly aborted: {e}')

must_raise('NEW code on the SAME input aborts',
           lambda: find_receptor_and_ga(tri, expected_ga_atoms=None),
           '2 protein segment(s) other than the receptor')

# =====================================================================================
# [4] THE SHIPPED SCRIPTS THEMSELVES.  Sections [1]-[3] above test the module, and for
#     build / fillvoid / neutralise they test COPIES of the asserts.  Here the real files are
#     executed; if a guard is ever edited out of one of them, only this section notices.
if os.environ.get('GOLFFREE_SELFTEST_SKIP_SUBPROCESS'):
    print()
    print('[4] SKIPPED (GOLFFREE_SELFTEST_SKIP_SUBPROCESS set) -- the shipped scripts were NOT '
          'executed, so nothing here proves the guards are still IN them')
else:
    import subprocess, tempfile, shutil, filecmp
    print()
    print('[4] THE SHIPPED SCRIPTS MUST ABORT ON WRONG INPUT  (subprocess; not a copy of the assert)')
    HERE = os.path.dirname(os.path.abspath(__file__))
    TMP = tempfile.mkdtemp(prefix='golffree_selftest_')

    def _run(script, args, env_extra=None):
        env = dict(os.environ)
        env['PYTHONPATH'] = HERE + os.pathsep + env.get('PYTHONPATH', '')
        env.update(env_extra or {})
        return subprocess.run([sys.executable, os.path.join(HERE, script)] + [str(a) for a in args],
                              capture_output=True, text=True, env=env, timeout=1800)

    def script_must_abort(name, script, args, expect, env_extra=None):
        p = _run(script, args, env_extra)
        txt = p.stdout + p.stderr
        last = ([l for l in txt.strip().splitlines() if l.strip()] or [''])[-1]
        if p.returncode == 0:
            bad(name, f'{script} EXITED 0 on deliberately wrong input -- the guard is not in '
                      f'the shipped file')
        elif expect.lower() not in txt.lower():
            bad(name, f'{script} aborted for the WRONG reason (rc={p.returncode}): {last[:160]}')
        else:
            ok(name, f'rc={p.returncode}  {last[:100]}')

    # --- build.py: Galpha size (the count that was never asserted) --------------------
    script_must_abort('SHIPPED golffree_strip_build.py aborts when Galpha != 6204 atoms',
                      'golffree_strip_build.py',
                      [PTPR, PGRO, f'{TMP}/x.gro', f'{TMP}/x.json'],
                      'atom-count mismatch', {'GOLFFREE_GA_ATOMS': '6203'})
    # --- build.py: the receptor LOOKUP itself -----------------------------------------
    script_must_abort('SHIPPED golffree_strip_build.py aborts when no segment answers the '
                      'R3.50 lookup',
                      'golffree_strip_build.py',
                      [PTPR, PGRO, f'{TMP}/x.gro', f'{TMP}/x.json'],
                      'receptor identification failed', {'GOLFFREE_REC_RESID': '9999'})
    # --- fillvoid.py: the index split -------------------------------------------------
    #  238201 = one WHOLE WATER too many.  MEASURED on golffree_strip_fillvoid.py.bak_20260914:
    #  the pre-patch script exits 0 on this input, reports 7,319 offered waters instead of
    #  7,320 and writes 243,508 atoms in place of 243,505 -- a different box, no error.
    #  (238199 is NOT that case: a non-multiple-of-3 overshoot already tripped the old
    #  `len(ow) * 3 == len(new)`.  Both are run so the distinction stays on the record.)
    for _nk, _why in ((238201, 'one WHOLE WATER too many -- pre-patch exits 0 and writes a '
                               'DIFFERENT box'),
                      (238199, 'one atom too many -- the old whole-water assert caught this '
                               'one incidentally')):
        script_must_abort(f'SHIPPED golffree_strip_fillvoid.py rejects nkeep={_nk} ({_why})',
                          'golffree_strip_fillvoid.py',
                          [PTPR, PGRO, f'{STRIP}/C3/build/solv_full.gro', _nk,
                           f'{TMP}/x.gro', f'{TMP}/x.json'],
                          'but the strip of')
    # --- neutralise.py: the sign of the computed residual -----------------------------
    #  resid 344 is ARG in Galpha (seg_1_PROB) and absent from the receptor, so the lookup
    #  resolves the WRONG chain as "receptor"; the receptor (+8 e, 5137 atoms) is then handed
    #  to the strip and the residual is -8 e.  The hardcoded NION = 6 would have added six
    #  chlorides to a box that needs eight POTASSIUMS and run it through PME at -14 e.
    script_must_abort('SHIPPED golffree_strip_neutralise.py aborts on a NEGATIVE computed '
                      'residual (chains swapped; hardcoded NION=6 would have run at -14 e)',
                      'golffree_strip_neutralise.py',
                      [PTPR, PGRO, f'{STRIP}/C3/build/solv_void.gro',
                       f'{TMP}/x.gro', f'{TMP}/x.json'],
                      'negative residual',
                      {'GOLFFREE_REC_RESID': '344', 'GOLFFREE_GA_ATOMS': '5137'})

    # --- neutralise.py guard (e): re-run on its OWN output ----------------------------
    #  MEASURED before the guard existed: this exited 0, took CLA 173 -> 179, wrote a box at
    #  -6 e and reported "net_charge_after_neutralisation_e": 1.9e-05.  Guard (d) cannot see it
    #  (243,493 - 238,198 = 5,295 = 3 x 1,765) and guard (c) cannot either (CLA still rises by
    #  exactly NION).  Re-running a build step is the likeliest operator error in this chain.
    script_must_abort('SHIPPED golffree_strip_neutralise.py aborts when re-run on its OWN '
                      'output (before the guard: rc=0, a -6 e box reported as neutral)',
                      'golffree_strip_neutralise.py',
                      [PTPR, PGRO, NEUTRAL, f'{TMP}/x.gro', f'{TMP}/x.json'],
                      'not the pre-neutralisation strip of this parent')

    # --- membrane_qc.py: a truncated lipid, on a REAL 243,493-atom box ----------------
    #  one POPC atom line deleted from the validated neutral.gro.  len(popc)/134 would have
    #  returned int(44486/134) = 331 -- one lipid too few, silently, in every APL and every
    #  leaflet count downstream.
    BROKEN = f'{TMP}/neutral_one_POPC_atom_missing.gro'
    with open(NEUTRAL) as fh:
        lines = fh.readlines()
    n = int(lines[1])
    cut = next(i for i, l in enumerate(lines[2:-1], start=2) if l[5:10].strip() == 'POPC')
    assert len(lines) == n + 3, f'{NEUTRAL} is not a {n}-atom .gro'
    with open(BROKEN, 'w') as out:
        out.writelines([lines[0], f'{n - 1}\n'] + lines[2:cut] + lines[cut + 1:])
    script_must_abort('SHIPPED golffree_strip_membrane_qc.py aborts on a truncated POPC '
                      '(hardcoded /134 would have reported 331 lipids)',
                      'golffree_strip_membrane_qc.py', [f'broken={BROKEN}'],
                      'do not have a uniform atom count')

    # --- REGRESSION: the retired tautology must not come back -------------------------
    #  This project has shipped four self-certifying asserts.  The fourth was
    #  `assert rec.segid != ga.segid` in build.py, removed 2026-09-14.  Nothing above would
    #  notice it being pasted back in next to the real check, so check the source directly.
    #  Matched on the PARSE TREE, not the text: build.py's docstring quotes the removed line
    #  verbatim (that is the retained history), and a grep would flag the documentation.
    import re, ast
    TAUT = re.compile(r'^[A-Za-z_]\w*\.segid\s*!=\s*[A-Za-z_]\w*\.segid$')

    def _tautological_segid_asserts(path):
        tree = ast.parse(open(path, encoding='utf-8').read())
        return [(n.lineno, ast.unparse(n.test)) for n in ast.walk(tree)
                if isinstance(n, ast.Assert) and TAUT.match(ast.unparse(n.test))]

    me = os.path.basename(os.path.abspath(__file__))
    shipped = [f for f in sorted(os.listdir(HERE))
               if f.startswith('golffree_strip_') and f.endswith('.py') and f != me]
    offenders = {f: h for f in shipped
                 for h in [_tautological_segid_asserts(os.path.join(HERE, f))] if h}
    if offenders:
        bad('the tautological `assert rec.segid != ga.segid` is in NO shipped script',
            f'it is back in {offenders}')
    else:
        ok('the tautological `assert rec.segid != ga.segid` is in NO shipped script',
           f'{len(shipped)} files scanned')
    src = open(os.path.join(HERE, 'golffree_strip_build.py'), encoding='utf-8').read()
    if 'NOT the first contiguous block' in src and 'ri[-1] < gi[0]' in src:
        ok('golffree_strip_build.py still carries the check that REPLACED it '
           '(receptor is the first contiguous block)')
    else:
        bad('golffree_strip_build.py still carries the check that REPLACED it',
            'the replacement check is GONE from the shipped file -- the tautology was removed '
            'and nothing took its place')

    # --- PASS side at script level: the patched chain must still reproduce C3 exactly ---
    REPRO = f'{TMP}/stripped_raw.gro'
    p = _run('golffree_strip_build.py', [PTPR, PGRO, REPRO, f'{TMP}/prov.json'])
    if p.returncode != 0:
        bad('SHIPPED golffree_strip_build.py on the real C3 inputs',
            f'rc={p.returncode}: {(p.stdout + p.stderr).strip().splitlines()[-1][:160]}')
    elif not filecmp.cmp(REPRO, STRIPPED, shallow=False):
        bad('SHIPPED golffree_strip_build.py reproduces the validated C3 strip',
            'output differs from C3/build/stripped_raw.gro -- the patch CHANGED the box')
    else:
        ok('SHIPPED golffree_strip_build.py reproduces C3/build/stripped_raw.gro BYTE-IDENTICALLY',
           f'{os.path.getsize(REPRO)} bytes')
    shutil.rmtree(TMP, ignore_errors=True)

print()
print(f'  {n_pass} passed, {n_fail} failed')
sys.exit(1 if n_fail else 0)
