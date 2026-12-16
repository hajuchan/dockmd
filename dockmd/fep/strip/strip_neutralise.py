#!/usr/bin/env python3
"""Neutralise the stripped box: convert N bulk TIP3 to CLA, N = the COMPUTED
residual charge of the box after the Galpha strip (+6 e for every arm built so far).

WHY NOT `gmx genion`: genion requires a CONTIGUOUS solvent group ("The solvent group
BULKWAT is not continuous"), so it cannot be restricted to bulk water, and its own
placement rule is 'most favourable electrostatic potential' -- for an anion next to a
+8 receptor whose Galpha face has just been exposed, that means parking Cl- in the
R3.50 IC pocket this campaign measures.  The substitution is therefore done here with an
explicit, deterministic, reproducible rule and no RNG:

  candidates = TIP3 whose OH2 is  (a) > 1.5 nm from every receptor/LIG heavy atom,
                                  (b) outside the bilayer slab, and
                                  (c) on the CYTOPLASMIC side -- the compartment the
                                      -6 charge was just deleted from, so local as well
                                      as global neutrality is restored
  choice     = farthest-point sampling, seeded at the candidate FARTHEST from the solute
               -> N maximally dispersed ions, identical on every re-run

Atom order is rebuilt to match topol.top exactly: PROA, LIG, CHL1, POPC, POT, CLA, TIP3.

usage: golffree_strip_neutralise.py <parent-tpr> <parent-gro> <in.gro> <out.gro> <out.json>

PATCH 2026-09-14 -- `NION = 6` WAS HARDCODED and the computed residual charge was never
read (`q_before = None` was dead).  6 happens to be right for all four arms (receptor +8.00,
Galpha -6.00, LIG -1.00 -> residual +6.00, verified per arm), but nothing in the script
checked that, so an apo arm (no LIG, residual +7) or a different parent would have been
silently under-neutralised and the run would have carried a net charge through PME.
NION is now COMPUTED from the parent topology's own charges and every step is asserted:
  (a) residual = q(parent box) - q(Galpha) must be INTEGRAL to 1e-3   -> fires on a wrong
      or partial-charge topology;
  (b) residual must be POSITIVE                                       -> this script only
      substitutes TIP3 -> CLA; a negative residual needs POT and aborts instead of
      quietly adding anions of the wrong sign;
  (c) the REBUILT box must actually contain n_CLA(in) + NION chloride residues and
      n_TIP3(in) - NION waters                                        -> fires if the
      Merge/reorder step drops or duplicates a substituted residue, which no charge
      arithmetic upstream could catch;
  (d) the .gro handed in must be the strip of THIS parent: its atom count minus
      (parent - Galpha) must be a non-negative multiple of 3 (whole added waters)
                                                                      -> fires if the
      wrong parent tpr or the wrong stage's .gro is passed.
  (e) the .gro handed in must be the PRE-NEUTRALISATION stage: its CLA and POT residue counts
      must still equal the parent's                                   -> fires if this script
      is re-run on its OWN output.

★ PATCH 2026-09-14b -- (e) ADDED, because (d) does NOT in fact catch "the wrong stage's .gro"
  and the note above over-claimed.  (d) only rejects an atom-count difference that is not a
  multiple of 3, and the script's own output differs from its input by exactly 2 atoms per
  substituted water: 243,493 - 238,198 = 5,295 = 3 x 1,765, so it passes.  MEASURED on the
  validated C3 box: `golffree_strip_neutralise.py <ptpr> <pgro> neutral.gro ...` exits 0,
  substitutes SIX MORE waters (167 -> 173 -> 179 CLA), writes a box that is at -6 e, and
  reports "net_charge_after_neutralisation_e": 1.9e-05 -- a provenance file asserting a
  neutrality that is false.  Re-running a build step is the single most likely operator error
  in this chain, so it must abort, not proceed.  Guard (c) cannot see it either: CLA still goes
  up by exactly NION.  Was exercised on the real neutral.gro by strip_chains_selftest.py
  section [4], removed 2026-12-16.
"""
import sys, json
import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree
from dockmd.fep.strip.strip_chains import find_receptor_and_ga

ptpr, pgro, gin, gout, jout = sys.argv[1:6]

par = mda.Universe(ptpr, pgro)
_rec, ga = find_receptor_and_ga(par)     # exactly one receptor, exactly one Galpha (6204)
z_ga = float(ga.positions[:, 2].mean())

# ---- ion count: COMPUTED from the parent's charges, never a constant ------------------
q_parent = float(par.atoms.charges.sum())
q_ga = float(ga.charges.sum())
q_resid = q_parent - q_ga                       # charge left in the box after the strip
NION = int(round(q_resid))
assert abs(q_resid - NION) < 1e-3, (
    f'residual charge {q_resid:+.6f} e is not integral -- refusing to guess an ion count')
assert NION > 0, (
    f'residual charge is {NION:+d} e; this script only substitutes TIP3 -> CLA and cannot '
    f'neutralise a negative residual (that needs POT). Aborting rather than adding the '
    f'wrong ion')

u = mda.Universe(gin)
_n_strip = len(par.atoms) - len(ga)
_added = len(u.atoms) - _n_strip
assert _added >= 0 and _added % 3 == 0, (
    f'{gin} has {len(u.atoms)} atoms; the strip of {ptpr} has {_n_strip}, so the void fill '
    f'added {_added} atoms -- not a whole number of 3-site waters. This .gro is not the '
    f'void-filled strip of this parent')
for _rn in ('CLA', 'POT'):
    _n_in = len(u.select_atoms(f'resname {_rn}').residues)
    _n_par = len(par.select_atoms(f'resname {_rn}').residues)
    assert _n_in == _n_par, (
        f'{gin} holds {_n_in} {_rn} residues but the parent {ptpr} holds {_n_par}: this is not '
        f'the pre-neutralisation strip of this parent. The most likely cause is running this '
        f'script on its OWN output -- which guard (d) cannot see (the two boxes differ by a '
        f'multiple of 3 atoms) and which would substitute another {NION} waters and write a '
        f'box at {-NION:+d} e while still reporting net ~0')

zP = u.select_atoms('resname POPC and name P').positions[:, 2]
m = np.median(zP)
zu, zl = zP[zP > m].mean(), zP[zP < m].mean()
z_mid = (zu + zl) / 2.0
halfslab = (zu - zl) / 2.0 + 5.0
cyto_is_upper = z_ga > z_mid

solute = u.select_atoms('(protein or resname LIG) and not name H*')
ow = u.select_atoms('resname TIP3 and name OH2')
d = cKDTree(solute.positions).query(ow.positions, workers=-1)[0]
zw = ow.positions[:, 2]
side = (zw > z_mid) if cyto_is_upper else (zw < z_mid)
cand = np.where((d > 15.0) & (np.abs(zw - z_mid) > halfslab) & side)[0]
assert len(cand) >= NION * 100, f'only {len(cand)} bulk-cytoplasmic candidates'

P = ow.positions[cand]
pick = [int(np.argmax(d[cand]))]
dm = np.linalg.norm(P - P[pick[0]], axis=1)
while len(pick) < NION:
    j = int(np.argmax(dm)); pick.append(j)
    dm = np.minimum(dm, np.linalg.norm(P - P[j], axis=1))
chosen = ow.residues[cand[pick]]

# ---- rebuild in topol.top block order ------------------------------------------------
# counted BEFORE the resname mutation below, which edits `u` in place
n_cla_in = len(u.select_atoms('resname CLA').residues)
n_tip3_in = len(u.select_atoms('resname TIP3').residues)
n_atoms_in = len(u.atoms)
new_cl_res = chosen
keepwat = u.select_atoms('resname TIP3') - new_cl_res.atoms
blocks = [u.select_atoms('protein'), u.select_atoms('resname LIG'),
          u.select_atoms('resname CHL1'), u.select_atoms('resname POPC'),
          u.select_atoms('resname POT'), u.select_atoms('resname CLA')]
# the NION substituted oxygens become the new CLA atoms
newcl = new_cl_res.atoms.select_atoms('name OH2')
newcl.names = 'CLA'
for a in newcl:
    a.residue.resname = 'CLA'
# PATCH 2026-09-14b -- the APO arm has NO LIG and `mda.Merge` raises
# "cannot merge empty AtomGroup" on a zero-length argument, so the apo build died here.
# Empty blocks are dropped, but ONLY after asserting that the only block allowed to be
# empty is LIG and that the box really carries no ligand -- an empty PROTEIN / POPC /
# TIP3 block is a broken input and must still abort.
BLOCK_NAMES = ['protein', 'LIG', 'CHL1', 'POPC', 'POT', 'CLA']
for _nm, _b in zip(BLOCK_NAMES, blocks):
    if len(_b) == 0 and _nm != 'LIG':
        raise RuntimeError(
            f'block {_nm} is EMPTY in {gin} -- this is not a strippable CHARMM-GUI box; '
            f'refusing to silently drop it from the rebuild')
n_lig_atoms = int(len(blocks[1]))
nonempty = [b for b in blocks if len(b)] + [newcl, keepwat]
assert len(nonempty) == len(blocks) + 2 - (1 if n_lig_atoms == 0 else 0)
merged = mda.Merge(*nonempty)
merged.dimensions = u.dimensions

# (c) the rebuild must have moved exactly NION residues from TIP3 to CLA
n_cla_out = len(merged.select_atoms('resname CLA').residues)
n_tip3_out = len(merged.select_atoms('resname TIP3').residues)
assert n_cla_out == n_cla_in + NION and n_tip3_out == n_tip3_in - NION, (
    f'rebuild lost track of the substitution: CLA {n_cla_in} -> {n_cla_out} '
    f'(expected {n_cla_in + NION}), TIP3 {n_tip3_in} -> {n_tip3_out} '
    f'(expected {n_tip3_in - NION})')
assert len(merged.atoms) == n_atoms_in - 2 * NION, (
    f'atom count {len(merged.atoms)} != {n_atoms_in - 2 * NION} '
    f'({n_atoms_in} in, minus 2 H per substituted water)')
merged.atoms.write(gout)

info = dict(n_CLA_added=NION,
            parent_box_charge_e=round(q_parent, 6),
            deleted_Galpha_charge_e=round(q_ga, 6),
            residual_charge_after_strip_e=round(q_resid, 6),
            net_charge_after_neutralisation_e=round(q_resid - NION, 6),
            void_fill_atoms_added=int(_added),
            z_mid_A=round(float(z_mid), 2), z_Galpha_mean_A=round(z_ga, 2),
            cytoplasmic_side='upper (z > z_mid)' if cyto_is_upper else 'lower (z < z_mid)',
            n_bulk_cytoplasmic_candidates=int(len(cand)),
            chosen_water_resids=[int(r.resid) for r in chosen],
            chosen_positions_A=[[round(float(v), 2) for v in p] for p in P[pick]],
            min_pair_separation_A=round(float(min(
                np.linalg.norm(P[pick][i] - P[pick][j])
                for i in range(NION) for j in range(i + 1, NION))), 2),
            min_dist_to_solute_A=round(float(d[cand][pick].min()), 2),
            n_CLA_after=int(len(blocks[5]) + NION),
            n_TIP3_after=int(len(keepwat) / 3),
            n_LIG_atoms=n_lig_atoms,
            n_atoms_after=int(len(merged.atoms)))
json.dump(info, open(jout, 'w'), indent=1)
print(json.dumps(info, indent=1))
