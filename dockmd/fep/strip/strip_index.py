#!/usr/bin/env python3
"""Regenerate CHARMM-GUI index groups (SOLU / MEMB / SOLV / SOLU_MEMB / SYSTEM) for the
stripped box.  ★ The parent index.ndx CANNOT be reused: deleting 6,204 atoms shifts every
index above 5,137.  Groups are rebuilt from RESIDUE NAMES, and their definitions are
verified against the parent file (SOLU = protein+LIG, MEMB = CHL1+POPC, SOLV = ions+water;
all three contiguous in the parent, checked).

Optionally emits BULKWAT = whole TIP3 molecules whose oxygen is > MIN_D nm from every
receptor/LIG heavy atom AND outside the bilayer slab -- the only molecules genion is
allowed to convert to Cl-, so no ion is parked in the IC pocket this campaign measures.

usage: golffree_strip_index.py <gro> <out.ndx> [--bulkwat MIN_D_nm] [--pull]

PATCH 2026-09-14 -- `--pull` regenerates the two groups the C2 / C4 PARENT production mdp
needs for its flat-bottom ligand restraint (pull-group1-name = LIGGRP, group2 = POCKET).
⚠ In the parent arms these were written as HARD-CODED ATOM INDICES
(build_c4.py: POCK = [1741, 1785, ...]).  Carrying hard-coded indices into a differently
numbered build is the defect class that has already voided three PMFs in this project, and
the strip renumbers everything after the receptor by -6,204.  So both groups are re-resolved
BY LOOKUP here:
  LIGGRP = every atom of `resname LIG`   (shifted by the strip -- must be looked up)
  POCKET = `resid <R> and name CA` for the 13 pocket residues, and each one's RESNAME is
           asserted against the identity read out of the parent tpr.  The receptor is the
           first block so these indices happen to be unchanged, but the assertion is what
           makes that a checked fact rather than an assumption.
"""
import sys
import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree

# POCKET, resolved from the parent topology (build_c4.py's 13 hard-coded CA indices
# 1741/1785/1796/2466/2520/2878/2895/3272/3312/4002/4072/4117/4177 read back as these
# residues in /workspace/datasets/golf_md_5arm/c4_butyrate/prod_rep1.tpr).
POCKET_RESIDS = [111, 114, 115, 158, 161, 183, 184, 208, 211, 254, 258, 261, 265]
POCKET_RESNAMES = ['ALA', 'SER', 'THR', 'PHE', 'LEU', 'HSD', 'GLN', 'VAL', 'VAL',
                   'TYR', 'ILE', 'SER', 'ARG']

argv = sys.argv[1:]
want_pull = '--pull' in argv
if want_pull:
    argv.remove('--pull')
gro, out = argv[0], argv[1]
mind = float(argv[3]) if len(argv) > 3 and argv[2] == '--bulkwat' else None
u = mda.Universe(gro)

solu = u.select_atoms('protein or resname LIG')
memb = u.select_atoms('resname CHL1 POPC')
solv = u.select_atoms('resname POT CLA TIP3')
assert len(solu) + len(memb) + len(solv) == len(u.atoms), 'group partition does not cover the box'
for nm, g in (('SOLU', solu), ('MEMB', memb), ('SOLV', solv)):
    i = g.indices + 1
    assert (np.diff(i) == 1).all(), f'{nm} is not contiguous -- atom order changed'

groups = [('SOLU', solu.indices + 1), ('MEMB', memb.indices + 1), ('SOLV', solv.indices + 1),
          ('SOLU_MEMB', np.concatenate([solu.indices, memb.indices]) + 1),
          ('SYSTEM', u.atoms.indices + 1)]

if mind is not None:
    solute = u.select_atoms('(protein or resname LIG) and not name H*')
    zP = u.select_atoms('resname POPC and name P').positions[:, 2]
    m = np.median(zP)
    z_mid = (zP[zP > m].mean() + zP[zP < m].mean()) / 2.0
    halfslab = (zP[zP > m].mean() - zP[zP < m].mean()) / 2.0 + 5.0
    ow = u.select_atoms('resname TIP3 and name OH2')
    d = cKDTree(solute.positions).query(ow.positions, workers=-1)[0]
    ok = (d > mind * 10.0) & (np.abs(ow.positions[:, 2] - z_mid) > halfslab)
    bw = ow.residues[ok].atoms
    groups.append(('BULKWAT', bw.indices + 1))
    print(f'BULKWAT: {ok.sum()} of {len(ow)} waters  (>{mind} nm from solute, outside '
          f'|z-{z_mid:.1f}|<{halfslab:.1f} A slab)')

if want_pull:
    lig = u.select_atoms('resname LIG')
    if len(lig) == 0:
        raise RuntimeError('--pull asked for but this box has no LIG: the flat-bottom '
                           'restraint groups cannot be built for an apo arm')
    pock = []
    for rid, exp in zip(POCKET_RESIDS, POCKET_RESNAMES):
        ca = u.select_atoms(f'protein and resid {rid} and name CA')
        if len(ca) != 1:
            raise RuntimeError(f'POCKET: resid {rid} gave {len(ca)} CA atoms, expected 1')
        got = ca.residues.resnames[0]
        if got != exp:
            raise RuntimeError(f'POCKET: resid {rid} is {got}, expected {exp} -- the '
                               f'residue numbering of this box is not the parent\'s')
        pock.append(int(ca.indices[0]) + 1)
    if not all(i < int(lig.indices[0]) + 1 for i in pock):
        raise RuntimeError('POCKET indices are not all below the first LIG atom')
    groups.append(('LIGGRP', lig.indices + 1))
    groups.append(('POCKET', np.array(pock)))
    print(f'LIGGRP {len(lig)} atoms  POCKET {len(pock)} CA atoms (all resnames verified)')

with open(out, 'w') as f:
    for nm, idx in groups:
        f.write(f'[ {nm} ]\n')
        for k in range(0, len(idx), 15):
            f.write(' '.join(f'{v:6d}' for v in idx[k:k+15]) + '\n')
for nm, idx in groups:
    print(f'{nm:10s} n={len(idx):8d} first={idx[0]:8d} last={idx[-1]:8d}')
