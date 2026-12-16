#!/usr/bin/env python3
"""Keep ONLY the gmx-solvate waters that land in the volume the deleted Galpha vacated.

`gmx solvate` fills every gap in the box, including lipid-tail gaps that the 180 ns
production frame had already equilibrated (7,320 waters here).  Adding those would be a
new build, not a strip.  The waters this job wants are exactly the ones occupying the
protein-shaped cavity left by the deleted chain.

RULE (deterministic, no random seed):
  keep a NEW water iff  min-dist(OW, deleted-Galpha atom positions) <= R_VOID nm
                  AND   |z(OW) - z_mid| >= CORE_HALF   (never seed the bilayer core)
R_VOID = 0.40 nm: inside a folded protein no point is further than ~0.4 nm from an atom
centre, so the union of 0.40 nm spheres about the deleted atoms IS the vacated volume
plus the ~1 water-layer shell that must now wet the exposed receptor face.

usage: golffree_strip_fillvoid.py <parent-tpr> <parent-gro> <solv_full.gro> <n_kept_atoms>
                                  <out.gro> <out.json>

PATCH 2026-09-14 -- two unasserted assumptions closed.

(1) GALPHA WAS IDENTIFIED BY NEGATION AND POSITION.  The old loop kept the LAST protein
    segment that FAILED the R3.50 test, with no positive receptor lookup, no check that
    exactly one such segment exists, and no check on its size.  With three protein chains
    (or with a parent whose receptor numbering differs) it would have silently defined the
    "void" from the wrong chain and placed the new waters in the wrong place -- and the
    only visible symptom would have been a slightly different water count.  Now:
      * the RECEPTOR is found by LOOKUP (the one protein segment answering ARG at resid
        124 = R3.50) and exactly one must match;
      * GALPHA is the one OTHER protein segment -- exactly one must exist -- and its atom
        count must equal GA_EXPECTED_ATOMS (6,204, measured; C3/build/strip_provenance.json).
    Both live in golffree_strip_chains.py and both raise on 0 and on >1 matches.

(2) THE SOLVATE OUTPUT WAS SPLIT BY BARE INDEX.  `old = u.atoms[:nkeep]` trusted an integer
    typed on the command line.  Too SMALL was caught downstream (the resname check below
    would see non-SOL atoms in `new`); too LARGE BY A WHOLE WATER WAS NOT -- the tail of the
    original box would have been silently reclassified as "newly added water" and part of the
    real solvent deleted.
    ⚠ MEASURED 2026-09-14b, because the first version of this note over-claimed.  An overshoot
    that is NOT a multiple of 3 trips the pre-existing `len(ow) * 3 == len(new)`: the pre-patch
    script does abort on nkeep = 238199.  A WHOLE-WATER overshoot slips through every old
    check -- pre-patch on nkeep = 238201 exits 0, reports 7,319 offered waters instead of
    7,320, and writes a 243,508-atom box in place of the validated 243,505 (different md5),
    with no error anywhere.  That is the silent corruption the guards below close, and both
    cases were exercised in strip_chains_selftest.py section [4], removed 2026-12-16.
    Two guards added:
      * nkeep must equal the strip size computed from the parent itself,
        len(parent) - len(Galpha);
      * `old` must contain NO gmx-solvate SOL residues, i.e. the split lands exactly on the
        boundary between the pre-existing box and the added waters.
"""
import sys, json
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array
from dockmd.fep.strip.strip_chains import find_receptor_and_ga

R_VOID, CORE_HALF = 4.0, 10.0          # Angstrom
ptpr, pgro, sgro, nkeep, gout, jout = sys.argv[1:7]
nkeep = int(nkeep)

par = mda.Universe(ptpr, pgro)
_rec, ga = find_receptor_and_ga(par)   # exactly one receptor, exactly one Galpha (6204 atoms)
GA = ga.positions.copy()

n_strip = len(par.atoms) - len(ga)
assert nkeep == n_strip, (
    f'n_kept_atoms={nkeep} but the strip of {ptpr} has {n_strip} atoms '
    f'({len(par.atoms)} - {len(ga)}). Splitting the solvate output at the wrong index would '
    f'silently reclassify real solvent as newly-added water')

u = mda.Universe(sgro)
assert len(u.atoms) > nkeep
old = u.atoms[:nkeep]
new = u.atoms[nkeep:]
assert set(np.unique(new.resnames)) == {'SOL'}, np.unique(new.resnames)
assert 'SOL' not in set(np.unique(old.resnames)), (
    f'the first {nkeep} atoms of {sgro} already contain gmx-solvate SOL residues -- the '
    f'split point is past the start of the added block')
ow = new.select_atoms('name OW')
assert len(ow) * 3 == len(new)

# bilayer mid-plane from the KEPT POPC phosphorus atoms (2-pass, leaflets are unequal)
zP = old.select_atoms('resname POPC and name P').positions[:, 2]
m = np.median(zP)
z_mid = float((zP[zP > m].mean() + zP[zP < m].mean()) / 2.0)

d = distance_array(ow.positions, GA, box=u.dimensions).min(axis=1)
in_void = d <= R_VOID
in_core = np.abs(ow.positions[:, 2] - z_mid) < CORE_HALF
sel = in_void & ~in_core

keep_res = ow.residues[sel]
kept = old + keep_res.atoms
# rename SPC216 SOL/OW/HW1/HW2 -> CHARMM TIP3/OH2/H1/H2 so TIP3.itp matches
for a in keep_res.atoms:
    a.residue.resname = 'TIP3'
kept.select_atoms('resname TIP3 and name OW').names = 'OH2'
kept.select_atoms('resname TIP3 and name HW1').names = 'H1'
kept.select_atoms('resname TIP3 and name HW2').names = 'H2'
kept.write(gout)

# void volume by grid (0.1 nm), independent of how many waters were placed
lo, hi = GA.min(0) - 3.0, GA.max(0) + 3.0
gx = [np.arange(lo[i], hi[i], 1.0) for i in range(3)]
G = np.stack(np.meshgrid(*gx, indexing='ij'), -1).reshape(-1, 3)
sub = np.random.default_rng(0).choice(len(G), size=min(400000, len(G)), replace=False)
G = G[sub]
from scipy.spatial import cKDTree
dg_ga = cKDTree(GA).query(G)[0]
kh = old.select_atoms('not name H*')
dg_keep = cKDTree(kh.positions).query(G)[0]
vox = (1.0**3) * (len(np.arange(lo[0], hi[0], 1.0)) * len(np.arange(lo[1], hi[1], 1.0)) *
                  len(np.arange(lo[2], hi[2], 1.0))) / len(G)
void_A3 = float(((dg_ga <= 2.4) & (dg_keep >= 3.0)).sum() * vox)

info = dict(new_waters_offered=int(len(ow)), kept_in_void=int(sel.sum()),
            rejected_not_in_void=int((~in_void).sum()),
            rejected_bilayer_core=int((in_void & in_core).sum()),
            R_VOID_A=R_VOID, CORE_HALF_A=CORE_HALF, z_mid_A=round(z_mid, 3),
            void_volume_A3_grid=round(void_A3, 1),
            void_volume_per_kept_water_A3=round(void_A3/max(1, int(sel.sum())), 2),
            n_atoms_out=int(len(kept)), n_TIP3_out=int(len(kept.select_atoms(
                '(resname TIP3 and name OH2)'))))
json.dump(info, open(jout, 'w'), indent=1)
print(json.dumps(info, indent=1))
