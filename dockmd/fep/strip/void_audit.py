#!/usr/bin/env python3
"""Measure the volume the deleted Galpha actually vacated, and how well it got filled.

Three DIFFERENT volumes get conflated when people say 'the void'; all three are reported:
  ga_vdw_envelope_A3      grid points within 2.0 A of a deleted Ga atom centre = the space
                          the chain's atoms themselves occupied
  newly_available_A3      grid points a WATER OXYGEN CENTRE can now occupy and could not
                          before: > 2.8 A from every kept heavy atom AND < 2.8 A from some
                          deleted Ga atom.  THIS is the number that sets the water count.
  expected_waters         newly_available_A3 * 0.0334 waters/A^3 (bulk TIP3 at 310 K)
and then the achieved local density of the waters actually placed there.

usage: golffree_void_audit.py <parent-tpr> <parent-gro> <stripped.gro> <filled.gro> <out.json>
"""
import sys, json
import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree

ptpr, pgro, sgro, fgro, jout = sys.argv[1:6]
BULK = 0.0334          # water oxygens per A^3 at 310 K, 1 bar
STEP = 1.0             # grid spacing, A

par = mda.Universe(ptpr, pgro)
ga = None
for seg in par.segments:
    ag = seg.atoms.select_atoms('protein')
    if not len(ag):
        continue
    ca = ag.select_atoms('resid 124 and name CA')
    if not (len(ca) == 1 and ca.residues.resnames[0] == 'ARG'):
        ga = ag
assert ga is not None, 'Galpha not identified'
GA = ga.positions

kept = mda.Universe(sgro).select_atoms('not name H*').positions
lo, hi = GA.min(0) - 6, GA.max(0) + 6
ax = [np.arange(lo[i], hi[i], STEP) for i in range(3)]
G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3).astype(np.float32)
dk = cKDTree(kept).query(G, workers=-1)[0]
dg = cKDTree(GA).query(G, workers=-1)[0]
avail = (dk > 2.8) & (dg < 2.8)
V = float(avail.sum() * STEP ** 3)
Venv = float((dg < 2.0).sum() * STEP ** 3)

fu = mda.Universe(fgro)
ow = fu.select_atoms('resname TIP3 and name OH2').positions
dow_k = cKDTree(kept).query(ow, workers=-1)[0]
dow_g = cKDTree(GA).query(ow, workers=-1)[0]
nin = int(((dow_k > 2.8) & (dow_g < 2.8)).sum())

info = dict(grid_step_A=STEP, grid_points=int(len(G)),
            ga_atoms=int(len(GA)), ga_vdw_envelope_A3=round(Venv, 1),
            newly_available_A3=round(V, 1),
            expected_waters_at_bulk_density=int(round(V * BULK)),
            water_O_in_newly_available_region=nin,
            achieved_density_per_A3=round(nin / V, 5), bulk_density_per_A3=BULK,
            achieved_fraction_of_bulk=round(nin / V / BULK, 4))
json.dump(info, open(jout, 'w'), indent=1)
print(json.dumps(info, indent=1))
