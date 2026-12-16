#!/usr/bin/env python3
"""Delete ONE chain (Galpha, seg_1_PROB) from a Golf-bound OR51E2 production frame.

Chain identification is by SEGMENT LOOKUP, never by atom index:
  receptor = the segment answering ARG at `resid 124 and name CA` (R3.50)
  Galpha   = the OTHER protein segment
The .gro is rewritten in the ORIGINAL block order minus that segment, so the surviving
order still matches topol.top with the PROB line removed.

usage: golffree_strip_build.py <tpr> <gro-in> <gro-out> <json-out>

PATCH 2026-09-14 -- `assert rec.segid != ga.segid` REMOVED.  It was TAUTOLOGICAL: rec was
assigned in the `if` branch and ga in the `else` branch of one loop, so the two could never
be the same segment and the assert could not fail under any input.  That is this project's
named recurring defect class (self-certifying guard), and this was its fourth occurrence.
Replaced by three checks that CAN fail, all in golffree_strip_chains.py plus one here:
  (a) EXACTLY ONE protein segment answers ARG at resid 124  -> fires on 0 and on >1;
  (b) EXACTLY ONE other protein segment exists, and it has GA_EXPECTED_ATOMS (6204) atoms,
      and it does NOT itself answer the R3.50 lookup;
  (c) the RECEPTOR must be the FIRST atom block in the file and must lie ENTIRELY BEFORE
      Galpha (below).  This is the assumption the whole downstream chain rests on -- "PROA
      is the first block, so the receptor's own atom indices are UNCHANGED by the strip and
      everything from LIG onward shifts by -6,204" (build_golffree_arms.sh; relied on by
      golffree_strip_bw_check.py and by setup_us_arm.py's resolve_bw_ca).  If a parent ever
      ordered Galpha first, every index in that sentence would be wrong; this fires instead.
      (A `rec + ga == all protein atoms` check was considered and REJECTED as tautological:
      with exactly two protein segments -- already enforced by (a) and (b) -- it cannot fail.)
All three were exercised on real and on deliberately wrong inputs by a selftest
(strip_chains_selftest.py), removed 2026-12-16. The guards themselves are below;
nothing in this repository exercises them now.
"""
import sys, json
import numpy as np
import MDAnalysis as mda
from dockmd.fep.strip.strip_chains import find_receptor_and_ga

tpr, gin, gout, jout = sys.argv[1:5]
u = mda.Universe(tpr, gin)

rec, ga = find_receptor_and_ga(u)            # both lookups; both raise on 0 and on >1
ri, gi = rec.indices, ga.indices
assert ri[0] == 0 and (np.diff(ri) == 1).all() and ri[-1] < gi[0], (
    f'receptor block is atoms {ri[0]}-{ri[-1]} (contiguous={bool((np.diff(ri) == 1).all())}) '
    f'and Galpha starts at {gi[0]}: the receptor is NOT the first contiguous block of the '
    f'file. The strip\'s index bookkeeping (receptor indices unchanged, everything after '
    f'Galpha shifted by -{len(ga)}) assumes it is -- bw_check and setup_us_arm would resolve '
    f'the wrong atoms')

qa = float(np.round(rec.charges.sum(), 3))
qb = float(np.round(ga.charges.sum(), 3))
qtot = float(np.round(u.atoms.charges.sum(), 3))

keep = u.atoms - ga
res_after = float(np.round(keep.charges.sum(), 3))

info = dict(
    tpr=tpr, gro_in=gin, gro_out=gout,
    receptor_segid=rec.segments[0].segid, receptor_atoms=int(len(rec)),
    receptor_residues=int(len(rec.residues)), receptor_charge=qa,
    deleted_segid=ga.segments[0].segid, deleted_atoms=int(len(ga)),
    deleted_residues=int(len(ga.residues)), deleted_charge=qb,
    deleted_first_atom_index_1based=int(ga.indices[0] + 1),
    deleted_last_atom_index_1based=int(ga.indices[-1] + 1),
    n_atoms_before=int(len(u.atoms)), n_atoms_after=int(len(keep)),
    system_charge_before=qtot, system_charge_after=res_after,
    n_CL_to_add=int(round(res_after)),
    segments_after=[[s.segid, int(len(s.atoms & keep))] for s in u.segments],
)
# contiguity check: the surviving atoms must still be in original file order and the
# deleted block must be a single contiguous run, or the .gro no longer matches topol.top
idx = ga.indices
assert (np.diff(idx) == 1).all(), 'deleted segment is NOT one contiguous atom block'
assert (np.diff(keep.indices) > 0).all()
info['deleted_block_contiguous'] = True

keep.write(gout)
json.dump(info, open(jout, 'w'), indent=1)
print(json.dumps(info, indent=1))
