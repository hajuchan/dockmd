#!/usr/bin/env python3
"""Did the void fill leave the receptor UNDER-hydrated?

Test: run `gmx solvate` again on the finished structure and count how many waters it can
still squeeze in NEAR THE RECEPTOR.  The number is only interpretable against a control,
because gmx solvate at its default -scale 0.57 over-inserts everywhere; the control here is
A_lig_only, an INDEPENDENT, 200 ns-equilibrated, genuinely Golf-free OR51E2 box.  If the
stripped box admits materially more waters at the receptor surface than that control does,
the fill was short.

usage: golffree_resolvate_test.py <gmx> <out.json> tag=structure.gro ...
"""
import sys, json, subprocess, tempfile, os
import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree

GMX, OUT = sys.argv[1], sys.argv[2]
res = {}
for spec in sys.argv[3:]:
    tag, gro = spec.split('=', 1)
    with tempfile.TemporaryDirectory() as td:
        o = os.path.join(td, 'r.gro')
        subprocess.run([GMX, 'solvate', '-cp', gro, '-cs', 'spc216.gro', '-o', o],
                       capture_output=True, text=True)
        base = mda.Universe(gro)
        n0 = len(base.atoms)
        u = mda.Universe(o)
        ow = u.atoms[n0:].select_atoms('name OW')
        prot = base.select_atoms('protein and not name H*').positions
        d = cKDTree(prot).query(ow.positions, workers=-1)[0]
        V = float(np.prod(base.dimensions[:3]) / 1000.0)
        res[tag] = dict(structure=gro, box_volume_nm3=round(V, 1),
                        insertable_total=int(len(ow)),
                        insertable_per_1000nm3=round(len(ow) / V * 1000, 2),
                        insertable_within_5A_of_receptor=int((d < 5).sum()),
                        insertable_within_8A_of_receptor=int((d < 8).sum()))
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps(res, indent=1))
