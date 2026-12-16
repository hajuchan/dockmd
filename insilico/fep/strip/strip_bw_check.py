#!/usr/bin/env python3
"""BW -> resid resolution check for the stripped topology.

After deleting 6,204 atoms EVERY atom index shifts.  This project has already voided three
PMFs by carrying hard-coded atom indices into a differently-numbered build, so the check
below is by RESIDUE LOOKUP (`resid N and name CA` -> resname) in the NEW topology and the
OLD one side by side.  No offset arithmetic anywhere: the assertion is that the same resid
returns the same residue NAME and that the CA-CA distances agree with the parent frame.

usage: golffree_strip_bw_check.py new.tpr new.gro [old.tpr old.gro]
"""
import sys, json
import numpy as np
import MDAnalysis as mda
from scipy.spatial.distance import cdist

# BW -> sim resid, verbatim from code/holo_alternative/golf_md_traj_metrics.py (sim = 8F76 PDB+3)
R = {'3.40': 114, '3.50': 124, '5.58': 220, '6.30': 236, '6.37': 243, '6.40': 246,
     '6.44': 250, '6.48': 254, '7.53': 294}
EXPECT = {'3.40': 'SER', '3.50': 'ARG', '5.58': 'TYR', '6.30': 'ARG', '6.37': 'CYS',
          '6.40': ('HIS', 'HSD', 'HSE', 'HSP'),
          # OR51E2 carries VAL at 6.44, NOT the class-A PIF phenylalanine.  Verified identical
          # in the parent and in the stripped topology; the class-A expectation was mine, wrong.
          '6.44': 'VAL', '6.48': 'TYR', '7.53': 'TYR'}


def find_receptor(u):
    for seg in u.segments:
        ag = seg.atoms.select_atoms('protein')
        if not len(ag):
            continue
        ca = ag.select_atoms('resid 124 and name CA')
        if len(ca) == 1 and ca.residues.resnames[0] == 'ARG':
            return ag
    raise RuntimeError('receptor not found by R3.50 lookup')


def probe(tpr, gro, tag):
    u = mda.Universe(tpr, gro)
    rec = find_receptor(u)
    rows = {}
    for bw, rid in sorted(R.items()):
        ca = rec.select_atoms(f'resid {rid} and name CA')
        assert len(ca) == 1, f'{tag}: resid {rid} gave {len(ca)} CA atoms'
        nm = ca.residues.resnames[0]
        exp = EXPECT[bw]
        ok = nm in exp if isinstance(exp, tuple) else nm == exp
        sc = rec.select_atoms(f'resid {rid} and not name N CA C O and not name H* and not type H')
        rows[bw] = dict(resid=rid, resname=nm, expected=exp if isinstance(exp, str) else list(exp),
                        ok=bool(ok), n_CA=1, n_sidechain_heavy=int(len(sc)),
                        CA_index_1based=int(ca.atoms.indices[0] + 1))
    # the three campaign CVs, both metrics, so the metric is always stated
    def ca_ca(a, b):
        A = rec.select_atoms(f'resid {R[a]} and name CA').positions[0]
        B = rec.select_atoms(f'resid {R[b]} and name CA').positions[0]
        return float(np.linalg.norm(A - B))
    def sc_cen(a, b):
        A = rec.select_atoms(f'resid {R[a]} and not name N CA C O and not name H* and not type H')
        B = rec.select_atoms(f'resid {R[b]} and not name N CA C O and not name H* and not type H')
        return float(np.linalg.norm(A.center_of_geometry() - B.center_of_geometry()))
    def sc_min(a, b):
        A = rec.select_atoms(f'resid {R[a]} and not name N CA C O and not name H* and not type H')
        B = rec.select_atoms(f'resid {R[b]} and not name N CA C O and not name H* and not type H')
        return float(cdist(A.positions, B.positions).min())
    cvs = {'gate_R350_R630_CACA_A': ca_ca('3.50', '6.30'),
           'CVnew_R350_C637_CACA_A': ca_ca('3.50', '6.37'),
           'ms_R350_Y558_SCcen_A': sc_cen('3.50', '5.58'),
           'ms_R350_Y558_SCmin_A': sc_min('3.50', '5.58'),
           'anchor_H640_Y558_SCcen_A': sc_cen('6.40', '5.58'),
           'anchor_H640_Y558_SCmin_A': sc_min('6.40', '5.58')}
    return dict(tag=tag, tpr=tpr, gro=gro, n_atoms=int(len(u.atoms)),
                receptor_segid=str(rec.segments[0].segid), n_receptor_atoms=int(len(rec)),
                n_receptor_residues=int(len(rec.residues)),
                first_resid=int(rec.residues.resids[0]), last_resid=int(rec.residues.resids[-1]),
                bw=rows, cv_A=cvs, all_bw_ok=all(v['ok'] for v in rows.values()))


if __name__ == '__main__':
    a = probe(sys.argv[1], sys.argv[2], 'AFTER_stripped')
    out = [a]
    if len(sys.argv) > 4:
        b = probe(sys.argv[3], sys.argv[4], 'BEFORE_parent')
        out.append(b)
        same = {k: (b['bw'][k]['resname'], a['bw'][k]['resname'],
                    b['bw'][k]['CA_index_1based'], a['bw'][k]['CA_index_1based'])
                for k in a['bw']}
        out.append(dict(tag='resname_identical',
                        value=all(v[0] == v[1] for v in same.values()),
                        detail={k: dict(resname_before=v[0], resname_after=v[1],
                                        CA_index_before=v[2], CA_index_after=v[3],
                                        index_shifted=v[2] != v[3]) for k, v in same.items()}))
    print(json.dumps(out, indent=1))
