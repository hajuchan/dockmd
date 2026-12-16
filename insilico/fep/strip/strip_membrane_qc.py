#!/usr/bin/env python3
"""Membrane / receptor QC for the Golf-strip build  (2026-09-13).

ONE metric definition applied identically BEFORE (Golf-bound parent frame) and AFTER
(stripped + resolvated + minimised + equilibrated).  Failure mode being ruled out:
vacuum collapse of the box / squeezed bilayer after 6,204 protein atoms are deleted.

METRIC CONVENTIONS -- state them on every number, never mix:
  * receptor  = the SEGMENT whose `resid 124 and name CA` is ARG (= R3.50).  A LOOKUP.
                Never "the first 5137 atoms": the strip renumbers every index.
  * z_mid     = midpoint of the two POPC-P leaflet means (2-pass; leaflets split at the
                MEDIAN P z first, because the leaflets are not equally populated).
  * thickness = <z(P)>_upper - <z(P)>_lower, POPC phosphorus only (P-P).  CHL1 has no P.
  * area per lipid, THREE variants, all from the SAME A_xy = box_x*box_y:
      apl_gross_upper / apl_gross_lower : A_xy / (lipids in that leaflet), receptor NOT
                                          subtracted.  Lipid COUNT is unchanged by the
                                          strip, so this is an exact like-for-like number.
      apl_prot_corr                     : (A_xy - A_rec) / mean leaflet count, with A_rec
                                          = xy convex-hull area of receptor heavy atoms
                                          within TM_SLAB of z_mid.
  * hydrophobic-core water = TIP3 oxygens with |z - z_mid| < CORE_HALF.  Reported twice:
      core_water_all           : includes the receptor's OWN internal waters (present in
                                 the parent too -- physiological, not a defect)
      core_water_lipid_facing  : > 0.6 nm from any receptor/LIG heavy atom = the number
                                 that would indicate a real bilayer breach
  * receptor tilt = angle(membrane normal z, 1st principal axis of the receptor TM-core
                    CA set = the project's ALIGN_CORE, resid 6-311 minus ICL2 131-142).
  * lipid COUNT   = number of POPC / CHL1 RESIDUES, taken from the topology.
                    PATCH 2026-09-14: this was `len(popc)/134` and `len(chl1)/74`, two
                    hardcoded CHARMM36 atom counts.  They are correct for this box (verified
                    134/134 and 74/74 on every residue of C3/build/neutral.gro) but they are
                    force-field- and build-specific, they were the ONLY place the lipid count
                    came from, and a truncated or split lipid would have produced a wrong
                    count with no error.  Both divisors are now DERIVED from the residue
                    decomposition by golffree_strip_chains.atoms_per_residue(), which asserts
                    that every residue of that resname has the SAME atom count and that
                    n_residues x atoms_per_residue accounts for every atom -- so a broken
                    lipid aborts instead of being rounded away.  The derived numbers are
                    reported (atoms_per_POPC / atoms_per_CHL1) so the value is on the record.
"""
import sys, json
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array
from insilico.fep.strip.strip_chains import atoms_per_residue
from insilico.fep.strip.strip_chains import find_receptor as _find_receptor_strict

CORE_HALF = 1.0
TM_SLAB   = 1.5


def hull_area(xy):
    from scipy.spatial import ConvexHull
    return float(ConvexHull(xy).volume)          # 2-D ConvexHull.volume == area


def find_receptor(u):
    """The receptor is the segment that answers ARG at resid 124 (R3.50).  Lookup, not offset.

    PATCH 2026-09-14: delegates to golffree_strip_chains.find_receptor, which additionally
    raises when MORE THAN ONE segment matches.  The old loop returned the first match, so in
    an ambiguous box it silently picked a chain instead of stopping.
    """
    return _find_receptor_strict(u)


def qc(u, tag):
    box = u.dimensions[:3] / 10.0
    at  = u.atoms
    popc_P = at.select_atoms('resname POPC and name P')
    popc   = at.select_atoms('resname POPC')
    chl1   = at.select_atoms('resname CHL1')
    watO   = at.select_atoms('(resname TIP3 and name OH2) or (resname SOL and name OW)')
    rec    = find_receptor(u)
    lig    = at.select_atoms('resname LIG')
    # lipid counts DERIVED from the topology, with per-residue homogeneity asserted
    n_popc, apr_popc = atoms_per_residue(popc, 'POPC')
    n_chl1, apr_chl1 = atoms_per_residue(chl1, 'CHL1')

    z = popc_P.positions[:, 2] / 10.0
    m = np.median(z)
    zu, zl = z[z > m].mean(), z[z < m].mean()
    z_mid = float((zu + zl) / 2.0)
    nu, nl = int((z > z_mid).sum()), int((z < z_mid).sum())
    thick = float(zu - zl)

    # cholesterol leaflet assignment by its O3 hydroxyl z
    chl_O = at.select_atoms('resname CHL1 and name O3')
    zc = chl_O.positions[:, 2] / 10.0
    cu, cl = int((zc > z_mid).sum()), int((zc < z_mid).sum())

    A_xy = float(box[0] * box[1])
    n_up, n_lo = nu + cu, nl + cl
    rec_heavy = rec.select_atoms('not name H*')
    zr = rec_heavy.positions[:, 2] / 10.0
    inslab = rec_heavy[np.abs(zr - z_mid) < TM_SLAB]
    A_rec = hull_area(inslab.positions[:, :2] / 10.0) if len(inslab) > 10 else float('nan')

    zw = watO.positions[:, 2] / 10.0
    core = watO[np.abs(zw - z_mid) < CORE_HALF]
    solute = (rec + lig).select_atoms('not name H*')
    if len(core):
        d = distance_array(core.positions, solute.positions, box=u.dimensions).min(axis=1)
        n_core_lipid = int((d > 6.0).sum())
    else:
        n_core_lipid = 0

    ca = rec.select_atoms('name CA and resid 6-311 and not resid 131-142')
    X = ca.positions - ca.positions.mean(axis=0)
    _, V = np.linalg.eigh(X.T @ X)
    tilt = float(np.degrees(np.arccos(abs(V[:, -1][2]))))

    return dict(tag=tag, n_atoms=int(len(at)), n_receptor_atoms=int(len(rec)),
                box_x_nm=round(float(box[0]), 5), box_y_nm=round(float(box[1]), 5),
                box_z_nm=round(float(box[2]), 5),
                volume_nm3=round(float(box[0]*box[1]*box[2]), 2),
                n_POPC=n_popc, n_CHL1=n_chl1,
                atoms_per_POPC=apr_popc, atoms_per_CHL1=apr_chl1,
                n_water=int(len(watO)),
                n_lipid_upper=n_up, n_lipid_lower=n_lo,
                A_xy_nm2=round(A_xy, 4), A_receptor_TM_nm2=round(A_rec, 4),
                apl_gross_upper_nm2=round(A_xy/n_up, 5), apl_gross_lower_nm2=round(A_xy/n_lo, 5),
                apl_prot_corr_nm2=round((A_xy-A_rec)/((n_up+n_lo)/2), 5),
                thickness_PP_nm=round(thick, 4), z_mid_nm=round(z_mid, 4),
                core_water_all=int(len(core)), core_water_lipid_facing=n_core_lipid,
                receptor_tilt_deg=round(tilt, 3), n_TMcore_CA=int(len(ca)))


def qc_traj(u, tag, stride, t0=None, t1=None):
    """Same metrics, averaged over frames.  A single snapshot cannot distinguish a
    deformed bilayer from a normal fluctuation, so anything measured on a trajectory is
    reported as mean +- SD over frames with the frame count stated."""
    rows = []
    for ts in u.trajectory[::stride]:
        tn = ts.time / 1000.0
        if (t0 is not None and tn < t0) or (t1 is not None and tn > t1):
            continue
        r = qc(u, tag)
        r['t_ns'] = float(ts.time / 1000.0)
        rows.append(r)
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    agg = {'tag': tag, 'n_frames': len(rows),
           't_range_ns': [rows[0]['t_ns'], rows[-1]['t_ns']]}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        agg[k] = dict(mean=round(float(v.mean()), 5),
                      sd=round(float(v.std(ddof=1)), 5) if len(v) > 1 else 0.0,
                      first=round(float(v[0]), 5), last=round(float(v[-1]), 5))
    agg['per_frame'] = {k: [round(float(r[k]), 4) for r in rows] for k in
                        ('t_ns', 'box_x_nm', 'box_z_nm', 'volume_nm3', 'thickness_PP_nm',
                         'apl_gross_upper_nm2', 'apl_gross_lower_nm2',
                         'core_water_all', 'core_water_lipid_facing', 'receptor_tilt_deg')}
    return agg


if __name__ == '__main__':
    out = []
    for spec in sys.argv[1:]:
        tag, files = spec.split('=', 1)
        parts = files.split(',')
        if len(parts) >= 3:                     # tag=tpr,xtc,stride  -> trajectory average
            u = mda.Universe(parts[0], parts[1])
            t0 = float(parts[3]) if len(parts) > 3 else None
            t1 = float(parts[4]) if len(parts) > 4 else None
            out.append(qc_traj(u, tag, int(parts[2]), t0, t1))
        else:
            out.append(qc(mda.Universe(*parts), tag))
    print(json.dumps(out, indent=1))
