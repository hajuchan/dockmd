#!/usr/bin/env python3
"""Box / area-per-lipid / pressure time series from a GROMACS .edr, with the parent's own
50-200 ns band as the yardstick.  Membrane deformation is judged in units of the PARENT'S
OWN fluctuation, not against a textbook value.

usage: golffree_box_from_edr.py <out.json> <gmx> tag=file.edr:n_up:n_lo ...
"""
import sys, json, subprocess, tempfile, os
import numpy as np



def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    if len(argv) < 4:
        raise SystemExit(__doc__)
    out, GMX = argv[1], argv[2]
    specs = argv[3:]
    
    res = {}
    for spec in specs:
        tag, rest = spec.split('=', 1)
        edr, nup, nlo = rest.split(':')
        nup, nlo = int(nup), int(nlo)
        with tempfile.TemporaryDirectory() as td:
            xvg = os.path.join(td, 'b.xvg')
            p = subprocess.run([GMX, 'energy', '-f', edr, '-o', xvg],
                               input='Box-X\nBox-Z\nVolume\nPres-XX\nPres-ZZ\n\n',
                               capture_output=True, text=True)
            if not os.path.exists(xvg):
                res[tag] = {'error': p.stdout[-2000:] + p.stderr[-2000:]}
                continue
            d = np.loadtxt(xvg, comments=['#', '@'])
        t = d[:, 0] / 1000.0
        r = {'t_range_ns': [float(t[0]), float(t[-1])], 'n_points': int(len(t))}
        for nm, c in [('box_x_nm', 1), ('box_z_nm', 2), ('volume_nm3', 3),
                      ('P_xx_bar', 4), ('P_zz_bar', 5)]:
            v = d[:, c]
            r[nm] = dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4),
                         first=round(float(v[0]), 4), last=round(float(v[-1]), 4),
                         last20pct_mean=round(float(v[t >= t[0] + 0.8*(t[-1]-t[0])].mean()), 4))
        A = d[:, 1] ** 2
        for nm, n in [('apl_gross_upper_nm2', nup), ('apl_gross_lower_nm2', nlo)]:
            v = A / n
            r[nm] = dict(mean=round(float(v.mean()), 5), sd=round(float(v.std(ddof=1)), 5),
                         last20pct_mean=round(float(v[t >= t[0]+0.8*(t[-1]-t[0])].mean()), 5))
        res[tag] = r
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()