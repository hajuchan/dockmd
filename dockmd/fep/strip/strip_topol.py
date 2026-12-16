#!/usr/bin/env python3
"""Write topol_golffree.top for a stripped box, DERIVED from the parent's own topology.

The C3 pilot's topol_golffree.top was written by hand.  For apo / C2 / C4 the molecule
counts differ per arm (apo has no LIG and one more CLA / three more TIP3 than C3), so the
file is generated instead -- but generated from the PARENT'S OWN #include list, so each arm
keeps its own force field, its own ligand .itp and its own extra-parameter file.  Nothing
is invented here: the include list is the parent's minus the Galpha line, and every count
in [ molecules ] is COUNTED off the neutralised .gro, not carried over.

usage: golffree_strip_topol.py <parent.top> <neutral.gro> <out.top> <out.json>

GUARDS (each one can fail):
  * the parent [ molecules ] block must contain exactly one Galpha line (PROB) and it is
    removed; 0 or >1 aborts;
  * every molecule name surviving in [ molecules ] must be present in the .gro, and every
    resname in the .gro must appear in [ molecules ] -- no silent drop either way;
  * the .gro's residues must appear in the SAME ORDER as the [ molecules ] block (GROMACS
    matches topology to coordinates positionally: a mismatch is a silently wrong system);
  * counts are taken from the .gro; the parent's numbers are only reported for the diff.
"""
import sys, json, os, re
import MDAnalysis as mda

GA_MOL = os.environ.get('GOLFFREE_GA_MOLNAME', 'PROB')
ptop, gro, out, jout = sys.argv[1:5]

txt = open(ptop).read()
lines = txt.splitlines()

# ---- includes: keep the parent's, drop the Galpha itp, make every path absolute ----------
pdir = os.path.dirname(os.path.abspath(ptop))
inc = []
for ln in lines:
    m = re.match(r'\s*#include\s+"([^"]+)"', ln)
    if not m:
        continue
    path = m.group(1)
    if os.path.basename(path) == f'{GA_MOL}.itp':
        continue
    ap = path if os.path.isabs(path) else os.path.join(pdir, path)
    if not os.path.exists(ap):
        raise RuntimeError(f'#include target does not exist: {ap} (from {ln.strip()})')
    inc.append(ap)
if not inc:
    raise RuntimeError(f'no #include lines found in {ptop}')

# ---- parent [ molecules ] ----------------------------------------------------------------
i = next(k for k, ln in enumerate(lines) if ln.strip().startswith('[') and
         'molecules' in ln.lower())
pmol = []
for ln in lines[i + 1:]:
    ln = ln.split(';')[0].strip()
    if not ln:
        continue
    if ln.startswith('['):
        break
    name, n = ln.split()
    pmol.append((name, int(n)))
ga_hits = [k for k, (nm, _) in enumerate(pmol) if nm == GA_MOL]
if len(ga_hits) != 1:
    raise RuntimeError(f'{ptop} [molecules] has {len(ga_hits)} {GA_MOL} lines; exactly 1 required')
kept = [(nm, n) for nm, n in pmol if nm != GA_MOL]

# ---- counts, COUNTED off the stripped .gro ------------------------------------------------
u = mda.Universe(gro)
resnames = u.residues.resnames
# molecule name -> the resname(s) that realise it.  PROA is one molecule of many residues.
order, counts = [], {}
prev = None
for rn in resnames:
    if rn != prev:
        order.append(rn)
        prev = rn
    counts[rn] = counts.get(rn, 0) + 1

prot = u.select_atoms('protein')
n_prot_res = prot.n_residues
gro_mol = []          # (molname, count) in .gro order
seen_protein = False
for rn in order:
    if rn in set(prot.residues.resnames):
        if not seen_protein:
            gro_mol.append(('PROA', 1))
            seen_protein = True
        continue
    gro_mol.append((rn, counts[rn]))

names_top = [nm for nm, _ in kept]
names_gro = [nm for nm, _ in gro_mol]
if names_top != names_gro:
    raise RuntimeError(f'molecule ORDER differs: topology {names_top} vs coordinates '
                       f'{names_gro}. GROMACS matches these positionally -- aborting')

body = ''.join(f'#include "{p}"\n' for p in inc)
mols = ''.join(f'{nm:<6s}\t{n:12d}\n' for nm, n in gro_mol)
open(out, 'w').write(
    ';; Golf-free stripped topology, GENERATED from the parent by\n'
    ';; golffree_strip_topol.py -- includes are the parent\'s minus %s.itp; every count in\n'
    ';; [ molecules ] is counted off %s.\n\n' % (GA_MOL, os.path.basename(gro)) +
    '; Include forcefield parameters\n' + body +
    '\n[ system ]\n; Name\nTitle\n\n[ molecules ]\n; Compound\t#mols\n' + mols)

info = dict(parent_top=os.path.abspath(ptop), gro=os.path.abspath(gro),
            out_top=os.path.abspath(out), includes=inc,
            deleted_molecule=GA_MOL,
            parent_molecules={nm: n for nm, n in pmol},
            stripped_molecules={nm: n for nm, n in gro_mol},
            n_protein_residues=int(n_prot_res),
            n_atoms_gro=int(len(u.atoms)))
json.dump(info, open(jout, 'w'), indent=1)
print(json.dumps(info, indent=1))
