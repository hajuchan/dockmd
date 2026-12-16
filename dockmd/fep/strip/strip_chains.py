#!/usr/bin/env python3
"""Chain identification for the Golf-strip lineage -- ONE implementation, with guards
that can fail.  (2026-09-14)

WHY THIS FILE EXISTS.  The same six lines ("walk the segments, ask which one answers ARG
at resid 124") were copy-pasted into golffree_strip_build.py, _fillvoid.py, _neutralise.py
and _membrane_qc.py.  Three of the four copies drifted:

  * build.py     identified the receptor by lookup but then asserted `rec.segid != ga.segid`,
                 which is TAUTOLOGICAL -- rec and ga are assigned in the two branches of one
                 if/else, so they can never be the same segment and the assert cannot fail.
  * fillvoid.py  and neutralise.py identified Galpha by NEGATION and kept the LAST protein
                 segment that failed the receptor test, with no check that exactly one such
                 segment exists and no check on its size.  With three protein chains they
                 would silently delete/measure the wrong one.
  * membrane_qc.py returned the FIRST segment that matched, with no uniqueness check.

THE RULE, stated once:
  receptor = the protein segment answering `resid <RESID> and name CA` with resname <RESNAME>
             (R3.50 = ARG 124 in this numbering).  A LOOKUP.  Never "the first 5137 atoms",
             never "segment index 0".
  Galpha   = the protein segment that is NOT the receptor.  There must be EXACTLY ONE.

Every function below raises on 0 matches and on >1 matches.  Both branches were exercised
by strip_chains_selftest.py, removed 2026-12-16.  The guards are unchanged; nothing in this
repository now shows that they fire.
"""
import os

__all__ = ['protein_segments', 'find_receptor', 'find_ga', 'find_receptor_and_ga',
           'atoms_per_residue', 'GA_EXPECTED_ATOMS', 'REC_RESID', 'REC_RESNAME']

# R3.50 in this project's numbering (8F76 PDB + 3); see or51e2-residue-numbering.
REC_RESID = int(os.environ.get('GOLFFREE_REC_RESID', 124))
REC_RESNAME = os.environ.get('GOLFFREE_REC_RESNAME', 'ARG')
# Galpha (seg_1_PROB) in the shared B_lig_gs box, measured: C3/build/strip_provenance.json.
# Overridable for a different parent, but NEVER silently: a mismatch aborts.
GA_EXPECTED_ATOMS = int(os.environ.get('GOLFFREE_GA_ATOMS', 6204))


def protein_segments(u):
    """[(segment, its protein AtomGroup)] for every segment holding protein atoms."""
    out = []
    for seg in u.segments:
        ag = seg.atoms.select_atoms('protein')
        if len(ag):
            out.append((seg, ag))
    return out


def _answers_lookup(ag, resid=REC_RESID, resname=REC_RESNAME):
    ca = ag.select_atoms(f'resid {resid} and name CA')
    return len(ca) == 1 and ca.residues.resnames[0] == resname


def find_receptor(u, resid=REC_RESID, resname=REC_RESNAME):
    """The ONE protein segment answering <resname> at `resid <resid> and name CA`.

    Raises if none matches (wrong topology / wrong numbering / wrong chain selected
    upstream) or if more than one does (ambiguous -- e.g. a homodimer box, where silently
    taking the first is how the wrong-chain defect enters).
    """
    segs = protein_segments(u)
    hits = [(seg, ag) for seg, ag in segs if _answers_lookup(ag, resid, resname)]
    if len(hits) != 1:
        raise RuntimeError(
            f'receptor identification failed: {len(hits)} of {len(segs)} protein segment(s) '
            f'answer {resname} at "resid {resid} and name CA" '
            f'(segids {[s.segid for s, _ in segs]}); exactly 1 is required')
    return hits[0][1]


def find_ga(u, receptor, expected_atoms=GA_EXPECTED_ATOMS):
    """The ONE protein segment that is NOT the receptor, with its size asserted.

    `expected_atoms=None` skips only the size check; the uniqueness check always runs.
    """
    rec_segid = receptor.segments[0].segid
    others = [ag for seg, ag in protein_segments(u) if seg.segid != rec_segid]
    if len(others) != 1:
        raise RuntimeError(
            f'Galpha identification failed: {len(others)} protein segment(s) other than the '
            f'receptor ({rec_segid}); exactly 1 is required. This box is not the 2-chain '
            f'Golf-bound parent -- refusing to guess which chain to delete')
    ga = others[0]
    if _answers_lookup(ga):
        raise RuntimeError(
            f'the segment picked as Galpha ({ga.segments[0].segid}) ALSO answers '
            f'{REC_RESNAME} at resid {REC_RESID} -- receptor/Galpha are not distinguishable '
            f'by this lookup in this topology')
    if expected_atoms is not None and len(ga) != expected_atoms:
        raise RuntimeError(
            f'Galpha atom-count mismatch: {ga.segments[0].segid} has {len(ga)} protein atoms, '
            f'expected {expected_atoms}. Either this is a different parent (set '
            f'GOLFFREE_GA_ATOMS) or the wrong chain was selected')
    return ga


def find_receptor_and_ga(u, expected_ga_atoms=GA_EXPECTED_ATOMS):
    rec = find_receptor(u)
    return rec, find_ga(u, rec, expected_ga_atoms)


def atoms_per_residue(ag, label):
    """Atoms per residue, DERIVED from the topology, with homogeneity asserted.

    Replaces the hardcoded 134 (POPC) / 74 (CHL1) in golffree_strip_membrane_qc.py.
    Raises if the residues of `ag` do not all have the same atom count -- which is what a
    split/broken/truncated lipid looks like, and is exactly the condition a hardcoded
    divisor hides.
    """
    if len(ag) == 0:
        return 0, 0
    counts = {}
    for r in ag.residues:
        counts[len(r.atoms)] = counts.get(len(r.atoms), 0) + 1
    if len(counts) != 1:
        raise RuntimeError(
            f'{label}: residues do not have a uniform atom count -- {counts} '
            f'(atoms/residue -> number of residues). A hardcoded divisor would silently '
            f'return a wrong lipid count here')
    n_per = next(iter(counts))
    n_res = ag.n_residues
    if n_per * n_res != len(ag):
        raise RuntimeError(f'{label}: {n_res} residues x {n_per} atoms != {len(ag)} atoms')
    return n_res, n_per
