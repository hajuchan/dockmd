# dockmd

A docking and molecular-dynamics pipeline for GPCRs, for peptide and
small-molecule ligands.

It is built for a specific situation: **you already have measured efficacy
data**, and you want to find the structural features that explain it, then
decide which mutations would change it. It is not a de-novo affinity
predictor — experimental potency is the reference the pipeline is steered by,
not the thing it tries to guess.

> **Status: pre-first-run.** Every stage is wired and its logic is verified on
> synthetic data, but the pipeline has not yet been run end-to-end on a real
> system. See [Status and limitations](#status-and-limitations) before relying
> on a number it produces.

## Installation

```bash
pip install -e .
```

That covers every stage that runs in the base environment. Two stages need
more, and `pdbfixer` is source-only on PyPI, so conda is the reliable route:

```bash
conda install -c conda-forge openmm pdbfixer   # fix, refine_relax
pip install -e ".[fingerprint]"                # ProLIF interaction fingerprints
```

The heavy tools it drives (AlphaFold3, Boltz-2, Chai-1, RoseTTAFold-AA, smina,
Rosetta, AIMNet2, xtb, GROMACS, gmx_MMPBSA, pmx) have conflicting
dependencies, so each is **called as an external process in its own conda
environment**. Map stage to environment in the `envs:` block of your config:

```yaml
envs:
  cofold: boltz-env
  relax:  rosetta-env
  mlip:   aimnet2-env
  md:     gmx-env
  fep:    pmx-env
```

A stage whose tool is missing fails with the reason rather than being skipped
silently.

## Quick start

```bash
# 1. Pin the target's residue numbering (Ballesteros-Weinstein <-> resid)
dockmd receptor build --sequence or51e2.fasta --pdb-id 8f76 -o receptor.json

# 2. See what will actually run, before running it
dockmd plan --config config/example.yaml

# 3. Run
dockmd run --config config/example.yaml

# 4. After several ligands have been run, test what explains the efficacy data
dockmd aggregate --run propionate=runs/prop --run acetate=runs/ace \
                 --experimental efficacy.json --output aggregate.json
```

`dockmd plan` prints only the stages that will execute for your ligand type and
settings, with the reason for each one that is skipped. Run it first.

## Pipeline

```
Stage 1   cofold -> pose_select -> vs_exp
Stage 2   fix -> dock -> pose_check -> refine_redock -> refine_relax
                                    -> refine_mlip -> sqm_score
Stage 3   membrane_md -> qc -> mmgbsa -> traj -> rrcs -> rest2
Stage 4   dockmd fep       (mutation ΔΔG — a printed manual procedure)
Aggregate dockmd aggregate (many runs x efficacy data)
```

Stages 1-3 run under `dockmd run`. Stage 4 does not: `dockmd fep` prints the
steps and the exact commands, because each FEP leg is a cluster job you submit
yourself. It has two arms, and which component you remove is what fixes the
meaning of the ΔΔG:

| Removed | ΔΔG means | Modules |
|---|---|---|
| the ligand | the mutation's effect on **affinity** | `mutate.spec` -> `mutate.hybrid` -> `fep.topology_splice` -> `fep.apo_builder` -> `fep.pmx_protein` |
| Gα | the mutation's effect on **coupling** (adjacent to efficacy) | `ternary.decompose` -> `fep/strip/` (11 steps) -> the same pmx machinery |

| Stage | What it does |
|---|---|
| `cofold` | AF3 / Boltz-2 / Chai-1 / RFAA multi-model backbone prediction |
| `pose_select` | Picks the consensus model; judges whether the ensemble converged |
| `vs_exp` | Compares against an experimental structure when you supply one |
| `fix` | PDBFixer, disulfides, protonation |
| `dock` | smina docking into the pocket |
| `pose_check` | Pose validity — PoseBusters for small molecules, MolProbity plus pocket checks for peptides |
| `refine_redock` | SurfDock re-docking (optional, comparison arm) |
| `refine_relax` | Rosetta FastRelax |
| `refine_mlip` | AIMNet2 pocket refinement, before membrane insertion |
| `sqm_score` | xtb/GFN2 rescoring of the truncated pocket |
| `membrane_md` | CHARMM-GUI membrane system, equilibration, production MD |
| `qc` | Equilibration quality checks |
| `mmgbsa` | MM-GBSA/PBSA binding free energy, per-term and per-residue |
| `traj` | Trajectory metrics: RMSD, RMSF, contacts, hydrogen bonds |
| `rrcs` | Residue-residue contact score over the conserved activation pathway |
| `rest2` | REST2 replica-exchange enhanced sampling |

Stage order is defined in exactly one place, `dockmd/cli.py`, as the `STAGES`
list. Stages carry declared properties rather than special cases:

| Property | Meaning |
|---|---|
| `pose_source` | Produces a new pose ensemble (`pose_select`, `dock`) |
| `per_pose` | Runs once per pose, in `<stage>/<pose_id>/` |
| `requires_ligand` | Refused **before launching** if no ligand is present |
| `filters_poses` | Drops failing poses and continues; stops only if all fail |
| `optional` | Enabled via `stages.enable` or `--enable` |

### Manual gate

CHARMM-GUI membrane insertion cannot be automated and is needed **once per
pose**. Before `membrane_md`, the pipeline prints the pose list and the
`charmm_dir_per_pose` block to paste into your config, then exits with code 2.
Resume with `dockmd run --config <cfg> --from membrane_md`.

## Pose ensembles

The pipeline never commits to a single pose. In an occluded pocket, MD
stability is weak evidence — a wrong pose stays trapped too — so an ensemble is
carried and narrowed at each stage:

```
cofold n_cofold -> [pose_select] -> n_refine -> [refine_mlip] -> n_md -> [fep] -> n_fep
```

Reduction is stratified: when `dock` turns 5 receptor poses into 50 docked
poses, narrowing to 5 keeps one from each receptor model rather than five from
one. Conclusions are reported across all surviving poses.

## Configuration

A single YAML file, with any key overridable from the command line:

```bash
dockmd run --config my.yaml --set docking.exhaustiveness=32 --set poses.n_refine=3
```

Sequences are pasted directly into the YAML (no FASTA plumbing), and complex
partners come from named presets in `config/complexes.yaml`. See
`config/example.yaml` for every key with its rationale inline.

**The shipped presets contain no sequences.** `config/complexes.yaml` defines
the partner roles for each preset but leaves every sequence empty, so that no
sequence enters a run unverified. Before using `preset: golf`, paste the
sequences you intend to model from UniProt into that file — GNAL for
`g_alpha`, GNB1 for `g_beta`, and your Gγ subtype (GNG2, GNG13, ...) for
`g_gamma`. A preset with an empty sequence is reported by `dockmd plan` as a
configuration error with exit code 2.

Configuration is validated before any stage launches — a missing preset, an
unknown partner role, a conflicting `g_alpha` and `mini_gas`, or a sequence
that looks like a nucleotide is reported as one line and exit code 2, not a
traceback halfway through a run.

## Outputs

Each stage writes to `<output_dir>/<stage>/<pose_id>/`. Summary JSON is for
reading; the arrays for re-analysis are written beside it:

| File | Contents |
|---|---|
| `traj/frames.npz` | Per-frame RMSD, Rg, per-residue RMSF, CA coordinates, contact matrices |
| `traj/contact_matrix.csv` | Residue x ligand-atom contact frequency |
| `mmgbsa/mmgbsa_per_frame.npz` | Per-frame energy terms |
| `pose_select/pose_consensus.json` | Ensemble convergence verdict |
| `pose_check/pose_validity.json` | Per-check pass / fail / not_evaluated |
| `rrcs/rrcs.json` | RRCS and ΔRRCS over the 34 conserved residue pairs |

This matters for post-hoc work: you can re-cut a time window and recompute
RMSF, drop equilibration frames and re-average the binding energy, or look at
contacts per ligand atom, without re-running the MD.

## Reporting rules

Two conventions run through the whole codebase, because breaking them produces
numbers that look fine and are wrong:

**Unmeasured is not passed.** Every check reports `pass`, `fail` or
`not_evaluated`, and `not_evaluated` is never counted as a pass. A pose whose
geometry could not be judged comes back `incomplete`, not `pass`, and the
output names which checks were not evaluated.

**Not comparable is not zero.** When two structures share too little to
compare, the result is `None` or `NaN` — never 0. Zero reads as "perfect
agreement", which would make an unmeasurable pose the best-scoring one.

## Status and limitations

**Not yet run on real data.** All verification so far is synthetic input and
dry runs. smina's command-line flags have not been checked against an actual
install.

**Open gaps**, listed with their locations in
[`docs/design-notes.md`](docs/design-notes.md):

- MolProbity JSON schema is unread, so Ramachandran, rotamer and cis-peptide
  checks return `not_evaluated`
- Pose-specific clash attribution: the global clashscore mixes receptor-internal
  and interface clashes, so it is reported but not used as a gate
- RRCS contact-score distance thresholds could not be verified against the
  source paper; ΔRRCS rankings are unaffected, absolute values are not
- Orthosteric-pocket occupancy check
- The aggregation step averages over the pose ensemble without a gate on
  ensemble spread

**Scope.** For predicted structures, the defensible claim is classification and
ranking, not absolute ΔΔG. Potency (EC50) is not affinity: for an agonist it
contains both binding and activation, so correlating a calculated ΔG against
pEC50 rests on an assumption the aggregation step states explicitly and tests
by rank.

## Documentation

- [`docs/design-notes.md`](docs/design-notes.md) — why each stage is built this
  way, and every defect found while building it (Korean)
- [`docs/docking-benchmark-review.md`](docs/docking-benchmark-review.md) —
  literature review behind the choice of docking engine

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Juchan Ha.

The external programs this pipeline drives are **called as separate processes** and
keep their own licenses: GROMACS (LGPL-2.1), gmx_MMPBSA (GPL-3.0), smina (GPL-2.0),
AlphaFold3 / Boltz-2 / Chai-1 / RoseTTAFold-AA (each with its own terms, some
non-commercial), Rosetta and PyRosetta (separate license required), Phenix/MolProbity
(separate license). `dockmd` imports none of their code, so their terms apply to those
programs rather than to this repository. MDAnalysis, which `dockmd` does import, is
LGPL-3.0-or-later, which permits use from differently licensed software.

If you redistribute a bundle that *includes* any of the copyleft programs above,
their terms apply to that bundle — check before packaging.

## Key references

The defaults are taken from the literature rather than chosen by hand:

- Zhou et al. 2019, *eLife* — conserved activation pathway, 34 residue pairs, RRCS. [10.7554/eLife.50279](https://doi.org/10.7554/eLife.50279)
- Wang et al. 2022, *Front. Pharmacol.* — MM/PB(GB)SA benchmarks on membrane proteins; GB recommended, membrane dielectric 7.0. [10.3389/fphar.2022.1018351](https://doi.org/10.3389/fphar.2022.1018351)
- Liu et al. 2025, *J. Med. Chem.* — OR1A1 agonist SAR with MD, MM-GBSA and contact-frequency analysis. [10.1021/acs.jmedchem.5c00282](https://doi.org/10.1021/acs.jmedchem.5c00282)
- Valdés-Tresanco et al. 2021, *JCTC* — gmx_MMPBSA. [10.1021/acs.jctc.1c00645](https://doi.org/10.1021/acs.jctc.1c00645)
- Buttenschoen et al. 2024, *Chem. Sci.* — PoseBusters. [10.1039/d3sc04185a](https://doi.org/10.1039/d3sc04185a)
- Williams et al. 2017, *Protein Sci.* — MolProbity. [10.1002/pro.3330](https://doi.org/10.1002/pro.3330)
