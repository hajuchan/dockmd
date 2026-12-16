#!/usr/bin/env python3
"""TM5-TM6 PACKING — the step the canonical mechanism puts between TM6 rotation and Golf binding.

Choi 2023 explains OR activation by TM5-TM6 packing (not an ionic lock), and this project had never
measured it.  The observable is DEFINED FROM THE EXPERIMENTAL PAIR first (2026-09-22):

  8W77 (inactive) -> 8HTI (active), TM5 x TM6 heavy-atom contacts
      whole interface   < 4.5 A :  31 -> 65   (+110 %)      <- the activation signal
                        < 5.5 A :  99 -> 253  (+156 %)
      cytoplasmic half  < 4.5 A :  31 -> 34   (+10 %)       <- nearly unchanged
  Largest Ca-Ca changes are ALL at the EXTRACELLULAR end: TM5 5.33-5.38 x TM6 6.56-6.60 close by
  5.5-6.4 A.  So the rearrangement is LIGAND-proximal, not Golf-proximal - the pocket closing around
  the odorant, and F155(4.57)/L158(4.60) line exactly that pocket.

Interface distances are interatomic, hence frame-independent: no superposition is needed and TM5's
membership in the stage-1 fitting core is irrelevant here.
Residues resolved by LOOKUP with a resname assertion where one is defined.
usage: tm5_tm6_packing.py <out.json> [--offset N] <sysdir|tag=top,traj> ...
"""
import sys, json, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, MDAnalysis as mda
from scipy.spatial.distance import cdist
ST='/workspace/datasets/results/paper1/stage1_drivability'
AX=json.load(open(f'{ST}/cv/axis.json')); SIM=AX['sim_resid']
TM5=[f'5.{i}' for i in range(32,65)]; TM6=[f'6.{i}' for i in range(30,61)]
EC5=[f'5.{i}' for i in range(33,39)]; EC6=[f'6.{i}' for i in range(56,61)]
IC5=[f'5.{i}' for i in range(50,65)]; IC6=[f'6.{i}' for i in range(30,49)]
EXPECT={'3.50':('ARG',),'5.58':('TYR',),'6.40':('HIS','HSD','HSE','HSP'),'6.48':('TYR',)}
REF={'contacts45_all':(31,65),'contacts55_all':(99,253),'contacts45_ic':(31,34)}
def heavy(p,bws,off):
    ids=[]
    for b in bws:
        if b not in SIM: continue
        ids+=list(p.select_atoms(f'resid {SIM[b]+off} and not name H* and not type H').indices)
    return np.array(ids,dtype=int)
def cas(p,bws,off):
    out=[]
    for b in bws:
        if b not in SIM: continue
        a=p.select_atoms(f'resid {SIM[b]+off} and name CA')
        if len(a)==1: out.append(int(a.indices[0]))
    return np.array(out,dtype=int)
def measure(tag,top,traj,off,out,stride=1):
    u=mda.Universe(top,traj) if traj else mda.Universe(top)
    p=u.select_atoms('protein')
    for b,exp in EXPECT.items():                     # guard that CAN fire
        a=p.select_atoms(f'resid {SIM[b]+off} and name CA')
        assert len(a)==1 and a.residues.resnames[0] in exp, f'{tag}: BW {b} -> {a.residues.resnames if len(a) else "none"}'
    i5,i6=heavy(p,TM5,off),heavy(p,TM6,off)
    e5,e6=cas(p,EC5,off),cas(p,EC6,off)
    j5,j6=heavy(p,IC5,off),heavy(p,IC6,off)
    c45=[];c55=[];ic45=[];ecd=[]
    for k,ts in enumerate(u.trajectory):
        if k%stride: continue
        P=u.atoms.positions.astype(float)
        D=cdist(P[i5],P[i6]); c45.append(int((D<4.5).sum())); c55.append(int((D<5.5).sum()))
        ic45.append(int((cdist(P[j5],P[j6])<4.5).sum()))
        ecd.append(float(cdist(P[e5],P[e6]).mean()))
    f=lambda v: dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else 0.0,n=len(v))
    out[tag]=dict(contacts45_all=f(c45),contacts55_all=f(c55),contacts45_ic=f(ic45),
                  EC_end_CaCa_mean_A=f(ecd))
    print(f"  {tag:34s} n={len(c45):5d}  <4.5Å 전체 {np.mean(c45):6.1f}  <5.5Å {np.mean(c55):6.1f}"
          f"  IC절반 {np.mean(ic45):5.1f}  EC끝 Cα {np.mean(ecd):6.2f} Å", flush=True)
if __name__=='__main__':
    a=sys.argv[1:]; outp=a.pop(0); off=0
    if a and a[0]=='--offset': a.pop(0); off=int(a.pop(0))
    out={'_experimental_reference':REF,'_note':'8W77 inactive -> 8HTI active; EC end = TM5 5.33-5.38 x TM6 6.56-6.60',
         '_resid_offset':off}
    for spec in a:
        if '=' in spec:
            tag,rest=spec.split('=',1); top,traj=rest.split(',')[:2]; measure(tag,top,traj,off,out)
        else:
            top=os.path.join(spec,'step5_input.pdb'); sysn=os.path.basename(spec)
            for xf in sorted(x for x in os.listdir(spec) if x.startswith('run') and x.endswith('.xtc')):
                measure(f'{sysn}/{xf}',top,os.path.join(spec,xf),off,out)
        json.dump(out,open(outp,'w'),indent=1)
    print(f'-> {outp}')
