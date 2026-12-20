#!/usr/bin/env python3
"""Capture original and optimized plugins in the same environment; compare without OpenMM."""
import argparse, json, os, time, hashlib
from pathlib import Path
import numpy as np


def capture(a):
    os.environ['TGNH_CHAIN_BACKEND']=a.backend
    os.environ['TGNH_KERNEL_MODE']=a.kernel
    import openmm as mm
    from openmm import unit
    from smoke_test import build, DT
    system, integ, ctx, order = build(a.molecules, False, 'double', 'CUDA', seed=a.seed, chains=a.chains, drude_chains=a.drude_chains, pme=a.pme, groups=a.groups, integrator=a.integrator, device=a.device)
    plat=ctx.getPlatform()
    meta=dict(openmm=mm.version.version, platform=plat.getName(), precision=plat.getPropertyValue(ctx,'Precision'), deterministic=plat.getPropertyValue(ctx,'DeterministicForces'), integrator=a.integrator,device=plat.getPropertyValue(ctx,'DeviceIndex'),backend=a.backend,kernel=a.kernel, label=a.label, molecules=a.molecules, groups=a.groups, seed=a.seed, chains=a.chains, drude_chains=a.drude_chains,pme=a.pme,dt=DT, system_sha256=hashlib.sha256(mm.XmlSerializer.serialize(system).encode()).hexdigest())
    assert meta['precision']=='double' and meta['deterministic'].lower()=='true'
    frames={}
    last=0
    for step in (0,1,2,5,10,20,50,100):
        if step>last: integ.step(step-last)
        state=ctx.getState(getPositions=True,getVelocities=True,getEnergy=True)
        for key,val in [('p',state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)),('v',state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)),('pe',state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)),('ke',state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))]:
            arr=np.asarray(val,dtype=np.float64); assert np.isfinite(arr).all(), (key,step); frames[f'{key}_{step}']=arr
        last=step
    np.savez(a.output,**frames,meta=json.dumps(meta,sort_keys=True))
    print(json.dumps(meta,indent=2))
    del ctx,integ,system
    if a.steps:
        times=[]
        for _ in range(a.repeats):
            system,integ,ctx,_=build(a.molecules,False,'double','CUDA',seed=a.seed,chains=a.chains,drude_chains=a.drude_chains,pme=a.pme, groups=a.groups, integrator=a.integrator, device=a.device)
            integ.step(a.warmup); ctx.getState(getPositions=True)
            start=time.perf_counter()
            for i in range(0,a.steps,a.chunk): integ.step(min(a.chunk,a.steps-i))
            ctx.getState(getPositions=True); times.append(time.perf_counter()-start)
            del ctx,integ,system
        result=dict(meta=meta,seconds=times,ns_per_day=a.steps*DT*86.4/float(np.median(times)),steps=a.steps,chunk=a.chunk,warmup=a.warmup)
        Path(str(a.output)+'.timing.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))


def compare(a):
    with np.load(a.reference,allow_pickle=False) as x, np.load(a.candidate,allow_pickle=False) as y:
        mx,my=[json.loads(str(z['meta'])) for z in (x,y)]
        for k in ('molecules','groups','seed','chains','drude_chains','pme','dt','precision','deterministic','openmm','device','system_sha256'):
            if mx[k]!=my[k]: raise ValueError(f'Mismatched {k}')
        rows=[]; passed=True
        if set(x.files)!=set(y.files): raise ValueError('Mismatched capture fields')
        for key in x.files:
            if key=='meta': continue
            u,v=x[key],y[key]
            if u.shape!=v.shape: raise ValueError(key)
            d=np.abs(u-v); bitwise=bool(np.array_equal(u.view(np.uint64),v.view(np.uint64)))
            ok=bool(np.allclose(u,v,atol=a.atol,rtol=a.rtol))
            if key.startswith(('p_','v_')): passed &= bitwise if a.require_bitwise else ok
            rows.append(dict(field=key,bitwise=bitwise,max_abs=float(d.max()),rms=float(np.sqrt(np.mean(d*d))),within_tolerance=ok))
        result=dict(reference=mx,candidate=my,same_serialized_system=mx['system_sha256']==my['system_sha256'],atol=a.atol,rtol=a.rtol,trajectory_pass=passed,rows=rows)
        print(json.dumps(result,indent=2)); Path(a.output).write_text(json.dumps(result,indent=2))
        if not passed: raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    c=sub.add_parser('capture'); c.add_argument('--integrator',choices=['original','optimized','openmm-nh'],default='optimized'); c.add_argument('--device',default='0'); c.add_argument('--backend',choices=['cpu','gpu'],default='cpu'); c.add_argument('--kernel',choices=['baseline','fused'],default='baseline'); c.add_argument('--label',default='candidate'); c.add_argument('--output',required=True); c.add_argument('--molecules',type=int,default=32); c.add_argument('--groups',type=int,choices=[1,2],default=1); c.add_argument('--seed',type=int,default=11); c.add_argument('--chains',type=int,default=3); c.add_argument('--drude-chains',action='store_true'); c.add_argument('--pme',action='store_true'); c.add_argument('--steps',type=int,default=0); c.add_argument('--chunk',type=int,default=1000); c.add_argument('--warmup',type=int,default=200); c.add_argument('--repeats',type=int,default=3)
    d=sub.add_parser('compare'); d.add_argument('reference'); d.add_argument('candidate'); d.add_argument('--output',default='parity.json'); d.add_argument('--atol',type=float,default=1e-12); d.add_argument('--rtol',type=float,default=1e-12); d.add_argument('--require-bitwise',action='store_true')
    a=p.parse_args()
    if a.cmd=='capture':
        if min(a.molecules,a.chains,a.chunk,a.warmup,a.repeats)<1 or a.steps<0: p.error('invalid counts')
        capture(a)
    else: compare(a)
