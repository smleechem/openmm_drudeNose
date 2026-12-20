#!/usr/bin/env python3
"""Synthetic GPU TGNH regression and timing tests. Requires OpenMM, numpy, plugin."""
import argparse
import json
import time
import numpy as np
import openmm as mm
from openmm import unit

MASS = np.array([12.0, 0.4, 16.0])
DT = 0.0005


def build(n, interleaved, precision, platform, seed=11, chains=1, drude_chains=False, pme=False, groups=2, integrator="optimized", device="0"):
    rng = np.random.default_rng(seed)
    system = mm.System()
    # Keep molecules physically identical but label alternating molecules with different thermostat groups.
    order = [(m, a) for a in range(3) for m in range(n)] if interleaved else [(m, a) for m in range(n) for a in range(3)]
    index = {pair: i for i, pair in enumerate(order)}
    for m, a in order:
        system.addParticle(float(MASS[a]))
    side = int(np.ceil(n**(1/3)))
    box = max(4.0, side*0.65+0.8)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box,0,0), mm.Vec3(0,box,0), mm.Vec3(0,0,box))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME if pme else mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.55)
    for m, a in order:
        nb.addParticle((0.1 if a == 0 else -0.1 if a == 1 else 0.) if pme else 0., 0.2, 0.)
    drude = mm.DrudeForce()
    bond = mm.HarmonicBondForce()
    for m in range(n):
        p,d,x = (index[m,a] for a in range(3))
        drude.addParticle(d,p,-1,-1,-1,-0.1 if pme else 0.1,0.001,1,1)
        if pme:
            nb.addException(p,d,0.,0.2,0.)
        bond.addBond(p,x,0.15,1000.0)
    for force in (nb, drude, bond):
        system.addForce(force)
    # Use explicit settings, so old Python/C++ default discrepancies do not affect the comparison.
    cuda = platform == 'CUDA'
    if integrator == 'original':
        if precision != 'double' or interleaved or groups != 1 or not cuda:
            raise ValueError('Original baseline requires CUDA double, contiguous molecules, one group')
        from drudetgnhoriginal import DrudeTGNHOriginalIntegrator as cls
    elif integrator == 'optimized':
        from drudetgnhplugin import DrudeTGNHIntegrator as cls
    elif integrator == 'openmm-nh':
        cls = None
    else:
        raise ValueError(integrator)
    if cls is None:
        integ = mm.DrudeNoseHooverIntegrator(300.,10.,1.,50.,DT,chains,5,3)
    else:
        integ = cls(300.,0.1,1.,0.02,DT,5,chains,drude_chains,cuda)
    integ.setMaxDrudeDistance(0.025)
    if cuda and cls is not None:
        for _ in range(groups):
            integ.addTempGroup()
        for m,a in order:
            integ.addParticleTempGroup(m%groups)
    props = {'Precision':precision, 'DeterministicForces':'true', 'DeviceIndex':str(device)} if cuda else {}
    ctx = mm.Context(system,integ,mm.Platform.getPlatformByName(platform),props)
    centers = np.array([(0.4+0.65*(m%side),0.4+0.65*((m//side)%side),0.4+0.65*(m//side**2)) for m in range(n)])
    centers = centers[rng.permutation(n)]
    pos = centers[:,None,:]+np.array([[0,0,0],[0,0,0.002],[0.15,0,0]])[None,:,:]
    vel = rng.normal(0,0.2,(n,3,3))
    vel[:,1,:] = vel[:,0,:]+rng.normal(0,0.02,(n,3))
    ctx.setPositions([mm.Vec3(*pos[m,a]) for m,a in order])
    ctx.setVelocities([mm.Vec3(*vel[m,a]) for m,a in order])
    return system,integ,ctx,order


def read(ctx,order):
    state = ctx.getState(getPositions=True,getVelocities=True,getEnergy=True)
    p = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    v = np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond))
    idx = np.argsort([3*m+a for m,a in order])
    p,v = p[idx],v[idx]
    expected = 0.5*np.sum(np.tile(MASS,len(order)//3)[:,None]*v*v)
    reported = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(reported), 'NaN/Inf'
    np.testing.assert_allclose(reported,expected,rtol=3e-5,atol=1e-5,err_msg='Incorrect reported kinetic energy')
    return p,v,float(reported)


def run(precision,platform,steps,n,chunk):
    # Two copies are constructed sequentially, avoiding simultaneous CUDA contexts in the benchmark.
    results=[]
    for interleaved in (False,True):
        system,integ,ctx,order=build(n,interleaved,precision,platform)
        read(ctx,order)
        integ.step(20)
        start=time.perf_counter()
        for i in range(0,steps,chunk):
            integ.step(min(chunk,steps-i))
        p,v,ke=read(ctx,order)
        elapsed=time.perf_counter()-start
        results.append((p,v,ke,elapsed))
        del ctx,integ,system
    # Permutation invariance: tolerances allow different summation order and single/mixed position rounding.
    p0,v0,ke0,elapsed=results[0]
    p1,v1,ke1,_=results[1]
    pos_rms=float(np.sqrt(np.mean((p0-p1)**2)))
    vel_rms=float(np.sqrt(np.mean((v0-v1)**2)))
    # Smoke check, not a production accuracy criterion. Long chaotic trajectories need ensemble comparison.
    if steps <= 1000:
        assert pos_rms < 0.005 and vel_rms < 0.1, (pos_rms,vel_rms)
    return {'platform':platform,'precision':precision,'particles':3*n,'steps':steps,'chunk':chunk,
            'wall_seconds':elapsed,'ns_per_day':steps*DT*86.4/elapsed,
            'permutation_position_rms_nm':pos_rms,'permutation_velocity_rms_nm_ps':vel_rms,'kinetic_energy_kj_mol':ke0}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--platform',choices=['CUDA','Reference'],default='CUDA')
    p.add_argument('--precision',choices=['single','mixed','double','all'],default='mixed')
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--molecules',type=int,default=8)
    p.add_argument('--chunk',type=int,default=100)
    p.add_argument('--output',default='smoke_results.json')
    a=p.parse_args()
    if min(a.steps,a.chunk) < 1 or a.molecules < 2: p.error('positive steps/chunk and at least two molecules required')
    precisions=['single','mixed','double'] if a.precision=='all' and a.platform=='CUDA' else [a.precision]
    results=[run(precision,a.platform,a.steps,a.molecules,a.chunk) for precision in precisions]
    with open(a.output,'w') as f: json.dump(results,f,indent=2)
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
