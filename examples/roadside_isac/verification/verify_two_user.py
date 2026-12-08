"""Re-score and reselect both streams independently using the closed-form array factor."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]


def obstructed(a, b, blocker):
    delta=b-a
    projection=np.dot(blocker-a,delta)/np.dot(delta,delta)
    return 0<projection<1 and np.linalg.norm(blocker-a-projection*delta)<1.25


def scores(row,t):
    beam_sines=np.arange(16)/8-15/16
    f=28e9+(np.arange(32)-15.5)*3.125e6
    blocker=np.array([row['xb']+t*row['vxb'],row['yb']+t*row['vyb']])
    channels=[]; status=[]
    for u in (1,2):
        ux=row[f'x{u}']+t*row[f'vx{u}'];uy=row[f'y{u}']+t*row[f'vy{u}']
        terminal=np.array([ux,uy]);image=np.array([ux,30.-uy])
        los=np.linalg.norm(terminal); refl=np.linalg.norm(image)
        hit=np.array([ux*15/(30.-uy),15.]); o=np.zeros(2)
        blocked=obstructed(o,terminal,blocker);status.append(int(blocked))
        wall_blocked=obstructed(o,hit,blocker) or obstructed(hit,terminal,blocker)
        def af(delta):
            d=delta/2
            return np.exp(7j*np.pi*d)*np.sinc(8*d)/np.sinc(d)
        g=(.1 if blocked else 1.)/los*af(beam_sines-uy/los)
        v=(.1 if wall_blocked else 1.)*np.sqrt(.2)/refl*af(beam_sines-(30-uy)/refl)
        h=g+v*np.exp(1j*row[f'phase{u}']-2j*np.pi*f[:,None]*(refl-los)/299792458)
        channels.append(.5*38**2*10**1.5*abs(h)**2)
    p1,p2=channels
    r1=np.log2(1+p1[:,:,None]/(1+p1[:,None,:])).mean(axis=0)
    r2=np.log2(1+p2[:,None,:]/(1+p2[:,:,None])).mean(axis=0)
    independ=(int(np.log2(1+p1).mean(0).argmax()),int(np.log2(1+p2).mean(0).argmax()))
    return r1,r2,independ,status


def best(m):
    return np.unravel_index(np.argmax(m.T),m.shape,order='F')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fixture',type=Path,default=BASE/'fixtures/two_user_scenes.csv')
    ap.add_argument('--trials',type=Path,default=BASE/'results/two_user.csv')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    with args.trials.open() as f:
        trials=list(csv.DictReader(f))
        archived={(int(r['scene']),int(r['cpi']),r['policy']):r for r in trials}
    assert len(archived)==len(trials)
    with args.fixture.open() as f: scenes=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    maxdiff=0.;checked=0
    for row in scenes:
        prev1,prev2,ind,_=scores(row,0.)
        for k in range(1,13):
            curr1,curr2,newind,status=scores(row,k/10.)
            options={'independent':ind, 'joint':best(prev1+prev2),
                     'joint_risk':best(prev1+prev2-2*((prev1<1.5).astype(float)+(prev2<1.5))),
                     'oracle_sum':best(curr1+curr2)}
            for policy,pair in options.items():
                record=archived[(int(row['scene']),k,policy)]
                assert (int(record['beam1'])-1,int(record['beam2'])-1)==pair
                assert [int(record['blocked1']),int(record['blocked2'])]==status
                maxdiff=max(maxdiff,abs(float(record['se1'])-curr1[pair]),abs(float(record['se2'])-curr2[pair]))
                checked+=1
            ind,prev1,prev2=newind,curr1,curr2
    assert checked==len(trials) and maxdiff<1e-8
    args.output.write_text(json.dumps({'independent_method':'Closed-form ULA Dirichlet factors, coherent two-path propagation; direct pairwise SINR recomputed per tone. Actions checked with previous or oracle true channel as appropriate.',
        'tested_scenes':len(scenes),'policy_cpi_records_checked':checked,'exact_beam_mismatches':0,
        'blockage_mismatches':0,'max_abs_spectral_efficiency_error':float(maxdiff)},indent=2)+'\n')


if __name__=='__main__':
    main()
