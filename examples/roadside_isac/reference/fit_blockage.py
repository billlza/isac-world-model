"""Host reference for fit_blockage.m. Inputs are identical causal feature rows."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def fit_blockage(train_csv, coeff_csv):
    with Path(train_csv).open(newline='') as stream:
        reader=csv.DictReader(stream)
        columns=['scene','cpi','policy','blocked']+[f'x{i}' for i in range(1,9)]
        if reader.fieldnames!=columns:
            raise ValueError(f'Unexpected features: {reader.fieldnames}')
        rows=list(reader)
    scenes=np.array([int(r['scene']) for r in rows])
    x=np.array([[float(r[k]) for k in columns[4:]] for r in rows])
    y=np.array([float(r['blocked']) for r in rows])
    ids=np.unique(scenes)
    if len(ids)<5 or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Invalid training sets or feature rows')
    val=np.isin(scenes,ids[4::5]); train=~val
    if np.unique(y[train]).size!=2: raise ValueError('Need both classes for training')
    center=x[train].mean(0); scale=x[train].std(0); scale[scale<1e-8]=1.
    A=np.column_stack([np.ones(len(y)),(x-center)/scale])
    F, target = A[train], y[train]
    alpha=.01; reg=np.diag([0]+[1]*8); theta=np.zeros(9)
    def objective(t):
        z=F@t
        return float((np.logaddexp(0.,z)-target*z).mean()+.5*alpha*(t[1:]@t[1:]))
    for it in range(1,81):
        p=.5*(1+np.tanh((F@theta)/2))
        g=F.T@(p-target)/len(p)+alpha*reg@theta
        if np.max(abs(g))<1e-9: break
        h=F.T@(F*(p*(1-p))[:,None])/len(p)+alpha*reg
        direction=np.linalg.solve(h,g); old=objective(theta); step=1.
        while objective(theta-step*direction)>old-1e-4*step*(g@direction):
            step/=2
            if step<1e-10:raise RuntimeError('Line search failed')
        theta-=step*direction
    p=.5*(1+np.tanh((F@theta)/2))
    gn=float(np.max(abs(F.T@(p-target)/len(p)+alpha*reg@theta)))
    if gn>=1e-8: raise RuntimeError('Fit did not converge')
    slopes=theta[1:]/scale;raw=np.r_[theta[0]-center@slopes,slopes]
    v=.5*(1+np.tanh((A[val]@theta)/2))
    stats=dict(fit_scenes=int(np.unique(scenes[train]).size),validation_scenes=len(ids[4::5]),
        fit_rows=len(target),validation_rows=int(val.sum()),fit_prevalence=float(target.mean()),
        validation_prevalence=float(y[val].mean()),validation_brier=float(np.mean((v-y[val])**2)),
        prevalence_only_validation_brier=float(np.mean((target.mean()-y[val])**2)),
        alpha=alpha,gradient_inf=gn,fit_iterations=it)
    np.savetxt(coeff_csv,raw[None,:],delimiter=',',fmt='%.17g')
    Path(str(coeff_csv)+'.stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    return raw,stats

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training_csv',type=Path); parser.add_argument('coeff_csv',type=Path)
    args=parser.parse_args(); fit_blockage(args.training_csv,args.coeff_csv)
