"""Freeze exogenous scene parameters. Units: metres, seconds, radians and m/s."""
import csv
import numpy as np
from pathlib import Path

seed=8120709
rng=np.random.default_rng(seed)
dest=Path(__file__).resolve().parents[1]/'fixtures/two_user_scenes.csv'
with dest.open('w',newline='') as stream:
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow('scene x1 y1 vx1 vy1 x2 y2 vx2 vy2 xb yb vxb vyb phase1 phase2'.split())
    for i in range(160):
        x1,x2=rng.uniform(24,45,2)
        y1=rng.uniform(-5,1)
        y2=y1+rng.uniform(2,10)
        xb=rng.uniform(11,21)
        yb=(y1/x1+y2/x2)*xb/2+rng.uniform(-2,2)
        vs=rng.uniform(-3,3,4)
        writer.writerow([i+1,x1,y1,vs[0],vs[1],x2,y2,vs[2],vs[3],xb,yb,rng.uniform(-1,1),rng.uniform(-4,4),*rng.uniform(-np.pi,np.pi,2)])
