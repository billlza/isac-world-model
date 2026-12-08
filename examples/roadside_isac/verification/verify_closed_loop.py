"""Recompute all execution channels from exported geometry; audit timing and pairing."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHODS = {'los','reflect','reactive','predict','learned','oracle'}


def disk_on_segment(a,b,blocker,radius):
    delta=b-a
    t=np.clip(np.sum((blocker-a)*delta,axis=1)/np.sum(delta*delta,axis=1),0,1)
    return np.linalg.norm(blocker-a-t[:,None]*delta,axis=1)<=radius


def physical_scores(scene,seed_offset):
    ue=scene[['ue_x','ue_y']].to_numpy()
    blocker=scene[['blocker_x','blocker_y']].to_numpy()
    wall=scene.wall_y.to_numpy()
    radius=scene.blocker_r.to_numpy()
    origin=np.zeros_like(ue)
    image=ue.copy();image[:,1]=2*wall-ue[:,1]
    bounce=image*(wall/image[:,1])[:,None]
    blocked=disk_on_segment(origin,ue,blocker,radius)
    refl=(bounce[:,0]>=scene.wall_xmin.to_numpy())&(bounce[:,0]<=scene.wall_xmax.to_numpy())
    refl &= ~disk_on_segment(origin,bounce,blocker,radius)&~disk_on_segment(bounce,ue,blocker,radius)
    np.testing.assert_array_equal(blocked,scene.blocked)
    np.testing.assert_array_equal(refl,scene.reflection_available)
    np.testing.assert_allclose(bounce[:,0],scene.bounce_x,rtol=0,atol=3e-9)
    dr,rr=np.linalg.norm(ue,axis=1),np.linalg.norm(image,axis=1)
    def af(s):
        delta=(np.arange(16)[None,:]/8-15/16-s[:,None])/2
        return np.exp(7j*np.pi*delta)*np.sinc(8*delta)/np.sinc(delta)
    direct=(10**(.85)*38/dr*np.where(blocked,.1,1))[:,None]*af(ue[:,1]/dr)
    reflected=(10**(.85)*38/rr*np.sqrt(.24)*refl)[:,None]*af(image[:,1]/rr)
    # Independent integer modular arithmetic for scene angle. Only the random
    # carrier-phase offset must be reconstructed; all geometry comes from CSV.
    block=seed_offset+int(scene.scene.iloc[0])-2
    prime=67108859
    phase=2*np.pi*((19790428*pow(131072,60000*block+15,prime))%prime)/prime
    freq=28e9 + 2e6*(np.arange(50)-24.5)
    rot=np.exp(1j*phase-2j*np.pi*(rr-dr)[:,None]*freq/299792458)
    h=direct[:,None,:]+rot[:,:,None]*reflected[:,None,:]
    return (7/8)*np.log2(1+np.abs(h)**2).mean(axis=1)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('results',type=Path);ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args();root=args.results
    dt=pd.read_csv(root/'trials.csv')
    geo=pd.read_csv(root/'scenes.csv')
    info=pd.read_csv(root/'run_info.csv').iloc[0]
    ntest,nstep,warm,switch=[int(info[k]) for k in ('test_scenes','steps','warmup','switch_cpi')]
    assert ntest==dt.scene.nunique()==geo.scene.nunique()
    assert len(dt)==ntest*(nstep-warm)*18
    assert len(geo)==ntest*nstep
    assert set(dt.policy)==METHODS and set(dt.band)=={'wide','cold20','switch'}
    assert not dt.duplicated(['scene','cpi','band','policy']).any()
    assert not geo.duplicated(['scene','cpi']).any()
    assert np.isfinite(dt[['time_s','se','rate_mbps','oracle_se']].to_numpy()).all()
    assert (dt.se>=0).all() and dt.beam.between(1,16).all()
    assert set(dt.cpi)==set(range(warm+1,nstep+1))
    assert int(info.test_block_first)>int(info.train_block_first+info.train_scenes-1)
    np.testing.assert_allclose(dt.time_s,(dt.cpi-1)*info.dt_s,atol=1e-10)
    np.testing.assert_array_equal(dt.decision_cpi,dt.cpi-(dt.policy!='oracle').astype(int))
    np.testing.assert_array_equal(dt.active_mhz,np.where((dt.band=='cold20')|((dt.band=='switch')&(dt.cpi>=switch)),20,100))
    np.testing.assert_array_equal(dt.outage,(dt.se<info.net_se_outage).astype(int))
    np.testing.assert_allclose(dt.rate_mbps,info.tx_mhz*dt.se,rtol=2e-12,atol=1e-11)
    dt=dt.sort_values(['scene','band','policy','cpi'])
    previous=dt.groupby(['scene','band','policy']).beam.shift(1).fillna(10).astype(int)
    np.testing.assert_array_equal(dt.previous_beam,previous)
    # A newly narrowed receiver first sees the changed aperture at k=17.
    # Its already commanded action for k=17 necessarily equals the wide one.
    modes=dt[dt.cpi<=switch].pivot(index=['scene','policy','cpi'],columns='band',values='beam')
    np.testing.assert_array_equal(modes.wide,modes['switch'])
    rerr,oerr=0.,0.
    buckets=dt.groupby('scene')
    for sid,g in geo.groupby('scene'):
        g=g.sort_values('cpi').reset_index(drop=True)
        rates=physical_scores(g,int(info.test_block_first))
        records=buckets.get_group(sid)
        k=records.cpi.to_numpy()-1
        np.testing.assert_array_equal(records.blocked,g.blocked.to_numpy()[k])
        np.testing.assert_array_equal(records.reflection_available,g.reflection_available.to_numpy()[k])
        realized=rates[k,records.beam.to_numpy()-1]
        rerr=max(rerr,np.max(np.abs(realized-records.se.to_numpy())))
        oerr=max(oerr,np.max(np.abs(rates.max(axis=1)[k]-records.oracle_se.to_numpy())))
        oracle=records[records.policy=='oracle']
        np.testing.assert_array_equal(oracle.beam,rates.argmax(axis=1)[oracle.cpi.to_numpy()-1]+1)
        assert (records.se<=records.oracle_se+1e-10).all()
    # Geometry is exported with 12 significant figures, then used in a 28 GHz phase.
    assert max(rerr,oerr)<3e-6
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'rows_checked':len(dt),'independent_test_scenes':ntest,
        'channel_reference':'normalized ULA Dirichlet response, coherent two-path 28 GHz channel, rate per 50 tones, 7/8 data fraction',
        'max_abs_net_se_error_from_rounded_positions':float(rerr),
        'max_oracle_net_se_error_from_rounded_positions':float(oerr),'oracle_beam_mismatches':0,
        'checked':['one record per scene/CPI/method/condition','reference/data resource convention','actual rate and threshold',
        'per-scene fixed wall and dynamic disk geometry','execution latency and command chain','oracle bound at every CPI',
        'matched pre-switch history and first switched-CPI beam','disjoint train/test modular generator scene indices']},indent=2)+'\n')


if __name__=='__main__':
    main()
