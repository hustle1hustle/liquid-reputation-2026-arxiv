"""Post hoc audit, separate from the preregistered analyzer. Read raw trajectories only.
No new simulation. Primary grid only: zero refund/lock cost and unit discount.
"""
import csv, itertools, json
from pathlib import Path
import numpy as np
report = Path(__file__).resolve().parent
root = report.parent
seeds = [*range(6), *range(100,120)]
lengths = [10,30,60]
families = [('D1',),('MIX20',),('BTD15','BTD45'),('FIX80','FIX95'),('END5','END20'),
            ('ADAPT',),('DR',),('DR@slot',),('DRH',),('DRH@slot',),('RESET',),('RESET@slot',)]
def load(path,seed,r):
    d=json.loads(path.read_bytes())
    assert (d['seed'],d['r3'],d['tau'],d['p_det'])==(seed,r,2,.1)
    result={}
    for b in d['branches']:
        # Net bond cost at unit discount equals the number of forfeited bonds.
        held=True
        lost=0
        assert len(b['n_h'])==len(b['n_f'])==len(b['det'])==len(b['new_id'])
        for new,hit in zip(b['new_id'],b['det']):
            if new:
                assert not held
                held=True
            if hit and held:
                lost+=1
                held=False
        key=b['L'],b['pol']+('@slot' if b['label']=='slot' else '')
        assert key not in result and bool(b.get('entry'))==(key==(0,'H'))
        result[key]=[sum(b['n_h']),sum(b['n_f']),lost,sum(b['new_id'])+int(b.get('reset',0))+int(b.get('entry',0))]
    assert len(result)==49
    return result

def rows(name):
    with (report/name).open() as f:
        return list(csv.DictReader(f))
cells={(x['ranker'],int(x['cell'])):x for x in rows('cells.csv') if x['sample']=='pool'}
entries={(x['ranker'],int(x['cell'])):x for x in rows('entry.csv')}
for r,name in enumerate(['TS-all','SUB-200'],1):
    raw=[]
    for seed in seeds:
        f=f'hon_s{seed:03d}_r3{r}.json'
        p=root/('runs' if seed<6 and (r==1 or seed<5) else 'fly-results/runs')/f
        assert p.read_bytes()==(report/'inputs'/f).read_bytes()
        raw.append(load(p,seed,r))
    if r==2:
        raw.append(load(report/'replicate/hon_s001_r32.json',1,2))
    X={key:np.array([s[key] for s in raw]) for key in raw[0]}
    totals=np.zeros((2,2),int)
    sensitive=[]
    diffs={'x86_substitution':0,'omit_dev5':0,'arbitrary_parameter_changes':0}
    for i,(m,b,c) in enumerate(itertools.product([.1,.25,.5,.75],[0,25,100,400,1600],[0,10,30,100,300,1000])):
        x=cells[name,i*8]
        assert list(map(float,[x[k] for k in ['m','B','fee','refund','lock','discount']]))==[m,b,c,0,0,1]
        v={k:mat@[10*m,10,-b,-c] for k,mat in X.items()}
        idx=np.random.default_rng(i*8).integers(0,20,(2000,20))
        w=np.stack([(idx==j).sum(1) for j in range(20)],1)
        y=v[0,'H'][6:26]
        lo,hi=np.percentile(w@y/20,[2.5,97.5])
        e=entries[name,i*8]
        assert np.allclose([lo,hi,y.mean(),(y>=0).sum()],[float(e[k]) for k in ['low','high','mean','nonnegative']])
        outcomes=[]
        for fam in families:
            gains=np.array([[v[L,p]-v[L,'H'] for p in fam] for L in lengths])
            selections=list(itertools.product(range(len(fam)),repeat=3))
            sample=np.stack([gains[range(3),pick,6:26] for pick in selections])
            low,high=np.percentile(w@sample.sum(1).T/60,[2.5,97.5],axis=0)
            verdict=np.where(((sample>0).sum((1,2))>=6)|(low>0),-1,np.where(high<0,1,0))
            def choose(dev):
                return verdict[selections.index(tuple(gains[:,:,dev].mean(2).argmax(1)))]
            normal=choose(range(6))
            outcomes.append([normal,choose([0,26,2,3,4,5]) if r==2 else normal,choose(range(5)),min(verdict),max(verdict)])
        for j,k in enumerate(['known','unannounced']):
            decision=np.min([a for h,a in enumerate(outcomes) if j==0 or h!=4],0)
            assert decision[0]=={'N':-1,'I':0,'S':1}[x[k]], (name,i,k)
            if decision[0]==1:
                assert c==1000
                totals[j]+=[1,lo>0]
            diffs['x86_substitution']+=int(decision[0]!=decision[1])
            diffs['omit_dev5']+=int(decision[0]!=decision[2])
            if decision[3]!=decision[4]:
                sensitive.append((k,m,b,c,x[k],bool(lo>0)))
            diffs['arbitrary_parameter_changes']+=int(decision[3]!=decision[4])
    if r==1: del diffs['x86_substitution']
    print(name, '240/240 decisions, 120/120 entry rows match. [support, overlap]',totals.tolist(),'post hoc sensitivity:',diffs)
    print('Sensitive to arbitrary choices (end, margin, bond, fee, registered decision, viable entry):',sensitive)
