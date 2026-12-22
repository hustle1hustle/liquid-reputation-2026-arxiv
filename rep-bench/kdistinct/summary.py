"""Ranges quoted in RESULTS.md (SYNTHETIC). Run: python -I summary.py"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = {N: json.load(open(os.path.join(H, f'results_kdistinct_N{N}.json')))['results'] for N in (30, 100)}
KD={3:[1,2,3],5:[1,2,3,5],10:[1,2,3,5,10]}
def g(N,k,kd,m,D,f,l): return R[N][f'N={N},k={k},kd={kd},m={m},D={D},{f}'][l]
for kd in (2,3,5,10):
    v=[];s=[];tp=[];tpa=[];ea=[];b1=[];fs=[]
    for N in (30,100):
        for k in (3,5,10):
            if kd not in KD[k]: continue
            for m in (1,5,20):
                for D in (0,100):
                    base=g(N,k,1,1,D,'partition','UCB')['regret_by_T'][-1][0]; r=g(N,k,kd,m,D,'partition','design')
                    v.append(r['regret_by_T'][-1][0]/base); s.append((N,r['slope'])); tp.append(r['rmse_release_only_top10pct'][0]); tpa.append(r['rmse_release_only'][0]); ea.append(r['rmse_exposure_aware'][0]); b1.append(r['rmse_release_only_best_agent']); fs.append(r['share_exposures_filler'])
    print('design kd',kd,'ratio',round(min(v),2),round(max(v),2),'slopeN30',min(x for n,x in s if n==30),max(x for n,x in s if n==30),'slopeN100',min(x for n,x in s if n==100),max(x for n,x in s if n==100),'tp top',min(tp),max(tp),'tp all',min(tpa),max(tpa),'ea',min(ea),max(ea),'best',min(b1),max(b1),'filler',min(fs),max(fs))
print('base slopes',[(N,k,g(N,k,1,1,0,'partition','UCB')['slope'],g(N,k,1,1,0,'partition','UCB')['regret_by_T'][-1][0]) for N in (30,100) for k in (3,5,10)])
for l in ('UCB','design','UCB_hold','ETC'):
  for f in ('overlap','partition'):
    for kdset,name in (((1,),'kd1'),((2,3,5,10),'kd>1')):
        A=[];T=[];E=[]
        for N in (30,100):
            for k in (3,5,10):
                for kd in kdset:
                    if kd not in KD[k]: continue
                    for m in (1,5,20):
                        r=g(N,k,kd,m,0,f,l); A.append(r['rmse_release_only'][0]);T.append(r['rmse_release_only_top10pct'][0]);E.append(r['rmse_exposure_aware'][0])
        print(l,f,name,'tp all',min(A),max(A),'top',min(T),max(T),'ea',min(E),max(E))
print('hold/design regret identical on both families:', all(g(N,k,kd,m,D,'overlap',l)['regret_by_T']==g(N,k,kd,m,D,'partition',l)['regret_by_T'] for N in (30,100) for k in (3,5,10) for kd in KD[k] for m in (1,5,20) for D in (0,100) for l in ('UCB_hold','design')))
for l in ('ETC','UCB','UCB_hold'):
  for f in ('partition','overlap'):
    v=[];s=[]
    for N in (30,100):
        for k in (3,5,10):
            for kd in KD[k]:
                if kd<2: continue
                for m in (1,5,20):
                    base=g(N,k,1,1,0,f,'UCB')['regret_by_T'][-1][0]
                    r=g(N,k,kd,m,0,f,l); v.append(r['regret_by_T'][-1][0]/base); s.append(r['slope'])
    print(l,f,'kd>=2 ratio vs UCB baseline',round(min(v),2),round(float(np.median(v)),2),round(max(v),2),'slope',min(s),max(s))
print('kd=k partition exposure-aware RMSE (N,k,ETC,design,UCB,hold m=1,hold m=20)', [(N,k,g(N,k,k,1,0,'partition','ETC')['rmse_exposure_aware'][0],g(N,k,k,1,0,'partition','design')['rmse_exposure_aware'][0], g(N,k,k,1,0,'partition','UCB')['rmse_exposure_aware'][0],g(N,k,k,1,0,'partition','UCB_hold')['rmse_exposure_aware'][0],g(N,k,k,20,0,'partition','UCB_hold')['rmse_exposure_aware'][0]) for N in (30,100) for k in (3,5,10)])
print('kd=k partition regret ratio design', [(N,k,[round(g(N,k,k,m,0,'partition','design')['regret_by_T'][-1][0]/g(N,k,1,1,0,'partition','UCB')['regret_by_T'][-1][0],2) for m in (1,20)],[g(N,k,k,m,0,'partition','design')['slope'] for m in (1,20)]) for N in (30,100) for k in (3,5,10)])
print('delay UCB extremes', sorted([(round(R[N][key.replace('D=0','D=100')]['UCB']['regret_by_T'][-1][0]/r['UCB']['regret_by_T'][-1][0],3),key) for N in (30,100) for key,r in R[N].items() if ',D=0,' in key])[:3])
print('ETC partition, m=1, N=100,k=5:', [(kd, g(100,5,kd,1,0,'partition','ETC')['regret_by_T'][-1], g(100,5,kd,1,0,'partition','ETC')['slope'], g(100,5,kd,1,0,'partition','ETC')['rmse_release_only_top10pct'][0], g(100,5,kd,1,0,'partition','ETC')['share_exposures_published']) for kd in (1,2,3,5)])
print('share published design N=100,k=5', [(kd,m,g(100,5,kd,m,0,'partition','design')['share_exposures_published']) for kd in (1,2,5) for m in (1,20)])
