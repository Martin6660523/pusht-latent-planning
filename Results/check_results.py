"""Verify the reported benchmark from compacted step logs. Python 3.9+, standard library."""
import csv, gzip, json, math, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
def table(file):
    with (HERE / file).open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))

def compare(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=1e-7), (x,y)

def circle_interval(k,n):
    z=1.959963984540054
    p=k/n
    a=p+z*z/(2*n)
    b=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return (a-b)/(1+z*z/n),(a+b)/(1+z*z/n)

def wall(z):
    x,y,t=z
    c,s=math.cos(t),math.sin(t)
    corners=[(-60,0),(60,0),(60,30),(15,30),(15,120),(-15,120),(-15,30),(-60,30)]
    return min(min(x+c*i-s*j-9,502-x-c*i+s*j,y+s*i+c*j-9,502-y-s*i-c*j) for i,j in corners)

protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf8'))
seeds=set(protocol['seeds'])
assert len(seeds)==200 and 946159 not in seeds
log={r['method']:{} for r in table('summary.csv')}
with gzip.open(HERE/'decision_log.jsonl.gz','rt',encoding='utf-8') as src:
    for line in src:
        episode=json.loads(line)
        k,i=episode['method'],episode['seed']
        assert i not in log[k]
        log[k][i]=episode
        assert len(episode['steps'])<=300 and episode['stop'] in ('steps','strict_success')
        assert all(s[1]<=12000 for s in episode['steps'])
        strict=[s[1] for s in episode['steps'] if s[2]>.95]
        coarse=[s[1] for s in episode['steps'] if s[2]>=.80]
        episode.update(gt95=min(strict,default=math.inf),ge80=min(coarse,default=math.inf))
for runs in log.values():
    assert set(runs)==seeds
    for i in seeds:
        assert all(runs[i][field]==log['A'][i][field] for field in ('initial','goal'))

def wins(k,metric='gt95',budget=12000):
    return {i for i,e in log[k].items() if e[metric]<=budget}

for row in table('episodes.csv'):
    k,i=row['method'],int(row['seed'])
    d=log[k][i]
    compare(d['elapsed_ms'],row['elapsed_ms'])
    compare(len(d['steps']),row['decisions'])
    compare(max(t[2] for t in d['steps']),row['peak_coverage'])
    compare(d['steps'][-1][2],row['final_coverage'])
    for met in ['gt95','ge80']:
        val=row[met+'_ms']
        if val: compare(d[met],val)
        else: assert math.isinf(d[met])
for row in table('summary.csv'):
    k=row['method']
    steps=[t for e in log[k].values() for t in e['steps']]
    ms=[s[0] for s in steps]
    pct=statistics.quantiles(ms,n=100,method='inclusive')
    compare(len(ms),row['decisions'])
    compare(sum(t[3] for t in steps),row['llm_calls'])
    compare(1000*len(ms)/sum(ms),row['decisions_per_s'])
    for p in [50,95]: compare(pct[p-1],row['p%d_ms'%p])
    for met in ['ge80','gt95']:
        hits=len(wins(k,met))
        compare(hits,row[met+'_hits'])
        lo,hi=circle_interval(hits,len(seeds))
        compare(lo,row[met+'_low'])
        compare(hi,row[met+'_high'])
    print(f"{k:6}  >=80 {len(wins(k,'ge80')):3}   >95 {hits:3}   p50/p95/p99 (ms) {pct[49]:.2f} / {pct[94]:.2f} / {pct[98]:.2f}   >10 ms {sum(t>10 for t in ms)}")
for row in table('paired.csv'):
    a,b=[wins(row[m],row['threshold']) for m in ('left','right')]
    x,y=len(a-b),len(b-a)
    for field,val in [('both',len(a&b)),('left_only',x),('right_only',y),('neither',len(seeds-a-b))]:compare(val,row[field])
    p=min(1,2*sum(math.comb(x+y,j) for j in range(min(x,y)+1))/2**(x+y))
    assert math.isclose(p,float(row['mcnemar_exact_p']),rel_tol=1e-8)
for row in table('budgets.csv'):
    for met in ['gt95','ge80']:
        compare(len(wins(row['method'],met,int(row['budget_ms']))),row[met+'_hits'])
joint=wins('A')&wins('B')&wins('C')
assert len(joint)==80
print('Shared successes',len(joint))
near={i for i in seeds if wall(log['A'][i]['goal'])<24}
for k in 'ABC':
    print(k,'Median time on shared successes (s)',round(statistics.median(log[k][i]['elapsed_ms'] for i in joint)/1000,3),
          'Near-wall target hits',len(wins(k)&near),'of',len(near))
same=sum(log['B'][i]['path_hash']==log['C'][i]['path_hash'] for i in seeds)
assert same==177
print('MPC vs hybrid, identical trajectories',same)
print('All archived formal counts, paired tests, budget checks and decision quantiles match.')
