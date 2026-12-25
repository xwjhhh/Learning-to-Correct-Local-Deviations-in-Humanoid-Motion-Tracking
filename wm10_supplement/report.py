"""Build seed-level analysis tables from verified evidence. Never merge historical queue results."""
from protocol import *
from run import complete
import math,statistics as stats
from collections import defaultdict

def p_two_tail(t,df):
    # t=sqrt(df)*cot(theta); the two-sided tail is the ratio of two integrals
    # of sin(theta)**(df-1), evaluated by reduction for df=1..7.
    def integral(x):
        a,b=x,2*math.sin(x/2)**2
        for n in range(2,df):
            a,b=b,((n-1)*a-math.sin(x)**(n-1)*math.cos(x))/n
        return a if df==1 else b
    return min(1.,max(0.,integral(math.atan2(math.sqrt(df),abs(t)))/integral(math.pi/2)))

def dump(name,fields,rows):
    path=ROOT/'tables'/name
    path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields.split(),extrasaction='ignore')
        out.writeheader()
        out.writerows(rows)
def endpoint(folder,model,seed,source):
    r=read(folder/'endpoint.json')['snapshots'][-1]
    st=read(folder/'endpoint_strict.json')['3500']
    assert r['iteration']==3500 and st['total']==160 and not st['nonfinite'] and len(st['per_clip'])==40
    return dict(model=model,seed=seed,source=source,passed=st['passed'],total=st['total'],strict_pct=100*st['passed']/st['total'],
                root_pos_cm=r['root_pos_cm'],norm_return=r['norm_return'],failed_replicas=r['failed_replicas'],body_pos_cm=r['body_pos_cm'])
def paired(rows,model,base,metric):
    x={r['seed']:r[metric] for r in rows if r['model']==model}
    y={r['seed']:r[metric] for r in rows if r['model']==base}
    seeds=sorted(x.keys()&y.keys())
    if len(seeds)<2:return None
    d=[x[s]-y[s] for s in seeds]
    mean=stats.mean(d)
    sd=stats.stdev(d)
    t=p=low=high=''
    if sd>0:
        se=sd/math.sqrt(len(d))
        t=mean/se
        df=len(d)-1
        p=p_two_tail(t,df)
        lo,hi=0.,16.
        for i in range(64):
            mid=(lo+hi)/2
            if p_two_tail(mid,df)>.05:lo=mid
            else:hi=mid
        low,high=mean-hi*se,mean+hi*se
    return dict(model=model,reference=base,metric=metric,seeds=' '.join(map(str,seeds)),n=len(seeds),
                delta=mean,sd=sd,t=t,p_two_sided=p,ci95_low=low,ci95_high=high)
def main():
    rows=[endpoint(PAPER/f'metadata/results/main/{m}_s{s}',m,s,'paper') for m in MAIN for s in (1,2,3)]
    robustness=[]
    zero=[]
    pending=[]
    for t in tasks().values():
        if not complete(t):
            pending.append(t)
            continue
        d=OUT/t['id']
        if t['action']=='robust':
            met=read(d/'metrics.json')
            robustness.append(dict(**t,**met,strict_pct=100*met['passed']/met['total']))
        elif t['action']=='zero':
            for category,r in read(d/'metrics.json')['groups'].items():
                zero.append(dict(method=t['model'],seed=t['seed'],protocol='paper_replay',category=category,n=r['n'],
                                 length_pct=100*r['full_length']/r['n'],strict_pct=100*r['strict']/r['n']))
        else:rows.append(endpoint(d/(t['base']+'_s'+str(t['seed'])),t['model'],t['seed'],'uniform_eval'))
    for name in [f'{m}_s{s}' for m in MAIN for s in (1,2,3)]+['sonic','hgpt']:
        d=OUT/'official'/name
        if not (d/'verified.json').is_file():continue
        v=read(d/'verified.json')
        assert v['sha256']==sha(d/'result.json') and not v['smoke'] and v['groups']['overall']['n']==2500
        for category,r in v['groups'].items():
            m,_,seed=name.rpartition('_s')
            zero.append(dict(method=m or name,seed=seed if m else '',protocol='official_runner',category=category,
                             n=r['n'],length_pct=100*r['success']/r['n'],strict_pct=''))
    for r in robustness:
        clean=next((x for x in robustness if x['model']==r['model'] and x['seed']==r['seed'] and x['mode']=='clean'),None)
        r['delta_pp_vs_clean']=r['strict_pct']-clean['strict_pct'] if clean else ''
        twin=[x['xi_sha256'] for x in robustness if x['mode']==r['mode']]
        if len(set(twin))>1:raise ValueError('Unpaired dynamics in '+r['mode'])
    grouped=defaultdict(list)
    for r in rows:grouped[r['model']].append(r)
    summary=[]
    for m,sub in grouped.items():
        for metric in ('strict_pct','norm_return','root_pos_cm','failed_replicas','body_pos_cm'):
            vals=[r[metric] for r in sub]
            summary.append(dict(model=m,n=len(vals),metric=metric,mean=stats.mean(vals),sample_sd=stats.stdev(vals) if len(vals)>1 else ''))
    contrasts=[('RT01','RISK_MLP'),('RT01','LS02'),('LS02','B00'),('RISK_MLP','B00'),('RT01','B00'),('SM_LOCAL','B00')]
    contrasts+=[(m,'RISK_MLP') for m in (*cp.VARIANTS,*SENS,*EXTRA)]
    contrasts+=[(m,'RT01') for m in ACTORS]
    pairs=[paired(rows,m,b,metric) for m,b in contrasts for metric in ('root_pos_cm','strict_pct','norm_return')]
    sens=[]
    for m,params in [('RISK_MLP',DEFAULT),*SENS.items()]:
        for s in (1,2,3):
            row=next((r for r in rows if r['model']==m and r['seed']==s),{})
            sens.append(dict(model=m,seed=s,epsilon=params[0],tau=params[1],eta=params[2],strict_pct=row.get('strict_pct',''),
                             root_pos_cm=row.get('root_pos_cm',''),norm_return=row.get('norm_return','')))
    dump('endpoints.csv','model seed source passed total strict_pct norm_return failed_replicas root_pos_cm body_pos_cm',rows)
    dump('summary.csv','model metric n mean sample_sd',summary)
    dump('paired.csv','model reference metric seeds n delta sd t p_two_sided ci95_low ci95_high',[r for r in pairs if r])
    dump('sensitivity.csv','model seed epsilon tau eta strict_pct norm_return root_pos_cm',sens)
    dump('robustness.csv','model seed mode eval_seed passed total strict_pct delta_pp_vs_clean norm_return failed_replicas completion xi_sha256',robustness)
    dump('zero.csv','method seed protocol category n length_pct strict_pct',zero)
    dump('pending.csv','id phase action required',pending)
    print(len(rows),'verified endpoints,',len(robustness),'robustness results,',len(zero),'zero-shot rows')
if __name__=='__main__':main()
