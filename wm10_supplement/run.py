"""Preview by default. Execution is gated to the explicitly selected physical GPU."""
from protocol import *
import argparse, sys, subprocess, importlib.util, platform, contextlib, datetime, time

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def prepared(t):
    return OUT/t['id']/'done.json'

def gpu_index():
    index=os.getenv('WM10_GPU_INDEX','1').strip()
    if index not in ('0','1'):
        raise RuntimeError('WM10_GPU_INDEX must identify physical GPU 0 or 1')
    return index
def complete(t):
    p=prepared(t)
    if not p.is_file():return False
    r=read(p)
    return r.get('task')==t and r.get('ok') is True and all((p.parent/f).is_file() and sha(p.parent/f)==v for f,v in r['results'].items()) and bool(r['results'])

def refresh():
    jobs=tasks()
    doc=['# 补充实验进度','','## 已下载的服务器记录','',
         '最后事件为 2026-12-24 19:21:21 +08:00。这里的勾代表日志和完成状态吻合，未代表通过了统一复评。','']
    for key,r in HIST.items():
        status={'done':f"已完成 {r['strict_passed']}/160，保留历史结果",'needs_review':'750 轮出现 Oops，保留现场，核查后再决定',
                'running':'最后记录为 running，未见完成收据，需核查','pending':'快照中待做'}[r['state']]
        doc.append(f"- [{'x' if r['state']=='done' else ' '}] `{key}` {status}")
    doc+=['','## 新队列','','只有结果文件和收据核验通过才会自动打勾。执行后刷新，也可运行 python -B run.py --refresh。各节可单独选用，非全量训练计划。']
    for phase,title in PHASES.items():
        items=[t for t in jobs.values() if t['phase']==phase]
        doc+=['',f'### {phase} · {title}','']
        for t in items:
            checked=complete(t)
            detail={'train':'训练和统一评测','review':'核查中断记录，默认阻止启动','reeval':'只复评旧权重','restore':'先找回权重，再复评',
                    'robust':'冻结 EMA，160 次','zero':'冻结 EMA，2500 段'}[t['action']]
            if t['model'] in SENS:detail+='，ε/τ/η = '+str(SENS[t['model']])
            if checked:detail='结果已核验'
            elif prepared(t).parent.exists():detail='已有未核验的工作目录，先检查日志'
            doc.append(f"- [{'x' if checked else ' '}] "+chr(96)+t['id']+chr(96)+' '+detail)
    doc+=['','### HumanTracker 官方程序 · 只计 2500 段全量完成','']
    for name in [f'{m}_s{s}' for m in MAIN for s in (1,2,3)]+['sonic','hgpt']:
        d=OUT/'official'/name
        ok=(d/'verified.json').is_file() and (d/'result.json').is_file()
        if ok:
            row=read(d/'verified.json')
            ok=not row['smoke'] and row['groups']['overall']['n']==2500 and sha(d/'result.json')==row['sha256']
        doc.append(f"- [{'x' if ok else ' '}] {name}  ·  whole_body")
    doc+=['','### 外部方法','']
    for case in ['supermimic_s1_n3500','supermimic_s2_n3500','supermimic_s3_n3500','BFM-Zero']:
        verified=(OUT/'external'/case/'process_exit.json').is_file()
        doc.append(f"- [{'x' if verified else ' '}] {case}  ·  只表示外部训练或导出进程结束，尚需统一评测")
    doc+=['- [ ] BeyondMimic 联合 40 段训练适配','- [ ] 三个外部方法的统一回放评分','- [ ] SuperMimic 延长训练的独立验证与收敛判定','','具体限制见 [external/README.md](external/README.md)。']
    tmp=ROOT/'TASKS.md.tmp'
    tmp.write_text('\n'.join(doc)+'\n',encoding='utf-8')
    tmp.replace(ROOT/'TASKS.md')
    print('Updated',ROOT/'TASKS.md')

@contextlib.contextmanager
def guard():
    if platform.system()!='Linux' or not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        raise SystemExit('Use Linux with normal Python (no -O).')
    import fcntl
    path=Path.home()/'.wm10_supplement.lock'
    with path.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
def idle(folder):
    index=gpu_index()
    def smi(*args):
        return subprocess.check_output(['nvidia-smi','-i',index,*args,'--format=csv,noheader,nounits'],text=True,timeout=12).strip()
    line=smi('--query-gpu=index,uuid,memory.free,utilization.gpu,temperature.gpu')
    idx,uuid,free,util,temp=[s.strip() for s in line.split(',')]
    if idx!=index or not uuid.startswith('GPU-'):raise RuntimeError(line)
    old=os.environ.get('CUDA_VISIBLE_DEVICES')
    if old is not None and old not in (index,uuid):raise RuntimeError('Conflicting pre-existing CUDA_VISIBLE_DEVICES')
    if smi('--query-compute-apps=pid') or int(free)<18000 or int(util)>10 or int(temp)>=75:
        raise RuntimeError('Selected GPU occupied, low free VRAM or hot. Stopping. '+line)
    mem=int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])
    if mem<16*1024**2 or shutil.disk_usage(folder).free < 10*1024**3:
        raise RuntimeError('Need at least 16 GiB available host RAM and 10 GiB free disk before next job')
    return uuid
def env_for(uuid,runtime):
    e=dict(os.environ)
    for k in ('BM_NO_CHECKPOINT','BM_EVAL_FD','BM_EVAL_EVERY','PYTHONOPTIMIZE'):e.pop(k,None)
    up=PAPER/'evaluation/humantracker_upstream'
    e.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid,WM10_DATA=str(DATA),WM10_PAPER=str(PAPER),
        WM10_WEIGHTS=str(WEIGHTS),HUMANTRACKER_UPSTREAM=str(up),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='2',PYTHONDONTWRITEBYTECODE='1',
        PYTHON=sys.executable,PYTHONPATH=os.pathsep.join(map(str,(runtime,runtime/'src',PAPER/'evaluation/diagnostics',up,ROOT))))
    return e

def inspect_input(t,mode,override=None,expected=None):
    if not (PAPER/'runtimes'/t['base']/'src/blinkmimic/train.py').is_file():raise FileNotFoundError(PAPER)
    xml=DATA/'g1_description/g1_29dof.xml'
    if not xml.is_file():raise FileNotFoundError(xml)
    if sha(xml)!=read(PAPER/'evaluation/zero_shot/paper_index.json')['mjcf_sha256']:raise ValueError('Paper G1 MJCF mismatch: '+str(xml))
    if t['action']!='zero':
        dirs=DATA/'lafan1_g1'
        clips=sorted([*dirs.glob('*.csv'),*dirs.glob('*.npz')])
        ref=read(PAPER/'metadata/results/main/B00_s1/endpoint_strict.json')['3500']['per_clip']
        if len(clips)!=40 or {x.stem for x in clips}!=set(ref):raise ValueError('40 paper motion names required: '+str(dirs))
    else:
        from zero import adapter
        z=adapter(t,OUT/t['id']/'raw')
        z['verify_inputs'](z['plan']())
    if mode=='train':return None
    if mode=='review':raise RuntimeError('Unverified interrupted job. Inspect first. Supply a verified checkpoint or explicitly retrain this ID.')
    f=override or WEIGHTS/t['required']
    if not f.is_file():raise FileNotFoundError(f)
    digest=expected or t.get('sha256')
    if not digest and f.with_suffix('.sha256').exists():digest=f.with_suffix('.sha256').read_text().split()[0]
    if not digest or sha(f)!=digest:raise ValueError('Verify provenance and supply correct SHA-256: '+str(f))
    return f.resolve()

def execute(t,mode,weight):
    folder=OUT/t['id']
    OUT.mkdir(parents=True,exist_ok=True)
    uuid=idle(OUT)
    folder.mkdir(exist_ok=False)
    start=stamp()
    save(folder/'started.json',dict(task=t,start=start,gpu=uuid,action=mode,source=str(weight) if weight else None))
    def call(rt,phase,cmd):
        print(stamp(),t['id'],phase,flush=True)
        with (folder/(phase+'.log')).open('x',encoding='utf-8') as log:
            save(folder/(phase+'.cmd.json'),cmd)
            subprocess.run(cmd,cwd=rt,env=dict(env_for(uuid,rt),WM10_JOB=t['id']),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True)
    key=t['model']+'_s'+str(t['seed'])
    run=folder/(t['base']+'_s'+str(t['seed']))
    log=run/'train'
    ck=log/'ckpt_003500.pt'
    if mode=='train':
        rt=build(t['model'],folder/'train_runtime',True)
        if t['model']=='SM_LOCAL':log.mkdir(parents=True)
        call(rt,'train',train_cmd(t,log))
        if not ck.is_file():raise FileNotFoundError(ck)
        save(folder/'trained.json',dict(sha256=sha(ck),task=t,source=str(ck)))
        weight=ck
        time.sleep(4)
        if idle(OUT)!=uuid:raise RuntimeError('GPU mapping changed')
    rt=build(t['model'],folder/'eval_runtime',False)
    cmd=[sys.executable,'-B','-u']
    if mode=='zero':
        call(rt,'zero',cmd+[str(ROOT/'zero.py'),t['id'],str(folder)])
        results=[folder/'metrics.json',*sorted((folder/'raw').glob('*.json'))]
        assert len(results)==11 and read(results[0])['total']==2500
    elif mode=='robust':
        call(rt,'robust',cmd+[str(ROOT/'robust.py'),t['id'],str(folder)])
        results=[folder/'metrics.json',folder/'rollouts.json']
        assert read(results[0])['total']==160
    else:
        if mode!='train':
            log.mkdir(parents=True)
            ck.symlink_to(weight)
        call(rt,'endpoint',cmd+[str(ROOT/'endpoint.py'),t['id'],str(run)])
        results=[run/f for f in ('endpoint.json','endpoint_strict.json','endpoint.done.json','endpoint.csv')]
        assert read(results[2])['passed']==read(results[1])['3500']['passed']
    save(folder/'done.json',dict(task=t,ok=True,action=mode,start=start,end=stamp(),checkpoint_sha256=sha(weight),
        results={f.relative_to(folder).as_posix():sha(f) for f in results}))
    print('Verified',key,folder)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--phase',choices=PHASES)
    group.add_argument('--id')
    group.add_argument('--queue',type=Path)
    group.add_argument('--refresh',action='store_true')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--retrain',action='store_true',help='Only one reviewed ID with no recovered final EMA')
    parser.add_argument('--checkpoint',type=Path,help='Recovered interrupted or appendix checkpoint, with --sha256')
    parser.add_argument('--sha256')
    a=parser.parse_args()
    jobs=tasks()
    if a.refresh:
        if a.execute:parser.error('Refresh is separate from execution')
        return refresh()
    if (a.retrain or a.checkpoint or a.sha256) and (a.id not in jobs or jobs[a.id]['action'] not in ('review','reeval','restore')):
        parser.error('Use --id with a recovery job')
    if bool(a.checkpoint)!=bool(a.sha256) or (a.retrain and a.checkpoint):parser.error('Choose recovery with SHA or retraining')
    if a.id:ids=[a.id]
    elif a.queue:ids=[s for line in a.queue.read_text(encoding='utf-8-sig').splitlines() if (s:=line.split('#')[0].strip())]
    elif a.phase:ids=[k for k,t in jobs.items() if t['phase']==a.phase]
    else:
        if a.execute:parser.error('Select one --id, --queue, or --phase')
        for phase,title in PHASES.items():print(phase,sum(t['phase']==phase for t in jobs.values()),title)
        print('Preview only. See TASKS.md and queue.txt.')
        return
    if set(ids)-jobs.keys() or not ids or len(ids)!=len(set(ids)):parser.error('Empty, duplicate or unknown task IDs')
    if a.check and a.execute:parser.error('Check and execute separately')
    if a.sha256 and jobs[a.id].get('sha256',a.sha256)!=a.sha256:parser.error('Mismatched historical EMA digest')
    errors=[]
    with guard() if a.execute else contextlib.nullcontext():
        for name in ids:
            t=jobs[name]
            mode='train' if a.retrain else 'recover' if a.checkpoint else t['action']
            if complete(t):
                print(name,'already verified')
                continue
            print(name,mode,'base',t['base'],'seed',t['seed'],t.get('required',''),flush=True)
            if mode=='train':print(' ',*train_cmd(t,'<isolated run>/train'))
            if not a.check and not a.execute:continue
            try:
                if prepared(t).parent.exists():raise FileExistsError('Inspect prior output first: '+str(prepared(t).parent))
                weight=inspect_input(t,mode,a.checkpoint,a.sha256)
                if a.execute:
                    for mod in ('torch','mujoco','mjlab','warp'):
                        if importlib.util.find_spec(mod) is None:raise ImportError(mod)
                    execute(t,mode,weight)
                else:print('  Input files OK')
            except Exception as exc:
                if a.execute:raise
                errors.append(name)
                print('  BLOCKED',exc)
            finally:
                if a.execute:refresh()
    if errors:raise SystemExit(f'{len(errors)} input checks blocked')
    if not a.execute:print('No job launched.')
if __name__=='__main__':main()
