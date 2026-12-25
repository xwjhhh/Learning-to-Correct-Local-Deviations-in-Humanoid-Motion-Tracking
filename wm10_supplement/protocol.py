"""Frozen task definitions. queue.txt contains only IDs, never executable shell strings."""
from pathlib import Path
import json, hashlib, csv, os, shutil, sys
import core_patches as cp

ROOT=Path(__file__).resolve().parent
PAPER=Path(os.getenv('WM10_PAPER', ROOT.parent/'wm10_paper_only')).resolve()
DATA=Path(os.getenv('WM10_DATA', PAPER/'data')).resolve()
WEIGHTS=Path(os.getenv('WM10_WEIGHTS', ROOT/'inputs')).resolve()
OUT=Path(os.getenv('WM10_OUT', ROOT/'runs')).resolve()
MAIN=('B00','RISK_MLP','LS02','RT01')
MODES=('clean','dynamics','sensing_delay','all','push')
DEFAULT=(0.15,0.025,1.4)
SENS={'EPS010':(0.10,.025,1.4),'EPS020':(0.20,.025,1.4),
      'TAU0125':(.15,.0125,1.4),'TAU050':(.15,.05,1.4),
      'ETA07':(.15,.025,.7),'ETA28':(.15,.025,2.8)}
ACTORS=('NOHIST','SHARED','ENC_UNIFORM','NO_COORD')
EXTRA=('HARD25_B00','MEAN_HINGE','UNIFORM_H')
PHASES={'core':'原 4 组主对照，旧权重优先复评','zero':'原回放器，两个缺失的单组件','robust':'四组鲁棒性配对复评','sm_local':'BlinkMimic 仓库内 SuperMimic 复现，3500 轮',
        'screen':'敏感性 s1','confirm':'敏感性 s2、s3','seeds':'主实验扩至 8 个种子',
        'restore':'恢复附录消融，先找旧权重或结果','zero_repeat':'原回放器，复核已有两组',
        'optional_actor':'可选编码消融，默认不排队','optional_loss':'可选定义检查，默认不排队'}
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.new')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
HIST={x['id']:x for x in read(ROOT/'snapshot/history.json')}
with (ROOT/'snapshot/checkpoints.csv').open(encoding='utf-8-sig',newline='') as f:
    WEIGHTMAP={x['id']:x for x in csv.DictReader(f)}
SOURCE=read(ROOT/'snapshot/source_sha256.json')

def tasks():
    items={}
    def add(phase,model,seed,action='train',mode=None):
        key=f'{model}_s{seed}'
        name=(f'ROB_{key}_{mode}' if mode else 'ZERO_'+key if action=='zero' else key)
        assert name not in items
        t=dict(id=name,phase=phase,model=model,seed=seed,action=action,base=base(model),iterations=3500)
        if mode:t.update(mode=mode,eval_seed=20261224,repeats=4)
        if model in SENS:t.update(zip(('epsilon','tau','eta'),SENS[model]))
        if key in WEIGHTMAP:t.update(required=WEIGHTMAP[key]['local_relative'],sha256=WEIGHTMAP[key]['sha256'])
        if action=='restore':t.update(required='restore/'+key+'.pt')
        items[name]=t
    for key,r in HIST.items():
        m,s=key.rsplit('_s',1)
        add('core',m,int(s),{'done':'reeval','pending':'train'}.get(r['state'],'review'))
    for m in ('RISK_MLP','LS02','B00','RT01'):
        for s in (1,2,3):add('zero' if m in ('RISK_MLP','LS02') else 'zero_repeat',m,s,'zero')
    for mode in MODES:
        for s in (1,2,3):
            for m in MAIN:add('robust',m,s,'robust',mode)
    for s in (1,2,3):
        for m in SENS:add('screen' if s==1 else 'confirm',m,s)
        add('sm_local','SM_LOCAL',s)
    for s in range(4,9):
        for m in (MAIN if s%2 else MAIN[::-1]):add('seeds',m,s)
    for m in ACTORS:
        for s in (1,2,3):add('restore' if m in ACTORS[:2] else 'optional_actor',m,s,'restore' if m in ACTORS[:2] else 'train')
    for m in EXTRA:
        for s in (1,2,3):add('optional_loss',m,s)
    return items

def base(m):
    if m in MAIN:return m
    if m in ACTORS:return 'RT01'
    if m in cp.VARIANTS:return cp.VARIANTS[m]['source']
    if m in ('HARD25_B00','SM_LOCAL'):return 'B00'
    if m in SENS or m in EXTRA:return 'RISK_MLP'
    raise ValueError(m)

def build(m,dest,training,link_data=True):
    """Use fresh copies even for evaluation. Never modify the downloaded files."""
    src=PAPER/'runtimes'/base(m)
    dest.mkdir(parents=True,exist_ok=False)
    for folder in ['src','arch','scripts']:
        if (src/folder).exists():cp.copy_runtime(src/folder,dest/folder)
    shutil.copy2(src/'strict.py',dest/'strict.py')
    if link_data:(dest/'data').symlink_to(DATA,target_is_directory=True)
    lib=dest/'src/blinkmimic'
    actor=lib/'replacement_actor.py'
    train=lib/'train.py'
    mdp=lib/'mdp.py'
    rep=cp.replace_once
    if m in ACTORS[:2]:
        origin=ROOT/'actors'/m/'replacement_actor.py'
        assert sha(origin)==SOURCE['actors'][m]
        shutil.copy2(origin,actor)
    if m=='ENC_UNIFORM':
        rep(actor,'p = torch.softmax(scores.float() - 0.5 * self.time, -1)','p = torch.full_like(scores.float(), 0.1) + 0. * scores.float()')
    if m=='NO_COORD':
        rep(actor,'messages = self.coordinate(global_in).reshape(-1, 5, 128)','messages = self.coordinate(global_in).reshape(-1, 5, 128) * 0.')
    if not training:return dest
    if m in cp.VARIANTS:
        dict(TERM25_B00=cp.patch_term25,RISK_MEAN=cp.patch_spatial_mean,
             RISK_UNIFORM=cp.patch_temporal_uniform,POS2X_B00=cp.patch_position_2x)[m](dest)
    if m=='HARD25_B00':
        cp.patch_term25(dest)
        rep(mdp,'        local = torch.sigmoid((self.local_peak(S, f) - 0.25) / tz)\n','')
        rep(mdp,' * (1 - local)\n','\n')
    if m in SENS:
        eps,tau,eta=SENS[m]
        rep(train,'risk.detach() / .025, dim=0',f'risk.detach() / {tau}, dim=0')
        rep(train,'torch.relu(risk - .15)',f'torch.relu(risk - {eps})')
        rep(train,'+ .14 * tail.mean()',f'+ {eta/10:.8g} * tail.mean()')
    if m=='UNIFORM_H':
        rep(train,'torch.softmax(risk.detach() / .025, dim=0) * c_t.detach()','c_t.detach() / HZ')
    if m=='MEAN_HINGE':
        rep(mdp,'dz[:, 13]), -1).abs().amax(-1)','dz[:, 13]), -1).abs()')
        rep(train,'risk = peak.view(HZ, B)','parts = peak.view(HZ, B, 5)\n    risk = parts.amax(-1)')
        rep(train,'torch.relu(risk - .15)','torch.relu(parts - .15).mean(-1)')
    return dest

def train_cmd(t,log):
    cmd=['bash','scripts/train.sh',str(log),'--seed',str(t['seed']),'--iterations','3500','--ckpt_every',
         '100' if t['phase']=='seeds' else '3500','--ckpt_minutes','0','--ckpt_light']
    if t['base'] in ('LS02','RT01'):cmd+=['--pi_arch','arch/LS02.json']
    if t['model']=='SM_LOCAL':
        # train.sh hard-codes PRESET[main]. The SuperMimic preset is empty.
        cmd=[sys.executable,'-B','-u','-m','blinkmimic.train','--log_dir',str(log)]+cmd[3:]
    return cmd
