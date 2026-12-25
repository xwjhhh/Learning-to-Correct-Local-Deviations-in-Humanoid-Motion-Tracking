"""Locate missing final checkpoints or copy verified files into inputs/. Source is read-only."""
from protocol import *
import argparse
def candidates(server,r):
    key=r['id']
    direct=server/r['server_relative']
    if r['local_relative'].startswith('main/'):return [direct]
    return [direct,server/f'icml35_followup_v1/runs/{key}/train/last.pt']
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,help='Mounted wm10 root, e.g. /path/to/wm10')
    ap.add_argument('--id',choices=tuple(WEIGHTMAP))
    ap.add_argument('--copy',action='store_true',help='Copy only verified missing final checkpoints')
    ap.add_argument('--set',choices=['all','main','followup'],default='all')
    a=ap.parse_args()
    if a.copy and not a.source:ap.error('Specify --source with --copy')
    count=0
    for k,r in WEIGHTMAP.items():
        if a.id and a.id!=k:continue
        if a.set!='all' and not r['local_relative'].startswith(a.set+'/'):continue
        dest=WEIGHTS/r['local_relative']
        if dest.exists():
            if sha(dest)!=r['sha256']:raise ValueError('Existing file has a different digest: '+str(dest))
            print('OK',k)
            continue
        files=candidates(a.source,r) if a.source else []
        f=next((path for path in files if path.is_file() and sha(path)==r['sha256']),None)
        if f is None:
            print('MISSING OR MISMATCH',k,r['server_relative'])
            count+=1
        elif not a.copy:print('AVAILABLE',k,f,f.stat().st_size)
        else:
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as dst, f.open('rb') as src:shutil.copyfileobj(src,dst,length=4*1024**2)
            if sha(dest)!=r['sha256']:raise IOError(dest)
            print('COPIED',k)
    print('Missing or mismatched:',count)
if __name__=='__main__':main()
