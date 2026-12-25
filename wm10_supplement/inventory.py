"""Regenerate the read-only task catalog and template files from the protocol."""
from protocol import *
from run import refresh
from external.lafan import canonical
from report import dump
if __name__=='__main__':
    entries=list(tasks().values())
    (ROOT/'tasks.jsonl').write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in entries),encoding='utf-8')
    dump('catalog.csv','id phase model seed action base iterations epsilon tau eta mode repeats eval_seed required',entries)
    target=ROOT/'external/motions.csv'
    if not target.exists():
        with target.open('x',encoding='utf-8-sig',newline='') as f:
            rows=csv.writer(f)
            rows.writerow(['clip','bfm_id','mapping_evidence'])
            rows.writerows((c,'','') for c in canonical())
    refresh()
