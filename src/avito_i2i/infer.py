"""Stream full-catalog predictions, then select the Stepik subset by request_id."""
import json
import resource
import sys
import time
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl

from .build import ROOT
from .check import validate
from .dataset import records, combine, metadata
from .experiment import ensemble, load_models
from .leakage_audit import require_audit, check_inputs


def infer(data=Path('data/raw')):
    require_audit()
    check_inputs(data)
    conf=json.loads((ROOT/'selection.json').read_text())
    k=conf['k']
    stats=metadata(0,k)
    models=load_models(conf,0)
    query=pl.read_parquet(data/'requests_extra.parquet')
    ids=query['request_id'].to_list()
    pairs=query.select('user_id','anchor_item_id').to_numpy()
    if stats['requests']!=len(ids):
        raise ValueError('Candidate pool incomplete')
    lookup={}
    durations=[]
    coverage=set()
    short=0
    start=time.perf_counter()
    for shard in range(64):
        for chunk in batched(records(ROOT/f'pool{k}'/f'0-{shard}.bin',k),2048):
            active=[]
            for h,block in chunk:
                user,anchor,idx,_,n=h
                if idx<0 or idx>=len(ids) or ids[idx] in lookup or tuple(pairs[idx])!=(user,anchor):
                    raise ValueError('Broken query alignment')
                lookup[ids[idx]]=''
                if n:
                    active.append((h,block))
                short+=int(n<10)
            if not active:
                continue
            b=combine(active)
            before=time.perf_counter()
            scores=ensemble(b,models,conf)
            durations.append((time.perf_counter()-before)*1000)
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite predictions')
            offset=0
            for _,_,idx,_,n in b.header:
                chosen=np.argsort(-scores[offset:offset+n],kind='stable')[:10]
                result=b.ids[offset+chosen].tolist()
                lookup[ids[idx]]=' '.join(map(str,result))
                coverage.update(result)
                offset+=n
        if shard%8==7:
            print(shard+1,len(lookup),time.perf_counter()-start,flush=True)
    if len(lookup)!=len(ids):
        raise ValueError('Missing queries')
    for name,requests in [('answer_extra.csv',ids),('answer.csv',pl.read_parquet(data/'requests.parquet')['request_id'])]:
        with (ROOT/name).open('w',encoding='utf8',newline='') as stream:
            stream.write('request_id,item_ids\n')
            for key in requests:
                stream.write(f'{key},{lookup[key]}\n')
    elapsed=time.perf_counter()-start
    print('Validating both outputs',flush=True)
    del models,lookup,query
    validate(data,ROOT/'answer.csv',ROOT/'answer_extra.csv')
    for name in ['answer_extra.csv','answer.csv']:
        (ROOT/name).replace(name)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report=dict(inference_seconds=elapsed,unique_items=len(coverage),short=short,
                max_rss_mib=rss/(1024**2 if sys.platform=='darwin' else 1024),
                scoring_batch_p95_ms=float(np.percentile(durations,95)),empty=stats['empty'])
    (ROOT/'inference.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    infer()
