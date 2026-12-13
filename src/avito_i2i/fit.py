"""Chronological model fitting. IDs, offsets and labels never enter X."""
import argparse
import gc
import json
import time
import numpy as np
from .build import ROOT, fingerprint
from .dataset import training, FEATURES
from . import rank


def fit(kinds,final=False):
    start = time.time()
    out = ROOT/('final' if final else 'models')
    out.mkdir(exist_ok=True)
    days = list(range(14,0 if final else 4,-1))
    X,y,groups = training(days,0 if final else 4)
    print('train',X.shape,len(groups),int(y.sum()),time.time()-start,flush=True)
    for kind in kinds:
        t=time.time()
        model=rank.train(X,y,groups,kind)
        rank.save(model,out/kind,kind)
        meta=dict(kind=kind,days=days,features=FEATURES,fingerprint=fingerprint(),
                  seconds=time.time()-t,rows=len(y),groups=len(groups))
        (out/f'{kind}.json').write_text(json.dumps(meta))
        print(kind,meta['seconds'],flush=True)
        del model
        gc.collect()


def restore(kind,day):
    out=ROOT/('final' if day==0 else 'models')
    meta=json.loads((out/f'{kind}.json').read_text())
    if min(meta['days'])<=day or meta['fingerprint']!=fingerprint() or meta['features']!=FEATURES:
        raise ValueError('Incompatible model or temporal overlap')
    return rank.load(out/kind,kind)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kinds',nargs='+',choices=['cat','lgb','yeti','nn','stable'])
    p.add_argument('--final',action='store_true')
    a=p.parse_args()
    fit(a.kinds,a.final)
