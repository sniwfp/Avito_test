"""Budgeted CPU v2 experiment on existing point-in-time candidate caches."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker
from avito_i2i import dataset, metrics
from avito_i2i.experiment import normalized

ROOT = Path('artifacts')
OUT = ROOT / 'cpu-v2'


def relative(x, groups):
    starts = groups.cumsum() - groups
    chosen = x[:, [0,11,12,14,16,21,22,24,35,36,38,45,47,56,58]]
    maximum = np.maximum.reduceat(chosen, starts, axis=0)
    mean = np.add.reduceat(chosen, starts, axis=0) / groups[:,None]
    ratio = np.sign(chosen)*np.log1p(np.abs(chosen)/(1e-4+np.repeat(np.abs(mean),groups,axis=0)))
    difference = np.repeat(maximum,groups,axis=0)-chosen
    return np.ascontiguousarray(np.column_stack((x,ratio,difference)),dtype=np.float32)


def training(limit):
    rng = np.random.default_rng(42)
    matrices, labels, sizes = [], [], []
    for day in range(5,15):
        batch = dataset.day_batch(day,100,only_hits=True)
        selected = np.sort(rng.choice(len(batch.header),min(limit,len(batch.header)),replace=False))
        ends = batch.groups.cumsum()
        starts = ends-batch.groups
        rows = np.concatenate([np.arange(starts[q],ends[q]) for q in selected])
        matrices.append(batch.X[rows]); labels.append(batch.y[rows]); sizes.append(batch.groups[selected])
        print('loaded day',-day,'queries',len(selected),flush=True)
        del batch
    return np.concatenate(matrices), np.concatenate(labels), np.concatenate(sizes)


def evaluation(day):
    batch = dataset.day_batch(day,100)
    expanded = pl.read_parquet(ROOT/f'extended{day}.parquet')
    keys = pl.DataFrame({'user_id':batch.header[:,0], 'anchor':batch.header[:,1]})
    aligned = keys.join(expanded,on=['user_id','anchor'],how='left',maintain_order='left')
    assert np.array_equal(aligned['known'].to_numpy(),batch.header[:,3])
    reference = np.load(ROOT/f'reference-scores-{day}.npy')
    assert reference.shape == batch.y.shape
    return batch, expanded, aligned['extended'].to_numpy(), reference


def ndcg(batch,scores,counts):
    return metrics.evaluate(batch.y,scores,batch.groups,counts)['ndcg10']


def main(args):
    OUT.mkdir(exist_ok=True)
    started=perf_counter()
    x,y,groups=training(args.queries_per_day) if not args.reuse_models else (None,None,None)
    if x is not None: print('training',x.shape,'queries',len(groups),'positives',int(y.sum()),flush=True)
    settings=dict(iterations=args.iterations,depth=6,learning_rate=.065,task_type='CPU',
                  thread_count=6,random_seed=42,verbose=100,allow_writing_files=False,border_count=64)
    specs=[]
    for use_relative in (False,True):
        if args.only_model and args.only_model.endswith('_relative') != use_relative:
            continue
        f=relative(x,groups) if use_relative and x is not None else x
        for name,cls,objective in [('logloss',CatBoostClassifier,'Logloss'),('yeti',CatBoostRanker,'YetiRank')]:
            key=name+('_relative' if use_relative else '')
            if args.only_model and key != args.only_model:
                continue
            specs.append((key,use_relative,name))
            if args.reuse_models:
                assert (OUT/f'{key}.cbm').is_file()
                continue
            model=cls(**settings,loss_function=objective)
            kw={'group_id':np.repeat(np.arange(len(groups)),groups)} if name=='yeti' else {}
            tick=perf_counter()
            model.fit(f,y,**kw)
            model.save_model(str(OUT/f'{key}.cbm'))
            print('trained',key,'seconds',round(perf_counter()-tick,1),flush=True)
            del model,kw
            gc.collect()
        del f
    del x,y,groups
    gc.collect()
    stages=sorted({min(args.iterations,200),args.iterations})
    results={}
    for day in (4,3):
        b,ext,counts,ref=evaluation(day)
        original=ndcg(b,ref,counts)
        for key,use_relative,name in specs:
            cls=CatBoostClassifier if name=='logloss' else CatBoostRanker
            model=cls().load_model(str(OUT/f'{key}.cbm'))
            f=relative(b.X,b.groups) if use_relative else b.X
            for rounds in stages:
                raw=model.predict(f,ntree_end=rounds,thread_count=6,**({'prediction_type':'RawFormulaVal'} if name=='logloss' else {}))
                score=normalized(raw,b.groups)
                for weight in (.25,.5,.75,1.):
                    key_trial=f'{key}:{rounds}:{weight}'
                    trial=ndcg(b,(1-weight)*ref+weight*score,counts)
                    row={'day':-day,'reference':float(original.sum()/len(ext)),
                         'ndcg10':float(trial.sum()/len(ext)), 'delta':float((trial-original).sum()/len(ext))}
                    results.setdefault(key_trial,[]).append(row)
            del model,f
        print('evaluated development day',-day,flush=True)
    best=max(results,key=lambda key: np.mean([r['delta'] for r in results[key]]))
    rows=results[best]
    selection={'trial':best,'development':rows,'accept_development':all(r['delta']>0 for r in rows)}
    print('selected',selection,flush=True)
    (OUT/'development.json').write_text(json.dumps(results,indent=2))
    # Hyperparameters and mixture are fixed before loading day -2 labels.
    key,rounds,weight=best.split(':'); rounds=int(rounds); weight=float(weight)
    name=key.split('_')[0]
    model=(CatBoostClassifier if name=='logloss' else CatBoostRanker)().load_model(str(OUT/f'{key}.cbm'))
    b,ext,counts,ref=evaluation(2)
    f=relative(b.X,b.groups) if key.endswith('_relative') else b.X
    score=normalized(model.predict(f,ntree_end=rounds,thread_count=6,**({'prediction_type':'RawFormulaVal'} if name=='logloss' else {})),b.groups)
    trial=ndcg(b,(1-weight)*ref+weight*score,counts); original=ndcg(b,ref,counts)
    deltas=ext.select(['user_id','anchor']).join(pl.DataFrame({'user_id':b.header[:,0],
        'anchor':b.header[:,1],'delta':trial-original}),on=['user_id','anchor'],how='left').with_columns(pl.col('delta').fill_null(0))
    selection['holdout']={'day':-2,'reference':float(original.sum()/len(ext)),
        'ndcg10':float(trial.sum()/len(ext)), 'delta_bootstrap':metrics.bootstrap(deltas['delta'].to_numpy(),deltas['user_id'].to_numpy())}
    selection['seconds']=perf_counter()-started
    (OUT/'report.json').write_text(json.dumps(selection,indent=2))
    print(json.dumps(selection,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--queries-per-day',type=int,default=800)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--only-model',choices=['logloss','yeti','logloss_relative','yeti_relative'])
    p.add_argument('--reuse-models',action='store_true')
    p.add_argument('--iterations',type=int,default=400)
    a=p.parse_args()
    if a.queries_per_day<1 or a.iterations<1: p.error('positive budgets required')
    OUT=a.output
    main(a)
