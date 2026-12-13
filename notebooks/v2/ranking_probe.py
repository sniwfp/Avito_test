"""Compare top-10 objectives on temporal validation, with no hidden lookups."""
from pathlib import Path
from time import perf_counter
import gc
import numpy as np
import polars as pl
from avito_i2i import dataset, fit, metrics, rank

ROOT=Path('artifacts')
DAYS_TRAIN=range(5,15)
DAYS_EVAL=(4,3,2)
SPECS=(
    ('control', 'lambdarank', 31, 30, False),
    ('top10', 'lambdarank', 63, 13, False),
    ('top10_relative', 'lambdarank', 63, 13, True),
    ('xendcg_relative', 'rank_xendcg', 63, 13, True),
)


def transform(X, groups):
    starts=groups.cumsum()-groups
    chosen=X[:, [0,11,12,14,16,21,22,24,35,36,38,45,47,56,58]]
    max_value=np.maximum.reduceat(chosen,starts,axis=0)
    mean=np.add.reduceat(chosen,starts,axis=0)/groups[:,None]
    log_ratio=np.sign(chosen)*np.log1p(np.abs(chosen)/(1e-4+np.repeat(np.abs(mean),groups,axis=0)))
    top_diff=np.repeat(max_value,groups,axis=0)-chosen
    return np.ascontiguousarray(np.column_stack((X, log_ratio, top_diff)),dtype=np.float32)


def stress(y,s,groups,n,total):
    v=metrics.evaluate(y,s,groups,n)
    return v['ndcg10'].sum()/total


def stored():
    result={}
    for d in DAYS_EVAL:
        b=dataset.day_batch(d,100)
        ext=pl.read_parquet(ROOT/f'extended{d}.parquet')
        rows=pl.DataFrame(dict(user_id=b.header[:,0],anchor=b.header[:,1]))
        n=rows.join(ext,on=['user_id','anchor'],how='left',maintain_order='left')['extended'].to_numpy()
        assert np.all(n>=b.header[:,3])
        prev=rank.predict(fit.restore('lgb',d),b.X,b.groups,'lgb')
        print(d,'previous',round(stress(b.y,prev,b.groups,n,len(ext)),6),flush=True)
        result[d]=(b,n,len(ext),prev)
    return result


def train():
    import lightgbm as lgb
    blocks=[dataset.day_batch(d,100,True) for d in DAYS_TRAIN]
    X=np.concatenate([x.X for x in blocks])
    y=np.concatenate([x.y for x in blocks])
    g=np.concatenate([x.groups for x in blocks])
    del blocks
    print('training',X.shape,'positives',y.sum(),flush=True)
    dev=stored()
    summaries=[]
    for name,objective,leaves,truncate,relative in SPECS:
        t=perf_counter()
        features=transform(X,g) if relative else X
        data=lgb.Dataset(features,label=y,group=g)
        model=lgb.train(dict(objective=objective,learning_rate=.07, num_leaves=leaves,
                             lambdarank_truncation_level=truncate, min_data_in_leaf=140,
                             max_bin=63,num_threads=6,force_col_wise=True,
                             deterministic=True,seed=42,verbosity=-1),data,num_boost_round=320)
        del data,features
        gc.collect()
        model.save_model(str(ROOT/f'pilot-rank-{name}'))
        print(name,'fit time',round(perf_counter()-t,2),flush=True)
        for d,(b,n,total,prev) in dev.items():
            f=transform(b.X,b.groups) if relative else b.X
            for it in (120,220,320):
                pred=model.predict(f,raw_score=True,num_iteration=it,num_threads=6)
                nd=stress(b.y,pred,b.groups,n,total)
                summaries.append(dict(kind=name,day=d,rounds=it,ndcg=nd))
                print(d,name,it,round(nd,6),flush=True)
    pl.DataFrame(summaries).write_csv(ROOT/'ranking_probe_scores.csv')


if __name__=='__main__':
    train()
