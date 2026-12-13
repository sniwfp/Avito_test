"""Chronological validation, selection, and one locked holdout comparison."""
import argparse
import json
from .provenance import validation_key
import numpy as np
from . import metrics, rank
from .dataset import day_batch, metadata
from .build import ROOT
from .fit import restore

KINDS = ['cat','lgb','yeti','nn','stable']


def report(batch, scores, name, log, total):
    r = metrics.evaluate(batch.y,scores,batch.groups,batch.header[:,3])
    values = {k:float(v.mean()) for k,v in r.items()}
    values['ndcg_all']=float(r['ndcg10'].sum()/total)
    log[name]=values
    print(name,*(round(x,6) for x in values.values()),flush=True)
    return r['ndcg10']


def sources(batch,log,total):
    # Ablate fusion scores on the common retrieved pool. Candidates absent
    # from the selected sources get zero credit even when the list is short.
    names=['regional','local','history','favorites','trends','graph','contact']
    rr=np.zeros(len(batch.y))
    from dataclasses import replace
    for name,cols in zip(names,[[(2,.8)],[(3,1.5),(4,1.1)],[(6,5)],[(7,5)],[(5,1)],[(8,2)],[(9,2)]]):
        for col,w in cols:
            r=batch.X[:,col]
            rr+=np.where(r>0,w/(20+r),0)
        report(replace(batch,y=batch.y*(rr>0)),rr,name,log,total)


def raw_scores(batch,kind,day):
    # Attention is trained for lists <=100, so leave larger pools to the trees.
    return rank.predict(restore(kind,day),batch.X,batch.groups,kind)


def validation(day,kinds):
    batch=day_batch(day,500)
    total=metadata(day,500)['requests']
    log={}
    sources(batch,log,total)
    for kind in kinds:
        if kind in ('nn','stable'):
            sub=batch.truncate(100)
            s=raw_scores(sub,kind,day)
            report(sub,s,kind+'100',log,total)
        else:
            s=raw_scores(batch,kind,day)
            for k in (100,300,500):
                mask=batch.X[:,1]<=k
                report(batch if k==500 else batch.truncate(k),s[mask],kind+str(k),log,total)
    path=ROOT/f'validation{day}.json'
    log['validation_key']=validation_key()
    path.write_text(json.dumps(log,indent=2))


def normalized(scores,groups):
    if len(groups) and groups.min()>0:
        s=np.asarray(scores,dtype=np.float64)
        ix=groups.cumsum()-groups
        avg=np.add.reduceat(s,ix)/groups
        delta=s-np.repeat(avg,groups)
        sd=np.sqrt(np.add.reduceat(delta*delta,ix)/groups)
        return (delta/np.repeat(np.maximum(sd,1e-8),groups)).astype(np.float32)
    return metrics.zscore(scores,groups).astype(np.float32)


def stack_inputs(batch, scores):
    return np.column_stack([*scores.values(),batch.X[:,[0,1,11,18,21,22,24,35]]])


def score_all(batch,kinds,day):
    return {kind:normalized(raw_scores(batch,kind,day),batch.groups) for kind in kinds}


def select():
    stats=[json.loads((ROOT/f'validation{d}.json').read_text()) for d in (4,3)]
    key=validation_key()
    if any(s.get('validation_key')!=key for s in stats):
        raise ValueError('Revalidate the current models before selection')
    def quality(k):
        return np.mean([s[k]['ndcg10'] for s in stats])
    # Treat small differences between pool sizes as noise. Prefer smaller pool
    # if within 0.0003 of the best across validation days.
    by_k={k:max(quality(m+str(k)) for m in KINDS if m not in ('nn','stable') or k==100) for k in (100,300,500)}
    k=min(i for i,v in by_k.items() if v>=max(by_k.values())-.0003)
    kinds=[m for m in KINDS if m not in ('nn','stable') or k==100]
    # Stacker sees only chronological out-of-fold base predictions.
    data=[]
    validation_scores=[]
    for day in (4,3):
        b=day_batch(day,k)
        raw=score_all(b,kinds,day)
        validation_scores.append((raw,b.y,b.groups,b.header[:,3]))
        data.append((stack_inputs(b,raw)[::3],b.y[::3]))
        del b
    from catboost import CatBoostClassifier
    model=CatBoostClassifier(iterations=85,depth=4,learning_rate=.14,verbose=False,
                             random_seed=42,allow_writing_files=False,thread_count=5)
    model.fit(*[np.concatenate(x) for x in zip(*data)])
    model.save_model(str(ROOT/'stack.cbm'))
    batch=day_batch(2,k)
    total=metadata(2,500)['requests']
    scores=score_all(batch,kinds,2)
    scores['stack']=normalized(model.predict(stack_inputs(batch,scores),prediction_type='RawFormulaVal'),batch.groups)
    log={}
    best=max(kinds,key=lambda m: quality(m+str(k)))
    baseline=report(batch,scores[best],best,log,total)
    trials=[{m:1.} for m in scores if m!=best]
    trials.extend({best:1-w,m:w} for m in scores if m!=best for w in (.25,.5,.75))
    trials.append({m:1/len(kinds) for m in kinds})
    trials.extend([{best:.5, **{m:.5/(len(kinds)-1) for m in kinds if m!=best}},
                   {best:.5,'nn':.25,'stable':.25}] if 'nn' in kinds and best not in ('nn','stable') else [])
    weights={best:1.}
    high=baseline.mean()
    for w in trials:
        s=sum(scores[m]*a for m,a in w.items())
        v=report(batch,s,str(w),log,total)
        # A blend must also improve both earlier days. Stacking is only
        # diagnostic because the earlier days were used to train the stacker.
        if v.mean()<=high+.00005 or 'stack' in w:
            continue
        deltas=[]
        for (sc,y,g,n),prev in zip(validation_scores,stats):
            blended=sum(sc[m]*a for m,a in w.items())
            result=metrics.evaluate(y,blended,g,n)['ndcg10'].mean()
            deltas.append(float(result-prev[best+str(k)]['ndcg10']))
        log[str(w)]['earlier_deltas']=deltas
        if min(deltas)>0:
            high=v.mean()
            weights=w
    conf=dict(validation_key=key,k=k,weights=weights,kinds=kinds,base=best,validation=by_k)
    print(conf)
    (ROOT/'blend.json').write_text(json.dumps(log,indent=2))
    (ROOT/'selection.json').write_text(json.dumps(conf,indent=2))


def ensemble(batch,models,conf):
    scores={kind:normalized(rank.predict(model,batch.X,batch.groups,kind),batch.groups)
            for kind,model in models.items() if kind!='stack'}
    if 'stack' in models:
        s=models['stack'].predict(stack_inputs(batch,scores),prediction_type='RawFormulaVal')
        scores['stack']=normalized(s,batch.groups)
    return sum(w*scores[m] for m,w in conf['weights'].items())


def required(conf):
    return conf['kinds'] if 'stack' in conf['weights'] else list(conf['weights'])


def load_models(conf,d):
    models={m:restore(m,d) for m in required(conf)}
    if 'stack' in conf['weights']:
        from catboost import CatBoostClassifier
        models['stack']=CatBoostClassifier().load_model(str(ROOT/'stack.cbm'))
    return models


def holdout():
    from .leakage_audit import require_audit
    require_audit()
    conf=json.loads((ROOT/'selection.json').read_text())
    b=day_batch(1,conf['k'])
    meta=metadata(1,500)
    total=meta['requests']
    log={}
    baseline=report(b,b.X[:,0],'rrf',log,total)
    single=report(b,raw_scores(b,conf['base'],1),'base',log,total)
    model=ensemble(b,load_models(conf,1),conf)
    observed=report(b,model,'selected',log,total)
    log['delta_vs_single']=metrics.bootstrap(observed-single,b.header[:,0])
    log['delta_vs_rrf']=metrics.bootstrap(observed-baseline,b.header[:,0])
    log['requests']=total
    log['nonempty']=len(observed)
    print(log)
    (ROOT/'holdout.json').write_text(json.dumps(log,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['validate','select','holdout'])

    a=p.parse_args()
    if a.step=='validate':
        for d in (4,3):
            print('Validation',d)
            validation(d,KINDS)
    elif a.step=='select':
        select()
    else:
        holdout()
