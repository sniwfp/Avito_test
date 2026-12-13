"""Compare Qwen, a structured control and the baseline on identical top-K candidates."""

import argparse
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from avito_i2i import metrics, rank
from avito_i2i.experiment import normalized
from features import input_matrix, load_history, pairs_to_text
from inputs import DEV_DAYS, REPORT_DAY, TRAIN_DAYS, day_batch, prepare_cache
from qwen_model import MODEL_ID, QwenPairs

MIXES = (0.25, 0.50)
ROOT = Path("artifacts")


def offsets(groups):
    return np.r_[0, groups.cumsum(dtype=np.int64)]


def stable_z(score):
    s=np.asarray(score,dtype=np.float64)
    deviation=s.std()
    return (s-s.mean())/deviation if deviation>1e-8 else np.zeros_like(s)


def ordered_scores(base, candidate_order, scores, mix):
    """Keep all rows and their baseline scores outside the top-K."""
    new=base.copy()
    reranked=(1-mix)*stable_z(base[candidate_order])+mix*stable_z(scores)
    order=np.argsort(-reranked,kind="stable")
    # Assign artificial rank scores to the whole fixed order. Score ties at the
    # cutoff cannot cause rows outside top-K to enter the reranked prefix.
    out=np.argsort(-base,kind="stable")
    out[:len(order)]=candidate_order[order]
    new[out]=np.arange(len(new),0,-1)
    return new


def make_reference():
    pieces=[day_batch(d,only_hits=True) for d in reversed(TRAIN_DAYS)]
    x,y,groups=(np.concatenate([getattr(b,key) for b in pieces])
                for key in ("X","y","groups"))
    del pieces
    models={kind:rank.train(x,y,groups,kind) for kind in ("lgb","nn")}
    del x,y,groups
    gc.collect()
    return models


def reference_score(models, batch):
    groups=batch.groups
    return sum(
        weight*normalized(rank.predict(models[k],batch.X,groups,k),groups)
        for k,weight in (("lgb",0.75),("nn",0.25))
    )


def make_control(args):
    # Sample natural retrieved candidates from completed training folds.
    rng=np.random.default_rng(args.seed)
    matrices=[]
    labels=[]
    for d in range(5,10):
        batch=day_batch(d,only_hits=True)
        selection=rng.choice(len(batch.header),min(args.fit_groups,len(batch.header)),replace=False)
        past=load_history(d,batch.header[selection,0],args.history_length)
        ends=offsets(batch.groups)
        for ix in selection:
            user,anchor=batch.header[ix,:2]
            take=slice(ends[ix],ends[ix+1])
            matrices.append(input_matrix(batch.X[take],batch.ids[take],anchor,past.get(user,()),args.history_length))
            labels.append(batch.y[take])
        print(f"Structured control training day {-d}: {len(selection):,} groups",flush=True)
    control=CatBoostClassifier(
        iterations=400,depth=7,learning_rate=.06,thread_count=6,random_seed=args.seed,
        verbose=False,allow_writing_files=False,
    )
    control.fit(np.concatenate(matrices),np.concatenate(labels))
    return control


@dataclass
class DayResult:
    day: int
    users: np.ndarray
    stats: dict
    ndcg_scores: dict
    details: list = field(default_factory=list)


def cached_scores(path, query, document, qwen, perm):
    """Resume identical prompt batches after a session interruption."""
    digest=hashlib.sha256()
    digest.update(qwen.revision.encode())
    for left,right in zip(query,document,strict=True):
        digest.update(json.dumps([left,right],separators=(",",":")).encode())
    file=path/f"{digest.hexdigest()}.npy"
    if file.is_file():
        values=np.load(file,allow_pickle=False)
        if len(values)==len(query) and np.isfinite(values).all():
            return values
    shuffled=qwen.score([query[i] for i in perm],[document[i] for i in perm])
    values=np.empty(len(query),dtype=np.float32)
    values[perm]=shuffled
    temporary=file.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream,values,allow_pickle=False)
    temporary.replace(file)
    return values


def evaluate_day(args, day, models, control, qwen):
    start=perf_counter()
    batch=day_batch(day)
    ref=reference_score(models,batch)
    expanded=pl.read_parquet(ROOT/f"extended{day}.parquet").sort(["user_id","anchor"])
    seed=args.seed+day
    if args.queries and args.queries<len(expanded):
        rows=np.sort(np.random.default_rng(seed).choice(len(expanded),args.queries,replace=False))
        expanded=expanded[rows]
    sampled=list(expanded.select("user_id","anchor","known","extended").iter_rows())
    known_idx={(int(h[0]),int(h[1])):i for i,h in enumerate(batch.header)}
    history=load_history(day,expanded["user_id"].to_numpy(),args.history_length)
    ends=offsets(batch.groups)
    variants=["baseline","oracle_topK"]+[f"{family}_{w:g}" for family in ("cat","qwen","both") for w in MIXES]
    values={variant:np.zeros(len(sampled),dtype=np.float64) for variant in variants}
    hits={variant:np.zeros(len(sampled),dtype=np.float64) for variant in variants}
    recall=np.zeros(len(sampled),dtype=np.float64)
    processed=0
    cache=ROOT/"qwen-scores"
    cache.mkdir(exist_ok=True)
    for block_start in range(0,len(sampled),128):
        rows=[]
        data=[]
        for j in range(block_start,min(block_start+128,len(sampled))):
            user,anchor,known,total=sampled[j]
            if known==0:
                continue  # true cold-only query kept in metric with zero scores
            g=known_idx[(user,anchor)]
            if batch.header[g,3]!=known:
                raise ValueError(f"Target count disagrees on day {-day}, query {j}")
            take=slice(ends[g],ends[g+1])
            base=ref[take]
            order=np.argsort(-base,kind="stable")[:args.top_k]
            if not len(order):
                continue
            matrix=input_matrix(batch.X[take][order],batch.ids[take][order],anchor,
                                history.get(user,()),args.history_length)
            data.append(matrix)
            rows.append((j,take,order,base))
        if data:
            matrix=np.concatenate(data)
            cat=control.predict(matrix,prediction_type="RawFormulaVal",thread_count=6)
            query,document=pairs_to_text(matrix)
            # Fixed permutation across independent pairs. Candidate-ID and baseline rank are absent from text.
            perm=np.random.default_rng(seed+block_start).permutation(len(matrix))
            llm=cached_scores(cache,query,document,qwen,perm)
            offset=0
            for j,take,order,base in rows:
                _,_,_,total=sampled[j]
                end=offset+len(order)
                scores={"baseline":base,
                        "oracle_topK":ordered_scores(base,order,batch.y[take][order],1)}
                for family,raw in (("cat",cat[offset:end]),("qwen",llm[offset:end]),("both",.5*(stable_z(cat[offset:end])+stable_z(llm[offset:end])))):
                    for w in MIXES:
                        scores[f"{family}_{w:g}"]=ordered_scores(base,order,raw,w)
                offset=end
                candidates=batch.y[take]
                recall[j]=candidates.sum()/total
                ideal=sum(1/np.log2(i+2) for i in range(min(10,total)))
                discounts=1/np.log2(np.arange(2,min(10,len(candidates))+2))
                for variant,s in scores.items():
                    target=candidates[np.argsort(-s,kind="stable")[:10]]
                    values[variant][j]=np.dot(target,discounts)/ideal
                    hits[variant][j]=bool(target.any())
            processed+=len(matrix)
        print(f"Day {-day}: sampled {min(block_start+128,len(sampled)):,}/{len(sampled):,}, scored {processed:,} pairs",flush=True)
    n=expanded["known"].to_numpy()
    stats={k:{
        "expanded_ndcg10":float(values[k].mean()),"expanded_hit10":float(hits[k].mean()),
        "expanded_ndcg10_on_known_queries":float(values[k][n>0].mean()) if np.any(n>0) else None,
    } for k in values}
    return DayResult(day,expanded["user_id"].to_numpy(),stats,values,[{
        "sampled_queries":len(sampled),"cold_only_queries":int((n==0).sum()),"qwen_pairs":processed,
        "candidate_recall100":float(recall.mean()),"elapsed_seconds":perf_counter()-start,
    }])


def write_report(results, choice, revision, settings=None):
    document={"qwen_revision":revision,"selected_on_days_minus_4_minus_3":choice,"days":{}}
    if settings is not None:
        document["settings"]={k:getattr(settings,k) for k in (
            "queries","top_k","history_length","fit_groups","seed","max_length",
        )}
    for result in results:
        entry={**result.details[0],"variants":result.stats}
        if choice:
            delta=result.ndcg_scores[choice]-result.ndcg_scores["baseline"]
            mean,low,high=metrics.bootstrap(delta,result.users)
            entry["selected_delta_bootstrap95"]=[mean,low,high]
        document["days"][-result.day]=entry
    out=ROOT/"qwen-report.json"
    out.write_text(json.dumps(document,indent=2))
    table=pl.DataFrame([
        {"day":-item.day,"variant":variant,**stats}
        for item in results for variant,stats in item.stats.items()
    ])
    table.write_csv(ROOT/"qwen-metrics.csv")
    print(table,flush=True)
    return out


def run(args):
    if not 10<=args.top_k<=100 or args.queries<0 or args.fit_groups<1 or not 1<=args.history_length<=16:
        raise ValueError("Use TOP_K=10..100, QUERIES>=0, FIT_GROUPS>=1 and HISTORY_LENGTH=1..16")
    if min(args.workers,args.batch_size,args.max_length)<1:
        raise ValueError("WORKERS, BATCH_SIZE and MAX_LENGTH must be positive")
    prepare_cache(args.data,args.cache,args.workers)
    ref=make_reference()
    control=make_control(args)
    qwen=QwenPairs(args.model,args.revision,args.batch_size,args.max_length)
    results=[]
    for day in DEV_DAYS:
        results.append(evaluate_day(args,day,ref,control,qwen))
        write_report(results,None,qwen.revision,args)
    variants=[key for key in results[0].stats if key!="oracle_topK"]
    choice=max(variants,key=lambda k:np.mean([item.stats[k]["expanded_ndcg10"] for item in results]))
    print("Configuration locked before day -2:",choice,flush=True)
    results.append(evaluate_day(args,REPORT_DAY,ref,control,qwen))
    print("Saved",write_report(results,choice,qwen.revision,args),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--model",default=MODEL_ID)
    parser.add_argument("--revision")
    parser.add_argument("--queries",type=int,default=800)
    parser.add_argument("--top-k",type=int,default=20)
    parser.add_argument("--fit-groups",type=int,default=800)
    parser.add_argument("--history-length",type=int,default=10)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--max-length",type=int,default=512)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args())
