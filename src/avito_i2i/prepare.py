"""Pack event streams into bounded shards. No features or labels are computed here."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import polars as pl
import pyarrow.parquet as pq

DAY = 86400
N = 64
NA = -2147483648
META = ['microcat_id','region_id','location_id']
ID = 'item_id'


def split(a, bucket, files):
    order = bucket.argsort(kind='stable')
    starts = np.bincount(bucket, minlength=N).cumsum()
    sorted_a = a[order]
    for i, block in enumerate(np.split(sorted_a, starts[:-1])):
        block.tofile(files[i])


def rows(df):
    return np.ascontiguousarray(df.to_numpy(),dtype='<i4')


def by_group(frame, files):
    if not frame.height:
        return
    a = rows(frame)
    mask = (a[:,0] ^ a[:,1]) % N
    split(a,mask,files)


def pack(data: Path, out: Path):
    out.mkdir(exist_ok=True,parents=True)
    files = [(out/f'item{i}').open('wb') for i in range(N)]
    history = pq.ParquetFile(data/'history.parquet')
    for batch in history.iter_batches(1_000_000):
        x = pl.from_arrow(batch)
        if x['event_time_offset_us'].min() < -28*DAY*10**6 or x['event_time_offset_us'].max() >= 0 or (x['event_time_offset_us']%10**6).max():
            raise ValueError('Expected negative integral seconds within 28 days')
        x = x.select(ID,'user_id',(pl.col('event_time_offset_us')//10**6).cast(pl.Int32).alias('t'),
                     pl.col('event_type').replace_strict({'view':0,'favorite':1,'first_text_message':2},return_dtype=pl.Int32),
                     *META).fill_null(NA)
        a = rows(x)
        split(a,a[:,0]%N,files)
    for f in files:
        f.close()
    print('Packed',history.metadata.num_rows,'events',flush=True)
    cat = pl.read_parquet(data/'catalog.parquet').select(ID,*META).drop_nulls()
    if cat[ID].n_unique()!=cat.height or (cat['region_id']==NA).any():
        raise ValueError('Ambiguous active catalog')
    req = pl.read_parquet(data/'requests_extra.parquet').with_row_index('idx').rename({'anchor_item_id':ID})
    req = req.join(cat,on=ID,how='left')
    if req['region_id'].null_count() or req.unique(['user_id',*META[:2]]).height!=req.height:
        raise ValueError('Missing or ambiguous query anchors')
    files = [(out/f'g{i}.bin').open('wb') for i in range(N)]
    # Records are (microcat, region, location, item, user, seconds, kind, first_day, last_day).
    # kind -2 = active catalog, -1 = supplied query. Day 0 is strictly isolated.
    by_group(req.select(*META,ID,'user_id',(pl.col('anchor_view_offset_us')//10**6).alias('t'),
                        pl.lit(-1).alias('kind'),'idx',pl.lit(0).alias('zero')),files)
    cats = (
        cat.with_columns((pl.col(ID)%N).alias('shard')).partition_by('shard',as_dict=True,include_key=False))
    del cat
    changes=0
    for i in range(N):
        a = np.fromfile(out/f'item{i}',dtype='<i4').reshape(-1,7)
        h = pl.DataFrame(a,schema=[ID,'user_id','t','ev',*META],orient='row')
        c = cats.pop((i,),pl.DataFrame(schema={k:pl.Int32 for k in [ID,*META]}))
        # Final serving metadata is known only at day zero. Map all historical
        # interactions of these items to that snapshot, including old contacts.
        x = h.select(ID,'user_id','t','ev').join(c,on=ID,how='inner')
        by_group(x.select(*META,ID,'user_id','t','ev',pl.lit(0).alias('lo'),pl.lit(0).alias('hi')),files)
        by_group(c.select(*META,ID,pl.lit(0).alias('u'),pl.lit(0).alias('t'),pl.lit(-2).alias('ev'),
                          pl.lit(0).alias('lo'),pl.lit(0).alias('hi')),files)
        # For each item build intervals of *historical* snapshot validity.
        # Last event strictly before -d days determines metadata. A future
        # update cannot retroactively change the mapping of an earlier fold.
        base = h.select(ID,'t',*META).sort([ID,'t',*META])
        last = base.group_by(ID,maintain_order=True).agg(
            *[pl.col(k).last() for k in META],
            pl.any_horizontal([pl.col(k).min()!=pl.col(k).max() for k in META]).alias('changed'))
        changed = last.filter('changed').select(ID)
        changes += changed.height
        fixed = last.filter(~pl.col('changed')).select(ID,*META).with_columns(
            pl.lit(1).alias('lo'),pl.lit(14).alias('hi'))
        if changed.height:
            b=base.join(changed,on=ID,how='semi').sort([ID,'t',*META])
            fixed=pl.concat([fixed]+[
                b.filter(pl.col('t') < -d*DAY).unique(ID,keep='last')
                 .select(ID,*META,pl.lit(d).alias('lo'),pl.lit(d).alias('hi'))
                for d in range(1,15)])
        # Do not mark an item as known until a past event exists (enforced by engine).
        hist = h.select(ID,'user_id','t','ev').join(fixed,on=ID).filter(pl.col('region_id')!=NA)
        by_group(hist.select(*META,ID,'user_id','t','ev','lo','hi'),files)
        (out/f'item{i}').unlink()
        if i%8==7: print('Shards',i+1,flush=True)
    for f in files:
        f.close()
    manifest = {}
    for path in data.glob('*.parquet'):
        with path.open('rb') as stream:
            manifest[path.name] = hashlib.file_digest(stream,'sha256').hexdigest()
    manifest['metadata_changes']=changes
    manifest['prepare']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/raw'))
    parser.add_argument('--out',type=Path,default=Path('artifacts/packed'))
    args=parser.parse_args()
    pack(args.data,args.out)
