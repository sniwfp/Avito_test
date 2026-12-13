"""Read-only exploratory diagnostics, independent of the modeling pipeline."""
from pathlib import Path
import json

import polars as pl

DATA = Path('data/raw')
HOUR = 3_600_000_000


def profile():
    q = pl.read_parquet(DATA/'requests_extra.parquet')
    subset = pl.read_parquet(DATA/'requests.parquet')
    catalog = pl.read_parquet(DATA/'catalog.parquet')
    events = pl.scan_parquet(DATA/'history.parquet')
    counts = events.group_by('event_type').len().collect(engine='streaming')
    groups = ['microcat_id','region_id']
    keys = ['user_id','item_id','t']
    views = (events.filter((pl.col('event_type')=='view') & (pl.col('event_time_offset_us')>=-6*HOUR))
             .rename({'event_time_offset_us':'t'}).collect(engine='streaming'))
    active = views.select(keys).join(catalog,on='item_id').drop_nulls('region_id')
    latest = active.filter(pl.col('t')==pl.col('t').max().over(['user_id',*groups]))
    query = q.rename({'anchor_item_id':'item_id','anchor_view_offset_us':'t'})
    anchor = query.join(catalog,on='item_id',how='left')
    drift = anchor.join(views,on=keys).unique(keys)
    size = anchor.join(catalog.group_by(groups).len(),on=groups)['len']
    report = dict(
        catalog=catalog.height, missing_region=catalog['region_id'].null_count(),
        events=dict(counts.rows()), requests=q.height, users=q['user_id'].n_unique(),
        subset=subset.height, exact_overlap=q.join(subset,on=q.columns,how='semi').height,
        eligible_group_size=[int(size.min()), int(size.median()), int(size.max())],
        matches_latest=query.join(latest,on=keys,how='semi').height,
        tied_groups=latest.group_by(['user_id',*groups]).agg(pl.col('item_id').n_unique().alias('n')).filter(pl.col('n')>1).height,
        mismatches={k:drift.filter(pl.col(k)!=pl.col(k+'_right')).height for k in [*groups,'location_id']})
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    profile()
