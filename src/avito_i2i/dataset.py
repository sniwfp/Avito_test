"""Read candidate records without passing keys, targets or query indices to models."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from .build import ROOT, fingerprint

FEATURES = (
    'rrf rank regional local home trend seen favorite graph contact sources '
    'anchor_sim history_sim max_sim coview cofavorite cocontact seed_count '
    'same_location home_location geo_share views fav recent last_age span anchor_delta '
    'events unique_items messages favorites anchor_age locations assortment '
    'buyers popularity trending age idle'
).split() + [f'{window}_{action}' for window in ('total','week','day','6h','1h')
             for action in ('views','favorites','messages')] + [
    'contact_rate','favorite_rate','day_contact_rate','day_favorite_rate','growth','repeat']
assert len(FEATURES)==60
WIDTH = len(FEATURES)+2


def metadata(day, pool):
    p = ROOT/f'pool{pool}'/f'{day}.json'
    meta = json.loads(p.read_text())
    if (meta['day'],meta['k'],meta['fingerprint'])!=(day,pool,fingerprint()):
        raise ValueError(f'Stale or mismatched cache {p}')
    return meta


def records(path, limit):
    data = np.fromfile(path, dtype='<i4')
    pos = 0
    while pos<len(data):
        head = data[pos:pos+5]
        n = int(head[4])
        pos += 5
        if n<0 or pos + WIDTH*n > len(data):
            raise ValueError(f'Corrupt shard {path}')
        block = data[pos:pos+WIDTH*min(n,limit)].reshape(-1,WIDTH)
        yield head, block
        pos += WIDTH*n


@dataclass
class Batch:
    header: np.ndarray
    X: np.ndarray
    y: np.ndarray
    ids: np.ndarray

    @property
    def groups(self):
        return self.header[:,4]

    def truncate(self, k):
        take = self.X[:,1]<=k
        h = self.header.copy()
        h[:,4] = np.minimum(h[:,4], k)
        return Batch(h,self.X[take],self.y[take],self.ids[take])


def combine(pairs, hits=False):
    h, rows = [], []
    for head, block in pairs:
        if hits and (len(block)<2 or not np.any(block[:,1])):
            continue
        h.append(head)
        rows.append(block)
    if not rows:
        raise ValueError('Empty batch')
    header = np.array(h)
    header[:,4] = [len(r) for r in rows]
    mat = np.concatenate(rows)
    return Batch(header,np.ascontiguousarray(mat[:,2:].view('<f4')),mat[:,1].copy(),mat[:,0].copy())


def day_batch(day,limit=100,only_hits=False):
    pool = 100 if day>=5 else 500
    if limit>pool:
        raise ValueError('Insufficient candidate pool')
    meta = metadata(day,pool)
    result = combine((pair for i in range(64)
                      for pair in records(ROOT/f'pool{pool}'/f'{day}-{i}.bin',limit)),only_hits)
    if not only_hits and (len(result.header)!=meta['positive'] or result.header[:,3].sum()!=meta['relevant']):
        raise ValueError('Incomplete evaluation set')
    return result


def training(days, target_day):
    if not days or min(days)<target_day+1:
        raise ValueError('Training horizon overlaps prediction time')
    batches = [day_batch(d,only_hits=True) for d in days]
    return tuple(np.concatenate([getattr(b,k) for b in batches]) for k in ('X','y','groups'))
