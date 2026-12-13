"""Build strictly scoped temporal snapshots using the native retrieval engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = Path('artifacts')
PACK = ROOT/'packed'
SRC = Path(__file__).with_name('engine.cpp')
ENGINE = ROOT/'engine'


def fingerprint():
    h = hashlib.sha256()
    for path in (SRC, PACK/'manifest.json'):
        h.update(path.read_bytes())
    return h.hexdigest()


def compile_engine():
    ROOT.mkdir(exist_ok=True)
    subprocess.run([os.getenv('CXX','c++'),'-O3','-std=c++17',str(SRC),'-o',str(ENGINE)],check=True)


def build(lo,hi,k,workers=4):
    compile_engine()
    dest = ROOT/f'pool{k}'
    dest.mkdir(exist_ok=True)
    key=fingerprint()
    def run(i):
        tmp = dest/f'shard{i}.tmp'
        res = subprocess.run([str(ENGINE),str(PACK/f'g{i}.bin'),str(tmp),str(lo),str(hi),str(k)],
                             check=True,capture_output=True,text=True)
        counts=np.zeros((hi-lo+1,5),dtype=np.int64)
        for line in res.stdout.splitlines():
            d,*nums=map(int,line.split())
            counts[d-lo]=nums
        for day in range(lo,hi+1):
            Path(f'{tmp}.{day}').replace(dest/f'{day}-{i}.bin')
        return counts
    total=np.zeros((hi-lo+1,5),dtype=np.int64)
    for day in range(lo,hi+1):
        (dest/f'{day}.json').unlink(missing_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for i,c in enumerate(pool.map(run,range(64))):
            total+=c
            if i%8==7: print('shards',i+1,flush=True)
    for d,c in enumerate(total,lo):
        stats=dict(zip(('requests','positive','relevant','rows','empty'),map(int,c)))
        stats.update(day=d,k=k,fingerprint=key)
        print(stats)
        (dest/f'{d}.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('first',type=int)
    p.add_argument('last',type=int)
    p.add_argument('k',type=int)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    build(a.first,a.last,a.k,a.workers)
