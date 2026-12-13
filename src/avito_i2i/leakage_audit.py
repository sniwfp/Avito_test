"""Temporal constraints and distribution diagnostics. Never use the holdout to fit a transform."""
import json
from pathlib import Path
import hashlib
import subprocess
import sys

import numpy as np

from .build import ROOT, PACK, fingerprint
from .dataset import FEATURES, day_batch, metadata
from .fit import restore
from .provenance import audit_key, validation_key


def check_inputs(data=Path('data/raw')):
    manifest = json.loads((PACK/'manifest.json').read_text())
    for key,digest in manifest.items():
        if key.endswith('.parquet'):
            with (data/key).open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                    raise ValueError(f'Source checksum mismatch: {key}')


def check_days(days,day):
    if not days or any(d<day+1 for d in days):
        raise ValueError('Incomplete label horizon for this fold')


def diagnostics():
    from catboost import CatBoostClassifier, Pool
    from sklearn.metrics import roc_auc_score
    rng=np.random.default_rng(42)
    samples=[]
    for day in (5,4):
        b=day_batch(day,100)
        chosen=rng.choice(len(b.y),60000,replace=False)
        users=np.repeat(b.header[:,0],b.groups)[chosen]
        samples.append((b.X[chosen],users))
    X=np.vstack([x[0] for x in samples])
    u=np.concatenate([x[1] for x in samples])
    y=np.repeat([0,1],60000)
    mask=(u%5)!=0
    detector=CatBoostClassifier(iterations=60,depth=5,random_seed=42,verbose=False,
                                allow_writing_files=False,thread_count=4)
    detector.fit(X[mask],y[mask])
    auc=roc_auc_score(y[~mask],detector.predict_proba(X[~mask])[:,1])
    from .rank import stabilize
    stabilized=stabilize(X)
    detector2=CatBoostClassifier(iterations=60,depth=5,random_seed=42,verbose=False,
                                 allow_writing_files=False,thread_count=4)
    detector2.fit(stabilized[mask],y[mask])
    stable_auc=roc_auc_score(y[~mask],detector2.predict_proba(stabilized[~mask])[:,1])
    model=restore('cat',4)
    shap=model.get_feature_importance(Pool(samples[1][0][:3000]),type='ShapValues',thread_count=4)
    def leaders(x):
        return {FEATURES[i]:float(x[i]) for i in np.argsort(-x)[:10]}
    return dict(day5_vs_day4_auc=float(auc), stabilized_auc=float(stable_auc),
                drift=leaders(detector.feature_importances_),
                shap=leaders(np.mean(np.abs(shap[:,:-1]),axis=0)))


def audit():
    path=ROOT/'audit.json'
    path.unlink(missing_ok=True)
    subprocess.run([sys.executable,'-m','pytest','-q','tests'],check=True)
    check_inputs()
    for d in range(2,15):
        metadata(d,100 if d>=5 else 500)
    for path_meta in (ROOT/'models').glob('*.json'):
        m=json.loads(path_meta.read_text())
        check_days(m['days'],4)
        if m['features']!=FEATURES or m['fingerprint']!=fingerprint():
            raise ValueError('Stale training run')
    conf=json.loads((ROOT/'selection.json').read_text())
    if conf.get('validation_key')!=validation_key():
        raise ValueError('Selection belongs to a different run')
    info=diagnostics()
    info['audit_key']=audit_key()
    info['fingerprint']=fingerprint()
    path.write_text(json.dumps(info,indent=2))
    print(info)


def require_audit():
    if json.loads((ROOT/'audit.json').read_text()).get('audit_key')!=audit_key():
        raise ValueError('Run leakage_audit on the current data and engine first')


if __name__=='__main__':
    audit()
