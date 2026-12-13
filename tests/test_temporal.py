import json
from unittest.mock import patch

import numpy as np
import pytest

from avito_i2i import dataset
from avito_i2i.experiment import normalized
from avito_i2i.leakage_audit import check_days
from avito_i2i.metrics import zscore


def test_oof_and_horizon():
    check_days([6,5],4)
    for days in ([],[5,4],[3],[0,7]):
        with pytest.raises(ValueError):
            check_days(days,4)
        with pytest.raises(ValueError):
            dataset.training(days,4)


def test_cache_keys(tmp_path):
    pool=tmp_path/'pool500'
    pool.mkdir()
    with patch.object(dataset,'ROOT',tmp_path), patch.object(dataset,'fingerprint',return_value='ok'):
        for d,k,key in [(1,500,'ok'),(2,100,'ok'),(2,500,'stale')]:
            (pool/'2.json').write_text(json.dumps(dict(day=d,k=k,fingerprint=key)))
            with pytest.raises(ValueError):
                dataset.metadata(2,500)


def test_scaling_is_query_local():
    a=np.array([1.,2.,5.,3.,4.])
    np.testing.assert_allclose(normalized(a,np.array([3,2])),zscore(a,[3,2]),rtol=1e-6)
    np.testing.assert_allclose(normalized(a,np.array([3,2]))[:3],normalized(a[:3],np.array([3])))


def test_features_exclude_keys_and_labels():
    assert not set(dataset.FEATURES).intersection({'item_id','user_id','request_id','target','label','day','idx'})
