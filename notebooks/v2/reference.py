"""Rebuild the first submission's validation ensemble against the broader labels."""
from pathlib import Path
import json
import numpy as np

from avito_i2i import dataset, rank
from avito_i2i.experiment import normalized
from gpu_probe import DEV_DAYS, expand_labels, summarize


def main():
    models={}
    for kind in ("lgb", "nn"):
        x,y,groups=dataset.training(list(range(5,15)),4)
        models[kind]=rank.train(x,y,groups,kind)
        del x,y,groups
    report={}
    for day in DEV_DAYS:
        batch=dataset.day_batch(day,100)
        expanded,n=expand_labels(batch,day)
        outputs=[normalized(rank.predict(models[k],batch.X,batch.groups,k),batch.groups)
                 for k in ("lgb","nn")]
        score=.75*outputs[0]+.25*outputs[1]
        report[-day]=summarize(batch,score,expanded,n)
        np.save(Path("artifacts")/f"reference-scores-{day}.npy",score)
        print(-day,report[-day],flush=True)
    Path("artifacts/reference-report.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
