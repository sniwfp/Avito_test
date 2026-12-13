"""Train a larger listwise model across candidate sets on Kaggle GPUs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from avito_i2i import dataset
from avito_i2i.rank import _group_batches, _normalization
from gpu_probe import DEV_DAYS, expand_labels, summarize

ARTIFACTS = Path("artifacts")


class CandidateRanker(nn.Module):
    def __init__(self, features, size=96):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(features, size), nn.LayerNorm(size))
        layer = nn.TransformerEncoderLayer(size, 4, size*2, 0.10, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 1))

    def forward(self, inputs, valid):
        embedded = self.project(inputs)
        context = self.encoder(embedded, src_key_padding_mask=~valid)
        return self.output(context).squeeze(-1)


def features(x, index, center, spread, device):
    rows = np.clip((x[index]-center)/spread, -12, 12)
    return torch.from_numpy(rows).to(device)


def evaluate(model, batch, center, spread, device):
    groups=batch.groups
    raw=np.empty(len(batch.y),dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for idx,mask in _group_batches(groups):
            valid=torch.from_numpy(mask).to(device)
            s=model(features(batch.X,idx,center,spread,device),valid)
            raw[idx[mask]]=s[valid].float().cpu().numpy()
    return raw


def fit(args):
    rng=np.random.default_rng(42)
    torch.manual_seed(42)
    device=torch.device(args.device)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator in Kaggle")
    if args.device=="cpu":
        torch.set_num_threads(4)
    x,y,groups=dataset.training(list(range(5,15)),4)
    if args.smoke:
        groups=groups[:256]
        x,y=x[:groups.sum()],y[:groups.sum()]
    center,spread=_normalization(x)
    model=CandidateRanker(x.shape[1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    observations=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        total=0.0
        for step,(idx,mask) in enumerate(_group_batches(groups,rng),1):
            valid=torch.from_numpy(mask).to(device)
            target=torch.from_numpy(y[idx]*mask).to(device=device,dtype=torch.float32)
            target=target/target.sum(-1,keepdim=True).clamp_min(1)
            scores=model(features(x,idx,center,spread,device),valid)
            masked=scores.masked_fill(~valid,-1e4)
            loss=-(target*masked.log_softmax(-1)).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2)
            optimizer.step()
            total+=float(loss.detach())
        print("epoch",epoch,"train loss",total/step,flush=True)
        for day in DEV_DAYS:
            batch=dataset.day_batch(day,100)
            cold,denom=expand_labels(batch,day)
            if args.smoke:
                header=batch.header[:128]
                rows=header[:,4].sum()
                batch=dataset.Batch(header,batch.X[:rows],batch.y[:rows],batch.ids[:rows])
                cold,denom=cold[:len(header)],len(header)
            s=evaluate(model,batch,center,spread,device)
            if not np.isfinite(s).all():
                raise ValueError("Non-finite model score")
            v=dict(day=-day,epoch=epoch,**summarize(batch,s,cold,denom))
            print(v,flush=True)
            observations.append(v)
        if not args.smoke:
            torch.save({"model":model.state_dict(),"center":torch.from_numpy(center),
                        "spread":torch.from_numpy(spread)},ARTIFACTS/f"attention-v2-{epoch}.pt")
            (ARTIFACTS/"attention-v2-report.json").write_text(json.dumps(observations,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--smoke",action="store_true")
    fit(p.parse_args())
