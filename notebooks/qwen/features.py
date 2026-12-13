"""Point-in-time evidence shared verbatim in meaning by CatBoost and Qwen."""

from pathlib import Path

import numpy as np
import polars as pl

from avito_i2i.dataset import FEATURES

DAY_US = 86_400_000_000
HOUR_US = DAY_US // 24
EVENTS = ("view", "favorite", "first_text_message")
ROLES = ("other item", "anchor", "candidate")
FIELDS = {
    "views": "prior buyer views",
    "fav": "prior buyer favorites",
    "last_age": "hours since last buyer interaction",
    "same_location": "same location as anchor (1=yes)",
    "geo_share": "buyer location affinity",
    "history_sim": "co-visit similarity to buyer history",
    "anchor_sim": "co-visit similarity to anchor",
    "cocontact": "historical transition strength toward a contact",
    "day_views": "marketplace views over prior day",
    "day_messages": "marketplace first contacts over prior day",
    "idle": "hours since latest marketplace event",
    "age": "hours since earliest observed marketplace event",
}
COLUMNS = [FEATURES.index(key) for key in FIELDS]


def load_history(day, users, event_count):
    """Read only the previous 24h and return the latest K events per user."""
    c = pl.col
    cutoff = -day * DAY_US
    keys = pl.DataFrame({"user_id": np.unique(users).astype(np.int32)})
    frame = (
        pl.scan_parquet(Path("data/raw/history.parquet"))
        .filter((c("event_time_offset_us") >= cutoff - DAY_US) & (c("event_time_offset_us") < cutoff))
        .select("user_id", "item_id", "event_time_offset_us", "event_type")
        .join(keys.lazy(), on="user_id", how="semi")
        .collect(engine="streaming")
        .sort(["user_id", "event_time_offset_us", "item_id", "event_type"])
        .group_by("user_id").tail(event_count)
    )
    history = {}
    for user, item, stamp, kind in frame.iter_rows():
        if not cutoff - DAY_US <= stamp < cutoff:
            raise ValueError("Future event in input")
        history.setdefault(user, []).append((item, EVENTS.index(kind), (cutoff - stamp)//HOUR_US))
    return history


def input_matrix(x, candidate_ids, anchor, past, history_length):
    """Encode shared inputs. Raw item IDs are used to compare roles and discarded."""
    evidence=x[:, COLUMNS].astype(np.float32, copy=True)
    for field in ("last_age", "idle", "age"):
        col=list(FIELDS).index(field)
        values=evidence[:,col]
        evidence[:,col]=np.where(values<0,-1,np.floor(values/3600))
    for field in ("geo_share", "history_sim", "anchor_sim", "cocontact"):
        col=list(FIELDS).index(field)
        evidence[:,col]=np.round(evidence[:,col], 3)
    sequence=np.full((len(x),history_length,3),-1,dtype=np.float32)
    for pos,(item,event,hours) in enumerate(past[-history_length:]):
        sequence[:,pos,0]=1 if item==anchor else (candidate_ids==item).astype(np.int8)*2
        sequence[:,pos,1]=event
        sequence[:,pos,2]=hours
    return np.column_stack([evidence,sequence.reshape(len(x),history_length*3)])


def pairs_to_text(matrix):
    queries=[]
    documents=[]
    size=len(FIELDS)
    for row in matrix:
        tokens=[]
        for role,event,hours in row[size:].astype(int).reshape(-1,3):
            if role>=0:
                tokens.append(f"{EVENTS[event]} / {ROLES[role]} / {hours}h ago")
        queries.append("Buyer events, oldest to newest: " + ("; ".join(tokens) if tokens else "none"))
        values = [f"{label}: {value:.4g}" for label,value in zip(FIELDS.values(),row[:size],strict=True)]
        documents.append("Candidate evidence (-1 means unavailable). " + "; ".join(values))
    return queries,documents
