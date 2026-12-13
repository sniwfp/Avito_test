"""Add future-only items to diagnostic labels. Never imported by feature code."""
from pathlib import Path
import polars as pl

ROOT = Path("artifacts")
DAY = 86_400_000_000
TIME = "event_time_offset_us"
GROUP = ["user_id", "microcat_id", "region_id"]
META = GROUP[1:]
PAIR = ["user_id", "item_id"]
c = pl.col


def labels(day):
    history = pl.scan_parquet("data/raw/history.parquet")
    cutoff = -day * DAY
    in_window = (c(TIME) >= cutoff) & (c(TIME) < cutoff + DAY)
    contacts = (
        history.filter(in_window & (c("event_type") == "first_text_message"))
        .select(*PAIR, *META).drop_nulls().unique().collect(engine="streaming")
    )
    views = (
        history.filter((c("event_type") == "view") & (c(TIME) >= cutoff-DAY//4) & (c(TIME) < cutoff))
        .select(*PAIR, TIME).collect(engine="streaming")
    )
    item_keys = pl.concat([f.select("item_id") for f in (contacts, views)]).unique()
    historical = (
        history.filter(c(TIME) < cutoff)
        .select("item_id", TIME, *META, "location_id")
        .join(item_keys.lazy(), on="item_id", how="semi")
        .group_by("item_id")
        .agg([c(k).sort_by([TIME, *META, "location_id"]).last() for k in META])
        .collect(engine="streaming")
    )
    anchors = (
        views.join(historical, on="item_id").drop_nulls()
        .sort([TIME, "item_id"]).unique(GROUP, keep="last")
        .select(*GROUP, c("item_id").alias("anchor"))
    )
    available_meta = historical.select("item_id", *[c(k).alias(k+"_pre") for k in META]).with_columns(pl.lit(True).alias("known"))
    eligible = (
        contacts.join(available_meta, on="item_id", how="left")
        .with_columns([pl.when(c("known").fill_null(False)).then(c(k+"_pre")).otherwise(c(k)).alias(k) for k in META])
        .drop_nulls(GROUP).join(anchors, on=GROUP)
        .filter(c("item_id") != c("anchor")).unique([*PAIR, "anchor"])
    )
    previously_messaged = (
        history.filter((c("event_type") == "first_text_message") & (c(TIME)<cutoff))
        .select(PAIR).join(eligible.select(PAIR).unique().lazy(), on=PAIR, how="semi")
        .unique().collect(engine="streaming")
    )
    counts=(
        eligible.join(previously_messaged, on=PAIR, how="anti")
        .group_by("user_id", "anchor")
        .agg(pl.len().alias("extended"), c("known").fill_null(False).sum())
    )
    counts.write_parquet(ROOT / f"extended{day}.parquet")
    print(-day, counts.height, counts["extended"].sum(), counts["known"].sum(), flush=True)


if __name__ == "__main__":
    for day in (4,3,2):
        labels(day)
