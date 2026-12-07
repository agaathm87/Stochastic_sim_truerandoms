"""
Real data for validation: Seven Dwarfs Mine Train (Walt Disney World), 2015-2021.

Source: TouringPlans.com "Disney World Ride Wait Time Datasets" (7_dwarfs_train.csv),
as packaged in the R package `touringplans` (L. D'Agostino McGowan, MIT licence),
https://github.com/LucyMcGowan/touringplans. Full raw CSV + notes: assignment3/data/.

The small cleaned files this module reads live in code/data/ so the code runs on its own:

  seven_dwarfs_actual_waits.csv   one row per wait timed by a visitor (standby queue):
                                  datetime, hour, wait (min), season (value/regular/peak)
  seven_dwarfs_posted_hourly.csv  mean posted standby wait per clock hour
  seven_dwarfs_outages.csv        outage proxy: gaps >= 20 min in the posted waits, 10:00-19:00
  park_seasons.csv                ticket season (value/regular/peak) of every park day

prepare() rebuilds them from the raw files in ../../data (only needed once).

Day types: the park's ticket season is used as the real counterpart of our day type,
value -> quiet, regular -> normal, peak -> busy.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = os.path.join(HERE, "data")
RAW = os.path.join(HERE, "..", "data")
SEASON_TO_DAYTYPE = {"value": 0, "regular": 1, "peak": 2}
OPEN_H, CLOSE_H = 10, 20            # the model's day: queue open 10:00-20:00
GAP_MIN = 20.0                      # a posting gap this long counts as an outage


def prepare(raw_dir=RAW, out_dir=SMALL):
    """Raw TouringPlans CSVs -> the three small cleaned CSVs."""
    df = pd.read_csv(os.path.join(raw_dir, "seven_dwarfs_train_waits.csv"), parse_dates=["wait_datetime"])
    days = pd.read_csv(os.path.join(raw_dir, "park_days.csv"))[["date", "wdw_ticket_season"]]
    days = days.rename(columns={"date": "park_date", "wdw_ticket_season": "season"})
    os.makedirs(out_dir, exist_ok=True)
    days.to_csv(os.path.join(out_dir, "park_seasons.csv"), index=False)

    a = df.dropna(subset=["wait_minutes_actual"])
    a = a[(a.wait_minutes_actual >= 0) & (a.wait_minutes_actual < 300)]       # drops one corrupt value
    a = a.merge(days, on="park_date", how="left")
    a = pd.DataFrame(dict(datetime=a.wait_datetime, park_date=a.park_date, hour=a.wait_datetime.dt.hour,
                          wait=a.wait_minutes_actual, season=a.season))
    a.to_csv(os.path.join(out_dir, "seven_dwarfs_actual_waits.csv"), index=False)

    p = df.dropna(subset=["wait_minutes_posted"]).copy()
    p["hour"] = p.wait_datetime.dt.hour
    p.groupby("hour").wait_minutes_posted.agg(["mean", "count"]).rename(columns={"mean": "posted_mean"}) \
        .to_csv(os.path.join(out_dir, "seven_dwarfs_posted_hourly.csv"))

    # outage proxy: per day, gaps between consecutive posted waits inside 10:00-19:00
    p = p[(p.hour >= OPEN_H) & (p.hour < 19)].sort_values("wait_datetime")
    rows = []
    for day, g in p.groupby("park_date"):
        t = g.wait_datetime
        if len(t) < 40:                       # day with too little data: skip
            continue
        gap = t.diff().dt.total_seconds().values[1:] / 60.0
        idx = np.flatnonzero(gap >= GAP_MIN)
        rows.append(dict(park_date=day, start=None, gap_min=np.nan))  # marks the day as observed
        for i in idx:
            rows.append(dict(park_date=day, start=t.iloc[i], gap_min=gap[i]))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "seven_dwarfs_outages.csv"), index=False)


def actual_waits(data_dir=SMALL, hours=(OPEN_H, CLOSE_H)):
    """Timed standby waits of visitors who entered the queue between 10:00 and 20:00."""
    a = pd.read_csv(os.path.join(data_dir, "seven_dwarfs_actual_waits.csv"))
    return a[(a.hour >= hours[0]) & (a.hour < hours[1])].reset_index(drop=True)


def posted_hourly(data_dir=SMALL):
    return pd.read_csv(os.path.join(data_dir, "seven_dwarfs_posted_hourly.csv"))


def outages(data_dir=SMALL):
    """Outage proxy. Returns (events per observed 9-hour day, outage lengths in min)."""
    o = pd.read_csv(os.path.join(data_dir, "seven_dwarfs_outages.csv"))
    n_days = o.park_date.nunique()
    gaps = o.gap_min.dropna().to_numpy()
    per_day = o.dropna(subset=["gap_min"]).groupby("park_date").size().reindex(o.park_date.unique(), fill_value=0)
    return per_day.to_numpy(), gaps, n_days


def season_share(data_dir=SMALL):
    """Fraction of value / regular / peak days (real counterpart of Params.day_prob)."""
    d = pd.read_csv(os.path.join(data_dir, "park_seasons.csv")).season.dropna()
    s = d.value_counts(normalize=True)
    return [float(s.get(k, 0.0)) for k in ("value", "regular", "peak")]
