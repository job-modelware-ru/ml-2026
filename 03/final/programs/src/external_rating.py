"""Evaluate past-price team ratings on external leagues with a fixed development period."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import hashlib
import io
import tempfile
import urllib.request

import numpy as np
import pandas as pd
from scipy.special import softmax
from market_residual import interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/external_rating"
LABELS = ["A", "D", "H"]


def load_source(key):
    league, year = key
    season = f"{year % 100:02d}{(year + 1) % 100:02d}"
    url = f"https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
    cache = Path(tempfile.gettempdir()) / f"football_rating_{season}_{league}.csv"
    if not cache.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            cache.write_bytes(response.read())
    raw = cache.read_bytes()
    frame = pd.read_csv(io.BytesIO(raw), encoding="latin1")
    frame = frame.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTR"]).copy()
    frame["date"] = pd.to_datetime(frame.Date, dayfirst=True, format="mixed")
    if frame.duplicated(["date", "HomeTeam", "AwayTeam"]).any() or not frame.FTR.isin(LABELS).all():
        raise ValueError(url)
    frame["season"] = year
    frame["league"] = league
    for name, prefix in [("early", "B365"), ("closing", "B365C")]:
        odds = frame[[prefix + c for c in LABELS]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
        odds[~(np.isfinite(odds) & (odds > 1)).all(axis=1)] = np.nan
        inverse = 1 / odds
        frame[[name + c for c in LABELS]] = inverse / inverse.sum(axis=1, keepdims=True)
    return frame, dict(url=url, sha256=hashlib.sha256(raw).hexdigest(), fixtures=len(frame))


def forecast(frame, drift, noise):
    # Independent Gaussian filters for relative strength and draw propensity.
    means = np.array([[0.38], [-0.27]])
    cov = np.array([[[0.12]], [[0.08]]])
    clubs = {}
    predictions = []
    previous = frame.date.min()
    for day, batch in frame.groupby("date", sort=True):
        new = sorted((set(batch.HomeTeam) | set(batch.AwayTeam)) - clubs.keys())
        if new:
            start = means.shape[1]
            clubs.update({name: start + i for i, name in enumerate(new)})
            means = np.pad(means, ((0, 0), (0, len(new))))
            cov = np.pad(cov, ((0, 0), (0, len(new)), (0, len(new))))
            ids = np.arange(start, means.shape[1])
            cov[:, ids, ids] = np.array([[0.9], [0.09]])
        days = (day - previous).days
        previous = day
        decay = 2 ** (-days / 730)
        means[:, 1:] *= decay
        cov[:, 1:, :] *= decay
        cov[:, :, 1:] *= decay
        ids = np.arange(1, means.shape[1])
        cov[:, ids, ids] += (days / 7) * np.array([[drift**2], [(drift / 4)**2]])
        cov[:, 0, 0] += days / 7 * 0.008**2
        n = len(batch)
        x = np.zeros((2, n, means.shape[1]))
        x[:, :, 0] = 1
        x[:, np.arange(n), batch.HomeTeam.map(clubs)] = 1
        x[:, np.arange(n), batch.AwayTeam.map(clubs)] = np.array([[-1], [1]])
        strength, draws = np.einsum("bik,bk->bi", x, means)
        probabilities = softmax(np.column_stack([-strength / 2, draws, strength / 2]), axis=1)
        predictions.append(pd.DataFrame(probabilities, index=batch.index, columns=LABELS))
        close = batch[["closing" + c for c in LABELS]].to_numpy()
        valid = np.isfinite(close).all(axis=1)
        if not valid.any():
            continue
        a, d, h = np.log(close[valid]).T
        for j, target in enumerate([h-a, d-(a+h)/2]):
            design = x[j, valid]
            cross = cov[j] @ design.T
            innovation = design @ cross + np.eye(valid.sum()) * (noise / (1 + j))**2
            gain = np.linalg.solve(innovation, cross.T).T
            means[j] += gain @ (target - design @ means[j])
            cov[j] -= gain @ cross.T
    return pd.concat(predictions).sort_index()


def run(replication=False):
    out = OUT.parent / "external_rating_replication" if replication else OUT
    leagues = ["N1", "P1", "B1"] if replication else ["I1", "F1"]
    out.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(load_source, product(leagues, range(2019, 2026))))
    pd.DataFrame([manifest for _, manifest in sources]).to_csv(out / "sources.csv", index=False)
    data = pd.concat([frame for frame, _ in sources], ignore_index=True)
    def predict(rows, drift, noise):
        return pd.concat([forecast(group, drift, noise) for _, group in rows.groupby("league")])
    if replication:
        drift, noise = 0.05, 0.18
    else:
        dev = data[data.season < 2023]
        scores = []
        for drift, noise in product([0.05, 0.10, 0.20], [0.18, 0.36]):
            pred = predict(dev, drift, noise)
            idx = dev.index[(dev.season >= 2021) & dev.earlyA.notna()]
            market = dev.loc[idx, ["early" + c for c in LABELS]].to_numpy()
            kl = (market * np.log(market / pred.loc[idx].to_numpy())).sum(axis=1).mean()
            scores.append(dict(drift=drift, noise=noise, dev_kl=kl))
        grid = pd.DataFrame(scores).sort_values("dev_kl")
        grid.to_csv(out / "development.csv", index=False)
        choice = grid.iloc[0]
        drift, noise = choice.drift, choice.noise
    test = data.join(predict(data, drift, noise)).query("season >= 2023").copy()
    test = test[["date","league","season","HomeTeam","AwayTeam","FTR",*LABELS,*["early"+c for c in LABELS]]]
    test.to_csv(out / "predictions.csv", index=False)
    rows = []
    for label, group in [("all", test), *test.groupby("league"), *test.groupby("season")]:
        matched = group.dropna()
        idx = np.arange(len(matched)), matched.FTR.map(dict(zip(LABELS, range(3)))).to_numpy()
        loss, market = [-np.log(matched[cols].to_numpy()[idx]) for cols in
                        [LABELS, ["early" + c for c in LABELS]]]
        low, high = interval(loss-market, matched.date.dt.to_period("W-SUN").astype(str).to_numpy())
        rows.append(dict(group=label, scheduled=len(group), n=len(loss), model=loss.mean(),
                         market=market.mean(), gap=(loss-market).mean(), low=low, high=high))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "metrics.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication", action="store_true")
    run(parser.parse_args().replication)



