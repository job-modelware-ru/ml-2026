"""Temporal evaluation of a multinomial correction with fixed market offsets."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.preprocessing import StandardScaler

from enriched_features_experiment import GROUPS, all_league_features, load_enriched
from experiment import CLASSES, ROOT
from market_anchor import KEYS

GRID = (10., 1., .1, .01)
FEATURES = GROUPS['full']
MARKET = [f'early_market_p_{c}' for c in CLASSES]


def objective(weights, x, offset, y, penalty):
    w = weights.reshape(x.shape[1], len(CLASSES))
    logits = offset + x @ w
    log_p = logits - logsumexp(logits, axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = -log_p[rows, y].mean() + .5 * penalty * (weights @ weights)
    errors = np.exp(log_p)
    errors[rows, y] -= 1
    grad = x.T @ errors / len(y) + penalty * w
    return loss, grad.ravel()


def fit(train, penalty):
    scaler = StandardScaler().fit(train[FEATURES])
    x = np.column_stack([scaler.transform(train[FEATURES]), np.ones(len(train))])
    outcome = encode(train)
    result = minimize(objective, np.zeros(x.shape[1] * len(CLASSES)),
                      args=(x, np.log(train[MARKET].to_numpy()), outcome, penalty),
                      jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    return scaler, result.x.reshape(x.shape[1], len(CLASSES))


def predict(model, frame):
    market = frame[MARKET].to_numpy()
    if model is None:
        return market.copy()
    scaler, weights = model
    x = np.column_stack([scaler.transform(frame[FEATURES]), np.ones(len(frame))])
    return softmax(np.log(market) + x @ weights, axis=1)


def encode(frame):
    return frame.target.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(dtype=int)


def individual_loss(p, y):
    return -np.log(p[np.arange(len(y)), y])


def load():
    features = all_league_features(load_enriched())
    market = pd.read_csv(ROOT/'results/market_backtest/market_matches.csv', parse_dates=['date'])
    data = market[KEYS + MARKET + ['target']].merge(
        features[KEYS + FEATURES + ['target']], on=KEYS, how='left',
        suffixes=('', '_features'), validate='one_to_one')
    if len(data) != 3198 or not (data.target == data.target_features).all():
        raise ValueError('Market and feature fixtures do not match')
    probabilities = data[MARKET].to_numpy()
    if not np.isfinite(probabilities).all() or (probabilities <= 0).any() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError('Invalid market probabilities')
    if not np.isfinite(data[FEATURES].to_numpy()).all():
        raise ValueError('Invalid features')
    return data.sort_values(KEYS).reset_index(drop=True)


def select(rows, allow_market):
    eligible = [r for r in rows if allow_market or r['penalty'] is not None]
    best = min(r['validation_log_loss'] for r in eligible)
    # Rows are in order of increasing complexity, including the market first.
    return next(r['penalty'] for r in eligible if r['validation_log_loss'] <= best + 1e-12)


def interval(delta, weeks):
    blocks = [np.flatnonzero(weeks == w) for w in np.unique(weeks)]
    totals = np.array([delta[b].sum() for b in blocks])
    sizes = np.array([len(b) for b in blocks])
    picks = np.random.default_rng(42).integers(len(blocks), size=(5000, len(blocks)))
    return np.quantile(totals[picks].sum(axis=1) / sizes[picks].sum(axis=1), [.025, .975])


def main():
    out = ROOT/'results/market_residual'
    out.mkdir(parents=True, exist_ok=True)
    data = load()
    train, val, test = (data[data.season == s] for s in ['2022-2023', '2023-2024', '2024-2025'])
    assert len(train) == len(val) == len(test) == 1066
    assert train.date.max() < val.date.min() and val.date.max() < test.date.min()
    y_val, y_test = encode(val), encode(test)
    tuning = []
    for penalty in (None, *GRID):
        model = None if penalty is None else fit(train, penalty)
        tuning.append({'penalty': penalty, 'validation_log_loss': individual_loss(predict(model, val), y_val).mean()})
    selected, forced = select(tuning, True), select(tuning, False)
    past = pd.concat([train, val], ignore_index=True)
    forced_fit = fit(past, forced)
    outputs = {'market': predict(None, test), 'selected': predict(None if selected is None else forced_fit, test),
               'forced_residual': predict(forced_fit, test)}
    assert selected is None or selected == forced
    weeks = test.date.dt.to_period('W-SUN').astype(str).to_numpy()
    market_loss = individual_loss(outputs['market'], y_test)
    metrics, predictions = [], []
    for name, p in outputs.items():
        loss = individual_loss(p, y_test)
        frame = test[KEYS + ['target']].copy().assign(model=name)
        frame[CLASSES] = p
        predictions.append(frame)
        for league in ['all', *sorted(test.league.unique())]:
            mask = np.ones(len(test), dtype=bool) if league == 'all' else test.league.to_numpy() == league
            delta = loss[mask] - market_loss[mask]
            lo, hi = interval(delta, weeks[mask])
            metrics.append({'model': name, 'league': league, 'n': int(mask.sum()), 'log_loss': loss[mask].mean(),
                            'accuracy': (p[mask].argmax(axis=1) == y_test[mask]).mean(),
                            'brier': np.square(p[mask]-np.eye(len(CLASSES))[y_test[mask]]).sum(axis=1).mean(),
                            'delta': delta.mean(), 'ci95_low': lo, 'ci95_high': hi})
    table = pd.DataFrame(metrics)
    pd.DataFrame(tuning).to_csv(out/'tuning.csv', index=False)
    table.to_csv(out/'metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out/'predictions.csv', index=False)
    scaler, weights = forced_fit
    coefficients = pd.DataFrame(weights, columns=CLASSES).assign(feature=[*FEATURES, 'intercept'])
    coefficients['train_mean'] = [*scaler.mean_, 0.]
    coefficients['train_scale'] = [*scaler.scale_, 1.]
    coefficients.to_csv(out/'coefficients.csv', index=False)
    paths = ['data/enriched_matches.csv', 'results/market_backtest/market_matches.csv',
             'docs/market_residual_protocol.md', 'src/market_residual.py', 'src/enriched_features_experiment.py', 'src/experiment.py']
    metadata = {'protocol': '1.7', 'run_date': '2026-11-08', 'protocol_commit': '6a4d6a5',
                'selected_penalty': selected, 'forced_penalty': forced, 'features': FEATURES,
                'split': {name: {'n': len(f), 'start': str(f.date.min().date()), 'end': str(f.date.max().date())}
                          for name, f in [('fit', train), ('validation', val), ('test', test)]},
                'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
                'sha256': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths}}
    (out/'run.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(pd.DataFrame(tuning).to_string(index=False))
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
