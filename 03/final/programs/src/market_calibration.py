"""Compare market recalibration with a second-stage correction using match features."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.preprocessing import StandardScaler

from market_residual import (CLASSES, FEATURES, GRID, KEYS, MARKET, ROOT, encode,
                             individual_loss, interval, load, objective, select)


def calibration_objective(params, log_market, y):
    logits = params[0] * log_market + params[1:]
    log_p = logits - logsumexp(logits, axis=1, keepdims=True)
    diff = params - [1., 0., 0., 0.]
    loss = -log_p[np.arange(len(y)), y].mean() + .05 * (diff @ diff)
    residual = np.exp(log_p)
    residual[np.arange(len(y)), y] -= 1
    grad = np.r_[(residual * log_market).sum(axis=1).mean(), residual.mean(axis=0)] + .1 * diff
    return loss, grad


def optimize(fun, initial, args, bounds=None):
    result = minimize(fun, initial, args=args, jac=True, method='L-BFGS-B', bounds=bounds,
                      options={'ftol': 1e-13, 'gtol': 1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def offset(frame, params):
    return params[0] * np.log(frame[MARKET].to_numpy()) + params[1:]


def fit_calibration(frame):
    return optimize(calibration_objective, [1., 0., 0., 0.],
                    (np.log(frame[MARKET].to_numpy()), encode(frame)), [(0.25, 4.), *[(None, None)]*3])


def fit_features(frame, params, penalty):
    scaler = StandardScaler().fit(frame[FEATURES])
    x = scaler.transform(frame[FEATURES])
    w = optimize(objective, np.zeros(x.shape[1]*len(CLASSES)), (x, offset(frame, params), encode(frame), penalty))
    return scaler, w.reshape(x.shape[1], len(CLASSES))


def predict(frame, params, feature_fit=None):
    logits = offset(frame, params)
    if feature_fit is not None:
        scaler, w = feature_fit
        logits += scaler.transform(frame[FEATURES]) @ w
    return softmax(logits, axis=1)


def main():
    out = ROOT/'results/market_calibration'
    out.mkdir(parents=True, exist_ok=True)
    data = load()
    train, val, test = (data[data.season == s] for s in ['2022-2023', '2023-2024', '2024-2025'])
    assert len(train) == len(val) == len(test) == 1066
    assert train.date.max() < val.date.min() and val.date.max() < test.date.min()
    params = fit_calibration(train)
    tuning = []
    for penalty in (None, *GRID):
        fitted = None if penalty is None else fit_features(train, params, penalty)
        p = predict(val, params, fitted)
        tuning.append({'penalty': penalty, 'validation_log_loss': individual_loss(p, encode(val)).mean()})
    chosen, forced = select(tuning, True), select(tuning, False)
    assert chosen is None or chosen == forced
    past = pd.concat([train, val], ignore_index=True)
    params_final = fit_calibration(past)
    forced_fit = fit_features(past, params_final, forced)
    pred = {'market': test[MARKET].to_numpy(), 'calibrated': predict(test, params_final),
            'selected': predict(test, params_final, None if chosen is None else forced_fit),
            'forced_features': predict(test, params_final, forced_fit)}
    y = encode(test)
    weeks = test.date.dt.to_period('W-SUN').astype(str).to_numpy()
    rows, forecasts = [], []
    for name, p in pred.items():
        assert np.isfinite(p).all() and (p > 0).all() and np.allclose(p.sum(axis=1), 1.)
        ref = 'market' if name in ('market', 'calibrated') else 'calibrated'
        loss = individual_loss(p, y)
        delta = loss - individual_loss(pred[ref], y)
        low, high = interval(delta, weeks)
        rows.append({'model': name, 'reference': ref, 'n': len(test), 'log_loss': loss.mean(),
                     'accuracy': (p.argmax(axis=1) == y).mean(), 'brier': np.square(p-np.eye(len(CLASSES))[y]).sum(axis=1).mean(),
                     'delta': delta.mean(), 'ci95_low': low, 'ci95_high': high})
        frame = test[KEYS+['target']].copy().assign(model=name)
        frame[CLASSES] = p
        forecasts.append(frame)
    scaler, weights = forced_fit
    coef = pd.DataFrame(weights, columns=CLASSES).assign(feature=FEATURES, train_mean=scaler.mean_, train_scale=scaler.scale_)
    metrics = pd.DataFrame(rows)
    for name, table in [('metrics', metrics), ('tuning', pd.DataFrame(tuning)), ('predictions', pd.concat(forecasts)), ('coefficients', coef)]:
        table.to_csv(out/(name+'.csv'), index=False, lineterminator='\n')
    inputs = ['data/enriched_matches.csv', 'results/market_backtest/market_matches.csv', 'src/market_calibration.py',
              'src/market_residual.py', 'src/enriched_features_experiment.py', 'src/experiment.py', 'docs/market_calibration_protocol.md']
    run = {'date': '2026-11-08', 'protocol': '1.8', 'protocol_commit': '51914ce', 'classes': CLASSES,
           'selected_penalty': chosen, 'forced_penalty': forced, 'validation_calibration': params.tolist(),
           'final_calibration': params_final.tolist(), 'split': {n: [len(f), str(f.date.min().date()), str(f.date.max().date())]
                                                                for n, f in [('fit', train), ('validation', val), ('test', test)]},
           'sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in inputs}}
    (out/'run.json').write_text(json.dumps(run, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(pd.DataFrame(tuning).to_string(index=False))
    print(metrics.to_string(index=False))


if __name__ == '__main__':
    main()
