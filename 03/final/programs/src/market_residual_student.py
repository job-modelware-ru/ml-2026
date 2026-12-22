"""Distil historical prices into a correction to causal independent forecasts."""
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from experiment import ROOT, CLASSES
from import_lineups import KEYS, digest
from market_distillation import FEATURES, CATEGORICAL, MARKET, kl, weights
from market_residual import encode, individual_loss, interval

BASE = [f'wide_{c}' for c in CLASSES]
GRID = [None] + [dict(penalty=p, half_life=h, market_weight=m) for p, h, m in
                 product([.001, .01, .1, 1.], [None, 365], [.5, 1.])]


def objective(flat, x, target, offset, w, penalty):
    beta = flat.reshape(x.shape[1], 3)
    logits = offset+x@beta
    lp = logits-logsumexp(logits, axis=1, keepdims=True)
    regularized = beta.copy(); regularized[-1] = 0
    value = -(w[:, None]*target*lp).sum()/w.sum()+.5*penalty*(regularized**2).sum()
    grad = x.T@(w[:, None]*(np.exp(lp)-target))/w.sum()+penalty*regularized
    return value, grad.ravel()


def fit(frame, config):
    if config is None:
        return None
    encoder = ColumnTransformer([('numeric', StandardScaler(), FEATURES),
        ('teams', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL)], sparse_threshold=0)
    x = np.column_stack([encoder.fit_transform(frame), np.ones(len(frame))])
    target = config['market_weight']*frame[MARKET].to_numpy() + (1-config['market_weight'])*np.eye(3)[encode(frame)]
    result = minimize(objective, np.zeros(x.shape[1]*3),
        args=(x, target, np.log(frame[BASE].to_numpy()), weights(frame, config['half_life']), config['penalty']),
        jac=True, method='L-BFGS-B', options={'maxiter': 1500, 'ftol': 1e-12, 'gtol': 1e-7})
    if not result.success:
        raise RuntimeError(result.message)
    return encoder, result.x.reshape(x.shape[1], 3)


def predict(model, frame):
    p = frame[BASE].to_numpy()
    if model is None:
        return p.copy()
    encoder, beta = model
    x = np.column_stack([encoder.transform(frame), np.ones(len(frame))])
    return softmax(np.log(p)+x@beta, axis=1)


def main():
    out = ROOT/'results/market_residual_student'; out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(ROOT/'results/market_distillation/features.csv', parse_dates=['date'])
    backbone = pd.read_csv(ROOT/'results/wide_calendar/predictions.csv', parse_dates=['date'])
    frame = frame.merge(backbone[KEYS+['target']+BASE], on=KEYS+['target'], validate='one_to_one')
    frame = frame.sort_values(['date', 'league', 'home', 'away']).reset_index(drop=True)
    outputs = []; tuning = []; selections = []; fits = []
    for season in ['2023-2024', '2024-2025']:
        prior = frame[frame.season<season]
        boundary = pd.Timestamp('2023-01-01' if season=='2023-2024' else '2023-07-01')
        training, val = prior[prior.date<boundary], prior[prior.date>=boundary]
        choices = []
        for i, config in enumerate(GRID):
            p = predict(fit(training, config), val)
            choices.append(dict(season=season, candidate=i, validation_log_loss=float(individual_loss(p, encode(val)).mean()),
                                validation_kl=float(kl(val[MARKET].to_numpy(), p).mean())))
        main_index = min(range(len(choices)), key=lambda i: choices[i]['validation_log_loss'])
        kl_index = min(range(len(choices)), key=lambda i: choices[i]['validation_kl'])
        for i, row in enumerate(choices):
            tuning.append(dict(**row, selected=i==main_index, selected_kl=i==kl_index,
                               **(GRID[i] or dict(penalty=None, half_life=None, market_weight=None))))
        selections.append(dict(season=season, main=GRID[main_index], kl=GRID[kl_index],
                               fit_end=str(training.date.max().date()), validation_end=str(val.date.max().date())))
        test = frame[frame.season==season]
        for month, batch in test.groupby(test.date.dt.to_period('M'), sort=True):
            cutoff = month.start_time; train = frame[frame.date<cutoff]
            inference = batch[KEYS+FEATURES+BASE].copy()
            part = batch[KEYS+['target']+MARKET+BASE].copy()
            for name, index in [('residual', main_index), ('kl_residual', kl_index)]:
                p = predict(fit(train, GRID[index]), inference)
                assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1), 1)
                part[[f'{name}_{c}' for c in CLASSES]] = p
            outputs.append(part)
            fits.append(dict(season=season, month=str(month), cutoff=str(cutoff.date()), train_end=str(train.date.max().date()),
                             n_train=len(train), n_test=len(batch), current_prices_used=False))
            print('residual month', season, month, selections[-1]['main'], flush=True)
    pred = pd.concat(outputs, ignore_index=True); assert len(pred)==2132
    metrics = []
    for scope, g in [('all', pred), *[(f'season:{s}', g) for s, g in pred.groupby('season')],
                     *[(f'league:{s}', g) for s, g in pred.groupby('league')]]:
        y = encode(g); q = g[MARKET].to_numpy(); b = g[BASE].to_numpy()
        weeks = g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        for name in ['residual', 'kl_residual', 'wide', 'market']:
            p = q if name=='market' else b if name=='wide' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss = individual_loss(p, y); dm = loss-individual_loss(q, y); db = loss-individual_loss(b, y)
            lo, hi = interval(dm, weeks); bl, bh = interval(db, weeks)
            metrics.append(dict(scope=scope, model=name, n=len(g), log_loss=loss.mean(), accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(), kl_market=kl(q, p).mean(),
                probability_rmse=np.sqrt(((p-q)**2).mean()), market_agreement=(p.argmax(1)==q.argmax(1)).mean(),
                delta_market=dm.mean(), market_low=lo, market_high=hi, delta_previous=db.mean(), previous_low=bl, previous_high=bh))
    for name, table in [('predictions', pred), ('metrics', pd.DataFrame(metrics)), ('tuning', pd.DataFrame(tuning)), ('fits', pd.DataFrame(fits))]:
        table.to_csv(out/f'{name}.csv', index=False)
    (out/'selection.json').write_text(json.dumps(selections, indent=2)+'\n')
    paths = ['src/market_residual_student.py', 'docs/market_residual_student_protocol.md',
             'results/market_distillation/features.csv', 'results/wide_calendar/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='4.1', protocol_commit='9f4cd55', n_matches=len(pred),
        market_used_for_training=True, current_fixture_market_used_for_prediction=False,
        training_backbone_predictions_are_past_only=True, sha256={p: digest(ROOT/p) for p in paths}), indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':
    main()
