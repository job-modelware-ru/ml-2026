"""Learn historical market distributions without current-fixture prices."""
import json
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from catboost import CatBoostRegressor, Pool

from adjusted_players import load
from dynamic_xg_experiment import build_ratings
from categorical_boosting import NUMERIC, CATEGORICAL
from experiment import ROOT, CLASSES
from import_lineups import KEYS, CACHE, digest
from market_residual import MARKET, encode, individual_loss, interval
from wide_calendar import build

MEMORY = ['memory_strength_diff', 'memory_strength_mean', 'memory_draw_mean',
          'memory_home_level', 'memory_draw_level', 'memory_history_min',
          'memory_history_diff', 'memory_age_max', 'memory_age_diff',
          'memory_expected_u', 'memory_expected_v']
FEATURES = NUMERIC + MEMORY
SOFT_GRID = [dict(penalty=p, half_life=h) for p, h in
             product([.0001, .001, .01, .1], [None, 365])]
TREE_GRID = [dict(depth=d, l2_leaf_reg=l) for d, l in product([3, 5], [10, 50])]


def market_memory(data):
    """Emit whole-day snapshots, then update from that day's available prices."""
    rows = []
    for league, frame in data.groupby('league', sort=True):
        state = {}; counts = defaultdict(int); level = np.array([.3, -.3])
        for date, batch in frame.sort_values('date').groupby('date', sort=True):
            snapshot = {}
            for team in set(batch.home) | set(batch.away):
                value, last = state.get(team, (np.zeros(2), date))
                snapshot[team] = value * 2 ** (-(date-last).days/730)
            updates = defaultdict(lambda: np.zeros(2)); shift = np.zeros(2)
            count_updates = defaultdict(int)
            for r in batch.itertuples():
                h, a = snapshot[r.home], snapshot[r.away]
                ages = [min((date-state[t][1]).days, 730) if t in state else 730
                        for t in [r.home, r.away]]
                u, v = level + [h[0]-a[0], .5*(h[1]+a[1])]
                values = [h[0]-a[0], .5*(h[0]+a[0]), .5*(h[1]+a[1]),
                          *level, min(counts[r.home], counts[r.away]),
                          counts[r.home]-counts[r.away], max(ages), ages[0]-ages[1], u, v]
                rows.append({**{k: getattr(r, k) for k in KEYS}, **dict(zip(MEMORY, values))})
                q = np.array([getattr(r, c) for c in MARKET])
                if not np.isfinite(q).all():
                    continue
                observed = log_ratios(q[None, :])[0]
                error = np.clip(observed-[u, v], -3, 3)
                updates[r.home] += [.2*error[0], .2*error[1]]
                updates[r.away] += [-.2*error[0], .2*error[1]]
                shift += .02*error
                count_updates[r.home] += 1; count_updates[r.away] += 1
            for team, change in updates.items():
                state[team] = (snapshot[team]+change, date)
                counts[team] += count_updates[team]
            level += shift
    return pd.DataFrame(rows)


def log_ratios(q):
    return np.column_stack([np.log(q[:, 2]/q[:, 0]),
                            np.log(q[:, 1])-.5*np.log(q[:, 0]*q[:, 2])])


def from_ratios(z):
    return softmax(np.column_stack([-.5*z[:, 0], z[:, 1], .5*z[:, 0]]), axis=1)


def kl(q, p):
    return (q*(np.log(q)-np.log(p))).sum(axis=1)


def weights(frame, half_life):
    if half_life is None:
        return np.ones(len(frame))
    return 2 ** (-(frame.date.max()-frame.date).dt.days.to_numpy()/half_life)


def objective(flat, x, targets, w, penalty):
    beta = flat.reshape(x.shape[1], 3)
    logits = x@beta
    lp = logits-logsumexp(logits, axis=1, keepdims=True)
    penalty_beta = beta.copy(); penalty_beta[-1] = 0
    value = -(w[:, None]*targets*lp).sum()/w.sum()+.5*penalty*(penalty_beta**2).sum()
    grad = x.T@(w[:, None]*(np.exp(lp)-targets))/w.sum()+penalty*penalty_beta
    return value, grad.ravel()


def fit_soft(frame, config, columns=FEATURES, hard=False):
    encoder = ColumnTransformer([('numeric', StandardScaler(), columns),
                                 ('teams', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL)],
                                sparse_threshold=0)
    x = np.column_stack([encoder.fit_transform(frame), np.ones(len(frame))])
    target = np.eye(3)[encode(frame)] if hard else frame[MARKET].to_numpy()
    result = minimize(objective, np.zeros(x.shape[1]*3),
                      args=(x, target, weights(frame, config['half_life']), config['penalty']),
                      jac=True, method='L-BFGS-B', options={'maxiter': 1500, 'ftol': 1e-12, 'gtol': 1e-7})
    if not result.success:
        raise RuntimeError(result.message)
    return encoder, result.x.reshape(x.shape[1], 3)


def predict_soft(model, frame):
    encoder, beta = model
    x = np.column_stack([encoder.transform(frame), np.ones(len(frame))])
    return softmax(x@beta, axis=1)


def tree_pool(frame, training=False):
    # Deliberately no label/price access while predicting.
    return Pool(frame[FEATURES+CATEGORICAL], cat_features=CATEGORICAL,
                label=log_ratios(frame[MARKET].to_numpy()) if training else None)


def new_tree(config, iterations):
    return CatBoostRegressor(loss_function='MultiRMSE', iterations=int(iterations),
        learning_rate=.03, depth=int(config['depth']), l2_leaf_reg=float(config['l2_leaf_reg']),
        boosting_type='Plain', has_time=True, one_hot_max_size=255,
        random_seed=42, thread_count=4, allow_writing_files=False, verbose=False)


def select_soft(fit, val, columns, hard, tuning, season, name):
    choices = []
    for config in SOFT_GRID:
        model = fit_soft(fit, config, columns, hard)
        p = predict_soft(model, val)
        score = individual_loss(p, encode(val)).mean() if hard else kl(val[MARKET].to_numpy(), p).mean()
        choices.append((float(score), config, p))
    best = min(range(len(choices)), key=lambda i: choices[i][0])
    tuning.extend(dict(season=season, model=name, candidate=i, score=s, selected=i==best, **c)
                  for i, (s, c, _) in enumerate(choices))
    return choices[best][1], choices[best][2]


def prepare(market_path=None):
    data, _ = load()
    values = pd.read_csv(ROOT/'results/historical_valuations/features_lag30.csv', parse_dates=['date'])
    raw = pd.read_csv(CACHE/'games.csv.gz', parse_dates=['date'])
    games = raw[(raw.competition_type=='domestic_league') |
                ((raw.competition_id=='CL') & raw['round'].str.startswith('Group', na=False))].copy()
    games = games[games.date<=data.date.max()].copy()
    correction = data.set_index('game_id').date
    mask = games.game_id.isin(correction.index)
    games.loc[mask, 'date'] = games.loc[mask, 'game_id'].map(correction)
    frame = data.merge(build_ratings(data, .05), on=KEYS, validate='one_to_one')
    frame = frame.merge(values, on=KEYS, validate='one_to_one')
    frame = frame.merge(build(data, games, 40, 80), on=KEYS, validate='one_to_one')
    market = pd.read_csv(market_path or ROOT/'results/market_backtest/market_matches.csv', parse_dates=['date'])
    frame = frame.merge(market[KEYS+MARKET], on=KEYS, how='left', validate='one_to_one')
    frame = frame.merge(market_memory(frame), on=KEYS, validate='one_to_one')
    return frame.sort_values(['date', 'league', 'home', 'away']).reset_index(drop=True)


def main(expanded=False):
    out = ROOT/('results/expanded_market_teacher' if expanded else 'results/market_distillation')
    out.mkdir(parents=True, exist_ok=True)
    frame = prepare(ROOT/'data/market_teacher_history.csv' if expanded else None)
    frame[KEYS+['target']+FEATURES+MARKET].to_csv(out/'features.csv', index=False)
    available = frame[frame[MARKET].notna().all(axis=1)].copy()
    if expanded:
        available = available[available.season>'2019-2020']
    outputs = []; tuning = []; selections = []; fits = []; validations = []
    for season in (['2022-2023', '2023-2024', '2024-2025'] if expanded else ['2023-2024', '2024-2025']):
        prior = available[available.season<season]
        boundary = pd.Timestamp(f'{int(season[:4])-1}-07-01') if expanded else pd.Timestamp('2023-01-01' if season=='2023-2024' else '2023-07-01')
        fit, val = prior[prior.date<boundary], prior[prior.date>=boundary]
        assert len(fit)>0 and fit.date.max()<val.date.min()<available[available.season==season].date.min()
        config, pv = select_soft(fit, val, FEATURES, False, tuning, season, 'soft')
        hard, _ = select_soft(fit, val, FEATURES, True, tuning, season, 'outcome')
        ablation, _ = select_soft(fit, val, NUMERIC, False, tuning, season, 'no_memory')
        tree_choices = []
        for index, tc in enumerate(TREE_GRID):
            m = new_tree(tc, 3000 if expanded else 1000)
            m.fit(tree_pool(fit, True), eval_set=tree_pool(val, True), early_stopping_rounds=150 if expanded else 80, use_best_model=True)
            p = from_ratios(m.predict(tree_pool(val)))
            tree_choices.append((float(kl(val[MARKET].to_numpy(), p).mean()), dict(**tc, iterations=int(m.tree_count_)), p))
            print('validation tree', season, index, tree_choices[-1][:2], flush=True)
        best = min(range(len(tree_choices)), key=lambda i: tree_choices[i][0])
        tuning.extend(dict(season=season, model='tree', candidate=i, score=s, selected=i==best, **c)
                      for i, (s, c, _) in enumerate(tree_choices))
        _, tc, pt = tree_choices[best]
        mix = [(float(kl(val[MARKET].to_numpy(), (1-w)*pv+w*pt).mean()), w)
               for w in [0., .25, .5, .75, 1.]]
        _, w = min(mix)
        tuning.extend(dict(season=season, model='mixture', score=s, weight=ww, selected=ww==w) for s, ww in mix)
        selections.append(dict(season=season, soft=config, tree=tc, outcome=hard, no_memory=ablation, tree_weight=w,
                               fit_end=str(fit.date.max().date()), validation_start=str(val.date.min().date()),
                               validation_end=str(val.date.max().date()), n_fit=len(fit), n_validation=len(val)))
        v = val[KEYS+['target']+MARKET].copy()
        for name, p in [('soft', pv), ('tree', pt), ('student', (1-w)*pv+w*pt)]:
            v[[f'{name}_{c}' for c in CLASSES]] = p
        validations.append(v.assign(test_season=season))
        for month, batch in available[available.season==season].groupby(available[available.season==season].date.dt.to_period('M'), sort=True):
            cutoff = month.start_time
            train = available[available.date<cutoff]
            # All test targets and test market columns are removed before model inference.
            inference = batch[KEYS+FEATURES].copy()
            part = batch[KEYS+['target']+MARKET+['memory_history_min']].copy()
            ps = predict_soft(fit_soft(train, config), inference)
            m = new_tree(tc, tc['iterations']); m.fit(tree_pool(train, True), use_best_model=False)
            pt = from_ratios(m.predict(tree_pool(inference)))
            probabilities = dict(soft=ps, tree=pt, student=(1-w)*ps+w*pt,
                outcome=predict_soft(fit_soft(train, hard, hard=True), inference),
                no_memory=predict_soft(fit_soft(train, ablation, NUMERIC), inference),
                memory=from_ratios(batch[['memory_expected_u', 'memory_expected_v']].to_numpy()))
            for name, p in probabilities.items():
                assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1), 1)
                part[[f'{name}_{c}' for c in CLASSES]] = p
            outputs.append(part)
            fits.append(dict(season=season, month=str(month), cutoff=str(cutoff.date()), train_end=str(train.date.max().date()),
                             n_train=len(train), n_test=len(batch), current_prices_used=False, test_eval_set_used=False))
            print('test month', season, month, len(train), flush=True)
    pred = pd.concat(outputs, ignore_index=True)
    base = pd.read_csv(ROOT/'results/wide_calendar/predictions.csv', parse_dates=['date'])
    pred = pred.merge(base[KEYS+['target']+[f'wide_{c}' for c in CLASSES]], on=KEYS+['target'], validate='one_to_one')
    assert len(pred)==(3198 if expanded else 2132)
    metrics = []
    scopes = [('all', pred), *[(f'season:{s}', g) for s, g in pred.groupby('season')],
              *[(f'league:{s}', g) for s, g in pred.groupby('league')],
              ('history:<5', pred[pred.memory_history_min<5]), ('history:>=5', pred[pred.memory_history_min>=5])]
    for scope, g in scopes:
        if not len(g): continue
        y = encode(g); q = g[MARKET].to_numpy(); weeks = g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        market_loss = individual_loss(q, y); previous = individual_loss(g[[f'wide_{c}' for c in CLASSES]].to_numpy(), y)
        for name in ['student', 'soft', 'tree', 'outcome', 'no_memory', 'memory', 'wide', 'market']:
            p = q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss = individual_loss(p, y); lo, hi = interval(loss-market_loss, weeks); bl, bh = interval(loss-previous, weeks)
            metrics.append(dict(scope=scope, model=name, n=len(g), log_loss=loss.mean(), accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(), kl_market=kl(q, p).mean(),
                probability_rmse=np.sqrt(((p-q)**2).mean()), market_agreement=(p.argmax(1)==q.argmax(1)).mean(),
                delta_market=(loss-market_loss).mean(), market_low=lo, market_high=hi,
                delta_previous=(loss-previous).mean(), previous_low=bl, previous_high=bh))
    for name, table in [('predictions', pred), ('metrics', pd.DataFrame(metrics)), ('tuning', pd.DataFrame(tuning)),
                        ('fits', pd.DataFrame(fits)), ('validation_predictions', pd.concat(validations, ignore_index=True))]:
        table.to_csv(out/f'{name}.csv', index=False)
    (out/'selection.json').write_text(json.dumps(selections, indent=2)+'\n')
    paths = ['src/market_distillation.py', 'docs/market_distillation_protocol.md', 'data/enriched_matches.csv',
             'results/market_backtest/market_matches.csv', 'results/historical_valuations/features_lag30.csv']
    if expanded:
        paths += ['docs/expanded_market_teacher_protocol.md', 'data/market_teacher_history.csv', 'data/market_teacher_manifest.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='4.2' if expanded else '4.0', protocol_commit='57c4f31' if expanded else 'ae3ac8b', n_matches=len(pred),
        primary_model='tree' if expanded else 'student',
        protocol_amendment_commit='50d608f' if expanded else None,
        market_used_for_training=True, current_fixture_market_used_for_prediction=False,
        numeric_features=FEATURES, categorical_features=CATEGORICAL,
        sha256={p: digest(ROOT/p) for p in paths}), indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded', action='store_true')
    main(expanded=parser.parse_args().expanded)
