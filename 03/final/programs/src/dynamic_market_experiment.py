"""Past-selected market-state forecaster, independent backbone and source ablations."""
import json
from itertools import product
from types import SimpleNamespace
import numpy as np
import pandas as pd
from experiment import ROOT, CLASSES
from import_lineups import KEYS, digest
from categorical_boosting import NUMERIC
from market_residual import MARKET, encode, individual_loss, interval
from market_distillation import kl
from market_closing_history import CLOSING
from dynamic_market_state import history_forecasts
from multihorizon_experiment import forecast

GRID = [dict(source=s, process=q, noise=r, integrated=i) for s, q, r, i in
        product(['early', 'closing'], [.015, .04, .08], [.1, .25, .5], [False, True])]
BLEND = [0., .25, .5, .75, 1.]


def independent_backbone(frame):
    output = []; fits = []
    selected = frame[frame.season>='2021-2022']
    settings = SimpleNamespace(C=.01, alpha=1., score_weight=.5)
    for month, batch in selected.groupby(selected.date.dt.to_period('M'), sort=True):
        cutoff = month.start_time
        train = frame[(frame.date<cutoff) & (frame.season>'2019-2020')]
        p = forecast(train, batch, NUMERIC, settings)
        part = batch[KEYS].copy(); part[[f'backbone_{c}' for c in CLASSES]] = p
        output.append(part)
        fits.append(dict(month=str(month), cutoff=str(cutoff.date()), train_end=str(train.date.max().date()),
                         n_train=len(train), n_test=len(batch)))
    return pd.concat(output, ignore_index=True), pd.DataFrame(fits)


def choose_mixture(variants, base, y, source=None):
    choices = []
    for index, (config, p) in enumerate(zip(GRID, variants)):
        if source is not None and config['source']!=source:
            continue
        for weight in BLEND:
            loss = individual_loss((1-weight)*base+weight*p, y).mean()
            choices.append(dict(candidate=index, weight=weight, validation_log_loss=float(loss), **config))
    best = min(range(len(choices)), key=lambda i: (choices[i]['validation_log_loss'], choices[i]['weight'], choices[i]['candidate']))
    for i, row in enumerate(choices):
        row['selected'] = i==best
    return choices[best], choices


def main():
    out = ROOT/'results/dynamic_market'; out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv', parse_dates=['date'])
    scores = pd.read_csv(ROOT/'data/enriched_matches.csv', parse_dates=['date'])
    frame = frame.merge(scores[KEYS+['home_goals', 'away_goals']], on=KEYS, validate='one_to_one')
    history = pd.read_csv(ROOT/'data/market_state_history.csv', parse_dates=['date'])
    frame = frame.merge(history[KEYS+CLOSING+['closing_fallback_to_early']], on=KEYS, validate='one_to_one')
    frame = frame.sort_values(['date', 'league', 'home', 'away']).reset_index(drop=True)
    backbone, fits = independent_backbone(frame)
    frame = frame.merge(backbone, on=KEYS, how='left', validate='one_to_one')
    variants = []; tables = []; covariance_audits = []
    for source, process, noise in product(['early', 'closing'], [.015, .04, .08], [.1, .25, .5]):
        table, audit = history_forecasts(frame, process, noise, source, audit=True)
        aligned = frame[KEYS].merge(table, on=KEYS, validate='one_to_one')
        for integrated in [False, True]:
            prefix = 'integrated' if integrated else 'plugin'
            variants.append(aligned[[f'{prefix}_{c}' for c in CLASSES]].to_numpy())
            tables.append(aligned)
        covariance_audits.extend(dict(source=source, process=process, noise=noise, **a) for a in audit)
        print('state completed', source, process, noise, flush=True)
    variants = np.array(variants)
    cache = ROOT/'artifacts/models/dynamic_market'; cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache/'candidate_probabilities.npz', probabilities=variants)
    outputs = []; validations = []; tuning = []; selections = []; chosen_states = []
    for season in ['2022-2023', '2023-2024', '2024-2025']:
        previous = f'{int(season[:4])-1}-{int(season[:4])}'
        vm = (frame.season==previous).to_numpy(); tm = (frame.season==season).to_numpy()
        val = frame.loc[vm]; test = frame.loc[tm]
        assert val.date.max()<test.date.min()
        base_val = val[[f'backbone_{c}' for c in CLASSES]].to_numpy()
        base_test = test[[f'backbone_{c}' for c in CLASSES]].to_numpy()
        chosen = {}
        for name, source in [('dynamic', None), ('early_policy', 'early'), ('closing_policy', 'closing')]:
            selection, rows = choose_mixture(variants[:, vm], base_val, encode(val), source)
            chosen[name] = selection
            tuning.extend(dict(season=season, policy=name, **r) for r in rows)
        q = val[MARKET].to_numpy()
        kl_scores = [float(kl(q, p).mean()) for p in variants[:, vm]]
        ki = min(range(len(GRID)), key=lambda i: kl_scores[i])
        for i, score in enumerate(kl_scores):
            tuning.append(dict(season=season, policy='kl', candidate=i, validation_kl=score, selected=i==ki, **GRID[i]))
        selections.append(dict(season=season, validation_season=previous, validation_end=str(val.date.max().date()),
                               policies=chosen, kl_candidate=ki, kl_config=GRID[ki]))
        part = test[KEYS+['target']+MARKET+[f'backbone_{c}' for c in CLASSES]].copy()
        vpart = val[KEYS+['target']+MARKET].copy().assign(test_season=season)
        for name, selection in chosen.items():
            index, weight = selection['candidate'], selection['weight']
            p = (1-weight)*base_test+weight*variants[index, tm]
            pv = (1-weight)*base_val+weight*variants[index, vm]
            part[[f'{name}_{c}' for c in CLASSES]] = p
            vpart[[f'{name}_{c}' for c in CLASSES]] = pv
        selected = chosen['dynamic']; index, weight = selected['candidate'], selected['weight']
        part[[f'pure_{c}' for c in CLASSES]] = variants[index, tm]
        part[[f'kl_state_{c}' for c in CLASSES]] = variants[ki, tm]
        for source in ['early', 'closing']:
            config = dict(GRID[index], source=source)
            matched = GRID.index(config)
            part[[f'{source}_matched_{c}' for c in CLASSES]] = (1-weight)*base_test+weight*variants[matched, tm]
        chosen_states.append(tables[index].loc[tm].assign(test_season=season, source=selected['source'],
            process=selected['process'], noise=selected['noise'], integrated=selected['integrated']))
        outputs.append(part); validations.append(vpart)
        print('selected', season, selected, flush=True)
    pred = pd.concat(outputs, ignore_index=True)
    previous = pd.read_csv(ROOT/'results/wide_calendar/predictions.csv', parse_dates=['date'])
    teacher = pd.read_csv(ROOT/'results/expanded_market_teacher/predictions.csv', parse_dates=['date'])
    pred = pred.merge(previous[KEYS+['target']+[f'wide_{c}' for c in CLASSES]], on=KEYS+['target'], validate='one_to_one')
    pred = pred.merge(teacher[KEYS+['target']+[f'tree_{c}' for c in CLASSES]].rename(columns={f'tree_{c}':f'teacher_{c}' for c in CLASSES}), on=KEYS+['target'], validate='one_to_one')
    assert len(pred)==3198
    names = ['dynamic', 'pure', 'kl_state', 'early_policy', 'closing_policy', 'early_matched', 'closing_matched', 'backbone', 'wide', 'teacher', 'market']
    metrics = []
    for scope, g in [('all', pred), *[(f'season:{s}', g) for s, g in pred.groupby('season')],
                     *[(f'league:{s}', g) for s, g in pred.groupby('league')]]:
        y = encode(g); q = g[MARKET].to_numpy(); weeks = g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        previous_loss = individual_loss(g[[f'wide_{c}' for c in CLASSES]].to_numpy(), y)
        backbone_loss = individual_loss(g[[f'backbone_{c}' for c in CLASSES]].to_numpy(), y)
        for name in names:
            p = q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1), 1)
            loss = individual_loss(p, y); dm = loss-individual_loss(q, y)
            lo, hi = interval(dm, weeks); pl, ph = interval(loss-previous_loss, weeks)
            bl, bh = interval(loss-backbone_loss, weeks)
            metrics.append(dict(scope=scope, model=name, n=len(g), log_loss=loss.mean(), accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(), kl_market=kl(q, p).mean(), probability_rmse=np.sqrt(((q-p)**2).mean()),
                delta_market=dm.mean(), market_low=lo, market_high=hi,
                delta_previous=(loss-previous_loss).mean(), previous_low=pl, previous_high=ph,
                delta_backbone=(loss-backbone_loss).mean(), backbone_low=bl, backbone_high=bh))
    for name, table in [('predictions', pred), ('metrics', pd.DataFrame(metrics)), ('tuning', pd.DataFrame(tuning)),
                        ('fits', fits), ('backbone_predictions', backbone), ('validation_predictions', pd.concat(validations, ignore_index=True)),
                        ('states', pd.concat(chosen_states, ignore_index=True)), ('covariance_audit', pd.DataFrame(covariance_audits))]:
        table.to_csv(out/f'{name}.csv', index=False)
    (out/'selection.json').write_text(json.dumps(selections, indent=2)+'\n')
    paths = ['src/dynamic_market_state.py', 'src/dynamic_market_experiment.py', 'docs/dynamic_market_protocol.md',
             'data/market_state_history.csv', 'data/market_state_manifest.json', 'results/expanded_market_teacher/features.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='5.0', protocol_commit='1f18e19', primary_model='dynamic',
        n_matches=len(pred), n_filters=18, n_probability_variants=36, current_fixture_prices_used=False,
        full_covariance=True, sha256={p: digest(ROOT/p) for p in paths}), indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':
    main()
