"""Attribute the historical v12 market gap by fixture and overlapping cohorts."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['league', 'season', 'date', 'home', 'away']
CLASSES = ['A', 'D', 'H']


def analyze(root=ROOT):
    forecasts = pd.read_csv(root/'results/transfer_shock/predictions.csv')
    market = forecasts[[f'early_market_p_{c}' for c in CLASSES]].to_numpy()
    model = forecasts[[f'transfer_{c}' for c in CLASSES]].to_numpy()
    for probabilities in (market, model):
        if not (np.isfinite(probabilities).all() and (probabilities > 0).all()
                and np.allclose(probabilities.sum(axis=1), 1)):
            raise ValueError('Invalid probabilities')
    if forecasts.duplicated(KEYS).any() or len(forecasts) != 3198:
        raise ValueError('Unexpected fixture population')
    outcome = forecasts.target.map(dict(zip(CLASSES, range(3)))).to_numpy(dtype=int)
    indexes = np.arange(len(forecasts)), outcome
    forecasts['gap'] = np.log(market[indexes]) - np.log(model[indexes])
    draw = outcome == 1
    # Factor the three-way score into draw vs decisive, then winner given decisive.
    draw_gap = np.where(draw, forecasts.gap, np.log1p(-market[:, 1])-np.log1p(-model[:, 1]))
    winner_gap = forecasts.gap - draw_gap
    forecasts['confidence'] = pd.cut(market.max(axis=1), [0, .5, .7, np.inf],
                                     labels=['below_50', '50_to_70', '70_plus'], right=False)
    rows = []
    for field in ['league', 'season', 'first5_season', 'transfer_exposed_lag7', 'confidence', 'target']:
        for label, group in forecasts.groupby(field, observed=True, dropna=False):
            rows.append(dict(axis=field, cohort=str(label), matches=len(group),
                             mean_gap=group.gap.mean(), total_gap=group.gap.sum(),
                             contribution=group.gap.sum()/len(forecasts),
                             share_of_net_gap=group.gap.sum()/forecasts.gap.sum()))
    cohorts = pd.DataFrame(rows)
    np.testing.assert_allclose(cohorts.groupby('axis').contribution.sum(), forecasts.gap.mean())
    out = root/'results/market_gap_attribution'
    out.mkdir(parents=True, exist_ok=True)
    cohorts.to_csv(out/'cohorts.csv', index=False, lineterminator='\n')
    pd.DataFrame({'component':['draw_vs_decisive','winner_given_decisive'],
                  'contribution':[draw_gap.mean(), winner_gap.mean()]}).to_csv(
        out/'components.csv', index=False, lineterminator='\n')
    forecasts[KEYS+['target','gap','confidence']].sort_values('gap', ascending=False).to_csv(
        out/'fixtures.csv', index=False, lineterminator='\n')
    print(cohorts.to_string(index=False))


if __name__ == '__main__':
    analyze()
