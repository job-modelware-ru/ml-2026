"""Invert historical 1X2 distributions into independent-Poisson equivalents."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from advanced_experiment import goal_probabilities
from experiment import ROOT
from import_lineups import KEYS, digest
from market_closing_history import CLOSING


def inverse_market(q):
    q = np.asarray(q, dtype=float)
    if q.shape!=(3,) or not np.isfinite(q).all() or (q<=0).any() or not np.isclose(q.sum(),1):
        raise ValueError('Expected a positive normalized A/D/H distribution')
    target = np.array([np.log(q[2]/q[0]), np.log(q[1])-.5*np.log(q[0]*q[2])])
    def residual(log_rates):
        h,a = np.exp(log_rates)
        p = np.maximum(goal_probabilities(h,a)[0],1e-300)
        return np.array([np.log(p[2]/p[0]),np.log(p[1])-.5*np.log(p[0]*p[2])])-target
    total = np.clip(np.exp(-.2*target[0]**2)/(2*np.pi*q[1]**2)+.5,.2,12)
    difference = np.tanh(target[0]/3)
    start = np.clip(.5*total*np.array([1+difference,1-difference]),.011,11.9)
    result = least_squares(residual,np.log(start),bounds=(np.log(.01),np.log(12)),
                           max_nfev=200,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    rates = np.exp(result.x); reconstructed = goal_probabilities(*rates)[0]
    error = float(np.max(np.abs(reconstructed-q)))
    return dict(market_log_home_rate=float(result.x[0]),market_log_away_rate=float(result.x[1]),
                inverse_probability_error=error,inverse_valid=bool(result.success and error<=1e-6),
                inverse_evaluations=int(result.nfev))


def main():
    path = ROOT/'data/market_state_history.csv'; frame = pd.read_csv(path)
    cache = {}; rows = []
    for i,r in enumerate(frame.itertuples()):
        q = tuple(getattr(r,c) for c in CLOSING)
        if q not in cache:
            cache[q] = inverse_market(q)
        rows.append({**{k:getattr(r,k) for k in KEYS},**cache[q]})
        if (i+1)%1000==0:
            print('inverted',i+1,'/',len(frame),flush=True)
    output = pd.DataFrame(rows)
    output.to_csv(ROOT/'data/market_implied_goals.csv',index=False)
    (ROOT/'data/market_implied_goals_manifest.json').write_text(json.dumps(dict(
        n_rows=len(output),n_unique_prices=len(cache),n_invalid=int((~output.inverse_valid).sum()),
        max_probability_error=float(output.inverse_probability_error.max()),
        source_sha256=digest(path),code_sha256=digest(ROOT/'src/market_implied_goals.py'),
        interpretation='independent Poisson equivalents, not observed goals or verified market goal expectations'),indent=2)+'\n')
    print('completed inversion',len(output),'invalid',int((~output.inverse_valid).sum()),flush=True)


if __name__=='__main__':
    main()
