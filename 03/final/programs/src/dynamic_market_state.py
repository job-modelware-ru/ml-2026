"""Joint Gaussian market-strength state with full opponent covariance."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from import_lineups import KEYS
from market_residual import MARKET
from market_closing_history import CLOSING
from market_distillation import log_ratios, from_ratios

_NODES, _WEIGHTS = np.polynomial.hermite.hermgauss(3)
POINTS = np.array([[a, b] for a in _NODES for b in _NODES])*np.sqrt(2)
QUADRATURE_WEIGHTS = np.array([a*b for a in _WEIGHTS for b in _WEIGHTS])/np.pi


def integrate(mean, covariance):
    eig, vectors = np.linalg.eigh((covariance+covariance.T)/2)
    if eig.min() < -1e-8:
        raise ValueError('Indefinite predictive covariance')
    root = vectors@np.diag(np.sqrt(np.maximum(eig, 0)))
    z = mean+POINTS@root.T
    return QUADRATURE_WEIGHTS@from_ratios(z)


def gaussian_update(mean, covariance, design, observed, variance):
    cross = covariance@design.T
    innovation_cov = design@cross+np.diag(variance)
    gain = cho_solve(cho_factor(innovation_cov, lower=True), cross.T).T
    posterior = mean+gain@(observed-design@mean)
    cov = covariance-gain@cross.T
    return posterior, (cov+cov.T)/2


class MarketState:
    def __init__(self, process, noise):
        self.process = process; self.noise = noise
        self.mean = np.array([.3, -.3, -.03])
        self.cov = np.diag(np.array([.3, .2, .05])**2)
        self.teams = {}; self.count = defaultdict(int); self.date = None

    def register(self, team):
        if team in self.teams:
            return
        index = len(self.mean); self.teams[team] = index
        self.mean = np.r_[self.mean, 0., 0.]
        expanded = np.zeros((index+2, index+2)); expanded[:index, :index] = self.cov
        expanded[index, index] = .8**2; expanded[index+1, index+1] = .2**2
        self.cov = expanded

    def advance(self, date):
        days = 0 if self.date is None else (date-self.date).days
        if days<0:
            raise ValueError('Time reversal')
        decay = np.ones(len(self.mean)); decay[3:] = 2**(-days/730)
        self.mean *= decay; self.cov *= decay[:, None]*decay[None, :]
        diffusion = np.array([.1, .1, np.sqrt(1e-5)]+[v for _ in self.teams for v in [1., .3]])
        self.cov += np.diag((diffusion*self.process)**2*days/7)
        self.date = date

    def designs(self, home, away, observed_u=None):
        h, a = self.teams[home], self.teams[away]
        u = np.zeros(len(self.mean)); u[0] = 1; u[h] = 1; u[a] = -1
        predicted_u = float(u@self.mean)
        v = np.zeros(len(self.mean)); v[1] = 1; v[h+1] = .5; v[a+1] = .5
        v[2] = (predicted_u if observed_u is None else observed_u)**2
        return np.vstack([u, v])

    def predict(self, home, away):
        design = self.designs(home, away)
        mean = design@self.mean
        jacobian = design.copy()
        jacobian[1] += 2*self.mean[2]*mean[0]*design[0]
        covariance = jacobian@self.cov@jacobian.T+np.diag([self.noise**2, (.3*self.noise)**2])
        return from_ratios(mean[None, :])[0], integrate(mean, covariance), mean, covariance

    def update_day(self, observations):
        designs = []; targets = []
        for home, away, q in observations:
            z = log_ratios(np.asarray(q)[None, :])[0]
            designs.append(self.designs(home, away, observed_u=z[0])); targets.extend(z)
        if designs:
            self.mean, self.cov = gaussian_update(self.mean, self.cov, np.concatenate(designs),
                np.array(targets), np.tile([self.noise**2, (.3*self.noise)**2], len(designs)))
        for home, away, _ in observations:
            self.count[home] += 1; self.count[away] += 1


def history_forecasts(data, process, noise, source, audit=False):
    if source not in ['early', 'closing']:
        raise ValueError(source)
    columns = MARKET if source=='early' else CLOSING
    records = []; audits = []
    for league, frame in data.groupby('league', sort=True):
        state = MarketState(process, noise)
        for date, batch in frame.sort_values(['date', 'home', 'away']).groupby('date', sort=True):
            for team in sorted(set(batch.home)|set(batch.away)):
                state.register(team)
            state.advance(date)
            observations = []
            for r in batch.itertuples():
                plugin, integrated, mean, covariance = state.predict(r.home, r.away)
                row = {k: getattr(r, k) for k in KEYS}
                row.update({f'plugin_{c}': p for c, p in zip(['A', 'D', 'H'], plugin)})
                row.update({f'integrated_{c}': p for c, p in zip(['A', 'D', 'H'], integrated)})
                row.update(state_u=mean[0], state_v=mean[1], state_u_std=np.sqrt(covariance[0, 0]),
                           state_v_std=np.sqrt(covariance[1, 1]), history_min=min(state.count[r.home], state.count[r.away]))
                records.append(row)
                q = np.array([getattr(r, c) for c in columns])
                if np.isfinite(q).all():
                    observations.append((r.home, r.away, q))
            # Batch assimilation happens after every fixture of this date was forecast.
            state.update_day(observations)
        if audit:
            audits.append(dict(league=league, last_date=str(state.date.date()), n_teams=len(state.teams),
                               covariance_min_eigenvalue=float(np.linalg.eigvalsh(state.cov).min())))
    return pd.DataFrame(records), audits
