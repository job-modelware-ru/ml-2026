"""Season-forward pilot. All valid features use strictly earlier calendar days."""
from pathlib import Path
from collections import defaultdict, deque
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, f1_score

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['A', 'D', 'H']
FEATURES = ['elo_diff', 'points_diff', 'goals_for_diff', 'goals_against_diff', 'history_min']

def load_matches(path):
    raw = pd.read_csv(path)
    df = raw.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    for c in ['home_goals', 'away_goals']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['date', 'home', 'away', 'home_goals', 'away_goals'])
    assert (df[['home_goals', 'away_goals']] >= 0).all().all()
    assert not df.duplicated(['season', 'home', 'away']).any(), 'Duplicate fixtures'
    df = df.sort_values(['date', 'home', 'away']).reset_index(drop=True)
    df['target'] = np.where(df.home_goals > df.away_goals, 'H', np.where(df.home_goals == df.away_goals, 'D', 'A'))
    return df, {'raw_rows': len(raw), 'completed_rows': len(df), 'excluded_rows': len(raw)-len(df), 'seasons': df.groupby('season').size().to_dict()}

def make_features(df):
    history = defaultdict(lambda: deque(maxlen=5))
    ratings = defaultdict(lambda: 1500.)
    rows = []
    for date, batch in df.groupby('date', sort=True):
        # Freeze the entire day: no match on the same day influences another.
        for idx, r in batch.iterrows():
            h, a = history[r.home], history[r.away]
            def averages(hist):
                return np.mean(hist, axis=0) if hist else np.array([1., 1.3, 1.3])
            delta = averages(h)-averages(a)
            rows.append({'idx': idx, 'elo_diff': ratings[r.home]-ratings[r.away], 'points_diff': delta[0], 'goals_for_diff': delta[1], 'goals_against_diff': delta[2], 'history_min': min(len(h),len(a))})
        updates = defaultdict(float)
        for _, r in batch.iterrows():
            hg, ag = r.home_goals, r.away_goals
            score = 1. if hg > ag else .5 if hg == ag else 0.
            expected = 1/(1+10**(-(ratings[r.home]+80-ratings[r.away])/400))
            change = 20*(score-expected)
            updates[r.home] += change
            updates[r.away] -= change
            history[r.home].append((3 if hg>ag else 1 if hg==ag else 0, hg, ag))
            history[r.away].append((3 if ag>hg else 1 if hg==ag else 0, ag, hg))
        for team, change in updates.items():
            ratings[team] += change
    return df.join(pd.DataFrame(rows).set_index('idx'))

def add_leakage_control(df):
    """Deliberately invalid control: final points per team in the same season."""
    totals = defaultdict(float)
    for r in df.itertuples():
        totals[r.season, r.home] += 3 if r.target=='H' else 1 if r.target=='D' else 0
        totals[r.season, r.away] += 3 if r.target=='A' else 1 if r.target=='D' else 0
    df = df.copy()
    df['future_points_diff'] = [totals[r.season,r.home]-totals[r.season,r.away] for r in df.itertuples()]
    return df

def metrics(y, p):
    encoded = np.array([CLASSES.index(t) for t in y])
    onehot = np.eye(3)[encoded]
    return {'accuracy': accuracy_score(y, np.array(CLASSES)[p.argmax(axis=1)]), 'macro_f1': f1_score(y, np.array(CLASSES)[p.argmax(axis=1)], labels=CLASSES, average='macro', zero_division=0), 'log_loss': log_loss(y,p,labels=CLASSES), 'brier': float(np.mean(np.sum((p-onehot)**2,axis=1)))}

def main():
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    df, audit = load_matches(ROOT/'data/matches.csv')
    df = add_leakage_control(make_features(df))
    seasons = sorted(df.season.unique())
    results, predictions = [], []
    for season in seasons[2:]:
        train = df[df.season < season]
        test = df[df.season == season]
        assert train.date.max() < test.date.min()
        for name, columns in [('frequency', None), ('elo_logistic', ['elo_diff']), ('form_logistic', FEATURES), ('gradient_boosting', FEATURES), ('INVALID_future_points', FEATURES+['future_points_diff'])]:
            if columns is None:
                p = np.tile([(train.target==c).mean() for c in CLASSES], (len(test),1))
            else:
                model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=5,random_state=42) if name=='gradient_boosting' else make_pipeline(StandardScaler(), LogisticRegression(C=1,max_iter=2000))
                model.fit(train[columns],train.target)
                p = model.predict_proba(test[columns])[:, [list(model.classes_).index(c) for c in CLASSES]]
            results.append({'season':season,'model':name,'n_train':len(train),'n_test':len(test), **metrics(test.target,p)})
            for r, prob in zip(test.itertuples(),p):
                predictions.append({'season':season,'date':str(r.date.date()),'home':r.home,'away':r.away,'target':r.target,'model':name,**dict(zip(CLASSES,prob))})
    table = pd.DataFrame(results)
    table.to_csv(out/'metrics.csv',index=False)
    pred = pd.DataFrame(predictions)
    pred.to_csv(out/'predictions.csv',index=False)
    # Paired bootstrap over whole calendar weeks, preserving within-week dependence.
    wide = pred.pivot(index=['season','date','home','away','target'],columns='model',values=CLASSES)
    targets = np.array([CLASSES.index(t) for t in wide.index.get_level_values('target')])
    losses = {}
    for name in table.model.unique():
        p = np.column_stack([wide[c,name].to_numpy() for c in CLASSES])
        losses[name] = -np.log(np.clip(p[np.arange(len(p)),targets],1e-15,1))
    weeks = pd.to_datetime(wide.index.get_level_values('date')).to_period('W').astype(str)
    blocks = [np.flatnonzero(weeks==w) for w in sorted(set(weeks))]
    rng = np.random.default_rng(42)
    cis = {}
    for name in losses:
        if name=='elo_logistic': continue
        delta = losses[name]-losses['elo_logistic']
        samples = [float(np.mean(delta[np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])])) for _ in range(2000)]
        cis[name] = {'delta_log_loss_vs_elo':float(delta.mean()),'week_bootstrap_ci95':np.quantile(samples,[.025,.975]).tolist()}
    metadata = {'audit':audit,'sha256':hashlib.sha256((ROOT/'data/matches.csv').read_bytes()).hexdigest(),'seed':42,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'bootstrap':cis,'protocol':'expanding-season; frozen model per season; features updated from earlier completed days; first two seasons warm-up; exploratory pilot'}
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10,5))
    for name, group in table.groupby('model'):
        ax.plot(group.season.str.replace('epl_',''),group.log_loss,marker='o',label=name)
    ax.set_ylabel('Log loss (lower is better)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=160)
    print(table.to_string(index=False))
    print(json.dumps(metadata,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
