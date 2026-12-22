"""Estimate action-based priors and refine with date-bounded two-way RAPM."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from advanced_experiment import goal_probabilities
from availability_projection import load_minutes
from dated_squad import role_group
from dynamic_player_filter import appearance_history
from historical_valuations import SOURCE_HASH
from import_lineups import CACHE, KEYS, ROOT, digest
from market_implied_goals import inverse_market
from market_residual import interval
from player_market import load_rosters
from player_skill_actions import main as action_history
from player_skill_dimensions import squad_aggregates
from player_strength_profiles import profiles
from replacement_stints import fit_data, OUT as STINTS
from table_stakes import CLASSES

OUT = ROOT/"results/augmented_player_rapm"
SKILLS = ["attack","defense"]
FEATURES = ["age","age_sq","age_missing","keeper","defender","midfield","attack_role",
            "minutes_log","goals90","assists90","shot_xg90","created_xg90","finishing",
            "shot_coverage","value","has_value"]
ROLE_INPUTS = dict(keeper="keeper",defender="defender",midfield="midfield",attack_role="attack")


def design(fixtures, starters):
    vocab,x,dates,v,_ = fit_data(fixtures,starters,separate=True)
    names = vocab.get_feature_names_out()
    player_cols = np.flatnonzero([k.startswith("player_") for k in names])
    ids = pd.Index([int(names[c][7:]) for c in player_cols],name="player_id")
    venue = np.array([k.startswith("venue_") for k in names])
    pos = x.maximum(0)
    neg = x.minimum(0)
    home = sparse.hstack([pos,neg],format="csr")
    away = sparse.hstack([-neg,pos.multiply(venue)-pos.multiply(~venue)],format="csr")
    matrix = sparse.vstack([home,away],format="csr")
    y = np.concatenate([.25*v[:,1]+.75*v[:,3],.25*v[:,2]+.75*v[:,4]])
    duration = np.tile(v[:,0],2)
    default = np.zeros(2*x.shape[1])
    default[np.flatnonzero(venue)] = .145
    default[x.shape[1]+np.flatnonzero(venue)] = .115
    return matrix,y,dates.append(dates),duration,ids,player_cols,default,x,dates,v[:,0]


def fit_rapm(matrix,goal,dates,duration,cutoff,after,center):
    take = (dates>=after)&(dates<cutoff)
    if not take.any():
        return center.copy()
    x = matrix[take]
    weights = duration[take]*2**(-((cutoff-dates[take]).days.to_numpy())/365)
    model = Ridge(alpha=40,fit_intercept=False,solver="lsqr",tol=1e-8)
    model.fit(x,goal[take]-x@center,sample_weight=weights)
    return center+model.coef_


def features(day, ids, apps, shots, bio, valuations):
    start = day-pd.Timedelta(days=365)
    ap = apps[(apps.date>=start)&(apps.date<day)&apps.minutes_played.gt(0)]
    sh = shots[(shots.date>=start)&(shots.date<day)]
    raw = ap.groupby("player_id")[["minutes_played","goals","assists"]].sum().reindex(ids).fillna(0)
    individual = sh.groupby("player_id")[["covered_minutes","shots","shot_xg","shot_goals","assisted_xg"]].sum().reindex(ids).fillna(0)
    age = (day-bio.date_of_birth.reindex(ids)).dt.days/365.25
    role = ap.dropna(subset=["position"]).drop_duplicates("player_id",keep="last").set_index("player_id").position
    role = role.map(role_group).reindex(ids)
    value = valuations[valuations.date<day-pd.Timedelta(days=30)].drop_duplicates("player_id",keep="last")
    value = value.set_index("player_id").market_value_in_eur.reindex(ids)
    f = pd.DataFrame(index=ids)
    f["age"] = (age.fillna(26)-26)/10
    f["age_sq"],f["age_missing"] = f.age**2,age.isna()
    for col,name in ROLE_INPUTS.items():
        f[col] = role.eq(name)
    f["minutes_log"] = np.log1p(raw.minutes_played/90)
    for c in ["goals","assists"]:
        f[c+"90"] = 90*raw[c]/(450+raw.minutes_played)
    for col,obs in [("shot_xg90","shot_xg"),("created_xg90","assisted_xg")]:
        f[col] = 90*individual[obs]/(450+individual.covered_minutes)
    f["finishing"] = (individual.shot_goals-individual.shot_xg)/(50+individual.shots)
    f["shot_coverage"] = individual.covered_minutes/(1+raw.minutes_played)
    f["value"],f["has_value"] = np.log1p(value.fillna(0)/1e6),value.notna()
    f["role"] = role
    return f


def validate_matches(fixtures,archive,minutes,variants):
    base = archive[["base_"+c for c in CLASSES]].to_numpy()
    rates = np.array([[r["market_log_home_rate"],r["market_log_away_rate"]] for r in map(inverse_market,base)])
    reference = goal_probabilities(*np.exp(rates).T)
    news = archive.away_loss.fillna(0)-archive.home_loss.fillna(0)
    assert archive[KEYS].duplicated().sum()==0
    idx = np.arange(len(archive)),archive.outcome.to_numpy(dtype=int)
    saved = archive[KEYS+["outcome"]].copy()
    existing = pd.read_csv(ROOT/"results/player_skill_dimensions/matches.csv")
    existing["date"] = pd.to_datetime(existing.date)
    saved = saved.merge(existing[KEYS+["net_skill_"+c for c in CLASSES]],on=KEYS,validate="1:1")
    for label,ratings in variants.items():
        f = squad_aggregates(fixtures,minutes,archive,ratings)
        pd.testing.assert_frame_equal(f[KEYS],archive[KEYS])
        one = .06*(f.home_attack+f.home_defense-f.away_attack-f.away_defense)
        shift = np.column_stack([one,-one])
        new = goal_probabilities(*np.exp(rates+shift).T)
        p = softmax(np.log(base)+np.log(new/reference)+news.to_numpy()[:,None]*np.array([-.5,0,.5]),axis=1)
        np.testing.assert_allclose(p.sum(1),1)
        saved[[label+"_"+c for c in CLASSES]] = p
    for label in ["squads_news","v12","market"]:
        saved[[label+"_"+c for c in CLASSES]] = archive[[label+"_"+c for c in CLASSES]]
    weeks = archive.date.dt.to_period("W-SUN").astype(str).to_numpy()
    def loss(model):
        p = saved[[model+"_"+c for c in CLASSES]].to_numpy()
        return -np.log(p[idx])
    rows = []
    for label in [*variants,"net_skill","squads_news","v12","market"]:
        val = loss(label)
        d = val-loss("neutral")
        lo,hi = interval(d,weeks)
        market = val-loss("market")
        mlo,mhi = interval(market,weeks)
        rows.append(dict(model=label,n=len(val),log_loss=val.mean(),vs_neutral=d.mean(),low=lo,high=hi,
                         vs_market=market.mean(),market_low=mlo,market_high=mhi))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"match_metrics.csv",index=False)
    saved.to_csv(OUT/"match_predictions.csv",index=False)
    print(metrics.to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fixtures,xi = load_rosters()
    apps = appearance_history(fixtures).sort_values(["date","game_id"])
    path = CACHE/"player_valuations.csv.gz"
    if digest(path)!=SOURCE_HASH:
        raise ValueError("Unexpected valuation snapshot")
    valuations = pd.read_csv(path,usecols=["player_id","date","market_value_in_eur"],parse_dates=["date"]).sort_values("date")
    bio = pd.read_csv(CACHE/"dynamic_players.csv.gz",usecols=["player_id","name","date_of_birth"],
                      parse_dates=["date_of_birth"]).set_index("player_id")
    shots = action_history(write_history=True,fixtures=(fixtures,xi),appearances=apps)
    matrix,y,dates,duration,stint_ids,pcols,center,x,stint_dates,exposure = design(fixtures,xi)
    ids = stint_ids.union(pd.Index(apps.player_id.unique())).rename("player_id")
    cols = np.column_stack([pcols,pcols+x.shape[1]])
    archive = pd.read_csv(ROOT/"results/full_squad_strength/predictions.csv",parse_dates=["date"])
    truth = pd.read_csv(STINTS/"strength_validation.csv")
    pilot = profiles().dropna(subset=["xt90","vaep90"]).set_index("player_id")[["xt90","vaep90"]]
    pilot_effect = ((pilot-pilot.mean())/pilot.std(ddof=0)).mean(axis=1)*.015
    prior_columns = {"augmented":FEATURES,"actions_no_value":FEATURES[:-2]}
    variants = {k:{} for k in ["neutral","prior_only","augmented","actions_no_value","augmented_xt_vaep",
                               "neutral_long","augmented_long"]}
    monthly_cuts = sorted({m.start_time-pd.Timedelta(days=1) for m in archive.date.dt.to_period("M")})
    examples,individual = [],[]
    final = pd.Timestamp("2025-05-26")
    for year in range(2020,2025):
        cut = pd.Timestamp("2020-08-15" if year==2020 else f"{year}-07-01")
        end = pd.Timestamp(f"{year+1}-07-01")
        f = features(cut,ids,apps,shots,bio,valuations)
        if examples:
            train = pd.concat(examples,ignore_index=True)
            mu = {}
            for label,fields in prior_columns.items():
                model = make_pipeline(StandardScaler(),Ridge(alpha=100))
                model.fit(train[fields],train[SKILLS])
                mu[label] = pd.DataFrame(model.predict(f[fields]),index=ids,columns=SKILLS)
            mu["augmented_xt_vaep"] = mu["augmented"].copy()
            if year>=2024:
                mu["augmented_xt_vaep"]["attack"] += pilot_effect.reindex(ids,fill_value=0)
            available = truth[truth.year==year].copy()
            available["pred_prior"] = mu["augmented"].sum(axis=1).reindex(available.player_id).to_numpy()
            available["pred_no_value"] = mu["actions_no_value"].sum(axis=1).reindex(available.player_id).to_numpy()
            individual.append(available)
            for day in [d for d in [*monthly_cuts,final] if cut<=d<end]:
                neutral = np.zeros((len(ids),2))
                post = fit_rapm(matrix,y,dates,duration,day,cut,center)
                neutral[ids.get_indexer(stint_ids)] = post[cols]
                variants["neutral"][day] = pd.DataFrame(neutral,index=ids,columns=SKILLS)
                variants["prior_only"][day] = mu["augmented"]
                for label,prior in mu.items():
                    prior_center = center.copy()
                    prior_center[cols] = prior.loc[stint_ids,SKILLS].to_numpy()
                    post = fit_rapm(matrix,y,dates,duration,day,cut,prior_center)
                    ratings = prior.copy()
                    ratings.loc[stint_ids,SKILLS] = post[cols]
                    variants[label][day] = ratings
                start = dates.min()
                long_center = center.copy()
                long_center[cols] = mu["augmented"].loc[stint_ids,SKILLS].to_numpy()
                for label, starting, fallback in [
                    ("neutral_long", center, variants["neutral"][day]),
                    ("augmented_long", long_center, mu["augmented"]),
                ]:
                    result = fallback.copy()
                    result.loc[stint_ids, SKILLS] = fit_rapm(
                        matrix,y,dates,duration,day,start,starting)[cols]
                    variants[label][day] = result
        season = (stint_dates>=cut)&(stint_dates<end)
        player_minutes = np.asarray(abs(x[season][:,pcols]).T@exposure[season]).ravel()*90
        target = fit_rapm(matrix,y,dates,duration,end,cut,center)
        f.loc[stint_ids,SKILLS] = target[cols]
        enough = stint_ids[player_minutes>=450]
        examples.append(f.loc[enough])
        print("Season",year,"training targets",len(enough),flush=True)
    v = pd.concat(individual,ignore_index=True)
    assert len(v)==len(truth)==2373
    rows = [dict(model=k,n=len(v),spearman=spearmanr(v[k],v.target).statistic)
            for k in ["forecast","pred_prior","pred_no_value"]]
    pd.DataFrame(rows).to_csv(OUT/"player_metrics.csv",index=False)
    v[["year","player_id","target","forecast","pred_prior","pred_no_value"]].to_csv(
        OUT/"player_validation.csv",index=False)
    for k in ["forecast","pred_prior","pred_no_value"]:
        print(k,spearmanr(v[k],v.target).statistic)
    latest = pd.DataFrame(index=ids).join(bio[["name"]])
    for key in ["neutral","prior_only","augmented","augmented_xt_vaep","neutral_long","augmented_long"]:
        latest = latest.join(variants[key][final].add_prefix(key+"_"))
    latest.to_csv(OUT/"latest.csv")
    # Same-side overlap in the latest season. Jaccard uses weighted playing time.
    own = x[season][:,pcols].maximum(0)
    opp = -x[season][:,pcols].minimum(0)
    weight = sparse.diags(exposure[season])
    overlap = (own.T@weight@own+opp.T@weight@opp).tocoo()
    totals = np.asarray((own+opp).T@exposure[season]).ravel()
    pairs = []
    for i,j,both in zip(overlap.row,overlap.col,overlap.data):
        if i>=j or min(totals[i],totals[j])<10:
            continue
        jaccard = both/(totals[i]+totals[j]-both)
        if jaccard>=.85:
            a,b = stint_ids[[i,j]]
            row = dict(first=latest.loc[a,"name"],second=latest.loc[b,"name"],
                       overlap=jaccard,shared_minutes=both*90)
            for label in ["neutral","prior_only","augmented"]:
                row[label+"_gap"] = (latest.loc[a,[label+"_attack",label+"_defense"]]-
                                      latest.loc[b,[label+"_attack",label+"_defense"]]).sum()
            pairs.append(row)
    pd.DataFrame(pairs).to_csv(OUT/"frequent_pairs.csv",index=False)
    validate_matches(fixtures,archive,load_minutes(fixtures),variants)


if __name__=="__main__":
    main()
