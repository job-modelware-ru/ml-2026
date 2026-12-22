"""Post-evaluation diagnostic strata; never used to retune reported models."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from experiment import ROOT,CLASSES
from transfer_experiment import target_data
from draw_experiment import evaluate

def main():
    out=ROOT/'results/transfer_diagnostics'
    out.mkdir(parents=True,exist_ok=True)
    frames=target_data(ROOT/'data/league_matches.csv')
    features=pd.concat(frames.values(),ignore_index=True)
    keys=['league','season','date','home','away']
    features['date']=features.date.dt.strftime('%Y-%m-%d')
    pred=pd.read_csv(ROOT/'results/transfer/predictions.csv')
    joined=pred.merge(features[keys+['elo_diff']],on=keys,how='left',validate='many_to_one')
    assert joined.elo_diff.notna().all()
    # Fixed diagnostic boundaries; these are rating strata, not true skill labels.
    joined['stratum']=np.where(joined.elo_diff>100,'home_rating_higher',np.where(joined.elo_diff<-100,'away_rating_higher','similar_rating'))
    models=['transfer_elo','transfer_form','pooled_form','transfer_form_draw_weight']
    rows=[]
    for (league,stratum,model),g in joined[joined.model.isin(models)].groupby(['league','stratum','model']):
        p=g[CLASSES].to_numpy()
        rows.append({'league':league,'stratum':stratum,'model':model,'n':len(g),'actual_draw_rate':float((g.target=='D').mean()),**evaluate(g.target,p,g.decision.to_numpy())})
    table=pd.DataFrame(rows)
    table.to_csv(out/'strata.csv',index=False)
    before=joined[joined.model=='transfer_form'].set_index(keys)
    after=joined[joined.model=='transfer_form_draw_weight'].set_index(keys).reindex(before.index)
    assert np.array_equal(before[CLASSES].to_numpy(),after[CLASSES].to_numpy())
    changed=before[['target','stratum','elo_diff']].copy()
    changed['before']=before.decision
    changed['after']=after.decision
    changed['correct_before']=changed.before==changed.target
    changed['correct_after']=changed.after==changed.target
    changed=changed[changed.before!=changed.after].reset_index()
    changed.to_csv(out/'changed_decisions.csv',index=False)
    transitions=[]
    for (league,stratum),g in changed.groupby(['league','stratum']):
        transitions.append({'league':league,'stratum':stratum,'changed':len(g),'newly_correct':int((~g.correct_before&g.correct_after).sum()),'lost_correct':int((g.correct_before&~g.correct_after).sum()),'still_wrong':int((~g.correct_before&~g.correct_after).sum())})
    pd.DataFrame(transitions).to_csv(out/'decision_transitions.csv',index=False)
    confusion=[]
    for (league,model),g in joined[joined.model.isin(['transfer_form','transfer_form_draw_weight'])].groupby(['league','model']):
        matrix=confusion_matrix(g.target,g.decision,labels=CLASSES)
        for i,actual in enumerate(CLASSES):
            for j,decision in enumerate(CLASSES):
                confusion.append({'league':league,'model':model,'actual':actual,'predicted':decision,'n':int(matrix[i,j])})
    pd.DataFrame(confusion).to_csv(out/'confusion.csv',index=False)
    metadata={'run_date':'2026-10-11','type':'post-evaluation exploratory error analysis','strata':{'home_rating_higher':'elo_diff > 100','away_rating_higher':'elo_diff < -100','similar_rating':'-100 <= elo_diff <= 100'},'aggregation':'All three evaluation seasons pooled per league and stratum. Not mean seasonal metrics.','models_retuned':False,'limitations':['Threshold 100 is a diagnostic convention, not validated optimum.','These same predictions were already inspected; strata are descriptive, not a new independent evaluation.','Rating strata are not causal estimates of team strength.']}
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(transitions).to_string(index=False))

if __name__=='__main__':main()
