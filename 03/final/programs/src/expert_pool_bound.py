"""Hindsight lower bound for any globally fixed weights on the seven expert forecasts."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sequential_experts import EXPERTS, PRIOR, ROOT, cols, outcome


def best(observed):
    def objective(w):
        p = observed@w
        return -np.log(p).mean(), -(observed / p[:,None]).mean(axis=0)
    opt = minimize(objective,PRIOR,jac=True,method="SLSQP",
                   bounds=[(0,1)]*len(PRIOR),constraints=[dict(type="eq",fun=lambda w:w.sum()-1)],
                   options={"ftol":1e-14,"maxiter":500})
    if not opt.success:
        raise RuntimeError(opt.message)
    w = opt.x.clip(0)
    w /= w.sum()
    value,grad = objective(w)
    # First-order lower bound on the entire simplex for a convex objective.
    lower = value + grad.min() - grad@w
    return w,value,lower


def main():
    out = ROOT/"results/sequential_experts"
    frame = pd.read_csv(out/"predictions.csv")
    p = np.stack([frame[cols(name)].to_numpy() for name in EXPERTS],axis=1)
    y = outcome(frame)
    draw = p[:,:,1]
    home = p[:,:,2]/(1-draw)
    decisive = y!=1
    tasks = {"outcome":p[np.arange(len(y)),:,y],
             "draw":np.where(y[:,None]==1,draw,1-draw),
             "side":np.where(y[decisive,None]==2,home[decisive],1-home[decisive])}
    rows = []
    for name,obs in tasks.items():
        w,value,lower = best(obs)
        rows.append(dict(task=name,n=len(obs),loss=value,lower=lower,**dict(zip(EXPERTS,w))))
    summary = pd.DataFrame(rows).set_index("task")
    summary.to_csv(out/"hindsight_bounds.csv")
    print(summary[["loss","lower"]])
    print("split bound",summary.loc["draw","lower"]+decisive.mean()*summary.loc["side","lower"])


if __name__=="__main__":
    main()
