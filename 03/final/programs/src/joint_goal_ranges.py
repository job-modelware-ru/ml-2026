"""Broader validation ranges for unified state after v6.0 boundary choices."""
from itertools import product
import joint_goal_experiment as experiment


if __name__=='__main__':
    experiment.GRID=[dict(process=q,market_noise=r,xg_weight=k) for q,r,k in
        product([.02,.05,.10,.20,.40],[.04,.08,.20,.40],[0.,.5,2.,8.,32.,128.])]
    experiment.main(expanded=True)
