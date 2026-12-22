import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import ROOT,CLASSES

class NonlinearTests(unittest.TestCase):
    def test_logistic_reproduces_previous_series(self):
        current=pd.read_csv(ROOT/'results/nonlinear/predictions.csv')
        old=pd.read_csv(ROOT/'results/transfer/predictions.csv')
        keys=['league','season','date','home','away','target']
        for training in ['transfer','local','pooled']:
            actual=current[(current.family=='logistic')&(current.training==training)].set_index(keys).sort_index()
            expected=old[old.model==training+'_form'].set_index(keys).reindex(actual.index)
            self.assertFalse(expected[CLASSES].isna().any().any())
            np.testing.assert_allclose(actual[CLASSES],expected[CLASSES],rtol=1e-10,atol=1e-12)

    def test_chronology_and_source_only_selection(self):
        out=ROOT/'results/nonlinear'
        split=pd.read_csv(out/'splits.csv')
        for column in ['source_train_max_date','local_train_max_date']:
            self.assertTrue((split[column]<split.test_min_date).all())
        selection=pd.read_csv(out/'selections.csv')
        self.assertTrue((selection.fit_max_date<selection.validation_min_date).all())
        tuning=pd.read_csv(out/'tuning.csv')
        self.assertEqual(len(tuning),33)
        for row in selection.itertuples():
            candidates=tuning[(tuning.test_season==row.test_season)&(tuning.family==row.family)]
            self.assertAlmostEqual(row.validation_log_loss,candidates.validation_log_loss.min())
            earliest=split[split.season==row.test_season].test_min_date.min()
            self.assertLess(row.validation_max_date,earliest)

    def test_saved_metrics_match_complete_prediction_sets(self):
        out=ROOT/'results/nonlinear'
        pred=pd.read_csv(out/'predictions.csv')
        metrics=pd.read_csv(out/'metrics.csv')
        self.assertEqual(len(metrics),54)
        self.assertEqual(len(pred),18522)
        for row in metrics.itertuples():
            part=pred[(pred.league==row.league)&(pred.season==row.season)&(pred.family==row.family)&(pred.training==row.training)]
            self.assertEqual(len(part),row.n_test)
            self.assertFalse(part.duplicated(['date','home','away']).any())
            np.testing.assert_allclose(part[CLASSES].sum(axis=1),1)
            self.assertAlmostEqual(log_loss(part.target,part[CLASSES],labels=CLASSES),row.log_loss)

if __name__=='__main__':unittest.main()
