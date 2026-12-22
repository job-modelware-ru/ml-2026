import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from transfer_calibration import fit_temperature
from advanced_experiment import temperature_scale
from experiment import ROOT,CLASSES

class TransferCalibrationTests(unittest.TestCase):
    def test_temperature_recovers_known_distribution(self):
        p=np.tile([.8,.1,.1],(100,1))
        y=np.array(['A']*60+['D']*20+['H']*20)
        t=fit_temperature(y,p)
        self.assertAlmostEqual(t,np.log(8)/np.log(3),places=4)
        calibrated=temperature_scale(p,t)
        np.testing.assert_allclose(calibrated.sum(axis=1),1)
        np.testing.assert_array_equal(calibrated.argmax(axis=1),p.argmax(axis=1))
        self.assertLess(log_loss(y,calibrated,labels=CLASSES),log_loss(y,p,labels=CLASSES))

    def test_saved_splits_and_predictions(self):
        out=ROOT/'results/transfer_calibration'
        params=pd.read_csv(out/'parameters.csv')
        for prefix in ['source','local']:
            self.assertTrue((params.fit_max_date<params[prefix+'_calibration_min_date']).all())
            self.assertTrue((params[prefix+'_calibration_max_date']<params.test_min_date).all())
            self.assertTrue(params[prefix+'_temperature'].between(.25,4).all())
        pred=pd.read_csv(out/'predictions.csv')
        keys=['league','group','season','date','home','away']
        raw=pred[pred.model=='raw'].set_index(keys).sort_index()
        for name in ['source_temperature','local_temperature']:
            calibrated=pred[pred.model==name].set_index(keys).reindex(raw.index)
            np.testing.assert_array_equal(raw[CLASSES].to_numpy().argmax(axis=1),calibrated[CLASSES].to_numpy().argmax(axis=1))
            np.testing.assert_allclose(calibrated[CLASSES].sum(axis=1),1)
        self.assertEqual(len(pd.read_csv(out/'metrics.csv')),36)

if __name__=='__main__':unittest.main()
