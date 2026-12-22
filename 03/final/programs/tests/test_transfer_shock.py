import sys
import json
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from import_transfer_announcements import dates,extract,normalize
from historical_valuations import lookup
from transfer_shock import build_features,design,fit_head,predict_head


class TransferShockTests(unittest.TestCase):
    def toy(self):
        fixtures=pd.DataFrame(dict(league=['epl']*3,season=['2022-2023']*3,date=pd.to_datetime(['2022-08-01','2022-08-02','2022-08-04']),home=['a']*3,away=['b']*3))
        capital=fixtures.copy().assign(value_log_total_diff=0.,value_log_total_mean=np.log1p(100),home_value_roster_known=True,away_value_roster_known=True)
        events=pd.DataFrame(dict(league=['epl','epl'],club=['a','b'],direction=['incoming','outgoing'],lag=[7,7],
            available_at=pd.to_datetime(['2022-08-02','2022-08-10']),value_eur=[20e6,10e6],value_known=[True,False]))
        return fixtures,capital,events

    def test_source_date_formats_and_future_years(self):
        row=SimpleNamespace(window='summer2019',announced_raw='06/05/2019',timestamp_raw='07/05/2019 21:11:13')
        a,t=dates(row);self.assertEqual(a,pd.Timestamp('2019-05-06'));self.assertEqual(t,pd.Timestamp('2019-05-07 21:11:13'))
        row.announced_raw='2019-07-01';row.timestamp_raw=str(int(pd.Timestamp('2019-07-02').timestamp()*1000));a,t=dates(row)
        self.assertEqual(a,pd.Timestamp('2019-07-01'));self.assertEqual(t,pd.Timestamp('2019-07-02'))
        row.timestamp_raw='2026-01-01';a,t=dates(row);self.assertTrue(pd.isna(a));self.assertTrue(pd.isna(t))
        self.assertEqual(normalize('João FÉLIX'),normalize('Joao Felix'))

    def test_schema_does_not_consume_fees_description_or_current_club(self):
        entry={'Player name':'Player','What was the previous club?':'a','What is the new club?':'b','Transfer status':'Done deal','Transfer type':'Free',
            'On what date was the transfer announced?':'01/07/2022','Timestamp':'02/07/2022','Price':'£100m','Short player description':'joins next year'}
        doc={'sheets':{'transfers':[entry]}};before=extract(doc,'summer2022');entry['Price']='£0';entry['Short player description']='different';entry['current_club']='future'
        self.assertEqual(before,extract(doc,'summer2022'))
        history={1:(np.array(['2022-05-31','2022-06-01','2022-07-01'],dtype='datetime64[ns]'),np.array([10.,20.,999.]))}
        value,date=lookup(history,1,pd.Timestamp('2022-06-01'));self.assertEqual(value,10.);self.assertEqual(date,pd.Timestamp('2022-05-31'));self.assertIsNone(lookup(history,99,pd.Timestamp('2022-06-01')))

    def test_strict_availability_and_future_perturbation(self):
        f,c,e=self.toy();before=build_features(f,e,c,7,30)
        self.assertEqual(before.home_incoming_log_count.iloc[1],0);self.assertGreater(before.home_incoming_log_count.iloc[2],0)
        changed=e.copy();changed.loc[1,'value_eur']=999e6
        after=build_features(f,changed,c,7,30);pd.testing.assert_frame_equal(before,after)
        e.loc[0,'value_eur']=0.;e.loc[0,'value_known']=False;unknown=build_features(f,e,c,7,30)
        self.assertEqual(unknown.home_incoming_log_value.iloc[2],0);self.assertGreater(unknown.home_incoming_log_missing.iloc[2],0)
        self.assertGreater(unknown.home_incoming_log_count.iloc[2],0)

    def test_head_cutoff_controls_and_unknown_value_design(self):
        f,c,e=self.toy();feat=build_features(f,e,c,7,30);rates=np.log(np.tile([1.5,1.],(3,1)))
        x=design(feat,rates);xc=design(feat,rates,False);self.assertGreater(x.shape[1],xc.shape[1]);self.assertFalse(any('incoming' in col for col in xc))
        dates_=f.date.to_numpy().repeat(2);target=np.linspace(-.1,.1,6);model,info=fit_head(x,target,dates_,'2022-09-01',10)
        self.assertLess(info['normal_equation_residual'],1e-7);self.assertEqual(predict_head(model,x).shape,(3,2))
        with self.assertRaises(ValueError):fit_head(x,target,dates_,'2022-08-04',10)

    def test_saved_source_cutoffs_selection_and_probabilities(self):
        out=ROOT/'results/transfer_shock'
        if not (out/'run.json').exists():self.skipTest('Transfer run incomplete')
        manifest=json.loads((ROOT/'data/transfer_capital_manifest.json').read_text());self.assertEqual(manifest['source_registry_unmapped'],[])
        audit=pd.read_csv(ROOT/'data/transfer_announcement_audit.csv');accepted=audit[audit.reason=='accepted']
        self.assertTrue(accepted.status.str.lower().isin(['done deal','done','confirmed']).all());self.assertTrue(accepted.announced.notna().all())
        known=accepted.value_known;self.assertTrue((pd.to_datetime(accepted.loc[known,'value_date'])<pd.to_datetime(accepted.loc[known,'announced'])-pd.Timedelta(days=30)).all())
        events=pd.read_csv(ROOT/'data/transfer_capital_events.csv',parse_dates=['available_at','announced','value_date']);self.assertTrue((events.available_at>=events.announced+pd.to_timedelta(events.lag,unit='D')).all())
        self.assertTrue((events[events.lag==7].groupby(['window','source_row','league','club']).direction.nunique()<=1).all())
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),75)
        for _,g in tuning.groupby('season'):
            self.assertEqual(g.selected.sum(),1);self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
        fits=pd.read_csv(out/'fits.csv');self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        for name in ['transfer','v111','no_transfer']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy();self.assertTrue((p>0).all());np.testing.assert_allclose(p.sum(1),1)
        self.assertFalse(json.loads((out/'run.json').read_text())['current_fixture_prices_XI_goals_xg_used'])
