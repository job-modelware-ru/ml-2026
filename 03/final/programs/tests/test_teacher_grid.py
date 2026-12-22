import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from market_teacher_grid import normalize


class ConsensusTests(unittest.TestCase):
    def test_partial_book_and_closing_quotes(self):
        f = pd.DataFrame(dict(B365A=[2.,2.],B365D=[3.,np.nan],B365H=[4.,4.],
                              B365CD=[1.9,1.9]))
        p = normalize(f,"B365")
        expected = np.array([.5,1/3,.25])
        np.testing.assert_allclose(p[0],expected/expected.sum())
        self.assertTrue(np.isnan(p[1]).all())
        self.assertTrue(np.isnan(normalize(f,"BW")).all())
