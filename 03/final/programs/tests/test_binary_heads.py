import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from independent_binary_heads import binary_losses,join_heads


class BinaryHeadTests(unittest.TestCase):
    def test_loss_factorizes_and_draw_has_no_winner_label(self):
        y = np.array([0,1,2])
        d,h = np.array([.3,.25,.2]),np.array([.6,.99,.7])
        p = join_heads(d,h)
        losses = binary_losses(d,y,"A").sum()+binary_losses(h,y,"B").sum()
        self.assertAlmostEqual(losses,-np.log(p[np.arange(3),y]).sum())
        h[1] = .01
        self.assertAlmostEqual(losses,-np.log(join_heads(d,h)[np.arange(3),y]).sum())
