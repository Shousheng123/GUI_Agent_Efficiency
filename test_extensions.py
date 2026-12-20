"""Checks on trial balance, paired transitions and the held-out role of evidence."""
import unittest
import numpy as np
import pandas as pd
from extra import data
from paired import transitions


class TestExtensions(unittest.TestCase):
    def test_fixed_pairs_and_ties(self):
        # One conflict created, one resolved, one action tie and one new byte tie.
        a = pd.DataFrame(
            dict(act=[1, 2, 1, 1], before=[10, 10, 10, 10], after=[12, 11, 8, 10])
        )
        b = pd.DataFrame(
            dict(act=[2, 1, 1, 2], before=[11, 12, 12, 12], after=[10, 10, 15, 10])
        )
        ix = np.arange(4).reshape(1, -1)
        v = transitions("example", 0, a, b, ix, "before", "after", 0)
        self.assertEqual((v["n"], v["created"], v["resolved"], v["AT"]), (3, 1, 1, 1))
        self.assertEqual(v["net"], 0)
        # The strict 10% margin excludes a 10% excess.
        a.loc[0, "after"] = 11
        v = transitions("example", 0, a, b, ix, "before", "after", 0.1)
        self.assertEqual(v["after"], 0)

    def test_arm_balance(self):
        q = data("live")
        self.assertEqual(q.groupby(["task", "view"]).size().tolist(), [2] * 16)
        self.assertTrue((q.success <= q.reachable).all())
        self.assertTrue((q["choice"] <= q.cards).all())
        self.assertTrue((q.pages + 1 == q.verified_frames).all())
        self.assertTrue((q.offered_png_bytes.gt(0) == q.view.eq("image")).all())
        self.assertTrue((q.first_cards == 12).all())
        self.assertEqual(q["first_screen_variants"].max(), 1)

    def test_blind_cases(self):
        b = data("blind")
        e = data("screen_witness_events")
        keys = ["task", "system", "call"]
        self.assertEqual(len(b.merge(e, on=keys, validate="one_to_one")), 20)
        self.assertEqual(len(b[b["first"] == 0].merge(e, on=keys)), 0)
        self.assertEqual(b.groupby("batch").task.nunique().tolist(), [10] * 4)


if __name__ == "__main__":
    unittest.main()
