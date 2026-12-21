"""Prepared for explicit SERVER execution. Never run on the research laptop."""
import unittest
import numpy as np
from libad_complementary.evaluation import robust,calibrate,combine,metrics


class CalibrationContract(unittest.TestCase):
    def test_monotone_scores_and_normal_only_thresholds(self):
        p={"threshold_quantile":.95}
        d=np.arange(55,dtype=float)
        x=d/10
        cal=calibrate(d,x,p)
        original=cal["thresholds"].copy()
        out=combine(np.array([-100.,1000.]),np.array([-100.,1000.]),cal)
        self.assertEqual(cal["thresholds"],original)
        self.assertEqual(out["ecdf_max"].tolist(),[0.,1.])
        self.assertGreater(out["robust_max"][1],out["robust_max"][0])
        self.assertAlmostEqual(cal["thresholds"]["dacore"],51.3)

    def test_degenerate_scale_is_explicit(self):
        cal=robust(np.ones(55))
        self.assertEqual(cal["fallback"],"constant_scale_one")
        self.assertEqual(cal["scale"],1.)

    def test_ecdf_ties_are_right_continuous(self):
        cal=calibrate(np.ones(55),np.ones(55),{"threshold_quantile":.95})
        values=combine(np.array([1.,2.]),np.array([1.,2.]),cal)
        self.assertEqual(values["ecdf_max"].tolist(),[1.,1.])
        self.assertEqual(cal["normal_val_fpr"]["ecdf_max"],1.)

    def test_ranking_and_fixed_threshold_have_separate_meaning(self):
        result=metrics([0,0,1,1],[0.,1.,2.,3.],4.)
        self.assertEqual(result["auroc"],1.)
        self.assertEqual(result["fpr95"],0.)
        self.assertEqual(result["fixed_recall"],0.)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            robust(np.full(55,np.nan))


if __name__=="__main__":
    unittest.main()
