"""Run on server via check_protocol.py only; never execute on laptop."""
import unittest
from libad_complementary.artifacts import ROOT,read

class MeanSupplementProtocol(unittest.TestCase):
    def test_predefined_nested_capacity_design(self):
        p=read(ROOT/"configs/mean_supplement.json")
        self.assertEqual(p["capacity_partitions"],["h7345","f1_00","f2_00"])
        self.assertEqual(p["hidden_widths"],[48,96,192])
        self.assertEqual(len(p["capacity_partitions"])*len(p["train_seeds"])*(len(p["hidden_widths"])-1),p["new_fits"])
    def test_primary_method_is_not_retuned(self):
        p=read(ROOT/"configs/mean_supplement.json")
        self.assertEqual(p["reference_width"],96)
        self.assertEqual(p["reference_quantile"],.95)
        self.assertEqual(p["epochs"],50)
        self.assertEqual(p["threshold_quantiles"],sorted(set(p["threshold_quantiles"])))
