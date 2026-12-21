"""Server unit checks for leakage constraints using synthetic entity identities."""
from types import SimpleNamespace
import unittest
from libad_complementary.data import validate_split
from libad_complementary.data import generate_splits
from libad_complementary.artifacts import ROOT, read, rows
from tempfile import TemporaryDirectory


class PartitionContract(unittest.TestCase):
    def setUp(self):
        self.pool=SimpleNamespace(records={**{f"n{i}":{"source":"normal"} for i in range(361)},
                                           **{f"a{i}":{"source":"anomaly"} for i in range(383)}})
        self.split={"train":[f"n{i}" for i in range(197)],"val":[f"n{i}" for i in range(197,252)],
                    "test":[f"n{i}" for i in range(252,361)]+[f"a{i}" for i in range(383)]}

    def test_complete_normal_only_partition(self):
        validate_split(self.split,self.pool)

    def test_legacy_index_missing_source_idx(self):
        protocol=read(ROOT/"configs/protocol.json")
        source=ROOT/"splits/historical"
        records=rows(source/f"LIBAD_normal70base_val15normal_seed{protocol['historical_split_seeds'][0]}.csv")
        pool=SimpleNamespace(records={r['sample_key']:{k:v for k,v in r.items() if k not in ('source_idx','split')} for r in records})
        paths={'historical_split_dir':str(source)}
        with TemporaryDirectory() as out:
            legacy=generate_splits(pool,paths,protocol,out)
        for r in records:pool.records[r['sample_key']]['source_idx']=int(r['source_idx'])
        with TemporaryDirectory() as out:
            indexed=generate_splits(pool,paths,protocol,out)
        self.assertEqual(legacy,indexed)
        self.assertEqual(len(legacy),30)
        pool.records[records[0]['sample_key']]['source_idx']=-1
        with TemporaryDirectory() as out, self.assertRaisesRegex(ValueError,'source index mismatch'):
            generate_splits(pool,paths,protocol,out)

    def test_view_leakage_rejected(self):
        self.split["val"][0]=self.split["train"][0]
        with self.assertRaises(ValueError):
            validate_split(self.split,self.pool)

    def test_anomaly_fitting_rejected(self):
        self.split["train"][0],self.split["test"][-1]=self.split["test"][-1],self.split["train"][0]
        with self.assertRaises(ValueError):
            validate_split(self.split,self.pool)
