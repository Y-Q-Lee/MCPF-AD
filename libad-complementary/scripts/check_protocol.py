"""Explicit server-only unit checks; no model fit, raw images or network access."""
import argparse
from pathlib import Path
import sys
import unittest

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--server-run",action="store_true",required=True)
    p.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"src"))
    suite=unittest.defaultTestLoader.discover(str(root/"tests"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
