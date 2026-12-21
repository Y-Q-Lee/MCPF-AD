"""Packaging utility: copy licensed upstream source, never execute it."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    a = p.parse_args()
    target = Path(__file__).resolve().parents[1]/"vendor"
    target.mkdir(parents=True,exist_ok=True)
    records = []
    for src_name,dst_name,class_name in (("models/memory_bank.py","memory_bank.py",None),
                                         ("engine/decision_fusion.py","decision_fusion.py","DecisionFusionCalibrator"),
                                         ("LICENSE","LICENSE.LIBAD",None)):
        source = a.source/src_name
        raw = source.read_bytes()
        text = raw.decode("utf-8-sig")
        transformation = "verbatim bytes"
        result = raw
        if class_name:
            node = next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name==class_name)
            # The image calibrator needs no extractor/dataset helpers. Preserve its class body verbatim.
            result = ("# Extracted upstream class; see LICENSE.LIBAD and provenance.json.\n"
                      "import numpy as np\nfrom sklearn import linear_model\n\n"+
                      "\n".join(text.splitlines()[node.lineno-1:node.end_lineno])+"\n").encode("utf-8")
            transformation = "exact DecisionFusionCalibrator class; unused pipeline imports/functions excluded"
        (target/dst_name).write_bytes(result)
        records.append(dict(source_file=src_name,destination=dst_name,source_sha256=hashlib.sha256(raw).hexdigest(),
                            destination_sha256=hashlib.sha256(result).hexdigest(),transformation=transformation))
    (target/"provenance.json").write_text(json.dumps({"upstream":"LIBAD local research snapshot",
        "license":"BSD-3-Clause, copyright 2026 Wenbo Sui", "files":records},indent=2)+"\n",encoding="utf-8")
    print(json.dumps(records,indent=2))


if __name__=="__main__":
    main()
