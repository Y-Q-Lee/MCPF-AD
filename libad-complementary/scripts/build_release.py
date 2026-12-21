"""Source-only packaging and static checks; never import research modules."""
import argparse
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(upstream,snapshot):
    """Maintainer operation using supplied saved sources; no model execution."""
    target=ROOT/"splits/historical"
    target.mkdir(parents=True,exist_ok=True)
    seeds=json.loads((ROOT/"configs/protocol.json").read_text())["historical_split_seeds"]
    split_sources=[]
    frozen=json.loads((snapshot/"frozen_protocol.json").read_text(encoding="utf-8-sig"))
    for seed in seeds:
        name=f"LIBAD_normal70base_val15normal_seed{seed}.csv"
        source=snapshot/"split_snapshot"/name
        expected=[v for k,v in frozen["input_hashes"].items() if k.endswith(name)]
        if len(set(expected))!=1 or sha(source)!=expected[0]:
            raise ValueError("Historical split hash differs from saved protocol: "+name)
        (target/name).write_bytes(source.read_bytes())
        rs=list(csv.DictReader(io.StringIO(source.read_text(encoding="utf-8-sig"))))
        if len(rs)!=744 or len({r["sample_key"] for r in rs})!=744:
            raise ValueError("Historical split744 identities invalid")
        split_sources.append(dict(file="historical/"+name,sha256=sha(source)))
    source=snapshot/"seed7345/xvis_nopos/fit/attempt001/partitions.json"
    parts=json.loads(source.read_text(encoding="utf-8-sig"))
    (ROOT/"splits/anchor_head_order.json").write_text(json.dumps({s:parts[s] for s in ("train","val")},indent=2)+"\n",encoding="utf-8")
    (ROOT/"splits/provenance.json").write_text(json.dumps(dict(files=split_sources,
        anchor="saved safe492 h7345 head TRAIN/VAL order",anchor_source_sha256=sha(source),
        note="entity identifiers only; no raw images; preserve attribution to LIBAD"),indent=2)+"\n",encoding="utf-8")
    source=upstream/"models/feature_extractor.py"
    text=source.read_text(encoding="utf-8-sig")
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=="DINOv3ViTBackbone")
    body="\n".join(text.splitlines()[node.lineno-1:node.end_lineno])+"\n"
    body=body.replace("            use_registers=False,\n","            use_registers=False,\n            weights_dir=None,\n",1)
    left=body.index("        model_info = get_dino_vit_model_info(")
    right=body.index("        self.variant = variant",left)
    body=body[:left]+'''        if dino_version != "v3" or variant != "small" or weights_dir is None:
            raise ValueError("This release supports only explicit local DINOv3 ViT-S/16")
        model_info = dict(model_name=str(weights_dir), patch_size=16, num_register_tokens=4, loader="automodel")

'''+body[right:]
    left=body.index("###\n")
    right=body.index("        self.precision = precision",left)
    body=body[:left]+"        local_files_only = True\n\n"+body[right:]
    body=body.replace("trust_remote_code=True","trust_remote_code=False")
    header='''# Derived from LIBAD; see LICENSE.LIBAD and provenance.json.
# Local path/model loader adapter only; input and output conversion retained.
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoBackbone
from transformers import DINOv3ViTBackbone as HFDINOv3ViTBackbone

'''
    result=(header+body).encode("utf-8")
    destination=ROOT/"vendor/feature_extractor.py"
    destination.write_bytes(result)
    manifest=ROOT/"vendor/provenance.json"
    provenance=json.loads(manifest.read_text())
    provenance["files"]=[r for r in provenance["files"] if r["destination"]!="feature_extractor.py"]
    provenance["files"].append(dict(source_file="models/feature_extractor.py",destination="feature_extractor.py",
        source_sha256=sha(source),destination_sha256=sha(destination),
        transformation="Extract ViT class; explicit local weights argument; fixedv3small AutoModel; disable remote code; preserve prepare_input/select_patch_tokens/forward"))
    manifest.write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")


def files():
    excluded={"__pycache__",".git",".venv","outputs","artifacts",".pytest_cache"}
    return sorted(p for p in ROOT.rglob("*") if p.is_file() and not excluded.intersection(p.relative_to(ROOT).parts)
                  and not p.name.endswith((".local.json",".zip",".pyc")) and p.name!="CHECKSUMS.sha256")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--snapshot",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT.parent/"libad_complementary_server.zip")
    a=parser.parse_args()
    if bool(a.upstream)!=bool(a.snapshot):parser.error("--upstream and --snapshot are paired maintainer arguments")
    if a.upstream:bootstrap(a.upstream,a.snapshot)
    for path in files():
        if path.suffix==".py":ast.parse(path.read_text(encoding="utf-8-sig"),filename=str(path))
        elif path.suffix==".json":json.loads(path.read_text(encoding="utf-8-sig"))
    records=json.loads((ROOT/"vendor/provenance.json").read_text())["files"]
    for rec in records:
        if sha(ROOT/"vendor"/rec["destination"])!=rec["destination_sha256"]:
            raise ValueError("Upstream vendor checksum differs")
    protocol=json.loads((ROOT/"configs/protocol.json").read_text())
    assert len(protocol["historical_split_seeds"])+2*protocol["partitions_per_family"]==30
    assert 30*len(protocol["conditions"])+len(protocol["repeat_partitions"])*len(protocol["extra_train_seeds"])*len(protocol["repeat_conditions"])==96
    anchor=json.loads((ROOT/"splits/anchor_head_order.json").read_text())
    for seed in protocol["historical_split_seeds"]:
        path=ROOT/"splits/historical"/f"LIBAD_normal70base_val15normal_seed{seed}.csv"
        rs=list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
        assert len(rs)==744 and len({r["sample_key"] for r in rs})==744
        for part,n in (("train",197),("val",55),("test",492)):
            selected=[r for r in rs if r["split"]==part]
            assert len(selected)==n
            if part!="test":assert all(r["source"]=="normal" and r["label_idx"]=="0" for r in selected)
            if seed==7345 and part!="test":assert set(anchor[part])=={r["sample_key"] for r in selected}
    required=["scripts/start_server.ps1","scripts/run_suite.py","scripts/extract_features.py",
              "scripts/verify_release.py","scripts/check_protocol.py","scripts/plot_results.py",
              "vendor/feature_extractor.py","LICENSE","README.md","RELEASE.json"]
    for name in required:
        if not (ROOT/name).is_file():raise ValueError("Required release asset missing: "+name)
    checks="".join(sha(p)+"  "+p.relative_to(ROOT).as_posix()+"\n" for p in files())
    (ROOT/"CHECKSUMS.sha256").write_text(checks,encoding="utf-8")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,"w",zipfile.ZIP_DEFLATED) as z:
        for p in files()+[ROOT/"CHECKSUMS.sha256"]:
            z.write(p,"libad-complementary/"+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(a.output) as z:
        if z.testzip() is not None:raise ValueError("ZIP CRC failure")
        count=len(z.infolist())
    a.output.with_suffix(a.output.suffix+".sha256").write_text(sha(a.output)+"  "+a.output.name+"\n",encoding="ascii")
    print(json.dumps(dict(archive=str(a.output.resolve()),bytes=a.output.stat().st_size,files=count,
                         sha256=sha(a.output),validation="AST/JSON/upstream SHA256/ZIP CRC only; no research execution"),indent=2))


if __name__=="__main__":main()
