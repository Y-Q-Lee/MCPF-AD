"""Verify release inventory with standard library only; no research execution."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    count=0
    for line in (ROOT/"CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines():
        expected,name=line.split("  ",1)
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError("Invalid inventory path")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("Release checksum differs: "+name)
        if path.suffix==".py":ast.parse(path.read_text(encoding="utf-8-sig"),filename=str(path))
        elif path.suffix==".json":json.loads(path.read_text(encoding="utf-8-sig"))
        count+=1
    print(f"Release verified: {count} files; SHA256/AST/JSON only. No model execution.")


if __name__=="__main__":main()
