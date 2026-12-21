"""Explicit local-files-only raw dataset extraction entry point."""
import os
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
if __name__=="__main__":
    from libad_complementary.extraction import main
    main()
