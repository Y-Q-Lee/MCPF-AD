"""Research-server entry point; local syntax validation only."""
import os
import sys
from pathlib import Path
source=Path(__file__).resolve().parents[1]/"src"
sys.path.insert(0,str(source))
os.environ["PYTHONPATH"]=str(source)+os.pathsep+os.environ.get("PYTHONPATH","")
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
if __name__=="__main__":
    from libad_complementary.mean_supplement import main
    main()
