from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.datasets import prepare,settings
if __name__=="__main__":
    index=prepare(settings())
    print("Complete originals:",len(index["records"]),index["manifest_sha256"])
