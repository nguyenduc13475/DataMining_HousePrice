import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_dataset
from src.demo_interval import fit_demo

if __name__ == "__main__":
    _, info, _ = fit_demo(*read_dataset())
    print(json.dumps(info, indent=2))
