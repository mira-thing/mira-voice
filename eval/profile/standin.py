# stand-in eval data root for the profile harness; never the real eval/index, eval/clips or eval/manifest.csv
# usage: from standin import ROOT, create   (prepend this directory to sys.path first: scripts run under python3 -I)
import os
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
ROOT = EVAL / "standin"


def create(path, mode="x"):
    # exclusive create (FileExistsError on an existing file), and only under ROOT
    p = Path(os.path.abspath(path))
    if ROOT not in p.parents:
        raise SystemExit(f"standin: refusing to write outside {ROOT}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return open(p, mode)
