"""Score the NumPy program clip by clip.   python benchmark.py data/dev.npz --workers 4 --output results/dev.json"""
import argparse
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from kws import LABELS, KeywordSpotter

spotter = None


def start():
    global spotter
    spotter = KeywordSpotter()


def score(x):
    t = time.perf_counter()
    s = spotter.scores(x)
    return s, time.perf_counter()-t


def balanced(hit, y):
    return np.mean([hit[y == c].mean() for c in range(len(LABELS))])*100


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--output")
    parser.add_argument("--scores", help="also save the raw scores (.npy)")
    args = parser.parse_args()
    d = np.load(args.data)
    x, y = d["x"], d["y"]
    with Pool(args.workers, start) as pool:
        out = pool.map(score, x, chunksize=64)
    s, seconds = np.stack([a for a, _ in out]), np.median([t for _, t in out])
    p = s.argmax(1)
    rng, groups = np.random.default_rng(0), [np.flatnonzero(y == c) for c in range(len(LABELS))]
    draws = [np.mean([(p[rng.choice(g, len(g))] == c).mean() for c, g in enumerate(groups)]) for _ in range(2000)]
    confusion = np.zeros((len(LABELS),)*2, int)
    np.add.at(confusion, (y, p), 1)
    report = dict(clips=len(y), balanced_accuracy=round(balanced(p == y, y), 2),
                  interval_95=[round(float(v)*100, 2) for v in np.percentile(draws, (2.5, 97.5))],
                  plain_accuracy=round(float((p == y).mean())*100, 2), ms_per_clip=round(float(seconds)*1e3, 1),
                  recall={c: round(float((p[g] == i).mean())*100, 1) for i, (c, g) in enumerate(zip(LABELS, groups))},
                  confusion=confusion.tolist())
    print({k: v for k, v in report.items() if k != "confusion"})
    if args.scores:
        np.save(args.scores, s)
    if args.output:
        json.dump(report, open(args.output, "w"), indent=1)
