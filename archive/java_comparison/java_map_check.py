import os
import sys
from pathlib import Path
import numpy as np
from benchmarks.datasets import DatasetName, load_dataset
g = load_dataset(DatasetName.WN18RR, Path(os.environ.get("ANYBURL_DATA", "scripts/data")))
D = Path(os.environ["ANYBURL_JAVA_DIR"]) / "data"
rows = {s: [l.split("\t") for l in (D / f"{s}.txt").read_text().splitlines() if l] for s in ("train", "valid", "test")}
index = {}
for s in ("train", "valid", "test"):
    for x in [h for h, _, _ in rows[s]] + [t for _, _, t in rows[s]]:
        index.setdefault(int(x), len(index))
print(len(index), g.num_entities)
ours = set(zip(*g.train.edge_index.tolist(), g.train.edge_type.tolist()))
rel = g.relations
theirs = {(index[int(h)], index[int(t)], rel[r]) for h, r, t in rows["train"]}
print("train match", len(ours & theirs), len(ours), len(theirs))
