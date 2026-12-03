"""Files written by the runs.

base run     <name>.pkl          one policy on one task: for every initial state the executed actions, every query
                                 (step, chunk), the privileged state and a snapshot before every step
start file   <cell>/<phase>_i<NN>.pkl.gz
                                 all branches of the breaking measure from one start of one initial state
cell         a folder per (policy, task): <policy>_t<task>

These are pickles of numpy arrays and plain containers, written and read on the machine that runs the measures.
Do not load pickles from sources you do not trust; the released result files are CSV, JSON and NPZ.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle


def save_pickle(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def load_base(path):
    with open(path, "rb") as f:
        base = pickle.load(f)
    if "policy" not in base and "model" in base:  # files written by earlier versions of this code
        base["policy"] = base["model"]
    return base


def save_json(path, obj, **kw):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def start_path(cell_dir, phase, init):
    return os.path.join(cell_dir, "%s_i%02d.pkl.gz" % (phase, int(init)))


def save_start(path, obj):
    tmp = path + ".tmp"
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def load_start(path):
    with gzip.open(path, "rb") as f:
        d = pickle.load(f)
    meta = d["meta"]
    if "policy" not in meta and "model" in meta:
        meta["policy"] = meta["model"]
    return d


def cell_name(policy, task):
    return "%s_t%d" % (policy, int(task))


def parse_ints(text):
    """"0-9,12" -> [0, 1, ..., 9, 12]"""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def code_version():
    """Hash of the package's source, stored with every result file."""
    root = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for folder, _, names in sorted(os.walk(root)):
        for name in sorted(names):
            if name.endswith(".py"):
                with open(os.path.join(folder, name), "rb") as f:
                    h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]
