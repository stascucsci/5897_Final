import inspect, ast
import contextlib
import sys
import time
import os
import joblib
import matplotlib.pyplot as plt

cache = joblib.Memory("out.nosync/joblib_cache", verbose=0).cache

@contextlib.contextmanager
def print_time(label=None):
    file = os.path.basename(inspect.stack()[2].filename)
    line = inspect.stack()[2].lineno
    start = time.time()
    yield
    print(f"""[{file}:{line}]{f" {label}" if label else ""} {time.time()-start}s""")


def autoEnum():
    line = inspect.stack()[1].code_context[0]
    return ast.parse(line.strip()).body[0].targets[0].id

def savefig(name):
    plt.savefig(f'out.nosync/{name}.svg', bbox_inches='tight')
    plt.savefig(f'out.nosync/{name}.png', bbox_inches='tight', dpi=200)


import pickle
from functools import wraps
from typing import Callable, Self
from dataclasses import dataclass
import numpy as np

cache_dir = "out/scache"
def scache(f:Callable):
    os.makedirs(cache_dir, exist_ok=True)
    src_path = f"{cache_dir}/{f.__name__}_scache_src.py"
    def check_src(write=False):
        src = inspect.getsource(f)
        if not os.path.exists(src_path):
            if write:
                with open(src_path, "w") as fp:
                    fp.write(src)
        else:
            with open(src_path, "r") as fp:
                if fp.read() != src:
                    print(f"WARNING: scache for {f.__name__} src does not match", file=sys.stderr)
    def get_run_files():
        if not os.path.exists(cache_dir): return []
        return [f"{cache_dir}/{p}" for p in os.listdir(cache_dir) if p.startswith(f"{f.__name__}_scache_run_")]
    def save_run():
        print(f"Running scache for {f.__name__}")
        check_src()
        ret = f()
        id = len(get_run_files())
        with open(f"{cache_dir}/{f.__name__}_scache_run_{id}.pkl", "wb") as fp:
            pickle.dump(ret, fp)
        check_src(write=True)
        return ret
    def clear():
        for p in get_run_files(): os.remove(p)
        if os.path.exists(src_path): os.remove(src_path)
    def get(n=999999999):
        check_src()
        if fs := get_run_files()[:n]:
            data = [pickle.load(open(f, "rb")) for f in fs]
            if len(data) > 1:
                return np.average(data, axis=0)
            return data[0]
        else:
            return save_run()
    @wraps(f)
    def w():
        return get()
    w.run = save_run
    w.clear = clear
    w.n_runs = lambda: len(get_run_files())
    w.n = get
    return w

@dataclass
class _T:
    v: tuple

    def __add__(self, o:Self):
        return _T(tuple(a+b for a,b in zip(self.v, o.v)))

    def __truediv__(self, o:float):
        return _T(tuple(a/o for a in self.v))

    def __getitem__(self, item):
        return self.v[item]

    def __repr__(self):
        return repr(self.v)

def T(*args):
    if len(args) == 1 and isinstance(args[0], tuple):
        return _T(args[0])
    else:
        return _T(tuple(args))