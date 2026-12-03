"""R46 summary: expected traces with shared random codes, on top of QRC and on top of TD(lambda), 3 new codes per size.

For every code (code seed 1-3), reward p and code size D: each agent's lambda and learning rate are chosen on seeds
101-110, and the value error is reported on seeds 111-120. Then for each (p, D) the three codes are pooled:
    gain = (error with ET - error of the best base agent) / (mean error of the best base agent of that code), per test seed,
    pooled over 3 codes x 10 seeds = 30 pairs, mean with a 95% t-interval (* = excludes 0), and how many codes had a
    significant gain / loss on their own.
Also: plain QRC (no ET) against TD(lambda) WITH expected traces (the R42q question, now on random codes).
Negative % = the first agent has the lower value error.

Usage (from stream-rep-rl):  python summarize_r46.py          (whole run)
                             python summarize_r46.py --early  (after ~1,024 episodes)
                             python summarize_r46.py --late   (last 20% of the run)
"""
import os, pickle, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
try:
    from scipy import stats
except ImportError:
    stats = None

TOTAL = 120000
TUNE, TEST = set(range(101, 111)), set(range(111, 121))
WINDOW = "early" if "--early" in sys.argv else ("late" if "--late" in sys.argv else "whole")
PAT = re.compile(r"multichain_env:MultiChainCodeS(\d)-m32-n4-p([\d.]+)-D(\d+)-k\d+-v0__(R46q|R46)_(qrc|etcnt|et)_lam([\d.]+)_lr([\d.]+)__(\d+)/")
BASES = [("R46q", "TD(λ)"), ("R46", "QRC")]
AGENTS = [("et", "ET const."), ("etcnt", "ET 1/visits")]


def load(p):
    try:
        with open(p) as f:
            lines = f.read().splitlines()
        head = lines[0].split(","); i, j = head.index("global_step"), head.index("value_rmse")
        rows = [ln.split(",") for ln in lines[1:] if ln]
        st = np.array([float(r[i]) for r in rows], dtype=np.float32)
        v = np.array([float(r[j]) if r[j] not in ("", "None") else np.nan for r in rows], dtype=np.float32)
        return (st, v) if len(st) and st[-1] >= 0.99 * TOTAL else None
    except (OSError, ValueError, IndexError):
        return None


cache = pickle.load(open("r46_cache.pkl", "rb")) if os.path.exists("r46_cache.pkl") else {}
found = {}
for e in os.scandir("logs"):
    p = f"logs/{e.name}/training_data.csv"
    m = PAT.search(p)
    if m:
        found[p] = m
todo = [p for p in found if p not in cache]
if todo:
    print(f"reading {len(todo)} new runs ({len(found) - len(todo)} already cached) ...", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(16) as pool:
        for k, (p, r) in enumerate(zip(todo, pool.map(load, todo)), 1):
            if r is not None:
                cache[p] = r
            if k % 2000 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", file=sys.stderr, flush=True)
            if k % 20000 == 0 or k == len(todo):
                pickle.dump(cache, open("r46_cache.pkl", "wb"))

err = defaultdict(lambda: defaultdict(dict))        # (code, p, D, prefix) -> (agent, lambda, lr) -> seed -> error
for p, m in found.items():
    if p not in cache:
        continue
    st, v = cache[p]
    cs, P, D, pre, ag, lam, lr, seed = m.groups()
    mask = {"early": (st >= 0.8 * 6144) & (st <= 1.2 * 6144), "whole": st >= 0, "late": st >= 0.8 * TOTAL}[WINDOW]
    x = v[mask]
    err[(int(cs), P, int(D), pre)][(ag, float(lam), float(lr))][int(seed)] = (
        float(x.mean()) if (len(x) and np.all(np.isfinite(x))) else np.inf)


def mean_on(d, seeds):
    x = [d[s] for s in seeds if s in d]
    return float(np.mean(x)) if len(x) >= max(2, len(seeds) // 2) else None


def choose(cells, agent):
    best = None
    for (ag, lam, lr), d in cells.items():
        if ag == agent:
            mu = mean_on(d, TUNE)
            if mu is not None and np.isfinite(mu) and (best is None or mu < best[0]):
                best = (mu, lam, lr)
    return cells[(agent, best[1], best[2])] if best else None


def rel_pairs(a, b):
    """Per-seed (a - b) / mean(b) on the test seeds, and whether this code alone is significant (sign)."""
    s = [x for x in sorted(TEST) if x in a and x in b and np.isfinite(a[x]) and np.isfinite(b[x])]
    if len(s) < 2:
        return [], 0
    bm = np.mean([b[x] for x in s]); d = np.array([(a[x] - b[x]) / bm for x in s])
    h = (stats.t.ppf(0.975, len(d) - 1) if stats else 2.26) * d.std(ddof=1) / np.sqrt(len(d))
    return list(d), (-1 if d.mean() + h < 0 else 1 if d.mean() - h > 0 else 0)


def pooled(items):
    """items: list of (per-seed relative differences, code significance)."""
    d = np.array([x for r, _ in items for x in r])
    if len(d) < 2:
        return "-"
    h = (stats.t.ppf(0.975, len(d) - 1) if stats else 2.05) * d.std(ddof=1) / np.sqrt(len(d))
    sig = "*" if (d.mean() + h < 0 or d.mean() - h > 0) else " "
    codes = f"codes better/worse {sum(1 for _, s in items if s < 0)}/{sum(1 for _, s in items if s > 0)} of {len(items)}"
    return f"{100 * d.mean():+6.1f}%{sig} [{100 * (d.mean() - h):+6.1f}, {100 * (d.mean() + h):+6.1f}]  {codes}  (n={len(d)})"


groups = sorted({(k[1], k[2]) for k in err}, key=lambda t: (t[0], -t[1]))
runs = sum(len(d) for c in err.values() for d in c.values())
print(f"R46 ({WINDOW} window): {runs} finished runs of 107,520. Negative % = first agent has the lower value error; "
      "* = 95% interval excludes 0.")
print("ET agents are compared with the best agent of their OWN base (no ET); last line compares plain QRC with TD(λ) + ET.")
summary = []
for P, D in groups:
    print(f"\n=== reward p={P}, code D={D}   (3 codes x 10 test seeds)")
    best = {}
    for pre, bname in BASES:
        for cs in (1, 2, 3):
            cells = err.get((cs, P, D, pre))
            if cells:
                best[(pre, cs)] = {ag: choose(cells, ag) for ag in ("qrc", "et", "etcnt")}
        errs = [mean_on(best[(pre, cs)]["qrc"], TEST) for cs in (1, 2, 3) if best.get((pre, cs), {}).get("qrc")]
        print(f"  {bname:6s} best base error (mean of codes): {np.mean(errs):.4f}" if errs else f"  {bname:6s} (no runs yet)")
        for ag, aname in AGENTS:
            items = [rel_pairs(best[(pre, cs)][ag], best[(pre, cs)]["qrc"]) for cs in (1, 2, 3)
                     if best.get((pre, cs), {}).get(ag) and best[(pre, cs)].get("qrc")]
            line = pooled(items)
            print(f"  {bname:6s} + {aname:11s} vs {bname:6s}: {line}")
            summary.append((P, D, f"{bname} + {aname} vs {bname}", line))
    for ag, aname in AGENTS:
        items = [rel_pairs(best[("R46", cs)]["qrc"], best[("R46q", cs)][ag]) for cs in (1, 2, 3)
                 if best.get(("R46", cs), {}).get("qrc") and best.get(("R46q", cs), {}).get(ag)]
        line = pooled(items)
        print(f"  plain QRC vs TD(λ) + {aname:11s}: {line}")
        summary.append((P, D, f"plain QRC vs TD(λ) + {aname}", line))

print(f"\nSUMMARY R46 ({WINDOW} window)")
for P, D, what, line in summary:
    print(f"  p={P} D={D:<3d} {what:34s} {line}")
