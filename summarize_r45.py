"""R45 summary: the expected-trace gain as a function of the strength of QRC's gradient correction ("dose").

Correction scale c: 0 = TD(lambda) (R42q runs), 0.1 / 0.3 / 0.5 (R45 runs), 1 = QRC (R42 runs).
Same protocol as summarize_r42.py: lambda and learning rate chosen on seeds 101-110, value error reported on 111-120.
For every task and c it prints the best base agent (no expected traces), the best agent with expected traces
(constant theta step, and theta step 1/visits), and the expected-trace gain paired over the test seeds
(negative = expected traces better; * = 95% interval excludes 0).
If the gain shrinks steadily as c grows, the gradient correction and the expected traces do the same job.

Usage (from stream-rep-rl):  python summarize_r45.py            (whole run)
                             python summarize_r45.py --early    (after ~1,024 episodes, the paper's measure)
                             python summarize_r45.py --figure   (also writes r45_dose.png)
Needs r42_cache.pkl and r42q_cache.pkl (from summarize_r42.py); R45 runs are read once and cached in r45_cache.pkl.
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
EARLY = "--early" in sys.argv
LEVELS = [(0.0, "R42q"), (0.1, "R45c010"), (0.3, "R45c030"), (0.5, "R45c050"), (1.0, "R42")]
TASKS = [("MultiChainPaperFeat-m8-n16", "shared features, 8 chains"), ("MultiChainPaperFeat-m32-n16", "shared features, 32 chains"),
         ("MultiChainPaperFeat-m128-n16", "shared features, 128 chains"), ("MultiChainPaper-m32-n4", "one-hot, 32 chains (control)")]
AGENTS = [("et", "ET const."), ("etcnt", "ET 1/visits")]
PAT = re.compile(r"multichain_env:(MultiChain\w+-m\d+-n\d+(?:-p[\d.]+)?)-v0__(R42q|R42|R45c\d+)_(qrc|etcnt|et)_lam([\d.]+)_lr([\d.]+)__(\d+)/")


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


cache = {}
for f in ("r42_cache.pkl", "r42q_cache.pkl"):
    if not os.path.exists(f):
        sys.exit(f"{f} not found: run  python summarize_r42.py {'R42q' if 'q' in f else ''}  first.")
    cache.update(pickle.load(open(f, "rb")))
own = pickle.load(open("r45_cache.pkl", "rb")) if os.path.exists("r45_cache.pkl") else {}
found = [f"logs/{e.name}/training_data.csv" for e in os.scandir("logs") if "__R45c" in e.name]
todo = [p for p in found if p not in own]
if todo:
    print(f"reading {len(todo)} new R45 runs ({len(found) - len(todo)} already cached) ...", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(16) as pool:
        for k, (p, r) in enumerate(zip(todo, pool.map(load, todo)), 1):
            if r is not None:
                own[p] = r
            if k % 2000 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", file=sys.stderr, flush=True)
    pickle.dump(own, open("r45_cache.pkl", "wb"))
cache.update(own)

wanted = {t for t, _ in TASKS}
err = defaultdict(lambda: defaultdict(dict))            # (task, prefix) -> (agent, lambda, lr) -> seed -> error
for p, (st, v) in cache.items():
    m = PAT.search(p)
    if not m or m.group(1) not in wanted:
        continue
    task, pre, ag, lam, lr, seed = m.groups()
    n = int(re.search(r"-n(\d+)", task).group(1))
    mask = ((st >= 0.8 * 1024 * (n + 2)) & (st <= 1.2 * 1024 * (n + 2))) if EARLY else (st >= 0)
    x = v[mask]
    err[(task, pre)][(ag, float(lam), float(lr))][int(seed)] = float(x.mean()) if (len(x) and np.all(np.isfinite(x))) else np.inf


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
    return best


def paired(e, q):
    common = [s for s in sorted(TEST) if s in e and s in q and np.isfinite(e[s]) and np.isfinite(q[s])]
    if len(common) < 2:
        return None
    d = np.array([e[s] - q[s] for s in common]); qm = np.mean([q[s] for s in common])
    h = (stats.t.ppf(0.975, len(d) - 1) if stats else 2.26) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(rel=100 * d.mean() / qm, lo=100 * (d.mean() - h) / qm, hi=100 * (d.mean() + h) / qm,
                sig=bool(d.mean() + h < 0 or d.mean() - h > 0), better=int((d < 0).sum()), n=len(d))


res = defaultdict(dict)
print(f"R45: expected-trace gain against the strength of QRC's gradient correction ({'after ~1,024 episodes' if EARLY else 'whole run'}; "
      "test seeds 111-120)\nc = 0 is TD(lambda) (R42q), c = 1 is QRC (R42). Negative % = expected traces better; * = significant.")
for task, name in TASKS:
    print(f"\n=== {name}   [{task}]")
    print(f"  {'c':>4}  {'runs':>6}  {'best base (no ET)':>24}  " + "  ".join(f"{n + ' vs base':>44}" for _, n in AGENTS))
    for c, pre in LEVELS:
        cells = err.get((task, pre))
        if not cells:
            print(f"  {c:>4g}  (no runs yet)")
            continue
        runs = sum(len(d) for d in cells.values())
        bq = choose(cells, "qrc")
        if not bq:
            print(f"  {c:>4g}  {runs:>6}  (base agent not finished)")
            continue
        qd = cells[("qrc", bq[1], bq[2])]
        res[task][c] = dict(base=mean_on(qd, TEST))
        line = f"  {c:>4g}  {runs:>6}  {mean_on(qd, TEST):.4f} (lam {bq[1]:g}, lr {bq[2]:g})".ljust(46)
        for ag, n in AGENTS:
            be = choose(cells, ag)
            cmp = paired(cells[(ag, be[1], be[2])], qd) if be else None
            res[task][c][ag] = cmp
            line += (f"  {mean_on(cells[(ag, be[1], be[2])], TEST):.4f} {cmp['rel']:+6.1f}%{'*' if cmp['sig'] else ' '} "
                     f"[{cmp['lo']:+6.1f}, {cmp['hi']:+6.1f}] {cmp['better']}/{cmp['n']}" if cmp else f"  {'-':>44}")
        print(line)

print("\nSUMMARY R45: expected-trace gain (%) at c = " + " / ".join(f"{c:g}" for c, _ in LEVELS))
for task, name in TASKS:
    for ag, n in AGENTS:
        row = [res[task].get(c, {}).get(ag) for c, _ in LEVELS]
        print(f"  {name:30s} {n:12s} " + " / ".join(f"{r['rel']:+.1f}{'*' if r['sig'] else ''}" if r else "-" for r in row))
for task, name in TASKS:
    row = [res[task].get(c, {}).get("base") for c, _ in LEVELS]
    print(f"  {name:30s} {'base error':12s} " + " / ".join(f"{r:.4f}" if r else "-" for r in row))

if "--figure" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#1f77b4", "#d62728", "#1baf7a", "#7f7f7f"]
    xs = np.arange(len(LEVELS))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2), sharey=True)
    for ax, (ag, n) in zip(axes, AGENTS):
        for (task, name), col in zip(TASKS, cols):
            r = [res[task].get(c, {}).get(ag) for c, _ in LEVELS]
            y = np.array([x["rel"] if x else np.nan for x in r]); lo = np.array([x["lo"] if x else np.nan for x in r])
            hi = np.array([x["hi"] if x else np.nan for x in r]); ok = np.isfinite(y)
            ax.errorbar(xs[ok], y[ok], yerr=[(y - lo)[ok], (hi - y)[ok]], color=col, lw=2, marker="o", ms=6, capsize=0,
                        ls="--" if "control" in name else "-", label=name)
        ax.axhline(0, color="#52514e", lw=1)
        ax.set_xticks(xs); ax.set_xticklabels([f"{c:g}" + (" (TD)" if c == 0 else " (QRC)" if c == 1 else "") for c, _ in LEVELS])
        ax.set_xlabel("strength of the gradient correction (c)"); ax.set_title(f"Expected-trace gain, {n}", loc="left", fontsize=11)
        ax.grid(alpha=.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("value error with ET vs without (%)\nbelow 0 = expected traces better")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("r45_dose.png", dpi=150)
    print("\nWrote r45_dose.png")
