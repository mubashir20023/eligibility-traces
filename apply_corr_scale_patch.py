"""R45 patch: --corr_scale for algorithms/qrc.py and algorithms/qrc-et-algo3.py   (run once from stream-rep-rl; safe to run again).

QRC's Q update is   delta * trace   +   gradient-correction terms (which use the h network).
--corr_scale c multiplies only the gradient-correction terms:
    c = 1  (default) : QRC, unchanged for every existing run
    c = 0            : the Q update is delta * trace, the same as --q_lambda (TD(lambda) on the multi-chain)
    0 < c < 1        : a weaker correction, used by R45 to test whether the expected-trace gain shrinks as the correction grows.
"""
import sys

FILES = {
    "algorithms/qrc.py": "grad_q_trace_t",
    "algorithms/qrc-et-algo3.py": "grad_q_trace_for_update",
}
OPTION_OLD = '''    q_lambda: bool = False
    """Online Watkins Q(lambda): drop the gradient-correction terms (Q update = delta * trace)."""
'''
OPTION_NEW = OPTION_OLD + '''    corr_scale: float = 1.0
    """R45: scale of QRC's gradient-correction terms (1 = QRC, 0 = delta * trace only, as --q_lambda)."""
'''
for path, trace in FILES.items():
    src = open(path).read()
    if "corr_scale" in src:
        print(f"{path}: already patched (--corr_scale)")
        continue
    update_old = f'''    if config.q_lambda:  # online Watkins Q(lambda): no gradient correction
        q_update = tree.scale(td_error, {trace})
'''
    update_new = f'''    if config.corr_scale != 1.0 and config.gradient_correction:  # R45: scale only the gradient-correction terms
        _base = tree.scale(td_error, {trace})
        q_update = tree.add(_base, tree.scale(config.corr_scale, tree.add(q_update, tree.neg(_base))))
''' + update_old
    for old in (OPTION_OLD, update_old):
        if src.count(old) != 1:
            sys.exit(f"PATCH FAILED in {path}: expected exactly one match for:\n{old}\nNothing was changed in this file.")
    src = src.replace(OPTION_OLD, OPTION_NEW).replace(update_old, update_new)
    open(path, "w").write(src)
    print(f"{path}: patched (--corr_scale)")
