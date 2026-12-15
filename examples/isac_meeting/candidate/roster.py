"""Select a complete 200 MHz proposal using only estimates and previous receipts."""
from time import perf_counter_ns

import numpy as np


def rank_roster(options, past, bands, risks, dual, current):
    """Return a stable shortlist. No channel truth, road identifiers or clocks are inputs."""
    q = options[:, 1:]
    if (options.ndim != 2 or options.shape[1] != 9 or not 0 <= current < len(q)
            or not 2 <= len(past) <= 11 or past.shape != (len(bands), 8)
            or risks.shape != (len(q), 2) or dual.shape != (len(q),)
            or not all(np.isfinite(a).all() for a in (options, past, bands, risks, dual))
            or (q < 0).any() or (past < 0).any() or not np.isin(bands, [50, 100, 200]).all()
            or (dual < 0).any() or (dual > 8).any() or (risks < 0).any()):
        raise ValueError("invalid proposal or past receipt")
    protected = q[current] >= 1.5
    omitted = q[current] == 0
    proposed = q >= 1.55
    extra = proposed & omitted
    ok = extra.any(1) & (proposed | ~protected).all(1)
    ok &= q.sum(1) >= q[current].sum()
    # The original four-horizon weighted risk table uses millionths.
    # Allow a small per-tenant change only if the combined cost does not rise.
    ok &= (risks <= risks[current] + 1000).all(1)
    ok &= risks.sum(1) <= risks[current].sum()
    if len(past) >= 3:
        for g, target in enumerate((1440., 1920.)):
            history = past[-3:, g::2].sum()
            windows = history + 200 * q[:, g::2].sum(1)
            ok &= windows >= min(target, windows[current])
    ids = np.flatnonzero(ok)
    missed = past < 1.5 * bands[:, None]
    # Priority for a missed last receipt, then accumulated recent shortfalls.
    debt = 1 + missed[-4:].sum(0) + 4 * missed[-1].astype(int)
    gains = extra[ids] @ debt
    return ids[np.lexsort((ids, -options[ids, 0], dual[ids], -gains))]


def Worker(args):
    from admission.available import safety
    from shared_delivery.cost import Worker as Guarded, COPY_NS, ALLOWANCE_NS

    worker = Guarded(args)
    worker.roster_log = np.zeros(5, dtype="<i8")
    if not args.get("protect_roster"):
        return worker
    select = worker.evaluator

    def protect(options, past, cell, depth):
        result = select(options, past, cell, depth)
        if cell % 3 != 2:
            return result
        i = int(result[1])
        k = len(past)
        log = worker.roster_log
        log[:] = i + 1, i + 1, 0, 0, 0
        if not (options[i, 1:] == 0).any():
            return result
        codes = worker.candidates[:, 0, 272:304].reshape(-1, 8, 4)
        active = (codes > 0).sum(2)
        if (active > 2).any() or not np.array_equal(active > 0, options[:, 1:] > 0):
            raise ArithmeticError("proposal and array codes disagree")
        dual = (active == 2).sum(1)
        risk = safety(worker.previous.data, options, past, cell)[2]
        order = rank_roster(options, past, worker.bands[:k], risk, dual, i)
        log[2] = len(order)
        for j in order:
            elapsed = perf_counter_ns() - worker.start_ns
            log[3:] = dual[j], elapsed
            if elapsed + int(dual[j]) * COPY_NS <= ALLOWANCE_NS:
                result[1] = j
                result[5:] = risk[j]
                log[1] = j + 1
                break
        return result

    worker.evaluator = protect
    return worker
