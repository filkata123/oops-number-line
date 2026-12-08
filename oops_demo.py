"""Levin/OOPS-style program search for the number-line agent. See README.md."""

import random
import time
from itertools import product

import numpy as np

random.seed(0)

N = 6                 # training strings have length < N
N_TRAIN = 20          # number of training samples
N_TEST = 2000         # number of test samples
TEST_MAX_LEN = 10 * N


# ---------------------------------------------------------------- data

def true_position(z):
    x = 0
    for u in z:
        x = x + 1 if u == 1 else x - 1
    return x


def random_string(length):
    return tuple(random.randint(0, 1) for _ in range(length))


def make_data(count, lengths):
    data = []
    for _ in range(count):
        z = random_string(random.choice(lengths))
        data.append((z, true_position(z)))
    return data


TRAIN_MIXED = make_data(N_TRAIN, range(1, N))
TRAIN_FIXED = make_data(N_TRAIN, [N - 1])
TEST = make_data(N_TEST, range(N, TEST_MAX_LEN + 1))


# ---------------------------------------------------------------- DSL machinery

def enumerate_by_size(terminals, binary_ops, max_size):
    """Yield (size, expr) for every expression, smallest first.
    Binary trees only, so sizes are 1, 3, 5, ..."""
    by_size = {1: [(t,) for t in terminals]}
    for e in by_size[1]:
        yield 1, e
    for size in range(3, max_size + 1, 2):
        level = []
        for left_size in range(1, size - 1, 2):
            right_size = size - 1 - left_size
            for op in binary_ops:
                for a, b in product(by_size[left_size], by_size[right_size]):
                    e = (op, a, b)
                    level.append(e)
                    yield size, e
        by_size[size] = level


def show(e):
    if len(e) == 1:
        return str(e[0])
    op, a, b = e
    if op == "ifu":
        return f"(if u==0 then {show(a)} else {show(b)})"
    if op in ("min", "max"):
        return f"{op}({show(a)}, {show(b)})"
    return f"({show(a)} {op} {show(b)})"


def evaluate(e, env):
    if len(e) == 1:
        t = e[0]
        return env[t] if isinstance(t, str) else t
    op, a, b = e
    if op == "ifu":
        return evaluate(a, env) if env["u"] == 0 else evaluate(b, env)
    va, vb = evaluate(a, env), evaluate(b, env)
    if op == "+":
        return va + vb
    if op == "-":
        return va - vb
    return va * vb


# ---------------------------------------------------------------- experiment A

def rollout(g, z):
    x = 0
    for u in z:
        x = evaluate(g, {"x": x, "u": u})
        if abs(x) > 10**6:          # cut off runaway programs
            return None
    return x


def fits(predict, data):
    return all(predict(z) == y for z, y in data)


def accuracy(predict, data):
    return sum(predict(z) == y for z, y in data) / len(data)


def experiment_a():
    print("=" * 72)
    print("A. Search for the step function g(x, u), rolled out from x0 = 0")
    print(f"   DSL: terminals x, u, 0, 1, 2   ops +, -, *, if-u")
    print(f"   train: {N_TRAIN} strings, lengths 1..{N - 1}")
    print(f"   test:  {N_TEST} strings, lengths {N}..{TEST_MAX_LEN}")
    print("=" * 72)
    start = time.perf_counter()
    tried = 0
    for size, g in enumerate_by_size(["x", "u", 0, 1, 2],
                                     ["+", "-", "*", "ifu"], 9):
        tried += 1
        if fits(lambda z: rollout(g, z), TRAIN_MIXED):
            elapsed = time.perf_counter() - start
            acc = accuracy(lambda z: rollout(g, z), TEST)
            print(f"   found after {tried:,} candidates ({elapsed:.2f} s), size {size}")
            print(f"   g(x, u) = {show(g)}")
            print(f"   test accuracy on longer strings: {acc:.1%}")
            # show a few long examples
            for z, y in sorted(TEST, key=lambda s: -len(s[0]))[:3]:
                print(f"     len {len(z):2d}: true {y:+d}, predicted {rollout(g, z):+d}")
            return
    print("   no program found within the size bound")


# ---------------------------------------------------------------- experiment B

def features(z):
    c1 = sum(z)
    return {"c1": c1, "c0": len(z) - c1, "len": len(z)}


def experiment_b(train, label, terminals, max_size):
    print(f"\n   training on {label}")
    tried = 0
    first = None
    consistent = []
    for size, e in enumerate_by_size(terminals, ["+", "-", "*"], max_size):
        tried += 1
        predict = lambda z, e=e: evaluate(e, features(z))
        if fits(predict, train):
            consistent.append((size, e, accuracy(predict, TEST)))
            if first is None:
                first = (tried, size, e)
    if first is None:
        print("     no consistent program up to size", max_size)
        return
    tried_first, size, e = first
    first_acc = consistent[0][2]
    print(f"     first consistent program (candidate #{tried_first:,}, size {size}): "
          f"{show(e)}  -> test accuracy {first_acc:.1%}")
    good = sum(acc == 1.0 for _, _, acc in consistent)
    print(f"     all consistent programs up to size {max_size}: {len(consistent)}, "
          f"of which {good} extrapolate perfectly, {len(consistent) - good} fail")
    bad = [(s, e, a) for s, e, a in consistent if a < 1.0][:3]
    for s, e, a in bad:
        print(f"       e.g. size {s}: {show(e)}  -> test accuracy {a:.1%}")


def experiment_b_all():
    print("\n" + "=" * 72)
    print("B. Search for the whole mapping F(z) from string features")
    print("=" * 72)

    print("\n B1. DSL: terminals c1, c0, len, 0, 1, 2   ops +, -, *")
    t = ["c1", "c0", "len", 0, 1, 2]
    experiment_b(TRAIN_MIXED, f"mixed lengths 1..{N - 1}", t, 7)
    experiment_b(TRAIN_FIXED, f"fixed length {N - 1}", t, 7)

    print("\n B2. DSL without c0 and len: terminals c1, 0, 1, 2   ops +, -, *")
    t = ["c1", 0, 1, 2]
    experiment_b(TRAIN_MIXED, f"mixed lengths 1..{N - 1}", t, 9)
    experiment_b(TRAIN_FIXED, f"fixed length {N - 1}", t, 9)


# ---------------------------------------------------------------- experiment C
#
# A tiny stack language over the raw string. Nothing about the answer's shape
# is given: no start value, no state, no counts. Tokens:
#   0 1        push a constant
#   + -        pop two values, push the result
#   dup swap   copy / swap the top of the stack
#   for … end  run the body once per action in z
#   u          push the current action (only inside a loop)
# The program's answer is the top of the stack when it finishes.

C_TOKENS = ["0", "1", "u", "dup", "swap", "+", "-", "for", "end"]

# Used by experiment E (C plus distractors); listed here so execute() knows them.
CONSTANTS = {"0": 0, "1": 1, "2": 2, "3": 3}
BINARY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "mod": lambda a, b: a if b == 0 else a % b,
    "min": min,
    "max": max,
}
# Used by incremental_oops.py and powerplay.py: name -> parsed program. Each frozen
# program is a token that pushes the value that program computes for the current
# string. Values are cached per (name, string); set them with set_frozen().
FROZEN = {}
_frozen_cache = {}


def set_frozen(frozen):
    """frozen: name -> token list."""
    FROZEN.clear()
    FROZEN.update({name: parse(p) for name, p in frozen.items()})
    _frozen_cache.clear()


def frozen_value(t, z):
    key = (t, z)
    if key not in _frozen_cache:
        _frozen_cache[key] = run_stack_program(FROZEN[t], z)
    return _frozen_cache[key]


class Fail(Exception):
    pass


def next_state(state, t):
    """Static check of one token. State: (stack depth, open loops, loop just opened).
    Returns the new state, or None if the token is not allowed here."""
    depth, open_loops, just_opened = state
    if (t in CONSTANTS or t in FROZEN or (t == "u" and open_loops)
            or (t == "dup" and depth >= 1)):
        return depth + 1, open_loops, False
    if (t in BINARY and depth >= 2) or (t == "drop" and depth >= 1):
        return depth - 1, open_loops, False
    if t == "swap" and depth >= 2:
        return depth, open_loops, False
    if t == "for":
        return depth, open_loops + 1, True
    if t == "end" and open_loops and not just_opened:
        return depth, open_loops - 1, False
    return None


def enumerate_stack_programs(length, tokens=C_TOKENS, prefix=()):
    """All syntactically valid token sequences of the given length that start with
    prefix, in a fixed order. Pruning: no stack underflow (loop bodies counted once),
    u only inside a loop, no empty loops, all loops closed, a value left at the end."""
    state = (0, 0, False)
    for t in prefix:
        state = next_state(state, t)
        if state is None:
            return

    def extend(program, state):
        remaining = length - len(program)
        if remaining == 0:
            if state[1] == 0 and state[0] >= 1:
                yield program
            return
        if remaining < state[1]:
            return
        for t in tokens:
            nxt = next_state(state, t)
            if nxt is not None:
                yield from extend(program + [t], nxt)
    yield from extend(list(prefix), state)


def parse(tokens):
    """Turn a flat token list into nested blocks: for … end becomes ("for", body)."""
    stack = [[]]
    for t in tokens:
        if t == "for":
            stack.append([])
        elif t == "end":
            body = stack.pop()
            stack[-1].append(("for", body))
        else:
            stack[-1].append(t)
    return stack[0]


def execute(block, z, stack, u):
    for t in block:
        if isinstance(t, tuple):
            for action in z:
                execute(t[1], z, stack, action)
        elif t in CONSTANTS:
            stack.append(CONSTANTS[t])
        elif t in FROZEN:
            value = frozen_value(t, z)
            if value is None:
                raise Fail
            stack.append(value)
        elif t == "u":
            stack.append(u)
        elif t == "dup":
            if not stack:
                raise Fail
            stack.append(stack[-1])
        elif t == "drop":
            if not stack:
                raise Fail
            stack.pop()
        else:
            if len(stack) < 2:
                raise Fail
            b, a = stack.pop(), stack.pop()
            if t == "swap":
                stack += [b, a]
            else:
                r = BINARY[t](a, b)
                if abs(r) > 10**30:     # runaway value; 2x + u reaches 2**60
                    raise Fail
                stack.append(r)


def run_stack_program(block, z):
    stack = []
    try:
        execute(block, z, stack, None)
    except Fail:
        return None
    return stack[-1] if stack else None


def experiment_c(max_length=10):
    print("\n" + "=" * 72)
    print("C. Search over raw strings in a tiny stack language")
    print("   tokens: 0 1 + - dup swap for ... end u   (no start value, state or counts given)")
    print(f"   train: {N_TRAIN} strings, lengths 1..{N - 1}")
    print("=" * 72)
    start = time.perf_counter()
    tried = 0
    for length in range(1, max_length + 1):
        consistent = []
        for tokens in enumerate_stack_programs(length):
            tried += 1
            block = parse(tokens)
            if fits(lambda z: run_stack_program(block, z), TRAIN_MIXED):
                if not consistent:
                    elapsed = time.perf_counter() - start
                    acc = accuracy(lambda z: run_stack_program(block, z), TEST)
                    print(f"   found after {tried:,} candidates ({elapsed:.1f} s), "
                          f"length {length} tokens")
                    print(f"   program: {' '.join(tokens)}")
                    print(f"   test accuracy on longer strings: {acc:.1%}")
                consistent.append(block)
        if consistent:
            # Census: every program of this length that fits the training data.
            sample = TEST[:200]
            good = sum(accuracy(lambda z, b=b: run_stack_program(b, z), sample) == 1.0
                       for b in consistent)
            print(f"   all {len(consistent)} fitting programs of length {length}: "
                  f"{good} extrapolate perfectly, {len(consistent) - good} fail "
                  f"(checked on {len(sample)} test strings)")
            print(f"   candidates checked in total: {tried:,} "
                  f"({time.perf_counter() - start:.1f} s)")
            return
    print(f"   no program found up to length {max_length}")


# ---------------------------------------------------------------- experiment D
#
# One broad language, fixed before looking at any task, run on a benchmark of
# different dynamics. The program shape (a step rule g(x, u) applied from 0)
# comes from the problem statement; the building blocks come from the types
# (integers and a binary action), not from any answer.
#
# To keep the search fast, programs that behave identically to a shorter one
# are skipped. Behaviour is compared on all (x, u) with -40 <= x <= 40.

D_TERMINALS = ["x", "u", 0, 1, 2, 3]
D_OPS = ["+", "-", "*", "mod", "min", "max", "ifu"]
D_MAX_SIZE = 9
PROBE = 40
CLIP = 10**6

_rt = random.Random(1)
RANDOM_TABLE = [[_rt.randrange(5) for _ in range(5)] for _ in range(2)]

D_TASKS = {
    "walk (original)":        lambda x, u: x + 2 * u - 1,
    "+3 per action":          lambda x, u: x + 3,
    "2x + u (order matters)": lambda x, u: 2 * x + u,
    "ring of 3 cells":        lambda x, u: (x + 2 * u - 1) % 3,
    "wall at 0":              lambda x, u: max(0, x + 2 * u - 1),
    "random table, 5 states": lambda x, u: RANDOM_TABLE[u][x],
}


def apply_op(op, a, b):
    """Shared semantics for the exact evaluator (ints) and the search (arrays).
    a mod 0 is defined as a. For arrays, b is a pair (values, u)."""
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "min":
        return np.minimum(a, b) if isinstance(a, np.ndarray) else min(a, b)
    if op == "max":
        return np.maximum(a, b) if isinstance(a, np.ndarray) else max(a, b)
    if op == "mod":
        if isinstance(a, np.ndarray):
            return np.where(b == 0, a, np.mod(a, np.where(b == 0, 1, b)))
        return a if b == 0 else a % b
    raise ValueError(op)


def d_evaluate(e, x, u):
    if len(e) == 1:
        t = e[0]
        return x if t == "x" else u if t == "u" else t
    op, a, b = e
    if op == "ifu":
        return d_evaluate(a if u == 0 else b, x, u)
    return apply_op(op, d_evaluate(a, x, u), d_evaluate(b, x, u))


def step_rollout(step, z):
    x = 0
    for u in z:
        x = step(x, u)
        if abs(x) > 10**30:
            return None
    return x


def experiment_d():
    print("\n" + "=" * 72)
    print("D. One fixed, broad language on a benchmark of different dynamics")
    print("   step rule g(x, u) applied from 0")
    print(f"   terminals: x, u, 0, 1, 2, 3   ops: {', '.join(D_OPS)}")
    print(f"   programs up to size {D_MAX_SIZE}; train/test strings as in A")
    print("=" * 72)
    start = time.perf_counter()

    # Columns: every (x, u) with -PROBE <= x <= PROBE.
    xs = np.repeat(np.arange(-PROBE, PROBE + 1), 2)
    us = np.tile([0, 1], 2 * PROBE + 1)
    fingerprint_weights = np.random.default_rng(0).integers(-2**62, 2**62, xs.size)

    train_z = [z for z, _ in TRAIN_MIXED]
    lengths = np.array([len(z) for z in train_z])
    actions = np.zeros((len(train_z), lengths.max()), dtype=np.int64)
    for i, z in enumerate(train_z):
        actions[i, :len(z)] = z
    names = list(D_TASKS)
    targets = np.array([[step_rollout(D_TASKS[t], z) for z in train_z] for t in names])

    def fits_per_task(tables):
        """Roll out every candidate on every training string at once."""
        rows = np.arange(len(tables))[:, None]
        x = np.zeros((len(tables), len(train_z)), dtype=np.int64)
        ok = np.ones(len(tables), dtype=bool)
        for t in range(actions.shape[1]):
            active = lengths > t
            ok &= ~(active & ((x < -PROBE) | (x > PROBE))).any(1)
            idx = (np.clip(x, -PROBE, PROBE) + PROBE) * 2 + actions[:, t]
            x = np.where(active, tables[rows, idx], x)
        return ok[:, None] & (x[:, None, :] == targets[None]).all(2)

    levels = {1: (np.array([xs if t == "x" else us if t == "u" else np.full(xs.size, t)
                            for t in D_TERMINALS]),
                  [(t,) for t in D_TERMINALS])}
    seen = set()
    found = {}
    distinct = 0

    def process(vals, trees_of):
        """Drop already-seen behaviours, check the rest against every task."""
        nonlocal distinct
        fp = (vals * fingerprint_weights).sum(1)
        _, first = np.unique(fp, return_index=True)
        first.sort()
        keep = np.array([k for k in first if int(fp[k]) not in seen], dtype=np.int64)
        seen.update(int(f) for f in fp[keep])
        new = vals[keep]
        fits = fits_per_task(new)
        for ti, name in enumerate(names):
            hits = np.flatnonzero(fits[:, ti])
            if name not in found and hits.size:
                j = hits[0]
                found[name] = (trees_of(keep[j]), distinct + j + 1)
        distinct += len(new)
        return new, keep

    process(levels[1][0].astype(np.int64), lambda k: levels[1][1][k])
    for size in range(3, D_MAX_SIZE + 1, 2):
        level_vals, level_trees = [], []
        for left_size in range(1, size - 1, 2):
            L_vals, L_trees = levels[left_size]
            R_vals, R_trees = levels[size - 1 - left_size]
            chunk = max(1, 200_000 // len(R_vals))
            for op in D_OPS:
                for lo in range(0, len(L_vals), chunk):
                    A = L_vals[lo:lo + chunk, None, :].astype(np.int64)
                    B = R_vals[None, :, :].astype(np.int64)
                    if op == "ifu":
                        vals = np.where(us == 0, A, B)
                    else:
                        vals = apply_op(op, A, B)
                    vals = np.clip(vals, -CLIP, CLIP).reshape(-1, xs.size)
                    n_right = len(R_vals)
                    tree = lambda k, lo=lo, op=op, Lt=L_trees, Rt=R_trees, n=n_right: \
                        (op, Lt[lo + k // n], Rt[k % n])
                    new, keep = process(vals, tree)
                    if size < D_MAX_SIZE:
                        level_vals.append(new.astype(np.int32))
                        level_trees.extend(tree(k) for k in keep)
        if size < D_MAX_SIZE:
            levels[size] = (np.concatenate(level_vals), level_trees)
        print(f"   size {size}: {distinct:,} distinct behaviours so far "
              f"({time.perf_counter() - start:.0f} s)")

    print()
    for name in names:
        print(f"   {name}")
        if name not in found:
            print(f"     no program up to size {D_MAX_SIZE} fits the training data")
            continue
        tree, n_distinct = found[name]
        g = lambda x, u, tree=tree: d_evaluate(tree, x, u)
        acc = accuracy(lambda z: step_rollout(g, z),
                       [(z, step_rollout(D_TASKS[name], z)) for z, _ in TEST])
        print(f"     g(x, u) = {show(tree)}")
        print(f"     found after {n_distinct:,} distinct behaviours; "
              f"test accuracy {acc:.1%}")


# ---------------------------------------------------------------- experiment E
#
# C's raw-string language plus distractors: no structure and no hand-picked
# building blocks. Same search as C, split across all CPU cores: each worker
# takes the programs that start with one 3-token prefix. Prefixes are handed
# out and collected in order, so candidate counts match a single-core search.

E_TOKENS = ["0", "1", "2", "3", "u", "dup", "swap", "drop",
            "+", "-", "*", "mod", "min", "max", "for", "end"]


def stack_prefixes(k, tokens):
    def extend(program, state):
        if len(program) == k:
            yield tuple(program)
            return
        for t in tokens:
            nxt = next_state(state, t)
            if nxt is not None:
                yield from extend(program + [t], nxt)
    yield from extend([], (0, 0, False))


def search_worker(job):
    length, prefix, tokens, frozen, train = job
    set_frozen(frozen)
    count, hits = 0, []
    for program in enumerate_stack_programs(length, tokens, prefix):
        count += 1
        block = parse(program)
        if fits(lambda z: run_stack_program(block, z), train):
            hits.append((count, program))
    return count, hits


def parallel_search(tokens, train, frozen=None, max_length=10,
                    stop_at_first=False, progress=False):
    """Shortest-first search on all cores. Returns (candidates tried, fitting programs
    of the shortest length as (candidate index, tokens)); stops at the first fit if
    stop_at_first, otherwise finishes that length."""
    from multiprocessing import Pool
    frozen = frozen or {}
    set_frozen(frozen)
    train = sorted(train, key=lambda s: len(s[0]))      # fail fast on short strings
    start = time.perf_counter()
    tried = 0
    with Pool() as pool:
        for length in range(1, max_length + 1):
            jobs = [(length, p, tokens, frozen, train)
                    for p in stack_prefixes(min(3, length), tokens)]
            fitting = []
            for count, hits in pool.imap(search_worker, jobs):
                fitting += [(tried + i, program) for i, program in hits]
                tried += count
                if stop_at_first and fitting:
                    return tried, fitting
            if progress:
                print(f"   length {length}: {tried:,} candidates so far "
                      f"({time.perf_counter() - start:.0f} s)", flush=True)
            if fitting:
                return tried, fitting
    return tried, []


def experiment_e(max_length=10):
    from multiprocessing import cpu_count
    print("\n" + "=" * 72)
    print("E. Raw-string stack language plus distractors")
    print(f"   tokens: {' '.join(E_TOKENS)}")
    print(f"   train: {N_TRAIN} strings, lengths 1..{N - 1}; {cpu_count()} processes")
    print("=" * 72)
    _, fitting = parallel_search(E_TOKENS, TRAIN_MIXED, max_length=max_length,
                                 progress=True)
    if not fitting:
        print(f"   no program found up to length {max_length}")
        return
    index, tokens = fitting[0]
    block = parse(tokens)
    acc = accuracy(lambda z: run_stack_program(block, z), TEST)
    print(f"   found after {index:,} candidates, length {len(tokens)} tokens")
    print(f"   program: {' '.join(tokens)}")
    print(f"   test accuracy on longer strings: {acc:.1%}")
    sample = TEST[:200]
    good = sum(accuracy(lambda z, b=parse(t): run_stack_program(b, z), sample) == 1.0
               for _, t in fitting)
    print(f"   all {len(fitting)} fitting programs of length {len(tokens)}: "
          f"{good} extrapolate perfectly, {len(fitting) - good} fail "
          f"(checked on {len(sample)} test strings)")
    for _, t in fitting[:5]:
        print(f"     {' '.join(t)}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["E"]:
        experiment_e()      # slow: tens of minutes on all cores
    else:
        experiment_a()
        experiment_b_all()
        experiment_c()
        experiment_d()
