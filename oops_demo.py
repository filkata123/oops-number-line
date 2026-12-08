"""Levin/OOPS-style program search for the number-line agent. See README.md."""

import random
import time
from itertools import product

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


class Fail(Exception):
    pass


def enumerate_stack_programs(length):
    """All syntactically valid token sequences of the given length, in a fixed order.
    Pruning: no stack underflow (loop bodies counted once), u only inside a loop,
    no empty loops, all loops closed, at least one value left at the end."""
    def extend(prefix, depth, open_loops, just_opened):
        remaining = length - len(prefix)
        if remaining == 0:
            if open_loops == 0 and depth >= 1:
                yield prefix
            return
        if remaining < open_loops:
            return
        for t in C_TOKENS:
            if t in ("0", "1"):
                nxt = (depth + 1, open_loops, False)
            elif t == "u":
                if open_loops == 0:
                    continue
                nxt = (depth + 1, open_loops, False)
            elif t == "dup":
                if depth < 1:
                    continue
                nxt = (depth + 1, open_loops, False)
            elif t in ("swap", "+", "-"):
                if depth < 2:
                    continue
                nxt = (depth - (t != "swap"), open_loops, False)
            elif t == "for":
                nxt = (depth, open_loops + 1, True)
            else:  # end
                if open_loops == 0 or just_opened:
                    continue
                nxt = (depth, open_loops - 1, False)
            yield from extend(prefix + [t], *nxt)
    yield from extend([], 0, 0, False)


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
        elif t == "0":
            stack.append(0)
        elif t == "1":
            stack.append(1)
        elif t == "u":
            stack.append(u)
        elif t == "dup":
            if not stack:
                raise Fail
            stack.append(stack[-1])
        else:
            if len(stack) < 2:
                raise Fail
            b, a = stack.pop(), stack.pop()
            if t == "swap":
                stack += [b, a]
            else:
                r = a + b if t == "+" else a - b
                if abs(r) > 10**9:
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


if __name__ == "__main__":
    experiment_a()
    experiment_b_all()
    experiment_c()
