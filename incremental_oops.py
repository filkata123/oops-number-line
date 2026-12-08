"""Experiment G: the incremental part of OOPS. See README.md.

Tasks are solved in order with E's language. Each solution is frozen as a new
token that later programs can call. Every task is also solved from scratch
(E's language alone) to measure what the frozen tokens save.
"""

import time

from oops_demo import (E_TOKENS, FROZEN, TEST, TRAIN_MIXED, accuracy, parallel_search,
                       parse, run_stack_program, true_position)


def double_then_add(z):
    x = 0
    for u in z:
        x = 2 * x + u
    return x


# (task, name of the frozen token its solution becomes, target y for a string z)
TASKS = [
    ("count right steps",      "rights", lambda z: sum(z)),
    ("count left steps",       "lefts",  lambda z: len(z) - sum(z)),
    ("walk (original)",        "walk",   true_position),
    ("2x + u (order matters)", "twox",   double_then_add),
]


def solve(tokens, frozen, target):
    train = [(z, target(z)) for z, _ in TRAIN_MIXED]
    start = time.perf_counter()
    _, fitting = parallel_search(tokens, train, frozen, stop_at_first=True)
    return fitting[0], time.perf_counter() - start


def main():
    frozen = {}
    for task, name, target in TASKS:
        (n_scratch, _), t_scratch = solve(E_TOKENS, {}, target)
        (n_incr, program), t_incr = solve(E_TOKENS + list(frozen), frozen, target)

        FROZEN.clear()
        FROZEN.update({k: parse(p) for k, p in frozen.items()})
        block = parse(program)
        acc = accuracy(lambda z: run_stack_program(block, z),
                       [(z, target(z)) for z, _ in TEST])

        print(f"{task}")
        print(f"  program:     {' '.join(program)}")
        print(f"  with frozen: {n_incr:>13,} candidates ({t_incr:.0f} s)")
        print(f"  from scratch:{n_scratch:>13,} candidates ({t_scratch:.0f} s)")
        print(f"  test accuracy: {acc:.1%}; frozen as token '{name}'\n", flush=True)
        frozen[name] = program


if __name__ == "__main__":
    main()
