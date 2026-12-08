"""Experiment H: PowerPlay-style self-invented tasks. See README.md.

Phase 1 sees only unlabelled action strings. Each round, the agent invents the
simplest new skill: the shortest program that tells apart two strings which all
its current skills treat as identical. The skill is frozen as a new token.
Phase 2 gives the walk task (with positions) and searches with the invented skills.
"""

import sys
import time
from itertools import product
from multiprocessing import Pool

from oops_demo import (E_TOKENS, TEST, TRAIN_MIXED, accuracy, enumerate_stack_programs,
                       parallel_search, parse, run_stack_program, set_frozen,
                       stack_prefixes, true_position)

# Unlabelled action strings: phase 1 never sees a position.
PROBE = [z for length in range(1, 6) for z in product([0, 1], repeat=length)]


def behaviour(program):
    """The program's output on every probe string, or None if it fails on one."""
    block = parse(program)
    values = []
    for z in PROBE:
        v = run_stack_program(block, z)
        if v is None:
            return None
        values.append(v)
    return tuple(values)


def adds_information(b, library_behaviours):
    """True if b tells apart two strings that every current skill treats the same."""
    seen = {}
    for i, value in enumerate(b):
        key = tuple(lib[i] for lib in library_behaviours)
        if seen.setdefault(key, value) != value:
            return True
    return False


_worker_library = None


def invent_worker(job):
    global _worker_library
    length, prefix, tokens, library, library_behaviours = job
    if library != _worker_library:          # keep cached skill values between jobs
        set_frozen(library)
        _worker_library = library
    count = 0
    for program in enumerate_stack_programs(length, tokens, prefix):
        count += 1
        b = behaviour(program)
        if b is not None and adds_information(b, library_behaviours):
            return count, (program, b)
    return count, None


def invent(pool, tokens, library, library_behaviours, max_length=9):
    """Shortest program that adds information, searched on all cores in order."""
    tried = 0
    for length in range(1, max_length + 1):
        jobs = [(length, p, tokens, library, library_behaviours)
                for p in stack_prefixes(min(3, length), tokens)]
        for count, hit in pool.imap(invent_worker, jobs):
            tried += count
            if hit:
                return hit[0], hit[1], tried
    return None, None, tried


def main(rounds):
    print(f"Phase 1: invent skills from {len(PROBE)} unlabelled strings (length 1-5)")
    library, behaviours = {}, []
    start = time.perf_counter()
    with Pool() as pool:
        for r in range(1, rounds + 1):
            set_frozen(library)
            program, b, tried = invent(pool, E_TOKENS + list(library), library, behaviours)
            if program is None:
                print("  no new skill up to the length limit")
                break
            name = f"s{r}"
            library[name] = program
            behaviours.append(b)
            print(f"  {name}: {' '.join(program):24s} {tried:>11,} candidates "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)

    print("\nPhase 2: the walk task, with and without the invented skills")
    train = [(z, true_position(z)) for z, _ in TRAIN_MIXED]
    tried, fitting = parallel_search(E_TOKENS + list(library), train, library,
                                     stop_at_first=True)
    index, program = fitting[0]
    set_frozen(library)
    block = parse(program)
    acc = accuracy(lambda z: run_stack_program(block, z), TEST)
    print(f"  with skills:  {' '.join(program)}   after {index:,} candidates; "
          f"test accuracy {acc:.1%}")
    print("  from scratch: 200,530,819 candidates (experiment E)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
