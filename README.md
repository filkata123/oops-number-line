# Number-line dynamics via program search

Can an agent learn its own dynamics from short examples and predict correctly on longer ones?

## Problem

An agent starts at position 0 on the integer line.
Action `0` moves it left by 1; action `1` moves it right by 1.

The agent does not know this rule. It only sees samples `(z, y)`:
an action string `z` and the position `y` it ends at.

| z | y |
|---|---|
| `0110` | 0 |
| `1111` | 4 |

Training strings are all shorter than `n`. Test strings are longer.
Recurrent networks and reservoir computing fit the training data but do not extrapolate reliably.

## Approach

Search over small programs, shortest first, and return the first one that reproduces every training sample.
This is the search order of Levin search, the core of the Optimal Ordered Problem Solver (OOPS, Schmidhuber 2004).

Preferring short programs is the inductive bias.
The program that matches the true rule is short; programs that also fit the data but break on longer strings need extra parts, so they come later.

## Experiments

`n = 6`. Training: 20 strings of length 1–5. Testing: 2,000 strings of length 6–60.

**A. Search for the step rule `g(x, u)`**, applied once per action, starting at 0.
Building blocks: `x`, `u`, `0`, `1`, `2`, `+`, `−`, `×`, `if u == 0 then … else …`.

**B. Search for the whole mapping `F(z)`** from summary counts of the string:
`c1` = number of 1s, `c0` = number of 0s, `len` = length.
Compares training on mixed lengths with training on a single length (5),
and counts how many of all fitting programs extrapolate.

A and B both hand the searcher an assumption:
A assumes a state updated once per action, starting at 0;
B assumes only the counts matter, not the order.

**C. Search over the raw string, with neither assumption.**
Programs are written in a tiny stack language:

| Token | Meaning |
|---|---|
| `0`, `1` | push a constant |
| `+`, `−` | pop two values, push the result |
| `dup`, `swap` | copy / swap the top value |
| `for … end` | run the body once per action in `z` |
| `u` | push the current action (inside a loop) |

The answer is the top of the stack at the end.
The searcher must invent the start value, the state and the update itself.

**D. One language, fixed in advance, on several different dynamics.**
The languages in A–C were designed knowing the answer. D's is not:
it searches for a step rule `g(x, u)`, as the problem statement implies,
but its building blocks are simply common operations on integers and a binary action:
`x`, `u`, `0`–`3`, `+`, `−`, `×`, `mod`, `min`, `max`, `if u == 0 then … else …`.
The same language is then run on six dynamics, including one with no short rule:
a random transition table, which should not be found.
To keep the search fast, a program that behaves exactly like a shorter one is skipped.

**E. C's language plus distractors.**
D still assumes a step rule. E assumes nothing: it is C's raw-string language
with seven extra tokens that the answer does not need:
`2`, `3`, `×`, `mod`, `min`, `max` and `drop` (remove the top value).
Nothing is skipped; every valid program is tried, split across all CPU cores.

## Results

**A** finds `x + (u + (u − 1))`, i.e. `x + 2u − 1`, after 4,239 candidates (0.02 s).
Test accuracy: **100%**.

**B**

| Building blocks | Training lengths | First program found | Test accuracy | Fitting programs that extrapolate |
|---|---|---|---|---|
| `c1, c0, len, 0, 1, 2` | 1–5 | `c1 − c0` | 100% | 1019 of 1019 |
| `c1, c0, len, 0, 1, 2` | 5 only | `c1 − c0` | 100% | 1019 of 1027 |
| `c1, 0, 1, 2` | 1–5 | none | — | — |
| `c1, 0, 1, 2` | 5 only | `2·(c1 − 2) − 1` | 0% | 0 of 398 |

**C** finds `0 for 1 u u + − − end` after 1.6 million candidates (12 s).
In words: start at 0; for each action, subtract `1 − 2u`. That is again `x + 2u − 1`.
Test accuracy: **100%**. All 20 programs of that length that fit the training data extrapolate.

**D**

| Dynamics | Program found | Distinct programs tried | Test accuracy |
|---|---|---|---|
| walk (original) | `x + (u + (u − 1))` | 1,324 | 100% |
| +3 per action | `x + 3` | 11 | 100% |
| `2x + u` (order matters) | `x + (x + u)` | 70 | 100% |
| ring of 3 cells | `2 − ((u − x) mod 3)` | 8,322 | 100% |
| wall at 0 | `x + (u − min(x, 1 − u))` | 33,938 | 100% |
| random table, 5 states | none up to size 9 (also none up to 11) | 744,506 | — |

The programs are often written unexpectedly but are correct.
For example, the wall rule subtracts `min(x, 1)` on a left step, so the agent stops at 0.

**E** finds `0 for 1 2 u × − − end` after 200 million candidates
(about 5 minutes on 12 threads; 17 minutes to check every program of that length).
In words: start at 0; for each action, subtract `1 − 2u`. The same rule as C.
Test accuracy: **100%**. All 36 programs of that length that fit the training data extrapolate.

| Language | Candidates before the rule |
|---|---|
| C (9 tokens) | 1.6 million |
| E (16 tokens) | 200 million |

## Takeaways

1. **The right rule is found and extrapolates**, even when the searcher must discover the stepwise structure itself (C).
2. **Correct assumptions buy speed; generality costs it.** Giving the true structure (A) cuts the search from 1.6 million candidates to about 4,000. Adding distractors (E) raises it to 200 million, about 130 times more.
3. **Mixed training lengths remove ambiguity.** With one length, some fitting programs hard-code that length and fail on longer strings. With several, none do.
4. **The building blocks decide what can be learned.** Without `c0` or `len`, B cannot write the true mapping. The search then either finds nothing or a program that is right only for the training length.
5. **A general language, fixed in advance, still works** (D, E). D finds every rule that has a short form and nothing for the random table, rather than a program that fits only the training data. E finds the rule with neither structure nor hand-picked building blocks.

## What is being learned

Every learner has three parts. Here:

| Part | Program search | Neural network |
|---|---|---|
| What can be learned | programs in the language | weight settings of the architecture |
| What is preferred | shorter programs (explicit) | smooth functions near the starting weights (implicit) |
| How data picks one | first program that fits every sample | gradient descent on a loss |

The data rules programs out; the preference for short programs picks among the rest.
Data alone cannot guarantee extrapolation: a program that fits lengths below `n`
could still break at `n`. The preference for short programs is what avoids those.

### The language is the limit

The learner is bounded by its language in two ways:

1. **What can be written.** Without `c0` or `len`, B cannot express the rule at all.
2. **What is short enough to find.** Search time grows exponentially with program
   length: in C, each extra token multiplies the candidates by about 7.

A general-purpose (Turing-complete) language removes the first limit, but not the second.
By the invariance theorem, shortest-program lengths in any two such languages differ
by at most a constant: the size of an interpreter from one to the other.
In theory the choice of language barely matters; in practice that constant decides
whether a rule is found at all.

OOPS loosens the second limit by freezing each solved task as a new single-token
building block, so later problems that reuse it become short.

### How hard is a problem?

Its size is the length of the shortest program for the true dynamics in the
learner's language (its Kolmogorov complexity), not the string length or `n`.
That length sets both the search cost and the data needed.

- Complex behaviour can have a short rule, so it is easy to find.
- Arbitrary behaviour has no rule shorter than a lookup table, so nothing generalizes.

## Limitations

**Of the approach**

- **Cost grows exponentially with rule length.** C needed 1.6 million candidates
  for a 9-token rule; each extra token multiplies that by about 7. Realistic
  dynamics with longer rules quickly become unreachable by brute-force search.
- **Data must be exact.** A program is accepted only if it reproduces every sample.
  With noisy observations nothing fits, and the search would need a tolerance or
  an error-vs-length trade-off instead.
- **Real-valued constants are awkward.** A rule such as `x + 0.37u` must be built
  from tokens, which is long or impossible. Program search suits discrete rules;
  continuous parameters are better fitted numerically.
- **Extrapolation is a bet, not a guarantee.** The shortest fitting program is
  correct only if the true dynamics are simple. If the real system changed beyond
  length `n`, for example a wall at position 100, no learner could tell from
  shorter data.

**Of this demo**

- **A–C use languages chosen knowing the answer.** Each contains just the needed
  building blocks and little else. D and E address this, each only partly:
  D's benchmark is small and its program shape (a step rule applied from 0)
  comes from the problem statement; E assumes no shape but is run only on the original task.
- **It is a simplified OOPS.** Programs are tried shortest first. There is no
  runtime-based time sharing (Levin search proper) and no reuse of earlier
  solutions (the incremental part of OOPS).
- **Narrow evaluation.** One random seed, one `n` (6), 20 training samples. The
  check of all fitting programs in C uses 200 test strings, not 2,000.
- **No neural baseline here.** The claim that recurrent networks do not
  extrapolate comes from earlier experiments, not from code in this repo.

## Run

```
python oops_demo.py
```

Python 3 and NumPy (used only by D). Runs A–D in about a minute.

```
python oops_demo.py E
```

Runs E on all CPU cores: about 17 minutes on 12 threads.
