# Number-line dynamics via program search

Can an agent learn its own dynamics from short examples and predict correctly on longer ones?

## Problem

An agent starts at position 0 on the integer line.
Action `0` moves it left by 1; action `1` moves it right by 1.
With position `x` and action `u`, the rule is `x ← x + 2u − 1`. We call it **the walk**.

The agent does not know this rule. It only sees samples `(z, y)`:
an action string `z` and the position `y` it ends at.

| z | y |
|---|---|
| `0110` | 0 |
| `1111` | 4 |

Training strings are all shorter than `n`. Test strings are longer.
Recurrent networks and reservoir computing fit the training data but do not extrapolate reliably (see experiment F).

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

**F. Neural baselines.** Two recurrent networks, trained by gradient descent on
every string of length 1–5 (62 strings, more than the search gets):
- a GRU with 32 hidden units, a standard choice;
- an additive RNN, `h ← h + w·u + b` from 0, with only `w` and `b` to learn.
Both use the same test strings; predictions are rounded to the nearest integer.
Both are also trained on `2x + u` (from D's benchmark), a rule the additive RNN cannot express.

**G. Incremental OOPS.** A–F solve every task independently. OOPS solves a sequence of tasks,
and freezes each solution as a new token that later programs can call.
G uses E's language on four tasks, in order:

| Task | Target | Frozen as |
|---|---|---|
| count right steps | number of 1s | `rights` |
| count left steps | number of 0s | `lefts` |
| walk (original) | final position | `walk` |
| `2x + u` | unrelated to the others | `twox` |

Calling a frozen token pushes the value its program computes for the current string.
Each task is also solved from scratch, with E's language alone, for comparison.

**H. Self-invented tasks.** In G we chose the tasks. In H the agent invents them,
in the spirit of PowerPlay (Schmidhuber, 2011). It first sees only action strings
(all 62 of length 1–5), never a position. Each round, it searches E's language plus
its skills so far, shortest first, for a new skill: a program that tells apart two
strings that all its current skills treat as identical. That program is frozen as a
token. After 7 rounds the walk task is given, with positions, and solved with the
invented skills.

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

**F** (test accuracy by string length; ranges over 3 random seeds)

| Dynamics | Network | Train (1–5) | 6–10 | 11–20 | 21–40 | 41–60 |
|---|---|---|---|---|---|---|
| walk, `x + 2u − 1` | GRU | 100% | 99–100% | 82–86% | 52–56% | 34–37% |
| walk, `x + 2u − 1` | additive RNN | 100% | 100% | 100% | 100% | 100% |
| `2x + u` | GRU | 100% | 17–18% | 0% | 0% | 0% |
| `2x + u` | additive RNN | 5% | 0% | 0% | 0% | 0% |

On the walk, the GRU fits the training data and degrades steadily on longer strings.
The additive RNN learns `w = 2.0000`, `b = −1.0000` and is exact at every length.

On `2x + u`, the GRU again fits the training data, then fails almost immediately.
The additive RNN cannot even fit the training data: no `w` and `b` produce doubling.
Program search finds `2x + u` exactly (see D and G).

**G**

| Task | Program found | With frozen tokens | From scratch | Test accuracy |
|---|---|---|---|---|
| count right steps | `0 for u + end` | 10,397 | 10,397 | 100% |
| count left steps | `0 for 1 u − + end` | 2.5 million | 1.4 million | 100% |
| walk (original) | `rights lefts −` | **604** | **200 million** | 100% |
| `2x + u` | `0 for 2 × u + end` | 6.8 million | 1.4 million | 100% |

With the earlier tasks solved, the walk becomes a 3-token program.
Solving the whole sequence up to the walk costs 2.5 million candidates in total,
80 times fewer than the walk alone from scratch.
Frozen tokens that do not help make the search slower: up to 5 times for `2x + u`.

**H**

| Skill | Program | What it computes | Candidates |
|---|---|---|---|
| `s1` | `for u end` | last action | 305 |
| `s2` | `0 1 for swap end` | 1 if the length is even, else 0 | 8,653 |
| `s3` | `0 for 1 + end` | length | 21,622 |
| `s4` | `0 for u + end` | number of right steps | 29,951 |
| `s5` | `0 for u end swap` | second-to-last action | 40,332 |
| `s6` | `0 for u swap − end` | alternating sum, `x ← u − x` | 0.9 million |
| `s7` | `0 for u swap mod end` | `x ← u mod x`, no simple meaning | 1.3 million |

Given the walk task, the search finds `2 s4 × s3 −` (2 × right steps − length)
after 285,000 candidates. Test accuracy: **100%**.
Including the 2.3 million candidates spent inventing skills,
that is 78 times fewer than the walk from scratch (see E).

Later skills become obscure and expensive. In a longer run, round 8
(third-to-last action) took 20 million candidates, and round 9 did not finish within 2 hours.

## Takeaways

1. **The right rule is found and extrapolates**, even when the searcher must discover the stepwise structure itself (see C).
2. **Correct assumptions buy speed; generality costs it.** Giving the true structure (see A) cuts the search from 1.6 million candidates to about 4,000. Adding distractors (see E) raises it to 200 million, about 130 times more.
3. **Mixed training lengths remove ambiguity.** With one length, some fitting programs hard-code that length and fail on longer strings. With several, none do.
4. **The building blocks decide what can be learned.** Without `c0` or `len`, B cannot write the true mapping. The search then either finds nothing or a program that is right only for the training length.
5. **A general language, fixed in advance, still works** (see D and E). D finds every rule that has a short form and nothing for the random table, rather than a program that fits only the training data. E finds the rule with neither structure nor hand-picked building blocks.
6. **Neural networks are not the problem; their bias is** (see F). Many functions fit lengths 1–5 exactly and disagree on longer strings, so extrapolation is decided by the learner's assumptions, not by how well it fits. The GRU fits every training string, but nothing in it favours "repeat the same update forever", and its bounded hidden state limits how far it can count. The additive RNN can only express rules of that kind, so it extrapolates exactly. That narrow bias cuts both ways: it cannot express a rule like `2x + u` (binary counting), whatever `w` and `b` are, and fails even on the training data.
7. **Reuse turns a hard problem into an easy one** (see G). Solutions to simpler tasks become building blocks, and the walk drops from 200 million candidates to 604. The language grows with experience, but extra tokens slow down the tasks they do not help.
8. **Useful skills can emerge without a teacher** (see H). Asked only for the simplest skill it does not have yet, the agent invented length and number of right steps within 4 rounds: the two ingredients of the walk. Inventing skills this way gets expensive quickly, and most later skills are not useful.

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

A neural network also has to choose, but its preference is implicit: gradient descent
stops at the first weights that fit the data, usually ones close to where training started.
The training samples only fix the network's outputs on strings of length 1–5.
On longer strings, its outputs are whatever those weights happen to produce,
and nothing favours the true rule (see F).

### The language is the limit

The learner is bounded by its language in two ways:

1. **What can be written.** Without `c0` or `len`, B cannot express the rule at all.
2. **What is short enough to find.** Search time grows exponentially with program
   length: in C, each extra token multiplies the candidates by about 7.
   Adding seven unneeded tokens to C's language made the same rule 130 times
   more expensive to find (see E).

The same holds for neural networks: the architecture is their language.
The additive RNN cannot express `2x + u`, just as B cannot express the walk without `c0` (see F).

A general-purpose (Turing-complete) language removes the first limit, but not the second.
By the invariance theorem, shortest-program lengths in any two such languages differ
by at most a constant: the size of an interpreter from one to the other.
In theory the choice of language barely matters; in practice that constant decides
whether a rule is found at all.

OOPS loosens the second limit by freezing each solved task as a new single-token
building block, so later problems that reuse it become short (see G).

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
- **It is a simplified OOPS.** Programs are tried shortest first, without
  runtime-based time sharing (Levin search proper). In G and H, frozen programs can only
  be called for their value, not to modify the stack.
- **G's tasks were chosen by us, and they carry a hint.** "Count right steps" and
  "count left steps" are the same decomposition that B's `c1` and `c0` give.
  The search found how to combine them, but not the decomposition itself.
  As in OOPS, the task sequence comes from outside. H tests whether a useful
  decomposition can emerge without us.
- **H's notion of a new skill was chosen by us.** "Tells apart strings that current
  skills treat the same" is one reasonable criterion. A first attempt ("not computable
  by any 3-token program") invented only arithmetic variants of earlier skills.
  H also runs for only 7 rounds, because later rounds become very expensive.
- **Narrow evaluation.** One random seed for the data, one `n` (6), 20 training
  samples. The check of all fitting programs in C and E uses 200 test strings, not 2,000.
- **One neural architecture.** F tests a single standard network (GRU) with one
  set of training settings, not a sweep.

## Run

```
python oops_demo.py
```

Python 3 and NumPy (used only by D). Runs A–D in about a minute.

```
python oops_demo.py E
```

Runs E on all CPU cores: about 17 minutes on 12 threads.

```
python neural_baseline.py
python incremental_oops.py
```

F needs PyTorch and takes about 2.5 minutes on a CPU.
G uses all CPU cores and takes about 6 minutes, mostly the walk from scratch.

```
python powerplay.py
```

H uses all CPU cores and takes about 6 minutes.
