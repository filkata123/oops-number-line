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

## Takeaways

1. **The right rule is found and extrapolates.** Searching for the step rule needs no hand-made features.
2. **Mixed training lengths remove ambiguity.** With one length, some fitting programs hard-code that length and fail on longer strings. With several, none do.
3. **The building blocks decide what can be learned.** Without `c0` or `len`, the true mapping cannot be written. The search then either finds nothing or a program that is right only for the training length.

## Run

```
python oops_demo.py
```

Python 3, standard library only. Takes about 20 seconds; experiment A alone takes well under a second.
