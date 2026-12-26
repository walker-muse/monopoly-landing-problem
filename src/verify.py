#!/usr/bin/env python3
"""Checker pass. Recomputes the stationary distribution by direct linear
solve (the model uses power iteration), checks the transition matrix, and
runs an independent token simulation with real cycling decks, which the
exact chain approximates by drawing cards with replacement."""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build, stationary, square_probs, analyse, simulate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "results", "summary.json")))
fails = []
def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'} {name}: {got:.6g} vs {want:.6g} (tol {tol:g})")
    if not ok: fails.append(name)

for pol in ["short", "long"]:
    P = build(policy=pol)
    check(f"{pol} row sums", float(np.abs(P.sum(1) - 1).max()), 0.0, 1e-12)
    # direct solve: v(P - I) = 0, sum v = 1
    A = (P - np.eye(123)).T; A[-1] = 1.0
    b = np.zeros(123); b[-1] = 1.0
    v = np.linalg.solve(A, b)
    sp = square_probs(v)
    check(f"{pol} illinois direct solve", 100 * sp[24], S[f"ill_{pol}_pct"], 1e-8)
    check(f"{pol} jail direct solve", 100 * sp[40], S[f"jail_{pol}_pct"], 1e-8)
    check(f"{pol} square shares sum", float(sp.sum()), 1.0, 1e-12)
    check(f"{pol} go-to-jail resting", float(sp[30]), 0.0, 1e-15)

# reality check against published tables not used as inputs
check("published short-stay Illinois", S["ill_short_pct"], S["collins_ill_short_pct"], 0.001)
_, _, sp_extra, _ = analyse(policy="long", jail_exit_extra=True)
check("published long-stay Illinois under its exit convention",
      100 * sp_extra[24], S["collins_ill_long_pct"], 0.001)
check("published long-stay jail under its exit convention",
      100 * sp_extra[40], S["collins_jail_long_pct"], 0.001)
check("MIDAS per-turn Illinois", S["ill_per_turn_long_pct"], S["midas_ill_per_turn_pct"], 0.01)
check("MIDAS per-turn orange", S["orange_per_turn_long_pct"], S["midas_orange_per_turn_pct"], 0.01)
# headline arithmetic recomputed from the inputs table values
check("recurrence is reciprocal", S["recurrence_ill_short"], 100 / S["ill_short_pct"], 1e-9)
check("per-turn is per-throw times rolls per turn",
      S["ill_per_turn_long_pct"], S["ill_long_pct"] * S["rolls_per_turn_long"], 1e-9)

# --- independent simulation with cycling decks (no replacement) ---
for pol in ["short", "long"]:
    sim = simulate(pol)
    sd = 100 * np.sqrt(0.03 * 0.97 / 2_000_000)  # percentage points, approx
    print(f"deck-cycling simulation {pol}: Illinois {sim[24]:.3f}% "
          f"(exact {S[f'ill_{pol}_pct']:.3f}%), in jail {sim[40]:.3f}% "
          f"(exact {S[f'jail_{pol}_pct']:.3f}%), MC sd about {sd:.3f} pp")
    check(f"deck-cycling {pol} Illinois within 4 sd", sim[24], S[f"ill_{pol}_pct"], 4 * sd)
    check(f"deck-cycling {pol} jail within 5 sd", sim[40], S[f"jail_{pol}_pct"],
          5 * 100 * np.sqrt(0.1 * 0.9 / 2_000_000))

if fails:
    print("FAILURES:", fails); sys.exit(1)
print("all checks passed")
