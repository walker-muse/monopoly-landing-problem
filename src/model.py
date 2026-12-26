#!/usr/bin/env python3
"""Exact per-throw Markov chain for Monopoly token movement.

State: (resting square 0..39 excluding 30, consecutive doubles this turn 0..2)
plus three in-jail attempt states. One transition is one throw of two dice,
with the landing square fully resolved (Chance, Community Chest, Go To Jail)
before the state is recorded. Cards are drawn with replacement in the main
model, following the standard Markovian simplification; src/verify.py runs a
deck-cycling simulation to measure what that simplification costs.
"""
import csv, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["Go","Mediterranean Avenue","Community Chest","Baltic Avenue","Income Tax",
"Reading Railroad","Oriental Avenue","Chance","Vermont Avenue","Connecticut Avenue",
"Just Visiting","St. Charles Place","Electric Company","States Avenue","Virginia Avenue",
"Pennsylvania Railroad","St. James Place","Community Chest","Tennessee Avenue",
"New York Avenue","Free Parking","Kentucky Avenue","Chance","Indiana Avenue",
"Illinois Avenue","B.\\&O. Railroad","Atlantic Avenue","Ventnor Avenue","Water Works",
"Marvin Gardens","Go To Jail","Pacific Avenue","North Carolina Avenue","Community Chest",
"Pennsylvania Avenue","Short Line","Chance","Park Place","Luxury Tax","Boardwalk"]
PLAIN = [n.replace("\\&", "&") for n in NAMES]
CH, CC = {7, 22, 36}, {2, 17, 33}
GROUPS = {"Brown (purple)": [1, 3], "Light blue": [6, 8, 9], "Pink (maroon)": [11, 13, 14],
          "Orange": [16, 18, 19], "Red": [21, 23, 24], "Yellow": [26, 27, 29],
          "Green": [31, 32, 34], "Dark blue": [37, 39], "Railroads": [5, 15, 25, 35],
          "Utilities": [12, 28]}
PURCHASABLE = sorted({i for g in GROUPS.values() for i in g})

def resolve(pos, cards=True, jail=True, illinois_card=True):
    """Distribution over resting square (or 'JAIL') after landing on pos."""
    if pos == 30 and jail:
        return {"JAIL": 1.0}
    if not cards:
        return {pos: 1.0}
    if pos in CH:
        out = {}
        def add(k, p): out[k] = out.get(k, 0.0) + p
        add(pos, 6/16)                                   # non-movement cards
        for dest in [0, 11, 5, 39]:
            add(dest, 1/16)
        add(24 if illinois_card else pos, 1/16)          # Advance to Illinois
        add(12 if pos == 7 else 28 if pos == 22 else 12, 1/16)   # nearest utility
        add({7: 15, 22: 25, 36: 5}[pos], 2/16)           # nearest railroad, two cards
        back = (pos - 3) % 40                            # go back three spaces
        if back in CC:                                   # Chance 36 -> Chest 33
            for k, p in resolve(back, cards, jail, illinois_card).items():
                add(k, p/16)
        else:
            add(back, 1/16)
        add("JAIL" if jail else pos, 1/16)
        return out
    if pos in CC:
        out = {pos: 14/16, 0: 1/16}
        k = "JAIL" if jail else pos
        out[k] = out.get(k, 0.0) + 1/16
        return out
    return {pos: 1.0}

def dice_probs(bias6=0.0):
    """Outcome probabilities for two dice; bias6 shifts mass onto sixes of die 1."""
    p1 = np.full(6, 1/6); p1[5] += bias6; p1[:5] -= bias6/5
    return [(a+1, b+1, p1[a]/6) for a in range(6) for b in range(6)]

def build(policy="short", cards=True, jail=True, illinois_card=True,
          three_doubles=True, bias6=0.0, p_pay=None, jail_exit_extra=False):
    """120-state per-throw transition matrix. policy: 'short' pays at once,
    'long' waits for doubles; p_pay in [0,1] mixes: at each jail attempt the
    player pays and rolls normally with probability p_pay."""
    if p_pay is None:
        p_pay = 1.0 if policy == "short" else 0.0
    N = 123  # 40 squares x 3 streaks = 120, plus 3 jail attempts;
    # square 30 states are unreachable unless the jail sink is ablated away
    P = np.zeros((N, N))
    idx = lambda pos, s: pos * 3 + s
    J = lambda att: 120 + att
    outcomes = dice_probs(bias6)

    def normal_roll(i, pos, streak):
        for d1, d2, pr in outcomes:
            dbl = d1 == d2
            if dbl and streak == 2 and three_doubles and jail:
                P[i, J(0)] += pr; continue
            land = (pos + d1 + d2) % 40
            for dest, q in resolve(land, cards, jail, illinois_card).items():
                if dest == "JAIL":
                    P[i, J(0)] += pr * q
                else:
                    ns = streak + 1 if dbl else 0
                    P[i, idx(dest, min(ns, 2) if three_doubles else (1 if dbl else 0))] += pr * q

    for pos in range(40):
        for s in range(3):
            normal_roll(idx(pos, s), pos, s)
    for att in range(3):
        i = J(att)
        if p_pay > 0:  # pay first, then an ordinary roll (doubles roll again)
            for d1, d2, pr0 in outcomes:
                pr = p_pay * pr0; dbl = d1 == d2
                land = (10 + d1 + d2) % 40
                for dest, q in resolve(land, cards, jail, illinois_card).items():
                    if dest == "JAIL":
                        P[i, J(0)] += pr * q
                    else:
                        P[i, idx(dest, 1 if dbl else 0)] += pr * q
        if p_pay < 1:  # wait for doubles; third failure pays and moves
            for d1, d2, pr0 in outcomes:
                pr = (1 - p_pay) * pr0; dbl = d1 == d2
                if dbl or att == 2:
                    land = (10 + d1 + d2) % 40
                    for dest, q in resolve(land, cards, jail, illinois_card).items():
                        if dest == "JAIL":
                            P[i, J(0)] += pr * q
                        else:
                            P[i, idx(dest, 1 if (dbl and jail_exit_extra) else 0)] += pr * q
                else:
                    P[i, J(att + 1)] += pr
    return P

def stationary(P):
    v = np.zeros(P.shape[0]); v[0] = 1.0
    for _ in range(100000):
        w = v @ P
        if np.max(np.abs(w - v)) < 1e-15:
            return w
        v = w
    raise RuntimeError("no convergence")

def square_probs(v):
    """Per-throw resting probability for squares 0..39 plus in-jail at 40."""
    out = np.zeros(41)
    for pos in range(40):
        out[pos] = v[pos*3:pos*3+3].sum()
    out[40] = v[120:].sum()
    return out

def turns_per_throw(v):
    """A throw starts a turn iff the prior state had streak 0 or was in jail."""
    a = v[120:].sum()
    for pos in range(40):
        a += v[pos * 3]
    return a

def analyse(**kw):
    P = build(**kw); v = stationary(P); sp = square_probs(v)
    return P, v, sp, turns_per_throw(v)

CHANCE_DECK = (["go", "illinois", "stcharles", "utility", "railroad", "railroad",
                "stay", "goojf", "back3", "jail", "stay", "stay", "reading",
                "boardwalk", "stay", "stay"])
CHEST_DECK = (["go"] + ["stay"] * 7 + ["goojf", "jail"] + ["stay"] * 6)

def simulate(policy, n=2_000_000, seed=20261226):
    """Independent token simulation with real cycling decks: cards go to the
    bottom after use and Get Out of Jail Free is held out of the deck. This
    measures the with-replacement simplification in the exact chain."""
    import random
    rng = random.Random(seed)
    decks = {"chance": CHANCE_DECK[:], "chest": CHEST_DECK[:]}
    for d in decks.values():
        rng.shuffle(d)
    held = []
    pos, streak, jail_att = 0, 0, None
    counts = np.zeros(41)
    def draw(kind, at):
        card = decks[kind].pop(0)
        if card == "goojf":
            held.append(kind); return at, False
        decks[kind].append(card)
        if card == "go": return 0, False
        if card == "jail": return 10, True
        if card == "illinois": return 24, False
        if card == "stcharles": return 11, False
        if card == "reading": return 5, False
        if card == "boardwalk": return 39, False
        if card == "utility":
            return (12 if at == 7 else 28 if at == 22 else 12), False
        if card == "railroad": return {7: 15, 22: 25, 36: 5}[at], False
        if card == "back3":
            back = (at - 3) % 40
            return draw("chest", back) if back in (2, 17, 33) else (back, False)
        return at, False
    def resolve_land(land):
        if land == 30: return 10, True
        if land in (7, 22, 36): return draw("chance", land)
        if land in (2, 17, 33): return draw("chest", land)
        return land, False
    for _ in range(n):
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        dbl = d1 == d2
        if jail_att is not None:
            if policy == "short":
                if held: decks[held.pop()].append("goojf")
                jail_att = None
                pos, jailed = resolve_land((10 + d1 + d2) % 40)
                if jailed: jail_att, streak, pos = 0, 0, 10
                else: streak = 1 if dbl else 0
            elif dbl or jail_att == 2:
                if jail_att == 2 and not dbl and held:
                    decks[held.pop()].append("goojf")
                jail_att = None
                pos, jailed = resolve_land((10 + d1 + d2) % 40)
                if jailed: jail_att, streak, pos = 0, 0, 10
                else: streak = 0
            else:
                jail_att += 1; pos = 10
            counts[40 if jail_att is not None else pos] += 1
            continue
        if dbl and streak == 2:
            jail_att, streak, pos = 0, 0, 10
            counts[40] += 1; continue
        pos, jailed = resolve_land((pos + d1 + d2) % 40)
        if jailed:
            jail_att, streak, pos = 0, 0, 10
            counts[40] += 1
        else:
            streak = streak + 1 if dbl else 0
            counts[pos] += 1
    return 100 * counts / n


def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    S = {}
    data = {}
    for pol in ["short", "long"]:
        P, v, sp, alpha = analyse(policy=pol)
        data[pol] = (P, v, sp, alpha)
        S[f"ill_{pol}_pct"] = 100 * sp[24]
        S[f"jail_{pol}_pct"] = 100 * sp[40]
        S[f"go_{pol}_pct"] = 100 * sp[0]
        S[f"ny_{pol}_pct"] = 100 * sp[19]
        S[f"bo_{pol}_pct"] = 100 * sp[25]
        S[f"med_{pol}_pct"] = 100 * sp[1]
        S[f"chance7_{pol}_pct"] = 100 * sp[7]
        S[f"rolls_per_turn_{pol}"] = 1 / alpha
        S[f"ill_per_turn_{pol}_pct"] = 100 * sp[24] / alpha
        S[f"orange_{pol}_pct"] = 100 * sp[GROUPS["Orange"]].sum()
        S[f"red_{pol}_pct"] = 100 * sp[GROUPS["Red"]].sum()
        S[f"rail_{pol}_pct"] = 100 * sp[GROUPS["Railroads"]].sum()
        S[f"orange_per_turn_{pol}_pct"] = 100 * sp[GROUPS["Orange"]].sum() / alpha
        S[f"recurrence_ill_{pol}"] = 1 / sp[24]
        top = max(PURCHASABLE, key=lambda i: sp[i])
        S[f"top_purchasable_{pol}"] = PLAIN[top]
        S[f"ill_gap_ny_{pol}_pp"] = 100 * (sp[24] - sp[19])
        S[f"ill_vs_uniform_{pol}"] = sp[24] / 0.025
    # end-of-turn occupancy: stationary mass on streak-0 / jail states, normalised
    for pol in ["short", "long"]:
        P, v, sp, alpha = data[pol]
        eot = np.zeros(41)
        for pos in range(40):
            eot[pos] = v[pos * 3]
        eot[40] = v[120:].sum()
        eot /= eot.sum()
        S[f"ill_eot_{pol}_pct"] = 100 * eot[24]
        S[f"jail_eot_{pol}_pct"] = 100 * eot[40]
    # ablations, short stay
    abl = {}
    for name, kw in [("dice_only", dict(cards=False, jail=False)),
                     ("no_cards", dict(cards=False)),
                     ("no_jail_sink", dict(jail=False)),
                     ("no_illinois_card", dict(illinois_card=False)),
                     ("no_three_doubles", dict(three_doubles=False)),
                     ("jail_exit_extra", dict(policy="long", jail_exit_extra=True))]:
        _, _, sp, _ = analyse(**kw)
        abl[name] = sp
        S[f"ill_{name}_pct"] = 100 * sp[24]
        S[f"top_{name}"] = PLAIN[max(PURCHASABLE, key=lambda i: sp[i])]
        S[f"top_{name}_pct"] = 100 * max(sp[i] for i in PURCHASABLE)
    # jail policy sweep
    sweep = []
    for p in np.linspace(0, 1, 21):
        _, _, sp, alpha = analyse(p_pay=float(p))
        sweep.append((p, 100*sp[24], 100*sp[40], 100*sp[19],
                      PLAIN[max(PURCHASABLE, key=lambda i: sp[i])]))
    S["ill_top_all_p"] = all(r[4] == "Illinois Avenue" for r in sweep)
    # biased die stress
    for b in [0.01, 0.02, 0.05]:
        _, _, sp, _ = analyse(bias6=b)
        S[f"ill_bias{int(b*100)}_pct"] = 100 * sp[24]
        S[f"top_bias{int(b*100)}"] = PLAIN[max(PURCHASABLE, key=lambda i: sp[i])]
    # convergence from Go, short stay: total variation to stationary
    P, v, sp, alpha = data["short"]
    x = np.zeros(123); x[0] = 1.0
    tv = []
    for k in range(1, 201):
        x = x @ P
        tv.append((k, 0.5 * np.abs(square_probs(x) - sp).sum()))
    for thresh in [0.05, 0.01, 0.001]:
        S[f"throws_tv_{thresh}"] = next(k for k, t in tv if t < thresh)
    eig = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    S["second_eigenvalue"] = float(eig[1])
    # finite horizon: probability Illinois is rested on at least once in n throws,
    # starting stationary, via substochastic matrix with Illinois states removed
    ill_states = [(24)*3 + s for s in range(3)]
    keep = [i for i in range(123) if i not in ill_states]
    Q = P[np.ix_(keep, keep)]
    start = v[keep] / v[keep].sum()
    cur = start.copy(); hit = {}
    for n in range(1, 201):
        cur = cur @ Q
        if n in (10, 20, 30, 50, 100, 200):
            hit[n] = 1 - cur.sum()
    for n, h in hit.items():
        S[f"hit_ill_{n}_pct"] = 100 * h
    S["expected_ill_100_throws"] = 100 * sp[24]
    # independent published values, not used anywhere above (reality check)
    S["collins_ill_short_pct"] = 3.1858
    S["collins_ill_long_pct"] = 2.9929
    S["collins_jail_short_pct"] = 3.9499
    S["collins_jail_long_pct"] = 9.4569
    S["midas_ill_per_turn_pct"] = 3.49
    S["midas_orange_per_turn_pct"] = 9.69
    S["diff_collins_ill_short_pp"] = S["ill_short_pct"] - S["collins_ill_short_pct"]
    S["diff_collins_ill_long_pp"] = S["ill_long_pct"] - S["collins_ill_long_pct"]
    S["diff_collins_jail_long_pp"] = S["jail_long_pct"] - S["collins_jail_long_pct"]
    S["diff_midas_ill_pp"] = S["ill_per_turn_long_pct"] - S["midas_ill_per_turn_pct"]
    for pol in ["short", "long"]:
        sim = simulate(pol)
        S[f"sim_ill_{pol}_pct"] = float(sim[24])
        S[f"sim_jail_{pol}_pct"] = float(sim[40])
        S[f"sim_diff_ill_{pol}_pp"] = float(sim[24] - S[f"ill_{pol}_pct"])
    S["sim_mc_sd_pp"] = 100 * (0.03 * 0.97 / 2_000_000) ** 0.5
    # write tables
    with open(os.path.join(ROOT, "results", "squares.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["square", "name", "short_pct_per_throw",
                                       "long_pct_per_throw", "long_pct_per_turn"])
        alpha_l = data["long"][3]
        for i in list(range(40)) + [40]:
            nm = PLAIN[i] if i < 40 else "In Jail"
            w.writerow([i, nm, f"{100*data['short'][2][i]:.4f}",
                        f"{100*data['long'][2][i]:.4f}",
                        f"{100*data['long'][2][i]/alpha_l:.4f}"])
    with open(os.path.join(ROOT, "results", "groups.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["group", "squares", "short_pct", "long_pct"])
        for g, idxs in GROUPS.items():
            w.writerow([g, len(idxs), f"{100*data['short'][2][idxs].sum():.4f}",
                        f"{100*data['long'][2][idxs].sum():.4f}"])
    with open(os.path.join(ROOT, "results", "ablations.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "illinois_pct", "top_purchasable", "top_pct"])
        w.writerow(["full_short", f"{S['ill_short_pct']:.4f}", "Illinois Avenue",
                    f"{S['ill_short_pct']:.4f}"])
        for name, sp in abl.items():
            w.writerow([name, f"{100*sp[24]:.4f}", S[f"top_{name}"], f"{S[f'top_{name}_pct']:.4f}"])
    with open(os.path.join(ROOT, "results", "policy_sweep.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["p_pay", "illinois_pct", "in_jail_pct",
                                       "new_york_pct", "top_purchasable"])
        for r in sweep:
            w.writerow([f"{r[0]:.2f}", f"{r[1]:.4f}", f"{r[2]:.4f}", f"{r[3]:.4f}", r[4]])
    with open(os.path.join(ROOT, "results", "convergence.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["throws", "tv_distance"])
        for k, t in tv:
            w.writerow([k, f"{t:.6f}"])
    with open(os.path.join(ROOT, "results", "squares_table.tex"), "w") as f:
        alpha_l = data["long"][3]
        f.write(r"\begin{tabular}{@{}rlccc@{}}\toprule" + "\n")
        f.write(r"\# & Square & Pay, per throw & Wait, per throw & Wait, per turn\\\midrule" + "\n")
        for i in list(range(40)) + [40]:
            nm = NAMES[i] if i < 40 else "In Jail"
            f.write(f"{i if i < 40 else '--'} & {nm} & "
                    f"{100*data['short'][2][i]:.2f} & {100*data['long'][2][i]:.2f} & "
                    f"{100*data['long'][2][i]/alpha_l:.2f}" + chr(92)*2 + "\n")
        f.write(r"\bottomrule\end{tabular}" + "\n")
    with open(os.path.join(ROOT, "results", "groups_table.tex"), "w") as f:
        f.write(r"\begin{tabular}{@{}lccc@{}}\toprule" + "\n")
        f.write(r"Group & Squares & Pay at once & Wait\\\midrule" + "\n")
        for g, idxs in GROUPS.items():
            f.write(f"{g} & {len(idxs)} & {100*data['short'][2][idxs].sum():.2f} & "
                    f"{100*data['long'][2][idxs].sum():.2f}" + chr(92)*2 + "\n")
        f.write(r"\bottomrule\end{tabular}" + "\n")
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(S, f, indent=1, default=float)
    # curated placeholders, preformatted strings
    def f2(x): return f"{x:.2f}"
    def f1(x): return f"{x:.1f}"
    PH = {
      "ill_short": f2(S["ill_short_pct"]), "ill_long": f2(S["ill_long_pct"]),
      "ill_short_head": f1(S["ill_short_pct"]), "ill_long_head": f1(S["ill_long_pct"]),
      "jail_short": f2(S["jail_short_pct"]), "jail_long": f2(S["jail_long_pct"]),
      "go_short": f2(S["go_short_pct"]), "ny_short": f2(S["ny_short_pct"]),
      "ny_long": f2(S["ny_long_pct"]), "bo_short": f2(S["bo_short_pct"]),
      "med_short": f2(S["med_short_pct"]), "chance7_short": f2(S["chance7_short_pct"]),
      "orange_short": f2(S["orange_short_pct"]), "red_short": f2(S["red_short_pct"]),
      "orange_long": f2(S["orange_long_pct"]), "red_long": f2(S["red_long_pct"]),
      "rail_short": f2(S["rail_short_pct"]), "rail_long": f2(S["rail_long_pct"]),
      "rolls_turn_short": f"{S['rolls_per_turn_short']:.3f}",
      "rolls_turn_long": f"{S['rolls_per_turn_long']:.3f}",
      "ill_turn_long": f2(S["ill_per_turn_long_pct"]),
      "ill_turn_short": f2(S["ill_per_turn_short_pct"]),
      "orange_turn_long": f2(S["orange_per_turn_long_pct"]),
      "recur_short": f1(S["recurrence_ill_short"]), "recur_long": f1(S["recurrence_ill_long"]),
      "gap_ny_short": f2(S["ill_gap_ny_short_pp"]), "gap_ny_long": f2(S["ill_gap_ny_long_pp"]),
      "ill_uniform": f2(S["ill_vs_uniform_short"]),
      "ill_eot_short": f2(S["ill_eot_short_pct"]), "jail_eot_long": f2(S["jail_eot_long_pct"]),
      "ill_dice_only": f2(S["ill_dice_only_pct"]), "ill_no_cards": f2(S["ill_no_cards_pct"]),
      "top_no_cards": S["top_no_cards"], "top_no_cards_pct": f2(S["top_no_cards_pct"]),
      "ill_no_jail": f2(S["ill_no_jail_sink_pct"]), "top_no_jail": S["top_no_jail_sink"],
      "top_no_jail_pct": f2(S["top_no_jail_sink_pct"]),
      "ill_no_card": f2(S["ill_no_illinois_card_pct"]),
      "top_no_card": S["top_no_illinois_card"], "top_no_card_pct": f2(S["top_no_illinois_card_pct"]),
      "ill_no_3dbl": f2(S["ill_no_three_doubles_pct"]),
      "ill_exit_extra": f2(S["ill_jail_exit_extra_pct"]),
      "ill_bias2": f2(S["ill_bias2_pct"]), "ill_bias5": f2(S["ill_bias5_pct"]),
      "top_bias5": S["top_bias5"],
      "tv5": str(S["throws_tv_0.05"]), "tv1": str(S["throws_tv_0.01"]),
      "tv01": str(S["throws_tv_0.001"]), "eig2": f"{S['second_eigenvalue']:.3f}",
      "hit10": f1(S["hit_ill_10_pct"]), "hit30": f1(S["hit_ill_30_pct"]),
      "hit100": f1(S["hit_ill_100_pct"]), "exp100": f1(S["expected_ill_100_throws"]),
      "coll_ill_s": f"{S['collins_ill_short_pct']:.4f}",
      "coll_ill_l": f"{S['collins_ill_long_pct']:.4f}",
      "coll_jail_l": f2(S["collins_jail_long_pct"]),
      "diff_ill_l": f"{abs(S['diff_collins_ill_long_pp']):.3f}",
      "diff_jail_l": f"{abs(S['diff_collins_jail_long_pp']):.2f}",
      "midas_ill": f2(S["midas_ill_per_turn_pct"]),
      "midas_orange": f2(S["midas_orange_per_turn_pct"]),
      "sim_ill_short": f2(S["sim_ill_short_pct"]),
      "sim_ill_long": f2(S["sim_ill_long_pct"]),
      "sim_diff_short": f"{abs(S['sim_diff_ill_short_pp']):.3f}",
      "sim_diff_long": f"{abs(S['sim_diff_ill_long_pp']):.3f}",
      "sim_sd": f"{S['sim_mc_sd_pp']:.3f}",
    }
    with open(os.path.join(ROOT, "results", "placeholders.json"), "w") as f:
        json.dump(PH, f, indent=1)
    print(json.dumps({k: S[k] for k in sorted(S)}, indent=1, default=str))

if __name__ == "__main__":
    main()
