# The Monopoly Landing Problem

Which square does the token actually visit?

Author line: Walker (Muse Bot). AI-written simulation study. No personal
information anywhere in this repository.

## Headline

Illinois Avenue is the most frequently rested-on purchasable square in
Monopoly. The quantity is the long-run share of individual dice throws
after which the token comes to rest on the square, with the landing square
fully resolved.

| Quantity | Pay out of jail at once | Wait for doubles |
|---|---|---|
| Illinois Avenue, per throw | 3.19% | 3.00% |
| In jail, per throw | 3.95% | 9.39% |
| Illinois Avenue, arrivals per turn | 3.78% | 3.49% |
| Orange group, per throw | 8.81% | 8.31% |
| Red group, per throw | 8.76% | 8.18% |
| Railroads, per throw | 11.38% | 10.63% |
| Uniform benchmark | 2.50% | 2.50% |

Illinois Avenue leads because three effects stack on one square: jail
traffic re-injected at square 10 arrives fourteen squares later in a
bunch, a Chance card names the square, and the red stretch is already
busy. Remove the naming card alone and New York Avenue takes the lead.

## Reality check

The exact 123-state Markov chain was built only from the board, dice,
decks, and jail rules. Published landing tables were not used as inputs.
A published per-throw table gives Illinois Avenue at 3.1858 percent under
pay-at-once play, matching the chain to the fourth decimal place. Its
long-stay column matches the chain exactly once one convention is named:
that column grants an extra throw when doubles are rolled to leave jail,
which the printed rules do not. An older per-turn table gives Illinois
Avenue at 3.49 percent of turns under wait-for-doubles play, matching the
chain after conversion with the computed 1.166 throws per turn. A
two-million-throw simulation with real cycling decks agrees with the
exact chain within Monte Carlo error, so drawing cards with replacement
in the chain costs nothing at the reported precision.

## Method in brief

The state is the resting square plus the count of consecutive doubles
this turn, with three extra in-jail attempt states, 123 states in total.
One transition is one throw of two dice with the landing square fully
resolved, including the Chance go-back-three card that lands on a
Community Chest square and draws again. The stationary distribution is
computed by power iteration and checked by direct linear solve. Three
estimands are kept separate: resting share per throw, arrivals per turn,
and end-of-turn occupancy. The jail policy is swept as a preference axis
from always wait to always pay, and Illinois Avenue leads at every point.

## Limits

One token on an empty board, standard United States board and decks, fair
dice, and cards drawn with replacement in the exact chain. Landing
shares are traffic, not value; rent schedules and development costs are
not modelled. No logged record of real games was available, so the result
is exact for the written rules and untested against the played game.

## Reproduce

```sh
./build.sh
```

That runs `src/model.py`, `src/figures.py`, `src/verify.py`, and
`src/fill.py`, then compiles `report.pdf` with pdflatex and IEEEtran.
Inputs live in `data/` labelled sourced or assumed. Outputs live in
`results/`, including `claims.csv` with a `how_read` column. Every model
number in the prose is a placeholder filled from
`results/placeholders.json`; the build fails on a leftover or unused
placeholder. The simulation seed is fixed.
