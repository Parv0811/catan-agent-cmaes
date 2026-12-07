# The challenge

This is a summary of the task set at the Hyde Catan Agent Hackathon (17 October 2026, one day, teams of 3–4).

## Goal

Write a Python program that plays **2-player Catan** and wins as often as possible against:

- **F**: catanatron's `ValueFunctionPlayer`, a greedy one-ply search over a hand-weighted 13-feature evaluation. Its code ships in [`examples/f_agent.py`](../examples/f_agent.py).
- **O**: the organisers' own trained bot, which beats F.
- the other teams' agents (round-robin group stage).

## Rules of the game

- catanatron engine, pinned to one commit, with a determinism patch (`catan_kit/_patch.py`).
- 2 players, 10 VP to win, official spiral board layout with random seeds.
- No trading between players; bank and port trades are allowed.
- A game still going at 1,000 turns counts as a loss for both sides.

## What the agent sees

The board, its own hand and dev cards, the bank, the opponent's public VPs, the opponent's resource hand (deducible anyway: 19 of each resource minus the bank and your own hand), the **number** of opponent dev cards, every played dev card, and the full move history.

The only hidden information is **which** dev cards the opponent holds. `obs.sample_world(rng)` gives a full `Game` consistent with what the agent can see, with the opponent's unplayed cards redrawn at random.

## Interface

```python
class Agent:
    def __init__(self): ...                       # free: up to 60 s, not on the clock
    def decide(self, obs, playable_actions) -> int  # return an index into playable_actions
```

The harness plays forced moves (one legal action) itself. These are about 47% of decisions.

## Compute budget

- One CPU core and 2 GB RAM per agent; no multiprocessing inside the agent.
- Per-game chess clock: `allowance = min(300 ms + 12.5 ms × decisions, 1500 ms)`, which averages about 1 s per game, or about 6× what F uses.
- When the clock runs out, the rest of the game is played with random moves.
- More than 2% illegal moves or exceptions disqualifies the submission.

## Scoring

- **Strength:** `0.5 × win rate vs F + 0.5 × win rate vs O` on a private board set.
- **Robustness:** mean win rate against the weaker half of your group (the half of your opponents you do worst against).
- A 4-page report and a presentation, marked on method, justification, insight and experimental quality.

The organisers' reading list suggested CMA-ES (Hansen & Ostermeier 2001) for tuning an F-style evaluation directly on win rate. That is the route this project took.
