# Catan Agent: Zero-Sum, Phase-Aware Evaluation Tuned with CMA-ES

An AI agent that plays **2-player Settlers of Catan**. It improves on catanatron's one-ply value-function bot ("F") in three ways: it scores positions **zero-sum**, it switches weights by **game phase**, and its weights are tuned with **CMA-ES** (an evolution strategy that needs no gradients).

I built it during the **Hyde Catan Agent Hackathon (October 2026)**, a one-day challenge: write a Python agent that beats two anchor bots under a strict per-game CPU budget, with hidden information.

<p align="center">
  <img src="docs/training_curve.png" width="640" alt="CMA-ES training curve">
</p>

---

## TL;DR

| Agent | Win rate vs F (400 games, seats alternated) | Mean CPU / game | Over budget | Errors |
|---|---|---|---|---|
| F (catanatron `ValueFunctionPlayer`) | 0.50 (by definition) | ~210 ms | 0 | 0 |
| **Zero-sum + phase weights, hand-set** | **0.505 ± 0.049** | 216 ms | 0 | 0 |
| Zero-sum + phase weights, **CMA-ES tuned** (`weights.json`) | 0.458 ± 0.049 | 228 ms | 0 | 0 |

The tuned agent also beats the random agent in **100 / 100** games.

**Takeaway:** in training, CMA-ES pushed the win rate from **0.575 to 0.65**. On 400 fresh games the tuned weights did *not* beat the hand-set ones. That is a textbook case of overfitting a noisy fitness signal (see [What I learned](#what-i-learned)). Both agents run at about F's cost, using roughly a quarter of the CPU allowance.

---

## The problem

- **Game:** standard Catan on catanatron (pinned build), 2 players, 10 VP to win, no trading between players (bank and port trades allowed), random boards.
- **Hidden information:** you see everything except which development cards the opponent holds. `obs.sample_world(rng)` returns a full game state consistent with what you can see.
- **Compute budget (chess clock):** `300 ms + 12.5 ms per decision`, capped at **1.5 s of CPU per game**, on one core. Once you run out, the harness plays random moves for you.
- **Opponents:** F (catanatron's greedy one-ply `ValueFunctionPlayer`) and O (the organisers' trained bot).

A fuller summary is in [`docs/PROBLEM.md`](docs/PROBLEM.md).

---

## Approach

### 1. Start from F

F looks one move ahead. For each legal action it simulates the result and scores the position with a hand-weighted sum of 13 features: VPs, production, opponent production, reachable production, buildable nodes, longest road, hand synergy, dev cards, army size and a few more. It then plays the best one.

The weakness is that F scores the board almost entirely from **its own point of view**. Its only opponent-aware feature is the opponent's production. It ignores the opponent's VPs, roads, army, hand and room to expand, so it never deliberately blocks or races.

### 2. Zero-sum evaluation

The agent evaluates each successor state for **both** players with the same value function and subtracts:

```
score(s) = [V(s, me) + bonus(s, me)] − λ · [V(s, opp) + bonus(s, opp)]
```

`λ` sets how much the agent cares about hurting the opponent compared with helping itself. With `λ = 0` you get F's greedy behaviour; with `λ = 1` the evaluation is fully zero-sum.

### 3. Phase-dependent weights

Catan strategy changes over a game: expand early, build cities and dev cards in the middle, race for VPs at the end. The agent keeps **three weight sets** and picks one from its own public VPs:

| Phase | Own VPs | Emphasis (hand-set defaults) | λ |
|---|---|---|---|
| Early | < 4 | production ×1.8, buildable nodes ×2, longest road ×1.5 | 0.60 |
| Mid | 4–6 | army ×2, longest road ×2, dev cards ×2 | 0.85 |
| Late | ≥ 7 | army ×3, longest road ×3, less weight on production | 1.00 |

### 4. Extra hand-crafted features

On top of catanatron's `base_fn`, a small additive bonus rewards:
- **port access** (owning a settlement or city on a port),
- **city readiness** (ore ≤ 3 and wheat ≤ 2 in hand),
- **road network size**.

### 5. Budget guard

If `obs.cpu_left` falls below 40 ms, the agent drops to F's single-pass evaluation so it never goes over the clock. In 800 benchmark games, no game ran out of budget.

### 6. CMA-ES weight tuning

[`my_agent/cma_es_train.py`](my_agent/cma_es_train.py) tunes **42 parameters**: 13 weight multipliers plus one λ for each of the 3 phases. Fitness is the **win rate against F**.

| Setting | Value |
|---|---|
| Optimiser | `cma` (pycma 4.x), σ₀ = 0.3, seed 42; falls back to SciPy differential evolution if `cma` is missing |
| Search space | multipliers in [0.05, 5], λ in [0.2, 1.5] |
| Start point | all multipliers 1.0 (F's weights), λ = (0.6, 0.85, 1.0) |
| Fitness | 20 fixed boards × 2 seats = **40 games per candidate** |
| Population | 15 candidates per generation |
| Run length | 12 generations (180 candidates, about 20 min wall-clock) |
| Parallelism | `multiprocessing.Pool`, one game per worker |

Raw CMA-ES logs are in [`results/cmaes/`](results/cmaes) and the per-generation summary is in [`results/cma_es_log.jsonl`](results/cma_es_log.jsonl).

**What CMA-ES learned** (multipliers on F's default weights, from `weights.json`):

| Feature | Early | Mid | Late |
|---|---|---|---|
| public VPs | 1.71 | 0.56 | 1.20 |
| production | 0.96 | 0.47 | 0.80 |
| enemy production | 1.79 | 0.42 | 0.79 |
| longest road | 1.59 | 1.10 | 1.45 |
| army size | 0.87 | 1.34 | 1.39 |
| dev cards in hand | 1.23 | 1.47 | 0.77 |
| hand resources | 1.16 | 0.69 | 0.30 |
| **λ (opponent weight)** | **0.59** | **1.29** | **1.22** |

Two patterns look sensible: λ rises above 1 after the opening (blocking matters more than building once both players are established), and army size gains weight as the game goes on. Other values, such as mid-game production at 0.47, look more like noise fitted to the 20 training boards.

---

## What I learned

1. **A 40-game fitness signal is too noisy for 42 parameters.** At 40 games, one standard error of a win rate is about ±8 points. The "best" candidate in each generation is partly selected for luck (the winner's curse). Reported 0.65 on training boards became 0.46 on unseen boards.
2. **Train the way you evaluate.** The trainer played on the full game state (`game.copy()`), but the real agent plays on a **sampled** world under hidden information. The trainer also left out the custom bonus features that the deployed agent adds. Both gaps mean CMA-ES optimised a slightly different agent from the one that was shipped.
3. **The zero-sum idea is cheap and roughly break-even on its own.** The hand-set version matches F (0.505 ± 0.049) at almost the same CPU cost. That leaves roughly 3–4× F's compute unused, which is the obvious place for deeper search.

### What I'd do next

- Re-run CMA-ES with **≥ 400 games per candidate** on a fixed seed set, plus a **separate validation seed set** for picking the final weights.
- Make the trainer call the exact deployed `Agent` through the kit's harness (sampled worlds, custom features, CPU clock).
- Use the spare budget: **2-ply expectimax over dice rolls**, or averaging over several sampled worlds (determinised search).
- Fit a value function to game outcomes (TD-learning / logistic regression on `create_sample_vector`) instead of hand-picked features.

---

## Repository layout

```
.
├── my_agent/
│   ├── agent.py            # the agent: zero-sum, phase-aware, budget-guarded
│   ├── cma_es_train.py     # CMA-ES / differential-evolution weight tuner
│   └── weights.json        # best weights found by CMA-ES (loaded automatically)
├── results/
│   ├── benchmarks/         # raw evaluate.py output behind the results table
│   ├── cma_es_log.jsonl    # per-generation best / mean win rate
│   └── cmaes/              # raw pycma logger output (fit.dat, xmean.dat, ...)
├── scripts/
│   └── plot_training.py    # regenerates docs/training_curve.png
├── docs/
│   ├── PROBLEM.md          # the challenge, summarised
│   └── training_curve.png
├── catan_kit/              # evaluation harness (from the hackathon starter kit)
├── examples/               # F and random reference agents (from the starter kit)
├── requirements.txt
├── LICENSE                 # GPL-3.0-or-later
└── NOTICE.md
```

---

## Getting started

Requires **Python 3.11** (the pinned catanatron build needs at least 3.11).

```bash
git clone https://github.com/Parv0811/catan-agent-cmaes.git
cd catan-agent-cmaes
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # on Linux, install CPU torch first, see below
```

`requirements.txt` pins `torch==2.8.0` because the original evaluation machine allowed it. This agent does **not** use torch. On Linux, install the CPU build first to avoid a huge CUDA download:
`pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`. Or delete that line.

> ⚠️ Don't `pip install catanatron` from PyPI. Its action space differs from the pinned commit.

**Check the install**

```bash
python -m catan_kit.selfcheck
```

**Play the agent against F**

```bash
python -m catan_kit.evaluate --a my_agent/agent.py --b examples/f_agent.py --games 400
```

**Use the hand-set weights instead of the CMA-ES ones** (the agent falls back to them when `weights.json` is missing):

```bash
mv my_agent/weights.json my_agent/weights.cmaes.json
```

**Re-run the tuner** (`pip install cma` first; it runs in parallel across your cores):

```bash
python my_agent/cma_es_train.py
python scripts/plot_training.py     # needs matplotlib
```

### Agent interface

Any agent the harness runs is a single class:

```python
class Agent:
    def __init__(self): ...
    def decide(self, obs, playable_actions) -> int:
        """Return the index of the chosen action in playable_actions."""
```

---

## How the numbers were measured

The table above comes from `catan_kit/evaluate.py` (raw output in [`results/benchmarks/`](results/benchmarks)) with default seeds on a 2-core cloud VM (Python 3.11, pinned engine). Each board is played twice with seats swapped and the same dice. The ± figures are 95% confidence intervals. CPU times depend on the machine, so compare them only with each other.

---

## Credits and license

- **Game engine:** [catanatron](https://github.com/bcollazo/catanatron) by Bryan Collazo (GPL-3.0-or-later). F is its `ValueFunctionPlayer`.
- **Starter kit:** `catan_kit/`, `examples/` and the challenge rules were provided by the **Hyde** hackathon organisers and are included unmodified so the agent can be evaluated. See [`NOTICE.md`](NOTICE.md).
- **CMA-ES:** N. Hansen and A. Ostermeier, *Completely derandomized self-adaptation in evolution strategies*, Evolutionary Computation, 2001. Implementation: [pycma](https://github.com/CMA-ES/pycma).
- **My work:** `my_agent/`, the training and analysis in `results/`, `scripts/` and `docs/`.

Released under **GPL-3.0-or-later** (required because the project builds on catanatron). See [`LICENSE`](LICENSE).
