"""CMA-ES weight optimiser for the zero-sum Catan agent.

Optimises the 13 weight multipliers for each of the 3 game phases
(early/mid/late) plus the 3 lambda values, for a total of:
  3 phases × (13 weight multipliers + 1 lambda) = 42 parameters.

Usage (run from the catan-hackathon-agent root directory):
  python my_agent/cma_es_train.py

Rules / constraints from the problem statement:
  - One CPU core per game in the evaluation. We parallelise ACROSS games
    with multiprocessing, one worker per game, torch.set_num_threads(1).
  - Agents run with their directory as cwd; we replicate that here.
  - The training writes the best weights to my_agent/weights.json so the
    agent picks them up automatically next run.

CMA-ES reference:
  Hansen & Ostermeier, "Completely derandomized self-adaptation in
  evolution strategies", Evolutionary Computation 2001.
  We use scipy.optimize.differential_evolution as a zero-dependency
  alternative when cma is not installed, and fall back gracefully.

Parallelism note:
  Python multiprocessing is blocked inside the agent process at evaluation
  time. Here we are the TRAINER, not the agent, so it is fine to use it.
  Set N_WORKERS to your physical core count.
"""
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

# ─── Configuration ─────────────────────────────────────────────────────────────
N_GAMES_PER_EVAL = 40    # games per CMA-ES fitness call (increase for accuracy)
N_WORKERS        = max(1, mp.cpu_count() - 1)  # parallel workers
MAX_GENERATIONS  = 80    # CMA-ES generations (iterations)
SIGMA0           = 0.3   # initial CMA-ES step size
SEED             = 42
VPS_TO_WIN       = 10

# Phase VP thresholds (must match agent.py)
EARLY_VP_CAP = 4
MID_VP_CAP   = 7

# Param key ordering (must be consistent)
PARAM_KEYS = [
    "public_vps", "production", "enemy_production", "num_tiles",
    "reachable_production_0", "reachable_production_1", "buildable_nodes",
    "longest_road", "hand_synergy", "hand_resources", "discard_penalty",
    "hand_devs", "army_size",
]
N_PARAMS  = len(PARAM_KEYS)   # 13
N_PHASES  = 3
# Solution vector: [phase0_mults(13), phase0_lambda, phase1_mults(13), phase1_lambda, ...]
SOLUTION_DIM = N_PHASES * (N_PARAMS + 1)   # 42

# ─── Paths ─────────────────────────────────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT  = os.path.dirname(_HERE)
_WEIGHTS_OUT = os.path.join(_HERE, "weights.json")
_LOG_FILE    = os.path.join(_REPO_ROOT, "results", "cma_es_log.jsonl")

# Add repo root to path so catan_kit is importable
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# ─── Imports after path fix ────────────────────────────────────────────────────
import catan_kit  # noqa: F401 – applies deterministic trade order fix
from catan_kit import _patch
_patch.ensure_hash_seed()   # must be called before any game

from catanatron.game import Game
from catanatron.models.player import Color, RandomPlayer
from catanatron.players.value import DEFAULT_WEIGHTS, base_fn


# ─── Solution encode/decode ────────────────────────────────────────────────────

def decode(x):
    """Convert flat solution vector → list of phase dicts."""
    phases = []
    idx = 0
    for _ in range(N_PHASES):
        mults  = x[idx: idx + N_PARAMS]
        lam    = float(x[idx + N_PARAMS])
        idx   += N_PARAMS + 1
        params = {k: DEFAULT_WEIGHTS[k] * max(m, 0.01) for k, m in zip(PARAM_KEYS, mults)}
        phases.append({"params": params, "lambda": float(lam)})
    return phases


def encode_default():
    """Encode the default phase config as a flat vector (all mults = 1.0)."""
    # Early lambda=0.6, mid=0.85, late=1.0
    lambdas = [0.6, 0.85, 1.0]
    x = []
    for lam in lambdas:
        x.extend([1.0] * N_PARAMS)
        x.append(lam)
    return x


# ─── Game worker (one game per call) ──────────────────────────────────────────

def _worker_init():
    """Initialise each worker process."""
    try:  # torch is optional for training; keep each worker single-threaded if present
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _play_one_game(args):
    """Play one game: candidate agent vs F. Returns 1 if candidate wins, 0 otherwise."""
    phases_data, board_seed, swap, rng_seed = args
    import random as _random
    _random.seed(rng_seed)

    from catanatron.models.player import Color, RandomPlayer
    from catanatron.players.value import DEFAULT_WEIGHTS, base_fn

    # Build phase value functions for candidate
    phase_fns    = [base_fn(ph["params"]) for ph in phases_data]
    phase_lambda = [ph["lambda"]          for ph in phases_data]
    fast_fn      = base_fn(DEFAULT_WEIGHTS)  # F's value function

    COLORS = [Color.RED, Color.BLUE]
    my_color  = COLORS[1] if swap else COLORS[0]
    opp_color = COLORS[0] if swap else COLORS[1]

    def get_opp(game, me):
        for c in game.state.colors:
            if c != me:
                return c
        return None

    def get_phase(vps):
        if vps < EARLY_VP_CAP:
            return 0
        elif vps < MID_VP_CAP:
            return 1
        return 2

    class CandidatePlayer(RandomPlayer):
        def __init__(self, color):
            super().__init__(color)
            self._rng = _random.Random(rng_seed ^ 0x1234)

        def decide(self, game, playable_actions):
            actions = list(playable_actions)
            if len(actions) == 1:
                return actions[0]
            state   = game.state
            i       = state.color_to_index[self.color]
            my_vps  = state.player_state[f"P{i}_VICTORY_POINTS"]
            ph      = get_phase(my_vps)
            val_fn  = phase_fns[ph]
            lam     = phase_lambda[ph]
            opp     = get_opp(game, self.color)

            best_a, best_v = actions[0], None
            for action in actions:
                s = game.copy()
                try:
                    s.execute(action)
                except Exception:
                    continue
                me_val  = val_fn(s, self.color)
                opp_val = val_fn(s, opp) if opp else 0.0
                v = me_val - lam * opp_val
                if best_v is None or v > best_v:
                    best_a, best_v = action, v
            return best_a

    class FPlayer(RandomPlayer):
        def __init__(self, color):
            super().__init__(color)
            self._rng = _random.Random(rng_seed ^ 0x5678)

        def decide(self, game, playable_actions):
            actions = list(playable_actions)
            if len(actions) == 1:
                return actions[0]
            best_a, best_v = actions[0], None
            for action in actions:
                s = game.copy()
                try:
                    s.execute(action)
                except Exception:
                    continue
                v = fast_fn(s, self.color)
                if best_v is None or v > best_v:
                    best_a, best_v = action, v
            return best_a

    _random.seed(board_seed)
    cand  = CandidatePlayer(my_color)
    f_bot = FPlayer(opp_color)
    order = [f_bot, cand] if swap else [cand, f_bot]

    try:
        game = Game(order, seed=board_seed, vps_to_win=VPS_TO_WIN)
        winner = game.play()
        return 1 if winner == my_color else 0
    except Exception:
        return 0


# ─── Fitness function ─────────────────────────────────────────────────────────

def fitness(x, board_seeds, pool):
    """Win rate of candidate (decoded from x) against F. Higher is better."""
    phases_data = decode(x)
    n   = len(board_seeds)
    # Each seed played twice (swap seats), matching evaluate.py convention
    args = []
    for seed_idx, seed in enumerate(board_seeds):
        rng = seed * 1_003 + seed_idx
        args.append((phases_data, seed, False, rng))
        args.append((phases_data, seed, True,  rng ^ 0xABCD))

    results = pool.map(_play_one_game, args)
    win_rate = sum(results) / len(results)
    return win_rate   # maximise


# ─── CMA-ES optimisation ──────────────────────────────────────────────────────

def save_weights(phases, win_rate):
    data = {
        "win_rate": win_rate,
        "phases":   phases,
        "param_keys": PARAM_KEYS,
    }
    with open(_WEIGHTS_OUT, "w") as fh:
        json.dump(data, fh, indent=2)
    print(f"  → saved to {_WEIGHTS_OUT}  (win_rate={win_rate:.4f})")


def log(entry):
    with open(_LOG_FILE, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def run_cma_es(pool, board_seeds):
    """Run CMA-ES with scipy if cma package is unavailable."""
    try:
        import cma as cma_lib
        _run_with_cma_lib(pool, board_seeds, cma_lib)
    except ImportError:
        print("cma package not found — using scipy differential_evolution")
        _run_with_scipy(pool, board_seeds)


def _run_with_cma_lib(pool, board_seeds, cma_lib):
    x0    = encode_default()
    # Bounds: multipliers ∈ [0.05, 5], lambdas ∈ [0.2, 1.5]
    lo, hi = [], []
    for _ in range(N_PHASES):
        lo.extend([0.05] * N_PARAMS);  hi.extend([5.0] * N_PARAMS)
        lo.append(0.2);                hi.append(1.5)

    opts = cma_lib.CMAOptions()
    opts["bounds"]   = [lo, hi]
    opts["seed"]     = SEED
    opts["maxiter"]  = MAX_GENERATIONS
    opts["tolx"]     = 1e-4
    opts["verbose"]  = 1

    es = cma_lib.CMAEvolutionStrategy(x0, SIGMA0, opts)
    best_x, best_wr = x0, 0.0

    gen = 0
    while not es.stop():
        solutions = es.ask()
        fitnesses = [fitness(x, board_seeds, pool) for x in solutions]
        # CMA-ES minimises, so negate win rate
        es.tell(solutions, [-f for f in fitnesses])
        es.logger.add()

        gen_best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
        gen_best_wr  = fitnesses[gen_best_idx]
        gen_best_x   = solutions[gen_best_idx]

        entry = {"gen": gen, "best_wr": gen_best_wr,
                 "mean_wr": sum(fitnesses)/len(fitnesses)}
        log(entry)
        print(f"Gen {gen:3d}  best_wr={gen_best_wr:.4f}  mean_wr={entry['mean_wr']:.4f}")

        if gen_best_wr > best_wr:
            best_wr, best_x = gen_best_wr, gen_best_x
            save_weights(decode(best_x), best_wr)
        gen += 1

    print(f"\nFinal best win rate: {best_wr:.4f}")


def _run_with_scipy(pool, board_seeds):
    """Fallback: use scipy differential_evolution (no gradient, parallelised)."""
    from scipy.optimize import differential_evolution

    lo, hi = [], []
    for _ in range(N_PHASES):
        lo.extend([0.05] * N_PARAMS);  hi.extend([5.0] * N_PARAMS)
        lo.append(0.2);                hi.append(1.5)
    bounds = list(zip(lo, hi))

    call_count = [0]
    best = {"wr": 0.0, "x": encode_default()}

    def neg_fitness(x):
        wr = fitness(x, board_seeds, pool)
        call_count[0] += 1
        entry = {"call": call_count[0], "wr": wr}
        log(entry)
        print(f"  call={call_count[0]:4d}  wr={wr:.4f}", flush=True)
        if wr > best["wr"]:
            best["wr"] = wr
            best["x"]  = x.tolist()
            save_weights(decode(x), wr)
        return -wr

    result = differential_evolution(
        neg_fitness, bounds,
        maxiter=MAX_GENERATIONS,
        popsize=6,
        seed=SEED,
        tol=1e-4,
        mutation=(0.5, 1.5),
        recombination=0.7,
        polish=False,
        init="latinhypercube",
        workers=1,     # we parallelise inside fitness()
        disp=True,
    )
    print(f"\nFinal best win rate: {best['wr']:.4f}")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import catan_kit._patch as _p
    _p.ensure_hash_seed()

    rng = random.Random(SEED)
    board_seeds = [rng.randint(0, 2**31) for _ in range(N_GAMES_PER_EVAL // 2)]

    print(f"CMA-ES trainer  |  {N_GAMES_PER_EVAL} games/eval  |  "
          f"{N_WORKERS} workers  |  {MAX_GENERATIONS} generations")
    print(f"Board seeds: {board_seeds[:4]}...")
    print(f"Output: {_WEIGHTS_OUT}")
    print(f"Log:    {_LOG_FILE}\n")

    # Evaluate default (F weights) as baseline
    with mp.Pool(N_WORKERS, initializer=_worker_init) as pool:
        base_wr = fitness(encode_default(), board_seeds, pool)
        print(f"Baseline (F weights) win rate: {base_wr:.4f}\n")
        run_cma_es(pool, board_seeds)
