"""Zero-Sum + Phase-Dependent agent for 2-player Catan.

KEY INSIGHT FROM F's SOURCE (catanatron base_fn):
  - F scores a position only from its own point of view. Its single
    opponent-aware term is `enemy_production`; it ignores the opponent's
    VPs, longest road, army, hand, dev cards and expansion room.
    We make the evaluation (nearly) zero-sum by evaluating BOTH players
    with the same value function and subtracting.
  - 13 named params: public_vps, production, enemy_production, num_tiles,
    reachable_production_0, reachable_production_1, buildable_nodes,
    longest_road, hand_synergy, hand_resources, discard_penalty,
    hand_devs, army_size.

STRATEGY:
  1. Zero-Sum: score(s) = V(s, me) - lambda * V(s, opp)
  2. Phase-Dependent: three param bundles conditioned on my VPs.
  3. Custom bonus features added on top of base value.
  4. Budget-Aware: fast fallback when cpu_left < threshold.
  5. Weights loaded from weights.json if CMA-ES training was run.
"""
import json
import os
import random

from catanatron.players.value import DEFAULT_WEIGHTS, base_fn

# ─── Paths ────────────────────────────────────────────────────────────────────
_DIR = os.path.dirname(os.path.abspath(__file__))
_WEIGHTS_FILE = os.path.join(_DIR, "weights.json")

# ─── Phase thresholds (own public VPs) ───────────────────────────────────────
_EARLY_VP_CAP = 4   # <4 VPs  → expand: settle + roads
_MID_VP_CAP   = 7   # 4-6 VPs → cities + dev cards
                    # ≥7 VPs  → endgame: VP race + army/road denial

# ─── Param keys for reference ────────────────────────────────────────────────
# public_vps, production, enemy_production, num_tiles,
# reachable_production_0, reachable_production_1, buildable_nodes,
# longest_road, hand_synergy, hand_resources, discard_penalty,
# hand_devs, army_size

def _scale(base, **overrides):
    """Copy DEFAULT_WEIGHTS and multiply named keys by given factors."""
    d = dict(DEFAULT_WEIGHTS)
    for k, factor in overrides.items():
        d[k] = d[k] * factor
    return d


def _default_phase_params():
    """Return three param dicts + lambdas for (early, mid, late) phases."""
    # Early: settle fast, build roads, maximise pip production
    early = _scale(
        DEFAULT_WEIGHTS,
        production=1.8,           # high-pip tiles crucial
        reachable_production_1=1.6,
        buildable_nodes=2.0,      # expansion space is gold
        army_size=0.3,            # knights not yet
        longest_road=1.5,
        hand_synergy=1.2,
        hand_devs=0.5,
        enemy_production=0.5,     # opponent is handled by the zero-sum term
    )

    # Mid: push cities, dev cards, army, longest road
    mid = _scale(
        DEFAULT_WEIGHTS,
        production=1.2,
        reachable_production_1=1.2,
        buildable_nodes=1.0,
        army_size=2.0,            # largest army = 2 free VPs
        longest_road=2.0,         # longest road = 2 free VPs
        hand_synergy=1.5,
        hand_devs=2.0,
        enemy_production=0.8,
    )

    # Late: pure VP denial, army/road bonuses are decisive
    late = _scale(
        DEFAULT_WEIGHTS,
        production=0.8,
        reachable_production_1=0.8,
        buildable_nodes=0.5,
        army_size=3.0,
        longest_road=3.0,
        hand_synergy=1.0,
        hand_devs=2.5,
        enemy_production=1.0,
    )

    return [
        {"params": early, "lambda": 0.6},
        {"params": mid,   "lambda": 0.85},
        {"params": late,  "lambda": 1.0},
    ]


def _load_weights():
    """Load CMA-ES trained weights from weights.json, fall back to defaults."""
    if os.path.exists(_WEIGHTS_FILE):
        try:
            with open(_WEIGHTS_FILE, "r") as fh:
                data = json.load(fh)
            # Validate structure
            phases = data["phases"]
            assert len(phases) == 3
            for ph in phases:
                assert "params" in ph and "lambda" in ph
                assert set(ph["params"].keys()) == set(DEFAULT_WEIGHTS.keys())
            return phases
        except Exception:
            pass
    return _default_phase_params()


def _get_opp_color(game, me):
    for c in game.state.colors:
        if c != me:
            return c
    return None


def _get_phase(vps):
    if vps < _EARLY_VP_CAP:
        return 0
    elif vps < _MID_VP_CAP:
        return 1
    return 2


# ─── Custom additive features ─────────────────────────────────────────────────

_PIP = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}

def _custom_bonus(game, color):
    """Return a small additive bonus capturing things base_fn misses.

    Features (all in small units relative to DEFAULT_WEIGHTS scale):
      + Port access bonus   (each port = ~2000 production units)
      + Ore+Wheat readiness (city-build readiness, scaled by production weight)
      + Road network density (raw roads built fraction)
    """
    bonus = 0.0
    try:
        st    = game.state
        board = st.board
        i     = st.color_to_index[color]
        ps    = st.player_state

        # 1. Port bonus: each port controlled ≈ 2% of a production unit
        port_bonus_per = DEFAULT_WEIGHTS["production"] * 0.02
        try:
            for port_nodes in board.map.port_nodes.values():
                for nid in port_nodes:
                    bld = board.graph.nodes[nid].get("building", None)
                    if bld is not None and bld.color == color:
                        bonus += port_bonus_per
                        break   # one port per resource type
        except Exception:
            pass

        # 2. Ore+Wheat readiness → city readiness
        ore   = ps.get(f"P{i}_ORE_IN_HAND", 0)
        wheat = ps.get(f"P{i}_WHEAT_IN_HAND", 0)
        # Each resource toward city is worth ~hand_resources * 3
        bonus += min(ore, 3) * DEFAULT_WEIGHTS["hand_resources"] * 3
        bonus += min(wheat, 2) * DEFAULT_WEIGHTS["hand_resources"] * 3

        # 3. Road network density: raw roads built / 15
        roads_available = ps.get(f"P{i}_ROADS_AVAILABLE", 15)
        roads_built = (15 - roads_available) / 15.0
        bonus += roads_built * DEFAULT_WEIGHTS["reachable_production_1"] * 0.5

    except Exception:
        pass
    return bonus


# ─── Pre-build value functions for each phase ─────────────────────────────────

# Loaded once at import time; calling base_fn(params) returns a closure.
_PHASE_DATA   = _load_weights()
_PHASE_FNS    = [base_fn(ph["params"]) for ph in _PHASE_DATA]
_PHASE_LAMBDA = [ph["lambda"] for ph in _PHASE_DATA]

# Fast fallback: F's exact behaviour
_FAST_FN = base_fn(DEFAULT_WEIGHTS)


def zero_sum_score(game, me, phase_idx):
    """Score from me's perspective: V(me) - lambda * V(opp) + custom."""
    lam    = _PHASE_LAMBDA[phase_idx]
    val_fn = _PHASE_FNS[phase_idx]

    me_val  = val_fn(game, me)  + _custom_bonus(game, me)
    opp     = _get_opp_color(game, me)
    if opp is None:
        return me_val

    opp_val = val_fn(game, opp) + _custom_bonus(game, opp)
    return me_val - lam * opp_val


# ─── Agent ────────────────────────────────────────────────────────────────────

class Agent:
    def __init__(self):
        self.rng = random.Random(0)

    def decide(self, obs, playable_actions) -> int:
        phase_idx = _get_phase(obs.my_public_vps)

        # Budget guard: if critically low CPU, use fast F-style single-pass
        cpu_left = obs.cpu_left
        if cpu_left is not None and cpu_left < 0.04:
            world = obs.sample_world(self.rng)
            best_i, best_v = 0, None
            for i, action in enumerate(playable_actions):
                s = world.copy()
                try:
                    s.execute(action)
                except Exception:
                    continue
                v = _FAST_FN(s, obs.me)
                if best_v is None or v > best_v:
                    best_i, best_v = i, v
            return best_i

        # Zero-sum evaluation with phase-dependent weights
        world = obs.sample_world(self.rng)
        best_i, best_v = 0, None
        for i, action in enumerate(playable_actions):
            s = world.copy()
            try:
                s.execute(action)
            except Exception:
                continue
            v = zero_sum_score(s, obs.me, phase_idx)
            if best_v is None or v > best_v:
                best_i, best_v = i, v

        return best_i
