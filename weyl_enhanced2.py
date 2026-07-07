#!/usr/bin/env python3
"""Weyl-enhanced adaptive-memory benchmark.

This benchmark keeps WeylL's exact, lazily carried permutation frame while
adding a controlled ablation ladder of techniques inspired by DeltaNet:

* ``weylDeltaWriteL`` replaces additive slot writes with a corrective delta rule.
* ``weylDeltaSTL`` adds straight-through hard frame arguments during training.
* ``weylDelta2L`` separates erase and write gates for slot updates.
* ``weylHybridL`` adds a small, initially suppressed residual DeltaNet state.

The original ``weylL`` and generic ``deltaL`` remain as baselines.  The task
suite covers static recall, overwrite memory, exact permutations, non-bijective
edits, arithmetic operations, and mixed workloads.

Task syntax
-----------
* Initial bindings and explicit writes use ``[key, value]``.
* Queries are single key tokens and are supervised at the query position.
* Context operations use ``[verb, key_a, key_b]``.
* Every semantic operation has four synonymous verb tokens; noise verbs are
  distractors.  The local 3-token feature extractor can therefore see a whole
  operation phrase at its final token.

Important fairness note
-----------------------
WeylL has task-specific structure: keys are literal memory lanes, writes are
structurally masked to value-after-key positions, operation firing is masked to
phrase-final positions, and its carried frame is exactly a permutation.  This
makes it a strong specialist on transposition-based relabeling, not a generally
stronger learner than DeltaL.  The extra tasks below are intended to expose
both the benefits and the limits of that inductive bias.

Examples
--------
  python weyl_enhanced.py list-models
  python weyl_enhanced.py list-tasks
  python weyl_enhanced.py smoke
  python weyl_enhanced.py train --task overwrite --models weylL,weylDeltaWriteL,weylDelta2L,deltaL
  python weyl_enhanced.py task-suite --tasks core --models enhanced --steps 800 --seeds 0,1,2
  python weyl_enhanced.py task-suite --tasks all --models ablations --steps 1600
  python weyl_enhanced.py train --task static --models ablations --eval-every 1 --eval-until 250 --fresh
  python weyl_enhanced.py ceiling --task mixed_all
  python weyl_enhanced.py reconcile

Models
------
The ``ablations`` model alias expands to the original WeylL, all four enhanced
variants, and DeltaL. The ``enhanced`` alias selects only the four new models;
``weyl`` selects the original plus all enhanced variants; ``all`` also includes
TTR, RAM-Net-style, and linear-attention controls.

``ttrL`` is the symbolic special case of fast-weight/test-time-regression
associative memory: one-hot keys and values, a one-token short convolution, and
an exact delta update.

Requires: jax, optax, numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

try:
    import optax
except ModuleNotFoundError:  # list-tasks/smoke/ceiling remain usable
    optax = None

# ------------------------------------------------------------------ vocabulary
N, NV = 16, 32
VERBS_PER_OP = 4

# All operation phrases have the form [verb, key_a, key_b].
OP_NAMES = (
    "swap",
    "copy",
    "move",
    "add",
    "xor",
    "max",
    "min",
    "conditional_swap",
    "interval_reverse",
    "interval_rotate",
    "block_swap",
    "noise",
)
K_VERB = N + NV
OP_INDEX = {name: i for i, name in enumerate(OP_NAMES)}
PAD = K_VERB + VERBS_PER_OP * len(OP_NAMES)
VOCAB = PAD + 1


def verb_token(rng: np.random.Generator, op: str) -> int:
    """Sample one of the lexical synonyms for an operation."""
    return K_VERB + VERBS_PER_OP * OP_INDEX[op] + int(rng.integers(VERBS_PER_OP))


def token_is_op(tok: int, op: str) -> bool:
    lo = K_VERB + VERBS_PER_OP * OP_INDEX[op]
    return lo <= int(tok) < lo + VERBS_PER_OP


TASKS = {
    "static": {
        "description": "Plain multi-query associative recall; no state changes.",
        "ops": (),
    },
    "duplicate_bindings": {
        "description": "Prefix contains repeated keys; the last binding must win.",
        "ops": (),
        "duplicate_prefix": True,
    },
    "stream_bindings": {
        "description": "New key-value pairs are inserted between queries.",
        "ops": (),
        "updates": "insert",
    },
    "overwrite": {
        "description": "Existing keys are repeatedly overwritten between queries.",
        "ops": (),
        "updates": "overwrite",
    },
    "swap": {
        "description": "Exact lexical transpositions without distractor verbs.",
        "ops": ("swap",),
    },
    "swap_noise": {
        "description": "Exact lexical transpositions mixed with no-op phrases.",
        "ops": ("swap",),
        "noise": True,
    },
    "swap_overwrite": {
        "description": "Transpositions, distractors, and true overwrites interleave.",
        "ops": ("swap",),
        "noise": True,
        "updates": "overwrite",
    },
    "copy": {
        "description": "copy(a,b): destination b receives a's value; a is unchanged.",
        "ops": ("copy",),
    },
    "move": {
        "description": "move(a,b): destination b receives a's value and a is cleared.",
        "ops": ("move",),
    },
    "add": {
        "description": "add(a,b): b <- (value[a] + value[b]) mod 32.",
        "ops": ("add",),
    },
    "xor": {
        "description": "xor(a,b): b <- value[a] XOR value[b].",
        "ops": ("xor",),
    },
    "conditional_swap": {
        "description": "Swap a and b only when value[a] < value[b].",
        "ops": ("conditional_swap",),
    },
    "interval_reverse": {
        "description": "Reverse all lane values in the inclusive interval [a,b].",
        "ops": ("interval_reverse",),
    },
    "interval_rotate": {
        "description": "Rotate all lane values right by one inside [a,b].",
        "ops": ("interval_rotate",),
    },
    "block_swap": {
        "description": "Swap two non-overlapping width-2 lane blocks starting at a,b.",
        "ops": ("block_swap",),
    },
    "mixed_permutation": {
        "description": "Mix swaps, interval reversals/rotations, block swaps, and noise.",
        "ops": ("swap", "interval_reverse", "interval_rotate", "block_swap"),
        "noise": True,
    },
    "mixed_alu": {
        "description": "Mix copy, move, modular add, XOR, min/max, conditional swap, noise.",
        "ops": ("copy", "move", "add", "xor", "max", "min", "conditional_swap"),
        "noise": True,
    },
    "mixed_all": {
        "description": "Mix every state-changing operation, distractors, and overwrites.",
        "ops": tuple(name for name in OP_NAMES if name != "noise"),
        "noise": True,
        "updates": "overwrite",
    },
}

CORE_TASKS = (
    "static",
    "duplicate_bindings",
    "stream_bindings",
    "overwrite",
    "swap_noise",
    "swap_overwrite",
    "copy",
    "add",
    "xor",
    "interval_reverse",
    "mixed_permutation",
    "mixed_alu",
)

WEYL_MODELS = (
    "weylL",
    "weylDeltaWriteL",
    "weylDeltaSTL",
    "weylDelta2L",
    "weylHybridL",
)
ENHANCED_MODELS = WEYL_MODELS[1:]
ABLATION_MODELS = WEYL_MODELS + ("deltaL",)
ALL_MODELS = WEYL_MODELS + ("deltaL", "ttrL", "ramnetL", "linearL")

MODEL_DESCRIPTIONS = {
    "weylL": "Original Weyl frame with additive, gated slot writes.",
    "weylDeltaWriteL": (
        "Weyl frame with normalized DeltaNet-style corrective slot writes."
    ),
    "weylDeltaSTL": (
        "Corrective writes plus straight-through hard frame arguments in training."
    ),
    "weylDelta2L": (
        "Straight-through frame plus separately learned erase and write gates."
    ),
    "weylHybridL": (
        "Delta2 slot memory plus a small gated residual generic DeltaNet state."
    ),
    "deltaL": "Generic DeltaNet fast-weight layer without Weyl structure.",
    "ttrL": "Parameter-free symbolic test-time-regression associative memory.",
    "ramnetL": "Product-softmax slot-memory baseline.",
    "linearL": "Additive linear-attention baseline.",
}


def is_weyl_model(model: str) -> bool:
    return model in WEYL_MODELS


# ------------------------------------------------------------------ task generator
def _swap_lanes(bind: dict[int, int], a: int, b: int) -> None:
    va, vb = bind.get(a), bind.get(b)
    if va is None:
        bind.pop(b, None)
    else:
        bind[b] = va
    if vb is None:
        bind.pop(a, None)
    else:
        bind[a] = vb


def _apply_lane_map(bind: dict[int, int], lane_map: dict[int, int]) -> None:
    """Move each old lane's value to lane_map[old], preserving other lanes."""
    old = dict(bind)
    affected = set(lane_map) | set(lane_map.values())
    for k in affected:
        bind.pop(k, None)
    for old_lane, new_lane in lane_map.items():
        if old_lane in old:
            bind[new_lane] = old[old_lane]


def _choose_two_bound(rng: np.random.Generator, bind: dict[int, int]) -> tuple[int, int]:
    ks = np.asarray(sorted(bind), dtype=np.int32)
    if len(ks) >= 2:
        a, b = rng.choice(ks, size=2, replace=False)
        return int(a), int(b)
    # Defensive fallback for unusual configurations such as pairs=1.
    a = int(ks[0]) if len(ks) else int(rng.integers(N))
    b = int((a + 1 + rng.integers(N - 1)) % N)
    if a not in bind:
        bind[a] = int(rng.integers(NV))
    if b not in bind:
        bind[b] = int(rng.integers(NV))
    return a, b


def _choose_block_starts(rng: np.random.Generator, width: int = 2) -> tuple[int, int]:
    starts = np.arange(N - width + 1)
    valid = [(int(a), int(b)) for a in starts for b in starts
             if a < b and a + width <= b]
    return valid[int(rng.integers(len(valid)))]


def _apply_operation(
    rng: np.random.Generator,
    bind: dict[int, int],
    op: str,
) -> tuple[int, int]:
    """Apply one semantic operation and return its two token arguments."""
    if op == "noise":
        a, b = rng.choice(N, size=2, replace=False)
        return int(a), int(b)

    if op == "swap":
        a, b = rng.choice(N, size=2, replace=False)
        a, b = int(a), int(b)
        _swap_lanes(bind, a, b)
        return a, b

    if op == "copy":
        a = int(rng.choice(np.asarray(sorted(bind))))
        b = int(rng.choice(np.asarray([k for k in range(N) if k != a])))
        bind[b] = bind[a]
        return a, b

    if op == "move":
        a = int(rng.choice(np.asarray(sorted(bind))))
        empty = [k for k in range(N) if k not in bind and k != a]
        if empty:
            b = int(rng.choice(np.asarray(empty)))
        else:
            b = int(rng.choice(np.asarray([k for k in range(N) if k != a])))
        bind[b] = bind[a]
        bind.pop(a, None)
        return a, b

    if op in ("add", "xor", "max", "min", "conditional_swap"):
        a, b = _choose_two_bound(rng, bind)
        va, vb = bind[a], bind[b]
        if op == "add":
            bind[b] = (va + vb) % NV
        elif op == "xor":
            bind[b] = va ^ vb
        elif op == "max":
            bind[b] = max(va, vb)
        elif op == "min":
            bind[b] = min(va, vb)
        elif va < vb:
            _swap_lanes(bind, a, b)
        return a, b

    if op in ("interval_reverse", "interval_rotate"):
        a, b = sorted(int(x) for x in rng.choice(N, size=2, replace=False))
        if op == "interval_reverse":
            lane_map = {k: a + b - k for k in range(a, b + 1)}
        else:
            width = b - a + 1
            lane_map = {k: a + ((k - a + 1) % width) for k in range(a, b + 1)}
        _apply_lane_map(bind, lane_map)
        return a, b

    if op == "block_swap":
        a, b = _choose_block_starts(rng, width=2)
        lane_map = {a: b, a + 1: b + 1, b: a, b + 1: a + 1}
        _apply_lane_map(bind, lane_map)
        return a, b

    raise ValueError(f"unknown operation: {op}")


def _event_counts(
    task: str,
    n_ops: int,
    n_noise: int,
    n_updates: int,
    n_queries: int,
) -> list[str]:
    spec = TASKS[task]
    events: list[str] = []
    if spec["ops"]:
        # Balanced deterministic counts followed by a random event ordering.
        pool = list(spec["ops"])
        events.extend(f"op:{pool[i % len(pool)]}" for i in range(n_ops))
    if spec.get("noise"):
        events.extend("op:noise" for _ in range(n_noise))
    if spec.get("updates"):
        events.extend("update" for _ in range(n_updates))
    events.extend("query" for _ in range(n_queries))
    return events


def gen(
    rng: np.random.Generator,
    batch: int,
    T: int,
    pairs: int,
    task: str = "swap_noise",
    n_ops: int = 12,
    n_noise: int = 6,
    n_updates: int = 6,
    n_queries: int | None = None,
):
    """Generate tokens, query targets, and exact transposition teacher signals."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {','.join(TASKS)}")
    if pairs < 1:
        raise ValueError("pairs must be >= 1")
    if pairs > N and not TASKS[task].get("duplicate_prefix"):
        raise ValueError(f"pairs must be <= {N} unless duplicate_bindings is used")

    n_queries = pairs if n_queries is None else n_queries
    toks = np.full((batch, T), PAD, np.int32)
    targ = np.full((batch, T), -1, np.int32)
    tm = np.zeros((batch, T), np.float32)
    ta = np.zeros((batch, T), np.int32)
    tb = np.zeros((batch, T), np.int32)
    spec = TASKS[task]

    for bi in range(batch):
        replace = bool(spec.get("duplicate_prefix"))
        keys = rng.choice(N, size=pairs, replace=replace)
        vals = rng.integers(0, NV, size=pairs)
        toks[bi, 0:2 * pairs:2] = keys
        toks[bi, 1:2 * pairs:2] = N + vals
        bind: dict[int, int] = {}
        for k, v in zip(keys, vals):
            bind[int(k)] = int(v)  # last write wins in the oracle

        events = _event_counts(task, n_ops, n_noise, n_updates, n_queries)
        rng.shuffle(events)
        cursor = 2 * pairs
        slots_needed = sum(3 if e.startswith("op:") else 2 if e == "update" else 1
                           for e in events)
        free = T - cursor - slots_needed
        if free < 0:
            raise ValueError(
                f"T={T} is too short for task={task}: need at least "
                f"{cursor + slots_needed} tokens"
            )
        gaps = rng.multinomial(free, np.ones(len(events)) / len(events))

        for event, gap in zip(events, gaps):
            cursor += int(gap)
            if event.startswith("op:"):
                op = event.split(":", 1)[1]
                a, b = _apply_operation(rng, bind, op)
                toks[bi, cursor:cursor + 3] = [verb_token(rng, op), a, b]
                if op == "swap":
                    tm[bi, cursor + 2] = 1.0
                    ta[bi, cursor + 2] = a
                    tb[bi, cursor + 2] = b
                cursor += 3
            elif event == "update":
                mode = spec["updates"]
                if mode == "insert":
                    candidates = [k for k in range(N) if k not in bind]
                    k = int(rng.choice(np.asarray(candidates))) if candidates else \
                        int(rng.choice(np.asarray(sorted(bind))))
                else:
                    k = int(rng.choice(np.asarray(sorted(bind))))
                v = int(rng.integers(NV))
                toks[bi, cursor:cursor + 2] = [k, N + v]
                bind[k] = v
                cursor += 2
            else:
                if not bind:  # Should not occur, but keeps arbitrary configs safe.
                    k, v = int(rng.integers(N)), int(rng.integers(NV))
                    bind[k] = v
                k = int(rng.choice(np.asarray(sorted(bind))))
                toks[bi, cursor] = k
                targ[bi, cursor] = bind[k]
                cursor += 1

    return (jnp.asarray(toks), jnp.asarray(targ), jnp.asarray(tm),
            jnp.asarray(ta), jnp.asarray(tb))


# ------------------------------------------------------------------ models
def lin(key, m, n, s=None):
    return jax.random.normal(key, (m, n)) * (s if s else 1 / math.sqrt(m))


def init(key, model, d=64, dv=16, dp=11):
    if model == "ttrL":
        # Parameter-free symbolic fast-weight memory. Learning happens in the
        # recurrent state during the forward pass, not in slow weights.
        return {}

    ks = iter(jax.random.split(key, 64))
    p = {
        "emb": lin(next(ks), VOCAB, d, 0.02),
        "conv": jax.random.normal(next(ks), (3, d, d)) * (0.4 / math.sqrt(d)),
        "wv": lin(next(ks), d, dv),
        "wg": lin(next(ks), d, 1),
        "wo": lin(next(ks), dv, d),
        "mlp1": lin(next(ks), d, 2 * d),
        "mlp2": lin(next(ks), 2 * d, d),
        "head": lin(next(ks), d, NV),
    }

    if is_weyl_model(model):
        p.update(
            wma=lin(next(ks), d, N),
            wmb=lin(next(ks), d, N),
            wmg=lin(next(ks), d, 1),
            bmg=jnp.full((1,), -3.0),
        )

        if model in ("weylDeltaWriteL", "weylDeltaSTL"):
            # Start close to an exact overwrite. A zero projection makes the
            # initial beta stable across tokens while remaining trainable.
            p.update(
                wbeta_slot=jnp.zeros((d, 1)),
                bbeta_slot=jnp.full((1,), 4.0),
            )

        if model in ("weylDelta2L", "weylHybridL"):
            # Separate removal and installation decisions. Both begin near one
            # so the initial behavior is close to last-write-wins.
            p.update(
                werase=jnp.zeros((d, 1)),
                berase=jnp.full((1,), 4.0),
                wwrite=jnp.zeros((d, 1)),
                bwrite=jnp.full((1,), 4.0),
            )

        if model == "weylHybridL":
            dk = 32
            p.update(
                wk_res=lin(next(ks), d, dk),
                wq_res=lin(next(ks), d, dk),
                wv_res=lin(next(ks), d, dv),
                wbeta_res=lin(next(ks), d, 1),
                bbeta_res=jnp.full((1,), -2.0),
                wres=jnp.zeros((d, 1)),
                bres=jnp.full((1,), -4.0),
            )
    elif model == "deltaL":
        dk = 32
        p.update(
            wk=lin(next(ks), d, dk),
            wq=lin(next(ks), d, dk),
            wbeta=lin(next(ks), d, 1),
            bbeta=jnp.zeros((1,)),
        )
    elif model in ("ramnetL", "linearL"):
        p.update(wa1=lin(next(ks), d, dp), wa2=lin(next(ks), d, dp))
    else:
        raise ValueError(f"unknown model: {model}")
    return p


def feats(p, toks):
    e = p["emb"][toks]
    x2 = jnp.concatenate([jnp.zeros_like(e[:2]), e], 0)
    f = (
        jnp.einsum("td,dk->tk", x2[:-2], p["conv"][0])
        + jnp.einsum("td,dk->tk", x2[1:-1], p["conv"][1])
        + jnp.einsum("td,dk->tk", e, p["conv"][2])
    )
    return jax.nn.gelu(f)


def soft_transposition(pa, pb):
    return (
        jnp.eye(N)
        - jnp.diag(pa)
        - jnp.diag(pb)
        + jnp.outer(pa, pb)
        + jnp.outer(pb, pa)
    )


def _straight_through_one_hot(logits):
    """Hard in the forward pass, softmax gradients in the backward pass."""
    soft = jax.nn.softmax(logits)
    hard = jax.nn.one_hot(jnp.argmax(logits), logits.shape[-1])
    return soft + jax.lax.stop_gradient(hard - soft)


def fwd_weyl_enhanced(
    p,
    toks,
    cfg,
    model="weylL",
    hard=False,
    tau=1.0,
    teach=None,
):
    """Weyl slot memory with an explicit DeltaNet-inspired ablation ladder."""
    if model not in WEYL_MODELS:
        raise ValueError(f"not a Weyl model: {model}")

    dv = cfg["dv"]
    f = feats(p, toks)
    prev = jnp.concatenate([jnp.full((1,), -1, toks.dtype), toks[:-1]])
    prev2 = jnp.concatenate([jnp.full((2,), -1, toks.dtype), toks[:-2]])
    is_key = toks < N
    is_val = (toks >= N) & (toks < N + NV) & (prev < N)
    lane = jnp.where(is_key, toks, jnp.where(is_val, jnp.clip(prev, 0), 0))
    wmask = is_val.astype(f.dtype)
    # Any [verb,key,key] phrase may trigger; semantic identity is learned.
    fmask = ((prev2 >= K_VERB) & (prev2 < PAD) & (prev < N) & is_key).astype(f.dtype)

    if teach is None:
        teacher = jnp.zeros((toks.shape[0], 2 * N + 1))
    else:
        m, la, lb = teach
        teacher = jnp.concatenate(
            [m[:, None], jax.nn.one_hot(la, N), jax.nn.one_hot(lb, N)], -1
        )
    use_teacher = teach is not None

    uses_st_frame = model in ("weylDeltaSTL", "weylDelta2L", "weylHybridL")
    uses_scalar_delta = model in ("weylDeltaWriteL", "weylDeltaSTL")
    uses_two_gate_delta = model in ("weylDelta2L", "weylHybridL")
    uses_residual_delta = model == "weylHybridL"

    def frame_update(frame, x, teacher_t, phrase_final):
        if use_teacher:
            move = teacher_t[0]
            pa = teacher_t[1:1 + N]
            pb = teacher_t[1 + N:]
        else:
            move = phrase_final * jax.nn.sigmoid(x @ p["wmg"] + p["bmg"])[0]
            logits_a = (x @ p["wma"]) / tau
            logits_b = (x @ p["wmb"]) / tau
            if hard:
                move = (move > 0.5).astype(x.dtype)
                pa = jax.nn.one_hot(jnp.argmax(logits_a), N)
                pb = jax.nn.one_hot(jnp.argmax(logits_b), N)
            elif uses_st_frame:
                pa = _straight_through_one_hot(logits_a)
                pb = _straight_through_one_hot(logits_b)
            else:
                pa = jax.nn.softmax(logits_a)
                pb = jax.nn.softmax(logits_b)
        transform = move * soft_transposition(pa, pb) + (1 - move) * jnp.eye(N)
        return frame @ transform

    def update_slot(memory, addr, x, write_t):
        value = x @ p["wv"]
        if model == "weylL":
            gate = jax.nn.sigmoid(x @ p["wg"])[0]
            return memory + write_t * gate * jnp.outer(addr, value)

        old_value = addr @ memory
        # Soft frame mixtures have ||addr||^2 < 1. This normalized LMS step is
        # the exact rank-one least-squares correction along the current address.
        denom = jnp.dot(addr, addr) + 1e-6
        if uses_scalar_delta:
            beta = jax.nn.sigmoid(x @ p["wbeta_slot"] + p["bbeta_slot"])[0]
            correction = beta * (value - old_value)
        elif uses_two_gate_delta:
            erase = jax.nn.sigmoid(x @ p["werase"] + p["berase"])[0]
            write = jax.nn.sigmoid(x @ p["wwrite"] + p["bwrite"])[0]
            correction = write * value - erase * old_value
        else:  # Defensive: every enhanced Weyl variant is covered above.
            raise ValueError(model)
        return memory + write_t * jnp.outer(addr, correction) / denom

    if uses_residual_delta:
        normalize = lambda z: z / (jnp.linalg.norm(z) + 1e-6)

        def step(carry, inp):
            memory, frame, residual_state = carry
            x, lane_t, write_t, teacher_t, phrase_final = inp
            frame = frame_update(frame, x, teacher_t, phrase_final)
            addr = frame @ jax.nn.one_hot(lane_t, N)
            memory = update_slot(memory, addr, x, write_t)

            key = normalize(jax.nn.silu(x @ p["wk_res"]))
            query = normalize(jax.nn.silu(x @ p["wq_res"]))
            value = x @ p["wv_res"]
            beta = 2.0 * jax.nn.sigmoid(
                x @ p["wbeta_res"] + p["bbeta_res"]
            )[0]
            residual_state = (
                residual_state
                - beta * jnp.outer(residual_state @ key, key)
                + beta * jnp.outer(value, key)
            )
            route = jax.nn.sigmoid(x @ p["wres"] + p["bres"])[0]
            y = addr @ memory + route * (residual_state @ query)
            return (memory, frame, residual_state), y

        dk = p["wk_res"].shape[1]
        carry0 = (jnp.zeros((N, dv)), jnp.eye(N), jnp.zeros((dv, dk)))
    else:
        def step(carry, inp):
            memory, frame = carry
            x, lane_t, write_t, teacher_t, phrase_final = inp
            frame = frame_update(frame, x, teacher_t, phrase_final)
            addr = frame @ jax.nn.one_hot(lane_t, N)
            memory = update_slot(memory, addr, x, write_t)
            y = addr @ memory
            return (memory, frame), y

        carry0 = (jnp.zeros((N, dv)), jnp.eye(N))

    _, ys = jax.lax.scan(step, carry0, (f, lane, wmask, teacher, fmask))
    h = f + ys @ p["wo"]
    h = h + jax.nn.gelu(h @ p["mlp1"]) @ p["mlp2"]
    return h @ p["head"]


def fwd_weylL(p, toks, cfg, hard=False, tau=1.0, teach=None):
    return fwd_weyl_enhanced(p, toks, cfg, "weylL", hard, tau, teach)


def fwd_weylDeltaWriteL(p, toks, cfg, hard=False, tau=1.0, teach=None):
    return fwd_weyl_enhanced(
        p, toks, cfg, "weylDeltaWriteL", hard, tau, teach
    )


def fwd_weylDeltaSTL(p, toks, cfg, hard=False, tau=1.0, teach=None):
    return fwd_weyl_enhanced(p, toks, cfg, "weylDeltaSTL", hard, tau, teach)


def fwd_weylDelta2L(p, toks, cfg, hard=False, tau=1.0, teach=None):
    return fwd_weyl_enhanced(p, toks, cfg, "weylDelta2L", hard, tau, teach)


def fwd_weylHybridL(p, toks, cfg, hard=False, tau=1.0, teach=None):
    return fwd_weyl_enhanced(p, toks, cfg, "weylHybridL", hard, tau, teach)


def fwd_ramnetL(p, toks, cfg, hard=False, tau=1.0, topk=8):
    dv, dp = cfg["dv"], cfg["dp"]
    f = feats(p, toks)

    def addr(x):
        logits = ((x @ p["wa1"])[:, None] + (x @ p["wa2"])[None, :]).reshape(-1)
        if hard:
            return jax.nn.one_hot(jnp.argmax(logits), dp * dp)
        weights = jax.nn.softmax(logits / tau)
        if topk:
            kth = jax.lax.top_k(weights, topk)[0][-1]
            weights = jnp.where(weights >= kth, weights, 0.0)
            weights = weights / (jnp.sum(weights) + 1e-9)
        return weights

    def step(memory, x):
        a = addr(x)
        gate = jax.nn.sigmoid(x @ p["wg"])[0]
        memory = memory + gate * jnp.outer(a, x @ p["wv"])
        return memory, a @ memory

    _, ys = jax.lax.scan(step, jnp.zeros((dp * dp, dv)), f)
    h = f + ys @ p["wo"]
    h = h + jax.nn.gelu(h @ p["mlp1"]) @ p["mlp2"]
    return h @ p["head"]


def fwd_deltaL(p, toks, cfg, hard=False, tau=1.0):
    """Delta-rule fast-weight layer with no task-specific masks or lane frame."""
    del hard, tau
    dv = cfg["dv"]
    f = feats(p, toks)
    normalize = lambda z: z / (jnp.linalg.norm(z, axis=-1, keepdims=True) + 1e-6)
    k = normalize(jax.nn.silu(f @ p["wk"]))
    q = normalize(jax.nn.silu(f @ p["wq"]))
    v = f @ p["wv"]
    beta = 2.0 * jax.nn.sigmoid(f @ p["wbeta"] + p["bbeta"])[:, 0]

    def step(state, inp):
        kt, qt, vt, bt = inp
        state = state - bt * jnp.outer(state @ kt, kt) + bt * jnp.outer(vt, kt)
        return state, state @ qt

    dk = p["wk"].shape[1]
    _, ys = jax.lax.scan(step, jnp.zeros((dv, dk)), (k, q, v, beta))
    h = f + ys @ p["wo"]
    h = h + jax.nn.gelu(h @ p["mlp1"]) @ p["mlp2"]
    return h @ p["head"]


def fwd_ttrL(p, toks, cfg, hard=False, tau=1.0):
    """Parameter-free test-time-regression / delta fast-weight memory.

    This is the symbolic MQAR construction suggested by the fast-weight and
    test-time-regression literature.  A fixed one-token delay (the shortest
    possible "short convolution") pairs a value token with its preceding key.
    Keys and values use their exposed one-hot identities.  The delta update

        M[k] <- M[k] + (one_hot(v) - M[k])

    stores a new association exactly and implements last-write-wins.  Queries
    read M[key].  No gradient-trained parameters are required.
    """
    del p, cfg, hard, tau
    prev = jnp.concatenate([jnp.full((1,), -1, toks.dtype), toks[:-1]])
    is_value = (toks >= N) & (toks < N + NV) & (prev >= 0) & (prev < N)
    write_key = jnp.clip(prev, 0, N - 1)
    write_value = jnp.clip(toks - N, 0, NV - 1)
    query_key = jnp.clip(toks, 0, N - 1)

    def step(memory, inp):
        key_t, value_t, write_t, query_t = inp
        key_vec = jax.nn.one_hot(key_t, N, dtype=memory.dtype)
        target = jax.nn.one_hot(value_t, NV, dtype=memory.dtype)
        residual = target - memory[key_t]
        memory = memory + write_t.astype(memory.dtype) * jnp.outer(key_vec, residual)
        return memory, memory[query_t]

    _, logits = jax.lax.scan(
        step,
        jnp.zeros((N, NV), dtype=jnp.float32),
        (write_key, write_value, is_value, query_key),
    )
    # Rows are exact one-hot distributions at valid queries.  Scaling merely
    # makes the output compatible with the cross-entropy/logit interface.
    return 30.0 * logits


def fwd_linearL(p, toks, cfg, hard=False, tau=1.0):
    del hard, tau
    dv = cfg["dv"]
    f = feats(p, toks)

    def step(state, x):
        k = jax.nn.softmax(x @ p["wa1"])
        state = state + jnp.outer(k, x @ p["wv"])
        return state, k @ state

    _, ys = jax.lax.scan(step, jnp.zeros((cfg["dp"], dv)), f)
    h = f + ys @ p["wo"]
    h = h + jax.nn.gelu(h @ p["mlp1"]) @ p["mlp2"]
    return h @ p["head"]


# ------------------------------------------------------------------ training
LEARNING_THRESHOLDS = (0.50, 0.90, 0.95, 0.99, 1.00)


def evaluation_steps(
    steps: int,
    eval_every: int = 0,
    eval_until: int | None = None,
) -> set[int]:
    """Return validation steps.

    ``eval_every > 0`` gives a uniform schedule and therefore exact
    threshold-crossing steps when set to 1.  The default schedule is cheap for
    large task suites but dense near initialization, where structured models
    can converge before the old ``steps // 8`` logger emitted anything.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if eval_every < 0:
        raise ValueError("eval_every must be >= 0")
    if eval_until is not None and eval_until < 0:
        raise ValueError("eval_until must be >= 0")
    if eval_every:
        cutoff = steps if eval_until is None else min(steps, eval_until)
        points = {0, steps, *range(eval_every, cutoff + 1, eval_every)}
        if cutoff < steps:
            points.update(evaluation_steps(steps, 0))
        return points

    points = {0, 1, 2, 5, 10, 20, 50, 100, 200, steps}
    stride = max(1, steps // 8)
    points.update(range(stride, steps + 1, stride))
    return {step for step in points if 0 <= step <= steps}


def learning_milestones(curve, key: str):
    """First observed threshold crossings for one accuracy series."""
    out = {}
    for threshold in LEARNING_THRESHOLDS:
        label = f"{int(round(100 * threshold))}%"
        for row in sorted(curve, key=lambda item: item["step"]):
            if row[key] + 1e-12 >= threshold:
                out[label] = {
                    "step": int(row["step"]),
                    "examples_seen": int(row["examples_seen"]),
                    "supervised_queries_seen": int(row["supervised_queries_seen"]),
                    "elapsed_seconds": float(row["elapsed_seconds"]),
                }
                break
    return out


def curve_auc(curve, key: str, steps: int) -> float:
    """Trapezoidal validation-accuracy AUC, normalized to [0, 1]."""
    rows = sorted(curve, key=lambda item: item["step"])
    if not rows or steps <= 0:
        return float("nan")
    area = 0.0
    for left, right in zip(rows, rows[1:]):
        width = right["step"] - left["step"]
        area += width * (left[key] + right[key]) / 2.0
    return float(area / steps)


def masked_ce(logits, targ):
    mask = targ >= 0
    safe_targets = jnp.clip(targ, 0)
    ce = -jnp.take_along_axis(
        jax.nn.log_softmax(logits, axis=-1), safe_targets[..., None], axis=-1
    )[..., 0]
    return jnp.sum(ce * mask) / jnp.maximum(jnp.sum(mask), 1)


def parameter_count(params) -> int:
    return int(
        sum(np.prod(np.asarray(x).shape, dtype=np.int64) for x in jax.tree_util.tree_leaves(params))
    )


def run(
    model,
    task="swap_noise",
    T=160,
    pairs=8,
    n_ops=12,
    n_noise=6,
    n_updates=6,
    n_queries=None,
    steps=800,
    batch=32,
    seed=0,
    teacher=False,
    eval_every=0,
    eval_until=None,
    eval_batch=64,
    fresh=False,
    log=print,
):
    if optax is None:
        raise ModuleNotFoundError(
            "Training requires optax. Install it with `pip install optax`."
        )
    cfg = dict(dv=16, dp=11)
    qtag = pairs if n_queries is None else n_queries
    tag = (
        f"{model}{'+teach' if teacher else ''}_{task}_P{pairs}xT{T}"
        f"xO{n_ops}xN{n_noise}xU{n_updates}xQ{qtag}"
        f"xI{steps}xB{batch}_s{seed}"
    )
    p = init(jax.random.PRNGKey(seed), model)
    warmup_steps = min(50, max(1, steps - 1))
    sched = optax.warmup_cosine_decay_schedule(
        0.0, 3e-3, warmup_steps, steps, 3e-4
    )
    opt = optax.adamw(sched, weight_decay=1e-4)
    state = opt.init(p)
    fwd: Callable = {
        "weylL": fwd_weylL,
        "weylDeltaWriteL": fwd_weylDeltaWriteL,
        "weylDeltaSTL": fwd_weylDeltaSTL,
        "weylDelta2L": fwd_weylDelta2L,
        "weylHybridL": fwd_weylHybridL,
        "ramnetL": fwd_ramnetL,
        "linearL": fwd_linearL,
        "deltaL": fwd_deltaL,
        "ttrL": fwd_ttrL,
    }[model]

    def loss(params, toks, targ, tau, teacher_batch):
        if is_weyl_model(model):
            logits = jax.vmap(
                lambda t, m, a, b: fwd(
                    params,
                    t,
                    cfg,
                    tau=tau,
                    teach=(m, a, b) if teacher else None,
                )
            )(toks, *teacher_batch)
        else:
            logits = jax.vmap(lambda t: fwd(params, t, cfg, tau=tau))(toks)
        return masked_ce(logits, targ)

    @jax.jit
    def train_step(params, opt_state, toks, targ, tau, tm, ta, tb):
        value, grads = jax.value_and_grad(loss)(
            params, toks, targ, tau, (tm, ta, tb)
        )
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, value

    def accuracy(params, toks, targ, tm, ta, tb, hard):
        if is_weyl_model(model) and teacher:
            logits = jax.vmap(
                lambda t, m, a, b: fwd(
                    params, t, cfg, hard=hard, teach=(m, a, b)
                )
            )(toks, tm, ta, tb)
        else:
            logits = jax.vmap(lambda t: fwd(params, t, cfg, hard=hard))(toks)
        pred = jnp.argmax(logits, -1)
        mask = targ >= 0
        return jnp.sum((pred == targ) * mask) / jnp.maximum(jnp.sum(mask), 1)

    accuracy_jit = jax.jit(accuracy, static_argnames="hard")
    gen_kwargs = dict(
        T=T,
        pairs=pairs,
        task=task,
        n_ops=n_ops,
        n_noise=n_noise,
        n_updates=n_updates,
        n_queries=n_queries,
    )
    rng = np.random.default_rng(seed)
    vt, vg, vm, va, vb = gen(
        np.random.default_rng(999), eval_batch, **gen_kwargs
    )

    if model == "ttrL":
        # There are no slow weights to optimize.  Time the first compiled
        # validation pass, which is the complete wall-clock cost to a solution
        # for tasks this memory rule represents exactly.
        t0 = time.perf_counter()
        soft = float(accuracy_jit(p, vt, vg, vm, va, vb, hard=False))
        elapsed = time.perf_counter() - t0
        hard_acc = soft
        hist = [
            dict(
                step=0,
                loss=0.0 if soft == 1.0 else None,
                acc_soft=soft,
                acc_hard=hard_acc,
                examples_seen=0,
                supervised_queries_seen=0,
                elapsed_seconds=round(elapsed, 6),
            )
        ]
        log(
            f"  [{tag}] zero-shot test-time memory soft {soft:.3f} "
            f"hard {hard_acc:.3f} wall {elapsed:.6f}s"
        )
        return dict(
            tag=tag,
            model=model,
            model_description=MODEL_DESCRIPTIONS[model],
            parameter_count=parameter_count(p),
            task=task,
            zero_shot=True,
            seconds=round(elapsed, 6),
            curve=hist,
            milestones_soft=learning_milestones(hist, "acc_soft"),
            milestones_hard=learning_milestones(hist, "acc_hard"),
            auc_soft=soft,
            auc_hard=hard_acc,
            final_soft=soft,
            final_hard=hard_acc,
        )

    hist, start = [], 1
    checkpoint = f"ckpt_weyl_enhanced_{tag}.pkl"
    if fresh and os.path.exists(checkpoint):
        os.remove(checkpoint)
        log(f"  [{tag}] removed old checkpoint for a fresh learning curve")
    if os.path.exists(checkpoint):
        ck = pickle.load(open(checkpoint, "rb"))
        p = jax.tree_util.tree_map(jnp.asarray, ck["p"])
        state = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x,
            ck["state"],
        )
        hist, start = ck["hist"], ck["step"] + 1
        rng = np.random.default_rng(seed + ck["step"])
        log(f"  [{tag}] resumed at {start}")

    # Backward compatibility with checkpoints written before learning-speed
    # accounting was added.
    queries_per_sequence = pairs if n_queries is None else n_queries
    for row in hist:
        row.setdefault("examples_seen", int(row["step"]) * batch)
        row.setdefault(
            "supervised_queries_seen",
            int(row["step"]) * batch * queries_per_sequence,
        )
        row.setdefault("elapsed_seconds", -1.0)

    t0 = time.time()
    phase1 = max(1, int(0.4 * steps))
    eval_steps = evaluation_steps(steps, eval_every, eval_until)

    # Step zero matters for sample-efficiency comparisons and was absent from
    # the original benchmark.  Do not duplicate it when resuming a new-format
    # checkpoint.
    if start == 1 and not any(row.get("step") == 0 for row in hist):
        soft = float(accuracy_jit(p, vt, vg, vm, va, vb, hard=False))
        hard_acc = float(accuracy_jit(p, vt, vg, vm, va, vb, hard=True))
        hist.append(
            dict(
                step=0,
                loss=None,
                acc_soft=soft,
                acc_hard=hard_acc,
                examples_seen=0,
                supervised_queries_seen=0,
                elapsed_seconds=round(time.time() - t0, 3),
            )
        )
        log(f"  [{tag}] step 0 loss n/a soft {soft:.3f} hard {hard_acc:.3f}")

    previous_soft = set(learning_milestones(hist, "acc_soft"))
    previous_hard = set(learning_milestones(hist, "acc_hard"))

    for it in range(start, steps + 1):
        toks, targ, tm, ta, tb = gen(rng, batch, **gen_kwargs)
        tau = (
            2.0 - 1.2 * it / phase1
            if it <= phase1
            else 0.8 - 0.5 * (it - phase1) / max(1, steps - phase1)
        )
        p, state, value = train_step(
            p, state, toks, targ, jnp.float32(tau), tm, ta, tb
        )
        if it in eval_steps:
            soft = float(accuracy_jit(p, vt, vg, vm, va, vb, hard=False))
            hard_acc = float(accuracy_jit(p, vt, vg, vm, va, vb, hard=True))
            row = dict(
                step=it,
                loss=float(value),
                acc_soft=soft,
                acc_hard=hard_acc,
                examples_seen=it * batch,
                supervised_queries_seen=it * batch * queries_per_sequence,
                elapsed_seconds=round(time.time() - t0, 3),
            )
            hist.append(row)

            soft_now = set(learning_milestones(hist, "acc_soft"))
            hard_now = set(learning_milestones(hist, "acc_hard"))
            notes = []
            label_order = [f"{int(round(100 * t))}%" for t in LEARNING_THRESHOLDS]
            soft_new = [label for label in label_order if label in soft_now - previous_soft]
            hard_new = [label for label in label_order if label in hard_now - previous_hard]
            if soft_new:
                notes.append("soft>=" + ",".join(soft_new))
            if hard_new:
                notes.append("hard>=" + ",".join(hard_new))
            previous_soft, previous_hard = soft_now, hard_now
            suffix = f" milestones {'; '.join(notes)}" if notes else ""
            log(
                f"  [{tag}] step {it} loss {float(value):.4f} "
                f"soft {soft:.3f} hard {hard_acc:.3f}{suffix}"
            )

        # Save after validation so a checkpoint at the final step contains the
        # final curve point rather than the preceding one.
        if it % 100 == 0 or it == steps:
            host = lambda tree: jax.tree_util.tree_map(np.asarray, tree)
            with open(checkpoint, "wb") as fh:
                pickle.dump(
                    dict(p=host(p), state=host(state), hist=hist, step=it), fh
                )

    # A completed checkpoint from the old logger may contain the final model
    # state but not its final validation point.  Recover that measurement.
    if start > steps and not any(row.get("step") == steps for row in hist):
        soft = float(accuracy_jit(p, vt, vg, vm, va, vb, hard=False))
        hard_acc = float(accuracy_jit(p, vt, vg, vm, va, vb, hard=True))
        hist.append(
            dict(
                step=steps,
                loss=None,
                acc_soft=soft,
                acc_hard=hard_acc,
                examples_seen=steps * batch,
                supervised_queries_seen=steps * batch * queries_per_sequence,
                elapsed_seconds=round(time.time() - t0, 3),
            )
        )
        log(
            f"  [{tag}] recovered final checkpoint measurement at step {steps}: "
            f"soft {soft:.3f} hard {hard_acc:.3f}"
        )

    # Old checkpoints may lack the new accounting fields.  Fill them in so
    # milestone summaries remain usable after a resume.
    for row in hist:
        row.setdefault("examples_seen", int(row["step"]) * batch)
        row.setdefault(
            "supervised_queries_seen",
            int(row["step"]) * batch * queries_per_sequence,
        )
        row.setdefault("elapsed_seconds", -1.0)

    soft_milestones = learning_milestones(hist, "acc_soft")
    hard_milestones = learning_milestones(hist, "acc_hard")
    total_seconds = round(time.time() - t0, 3)
    return dict(
        tag=tag,
        model=model,
        model_description=MODEL_DESCRIPTIONS[model],
        parameter_count=parameter_count(p),
        task=task,
        seconds=total_seconds,
        seconds_per_optimizer_step=(round(total_seconds / steps, 6) if steps else None),
        curve=hist,
        milestones_soft=soft_milestones,
        milestones_hard=hard_milestones,
        auc_soft=round(curve_auc(hist, "acc_soft", steps), 6),
        auc_hard=round(curve_auc(hist, "acc_hard", steps), 6),
        final_soft=hist[-1]["acc_soft"],
        final_hard=hist[-1]["acc_hard"],
    )


def ceiling(
    task="swap_noise",
    n_seq=300,
    T=160,
    pairs=8,
    n_ops=12,
    n_noise=6,
    n_updates=6,
    n_queries=None,
):
    """Chance and an oracle that ignores every event after the initial prefix."""
    rng = np.random.default_rng(5)
    correct = total = 0
    for _ in range(n_seq):
        toks, targets, *_ = gen(
            rng,
            1,
            T,
            pairs,
            task,
            n_ops,
            n_noise,
            n_updates,
            n_queries,
        )
        toks, targets = np.asarray(toks)[0], np.asarray(targets)[0]
        initial: dict[int, int] = {}
        for i in range(0, 2 * pairs, 2):
            initial[int(toks[i])] = int(toks[i + 1]) - N
        for pos in np.where(targets >= 0)[0]:
            total += 1
            correct += int(initial.get(int(toks[pos]), -1) == targets[pos])
    return {
        "task": task,
        "chance": round(1 / NV, 3),
        "ignore_post_prefix_events": round(correct / max(total, 1), 3),
        "oracle": 1.0,
    }


def smoke_tasks(T=160, pairs=8, n_ops=4, n_noise=2, n_updates=3):
    """Cheap generator and teacher-signal checks for every registered task."""
    report = {}
    for i, task in enumerate(TASKS):
        toks, targ, tm, ta, tb = gen(
            np.random.default_rng(1000 + i),
            3,
            T,
            pairs,
            task,
            n_ops,
            n_noise,
            n_updates,
            pairs,
        )
        t = np.asarray(toks)
        g = np.asarray(targ)
        m, a, b = map(np.asarray, (tm, ta, tb))
        assert t.shape == (3, T) and g.shape == (3, T)
        assert np.all((0 <= t) & (t < VOCAB))
        assert np.all((g == -1) | ((0 <= g) & (g < NV)))
        assert np.all(np.sum(g >= 0, axis=1) == pairs)
        fires = np.argwhere(m > 0.5)
        for bi, pos in fires:
            assert pos >= 2
            assert token_is_op(t[bi, pos - 2], "swap")
            assert t[bi, pos - 1] == a[bi, pos]
            assert t[bi, pos] == b[bi, pos]
        report[task] = {
            "queries_per_sequence": int(np.sum(g[0] >= 0)),
            "teacher_swaps": int(np.sum(m[0])),
            "status": "ok",
        }
    return report


# ------------------------------------------------------------------ reconciliation demo
def reconcile_demo(n=32, d=64, writes=40, relabels=25, seed=0):
    """Constant-size checkpoint reconciliation with a lazy signed-perm frame."""
    r = np.random.default_rng(seed)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    roots, idx = [], {}
    for i, j in pairs:
        for si in (0, 1):
            for sj in (0, 1):
                idx[(i, j, si, sj)] = len(roots)
                roots.append((i, j, si, sj))
    slots = len(roots)
    ident = lambda: (np.arange(n), np.zeros(n, np.uint8))

    def compose(a, b):
        return b[0][a[0]], (a[1] ^ b[1][a[0]]).astype(np.uint8)

    def inverse(a):
        p, bits = a
        q = np.empty_like(p)
        q[p] = np.arange(n)
        return q, bits[q].astype(np.uint8)

    generators = []
    for i in range(n - 1):
        p = np.arange(n)
        p[[i, i + 1]] = p[[i + 1, i]]
        generators.append((p, np.zeros(n, np.uint8)))
    p = np.arange(n)
    p[[n - 2, n - 1]] = p[[n - 1, n - 2]]
    bits = np.zeros(n, np.uint8)
    bits[[n - 2, n - 1]] = 1
    generators.append((p, bits))

    def act(group, root):
        p, bits = group
        q = np.empty_like(p)
        q[p] = np.arange(n)
        i, j, si, sj = root
        oi, oj = q[i], q[j]
        osi, osj = si ^ bits[oi], sj ^ bits[oj]
        if oi > oj:
            oi, oj, osi, osj = oj, oi, osj, osi
        return int(oi), int(oj), int(osi), int(osj)

    physical = lambda group, root: idx[act(inverse(group), root)]
    bank = np.zeros((slots, d))
    group = ident()
    for _ in range(600):
        bank[physical(group, roots[r.integers(slots)])] = r.standard_normal(d)
    checkpoint1 = (bank.copy(), (group[0].copy(), group[1].copy()))
    truth, word = set(), ident()
    ops = (
        [("w", roots[r.integers(slots)]) for _ in range(writes)]
        + [("r", int(r.integers(len(generators)))) for _ in range(relabels)]
    )
    r.shuffle(ops)
    for kind, arg in ops:
        if kind == "w":
            slot = physical(group, arg)
            bank[slot] = r.standard_normal(d)
            truth.add(slot)
        else:
            group = compose(generators[arg], group)
            word = compose(generators[arg], word)
    checkpoint2 = (bank.copy(), (group[0].copy(), group[1].copy()))
    (bank1, group1), (bank2, group2) = checkpoint1, checkpoint2
    delta = compose(group2, inverse(group1))
    assert np.array_equal(delta[0], word[0]) and np.array_equal(delta[1], word[1])
    aligned = {int(s) for s in np.where(np.any(bank1 != bank2, 1))[0]}
    naive = {
        root_i
        for root_i in range(slots)
        if not np.array_equal(
            bank1[physical(group1, roots[root_i])],
            bank2[physical(group2, roots[root_i])],
        )
    }
    truth_logical = {idx[act(group2, roots[s])] for s in truth}
    precision_recall = lambda pred, target: (
        len(pred & target) / max(len(pred), 1),
        len(pred & target) / max(len(target), 1),
    )
    pa, ra = precision_recall(aligned, truth)
    pn, rn = precision_recall(naive, truth_logical)
    return {
        "slots": slots,
        "frame_diff_bytes": n + (n + 7) // 8,
        "frame_diff_equals_relabel_word": True,
        "aligned": {
            "flagged": len(aligned),
            "precision": round(pa, 3),
            "recall": round(ra, 3),
        },
        "naive": {
            "flagged": len(naive),
            "precision": round(pn, 3),
            "recall": round(rn, 3),
        },
    }


# ------------------------------------------------------------------ CLI
def parse_tasks(raw: str, fallback: str | None = None) -> list[str]:
    if raw == "all":
        return list(TASKS)
    if raw == "core":
        return list(CORE_TASKS)
    if not raw and fallback:
        return [fallback]
    tasks = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in tasks if x not in TASKS]
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}; use list-tasks")
    return tasks


def parse_models(raw: str) -> list[str]:
    aliases = {
        "enhanced": list(ENHANCED_MODELS),
        "weyl": list(WEYL_MODELS),
        "ablations": list(ABLATION_MODELS),
        "all": list(ALL_MODELS),
    }
    if raw in aliases:
        return aliases[raw]
    models = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [model for model in models if model not in ALL_MODELS]
    if unknown:
        raise ValueError(
            f"unknown models: {unknown}; use list-models or one of "
            f"{sorted(aliases)}"
        )
    return models


def smoke_models(T=96, pairs=8):
    """Forward and backward checks for every model without Optax."""
    cfg = dict(dv=16, dp=11)
    toks, targ, tm, ta, tb = gen(
        np.random.default_rng(2026),
        2,
        T,
        pairs,
        "swap_noise",
        4,
        2,
        2,
        pairs,
    )
    fwd_map = {
        "weylL": fwd_weylL,
        "weylDeltaWriteL": fwd_weylDeltaWriteL,
        "weylDeltaSTL": fwd_weylDeltaSTL,
        "weylDelta2L": fwd_weylDelta2L,
        "weylHybridL": fwd_weylHybridL,
        "deltaL": fwd_deltaL,
        "ttrL": fwd_ttrL,
        "ramnetL": fwd_ramnetL,
        "linearL": fwd_linearL,
    }
    report = {}
    for index, model in enumerate(ALL_MODELS):
        params = init(jax.random.PRNGKey(index), model)
        fwd = fwd_map[model]

        def batch_loss(current):
            if is_weyl_model(model):
                logits = jax.vmap(
                    lambda t, m, a, b: fwd(current, t, cfg, teach=None)
                )(toks, tm, ta, tb)
            else:
                logits = jax.vmap(lambda t: fwd(current, t, cfg))(toks)
            return masked_ce(logits, targ), logits

        loss_value, logits = batch_loss(params)
        assert logits.shape == (2, T, NV)
        assert bool(jnp.all(jnp.isfinite(logits)))
        grad_ok = True
        if model != "ttrL":
            grads = jax.grad(lambda current: batch_loss(current)[0])(params)
            leaves = jax.tree_util.tree_leaves(grads)
            grad_ok = all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
            assert grad_ok
        report[model] = {
            "parameters": parameter_count(params),
            "loss": round(float(loss_value), 6),
            "finite_gradients": grad_ok,
            "status": "ok",
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "train",
            "suite",
            "task-suite",
            "ceiling",
            "reconcile",
            "list-tasks",
            "list-models",
            "smoke",
            "smoke-models",
        ],
    )
    parser.add_argument(
        "--models",
        default="ablations",
        help=(
            "comma-separated models or alias: enhanced, weyl, ablations, all"
        ),
    )
    parser.add_argument("--task", default="swap_noise")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--ops", type=int, default=None)
    parser.add_argument(
        "--swaps",
        type=int,
        default=12,
        help="backward-compatible alias for --ops",
    )
    parser.add_argument("--noise", type=int, default=6)
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--queries", type=int, default=None)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--T", type=int, default=160)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help=(
            "validation interval in optimizer steps; 0 uses a cheap schedule "
            "dense near step zero, while 1 gives exact per-step crossings"
        ),
    )
    parser.add_argument(
        "--eval-until",
        type=int,
        default=None,
        help=(
            "when --eval-every is set, stop dense validation after this step "
            "and use the default sparse schedule thereafter"
        ),
    )
    parser.add_argument(
        "--eval-batch",
        type=int,
        default=64,
        help="number of fixed validation sequences used for learning curves",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="discard a matching checkpoint instead of resuming it",
    )
    parser.add_argument("--out", default="weyl_enhanced_results.json")
    args = parser.parse_args()
    n_ops = args.swaps if args.ops is None else args.ops

    if args.mode == "list-tasks":
        print(json.dumps({k: v["description"] for k, v in TASKS.items()}, indent=2))
        return
    if args.mode == "list-models":
        print(json.dumps(MODEL_DESCRIPTIONS, indent=2))
        return
    if args.mode == "smoke":
        print(
            json.dumps(
                {
                    "tasks": smoke_tasks(args.T, args.pairs),
                    "models": smoke_models(min(args.T, 96), args.pairs),
                },
                indent=2,
            )
        )
        return
    if args.mode == "smoke-models":
        print(json.dumps(smoke_models(min(args.T, 96), args.pairs), indent=2))
        return
    if args.mode == "reconcile":
        print(json.dumps(reconcile_demo(), indent=2))
        return
    if args.mode == "ceiling":
        print(
            json.dumps(
                ceiling(
                    args.task,
                    T=args.T,
                    pairs=args.pairs,
                    n_ops=n_ops,
                    n_noise=args.noise,
                    n_updates=args.updates,
                    n_queries=args.queries,
                ),
                indent=2,
            )
        )
        return

    models = parse_models(args.models)
    seeds = [int(s) for s in args.seeds.split(",")]

    if args.mode == "task-suite":
        tasks = parse_tasks(args.tasks or "core")
    elif args.mode == "suite":
        tasks = parse_tasks(args.tasks, fallback=args.task)
    else:
        tasks = parse_tasks(args.tasks, fallback=args.task)

    references = {
        task: ceiling(
            task,
            T=args.T,
            pairs=args.pairs,
            n_ops=n_ops,
            n_noise=args.noise,
            n_updates=args.updates,
            n_queries=args.queries,
        )
        for task in tasks
    }
    out = {
        "references": references,
        "reconciliation": reconcile_demo(),
        "config": vars(args),
        "model_descriptions": {model: MODEL_DESCRIPTIONS[model] for model in models},
        "runs": [],
    }
    for task in tasks:
        for model in models:
            for seed in seeds:
                out["runs"].append(
                    run(
                        model,
                        task=task,
                        T=args.T,
                        pairs=args.pairs,
                        n_ops=n_ops,
                        n_noise=args.noise,
                        n_updates=args.updates,
                        n_queries=args.queries,
                        steps=args.steps,
                        batch=args.batch,
                        seed=seed,
                        teacher=args.teacher,
                        eval_every=args.eval_every,
                        eval_until=args.eval_until,
                        eval_batch=args.eval_batch,
                        fresh=args.fresh,
                    )
                )
                with open(args.out, "w") as fh:
                    json.dump(out, fh, indent=2)
    print(
        json.dumps(
            [
                {
                    key: result[key]
                    for key in (
                        "model",
                        "task",
                        "tag",
                        "parameter_count",
                        "seconds",
                        "seconds_per_optimizer_step",
                        "final_soft",
                        "final_hard",
                        "milestones_soft",
                        "milestones_hard",
                        "auc_soft",
                        "auc_hard",
                    )
                }
                for result in out["runs"]
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
