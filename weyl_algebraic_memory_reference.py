#!/usr/bin/env python3
"""Standalone reference implementation of entropy-closed Weyl memory.

The goal is clarity, not peak throughput.  The file demonstrates four ideas:

1. A lazy Weyl/permutation frame maps logical lanes to physical memory slots.
2. Values live on a finite one-hot carrier instead of an unconstrained vector space.
3. Each operation is a learned Cayley tensor T[op, a, b, result].
4. Straight-through categorical projection closes every recurrent write over the carrier.

A local operation loss trains the selected Cayley-table entry immediately.  The
final query loss still trains the entire recurrent computation end to end.

Requirements:
    pip install torch numpy

Examples:
    python weyl_algebraic_memory_reference.py --task xor --steps 200
    python weyl_algebraic_memory_reference.py --task mixed --steps 300
    python weyl_algebraic_memory_reference.py --task mixed --ablation no-local
    python weyl_algebraic_memory_reference.py --task mixed --ablation continuous

This is an educational implementation.  It intentionally uses a Python loop over
operation steps and a dense Cayley tensor.  A production implementation would use
factorized operation laws and fused/chunkwise kernels.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import random
import time
from typing import Iterable

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


OP_NAMES = ("swap", "copy", "add", "xor", "max", "min")
OP_TO_ID = {name: i for i, name in enumerate(OP_NAMES)}
ALU_OPS = tuple(name for name in OP_NAMES if name != "swap")


@dataclasses.dataclass
class Batch:
    initial_values: Tensor      # [B, N]
    op_ids: Tensor              # [B, T]
    arg_a: Tensor               # [B, T]
    arg_b: Tensor               # [B, T]
    transition_targets: Tensor  # [B, T], -1 for pure frame operations
    query_lanes: Tensor         # [B, Q]
    query_targets: Tensor       # [B, Q]
    final_values: Tensor        # [B, N] in logical-lane order (evaluation oracle)


def _apply_operation(values: np.ndarray, frame: np.ndarray, op: str, a: int, b: int,
                     value_count: int) -> int:
    """Mutate the oracle state and return the operation-result target.

    ``frame[logical_lane]`` is the physical slot currently addressed by that lane.
    Swaps change only the frame.  ALU operations write a canonical value to the
    physical slot addressed by logical destination ``b``.
    """
    if op == "swap":
        frame[a], frame[b] = frame[b], frame[a]
        return -1

    va = int(values[frame[a]])
    vb = int(values[frame[b]])
    if op == "copy":
        result = va
    elif op == "add":
        result = (va + vb) % value_count
    elif op == "xor":
        result = va ^ vb
    elif op == "max":
        result = max(va, vb)
    elif op == "min":
        result = min(va, vb)
    else:
        raise ValueError(op)
    values[frame[b]] = result
    return result


def generate_batch(
    batch_size: int,
    lanes: int,
    value_count: int,
    operation_steps: int,
    task: str,
    device: torch.device,
    query_count: int = 2,
) -> Batch:
    if value_count & (value_count - 1):
        raise ValueError("value_count must be a power of two so XOR stays in range")
    if lanes < 2:
        raise ValueError("lanes must be at least 2")

    initial = np.random.randint(0, value_count, size=(batch_size, lanes), dtype=np.int64)
    op_ids = np.zeros((batch_size, operation_steps), dtype=np.int64)
    arg_a = np.zeros_like(op_ids)
    arg_b = np.zeros_like(op_ids)
    transition_targets = np.full_like(op_ids, -1)
    finals = np.zeros_like(initial)
    query_lanes = np.zeros((batch_size, query_count), dtype=np.int64)
    query_targets = np.zeros_like(query_lanes)

    if task == "xor":
        operation_pool: Iterable[str] = ("xor",)
    elif task == "mixed":
        operation_pool = OP_NAMES
    else:
        raise ValueError(f"unknown task: {task}")

    for row in range(batch_size):
        physical_values = initial[row].copy()
        frame = np.arange(lanes, dtype=np.int64)
        for step in range(operation_steps):
            op = random.choice(tuple(operation_pool))
            a, b = random.sample(range(lanes), 2)
            op_ids[row, step] = OP_TO_ID[op]
            arg_a[row, step] = a
            arg_b[row, step] = b
            transition_targets[row, step] = _apply_operation(
                physical_values, frame, op, a, b, value_count
            )
        finals[row] = physical_values[frame]
        query_lanes[row] = np.random.choice(lanes, size=query_count, replace=query_count > lanes)
        query_targets[row] = finals[row, query_lanes[row]]

    to_tensor = lambda array: torch.as_tensor(array, device=device)
    return Batch(
        initial_values=to_tensor(initial),
        op_ids=to_tensor(op_ids),
        arg_a=to_tensor(arg_a),
        arg_b=to_tensor(arg_b),
        transition_targets=to_tensor(transition_targets),
        query_lanes=to_tensor(query_lanes),
        query_targets=to_tensor(query_targets),
        final_values=to_tensor(finals),
    )


def straight_through_one_hot(logits: Tensor, temperature: float = 1.0) -> Tensor:
    """One-hot in the forward pass, softmax Jacobian in the backward pass."""
    soft = F.softmax(logits / temperature, dim=-1)
    hard = F.one_hot(soft.argmax(dim=-1), soft.shape[-1]).to(soft.dtype)
    return soft + (hard - soft).detach()


def gather_lanes(memory: Tensor, physical_index: Tensor) -> Tensor:
    """Read one physical slot per batch element from [B, N, D] memory."""
    batch_index = torch.arange(memory.shape[0], device=memory.device)
    return memory[batch_index, physical_index]


def scatter_lanes(memory: Tensor, physical_index: Tensor, values: Tensor) -> Tensor:
    """Functional one-slot write, avoiding in-place autograd hazards."""
    one_hot_address = F.one_hot(physical_index, memory.shape[1]).to(memory.dtype)
    return memory * (1.0 - one_hot_address.unsqueeze(-1)) + one_hot_address.unsqueeze(-1) * values.unsqueeze(1)


class WeylAlgebraicMemory(nn.Module):
    """Lazy permutation frame plus an entropy-closed finite value algebra."""

    def __init__(self, value_count: int, operation_count: int = len(OP_NAMES)) -> None:
        super().__init__()
        self.value_count = value_count
        # Near-zero initialization avoids imposing an identity bias.  A local
        # transition target can establish the winning result immediately.
        self.cayley_logits = nn.Parameter(
            1e-4 * torch.randn(operation_count, value_count, value_count, value_count)
        )

    def forward(self, batch: Batch, temperature: float = 1.0) -> tuple[Tensor, Tensor]:
        batch_size, lanes = batch.initial_values.shape
        memory = F.one_hot(batch.initial_values, self.value_count).float()
        frame = torch.arange(lanes, device=memory.device).expand(batch_size, lanes).clone()
        transition_logits = []
        batch_index = torch.arange(batch_size, device=memory.device)

        for step in range(batch.op_ids.shape[1]):
            op = batch.op_ids[:, step]
            a = batch.arg_a[:, step]
            b = batch.arg_b[:, step]
            physical_a = frame[batch_index, a]
            physical_b = frame[batch_index, b]

            value_a = gather_lanes(memory, physical_a)
            value_b = gather_lanes(memory, physical_b)

            # Bilinear indexing supports soft values during backpropagation and
            # becomes an exact table lookup because recurrent state is one-hot.
            table = self.cayley_logits[op]  # [B, V, V, V]
            pair = torch.einsum("bi,bj->bij", value_a, value_b)
            logits = torch.einsum("bij,bijk->bk", pair, table)
            transition_logits.append(logits)
            candidate = straight_through_one_hot(logits, temperature)

            is_swap = op.eq(OP_TO_ID["swap"])
            # ALU writeback: logical destination b receives a canonical vertex.
            write_mask = (~is_swap).to(memory.dtype).unsqueeze(-1)
            old_b = gather_lanes(memory, physical_b)
            new_b = write_mask * candidate + (1.0 - write_mask) * old_b
            memory = scatter_lanes(memory, physical_b, new_b)

            # Weyl action: swap logical-to-physical addresses, not the memory bank.
            old_a = frame[batch_index, a]
            old_b_index = frame[batch_index, b]
            swap_mask = is_swap.to(frame.dtype)
            next_a = swap_mask * old_b_index + (1 - swap_mask) * old_a
            next_b = swap_mask * old_a + (1 - swap_mask) * old_b_index
            frame = frame.scatter(1, a.unsqueeze(1), next_a.unsqueeze(1))
            frame = frame.scatter(1, b.unsqueeze(1), next_b.unsqueeze(1))

        logical_memory = memory.gather(
            1, frame.unsqueeze(-1).expand(-1, -1, self.value_count)
        )
        return logical_memory, torch.stack(transition_logits, dim=1)


class ContinuousFastWeightBaseline(nn.Module):
    """A small continuous recurrent baseline with no categorical closure.

    It receives the same exact lane addresses, but ALU results are dense vectors
    produced by an MLP and are trained only through final query supervision.
    Repeated operations therefore compose unconstrained continuous states.
    """

    def __init__(self, value_count: int, hidden_size: int = 48) -> None:
        super().__init__()
        self.value_count = value_count
        self.value_embedding = nn.Embedding(value_count, hidden_size)
        self.op_embedding = nn.Embedding(len(OP_NAMES), hidden_size)
        self.transition = nn.Sequential(
            nn.Linear(3 * hidden_size, 2 * hidden_size),
            nn.GELU(),
            nn.Linear(2 * hidden_size, hidden_size),
        )
        self.decoder = nn.Linear(hidden_size, value_count)

    def forward(self, batch: Batch) -> Tensor:
        batch_size, lanes = batch.initial_values.shape
        memory = self.value_embedding(batch.initial_values)
        frame = torch.arange(lanes, device=memory.device).expand(batch_size, lanes).clone()
        batch_index = torch.arange(batch_size, device=memory.device)

        for step in range(batch.op_ids.shape[1]):
            op = batch.op_ids[:, step]
            a = batch.arg_a[:, step]
            b = batch.arg_b[:, step]
            physical_a = frame[batch_index, a]
            physical_b = frame[batch_index, b]
            value_a = gather_lanes(memory, physical_a)
            value_b = gather_lanes(memory, physical_b)
            candidate = self.transition(
                torch.cat([self.op_embedding(op), value_a, value_b], dim=-1)
            )

            is_swap = op.eq(OP_TO_ID["swap"])
            write_mask = (~is_swap).float().unsqueeze(-1)
            old_b = gather_lanes(memory, physical_b)
            memory = scatter_lanes(
                memory, physical_b, write_mask * candidate + (1 - write_mask) * old_b
            )

            old_a = frame[batch_index, a]
            old_b_index = frame[batch_index, b]
            swap_mask = is_swap.to(frame.dtype)
            frame = frame.scatter(
                1, a.unsqueeze(1), (swap_mask * old_b_index + (1 - swap_mask) * old_a).unsqueeze(1)
            )
            frame = frame.scatter(
                1, b.unsqueeze(1), (swap_mask * old_a + (1 - swap_mask) * old_b_index).unsqueeze(1)
            )

        logical_memory = memory.gather(
            1, frame.unsqueeze(-1).expand(-1, -1, memory.shape[-1])
        )
        return self.decoder(logical_memory)


@torch.no_grad()
def evaluate(model: nn.Module, task: str, lanes: int, value_count: int,
             operation_steps: int, batch_size: int, device: torch.device,
             query_count: int) -> float:
    model.eval()
    batch = generate_batch(
        batch_size, lanes, value_count, operation_steps, task, device, query_count
    )
    if isinstance(model, WeylAlgebraicMemory):
        logits, _ = model(batch, temperature=0.25)
    else:
        logits = model(batch)
    return logits.argmax(dim=-1).eq(batch.final_values).float().mean().item()


def train(args: argparse.Namespace) -> dict[str, float | int | str]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    if args.ablation == "continuous":
        model: nn.Module = ContinuousFastWeightBaseline(args.values, args.hidden).to(device)
    else:
        model = WeylAlgebraicMemory(args.values).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    start = time.perf_counter()
    best = 0.0
    first_above_ceiling = -1

    # A fresh random state is expected to get many final lanes right simply
    # because they were never touched.  This measured baseline is more useful
    # than chance accuracy for state-editing tasks.
    untouched_ceiling = estimate_ignore_operations_ceiling(
        args.task, args.lanes, args.values, args.operations, 4096, device,
        args.queries
    )

    for step in range(1, args.steps + 1):
        model.train()
        batch = generate_batch(
            args.batch, args.lanes, args.values, args.operations, args.task, device,
            args.queries
        )
        optimizer.zero_grad(set_to_none=True)

        if isinstance(model, WeylAlgebraicMemory):
            query_logits, transition_logits = model(
                batch, temperature=max(0.25, 1.5 - step / max(args.steps, 1))
            )
            selected = query_logits.gather(
                1, batch.query_lanes.unsqueeze(-1).expand(-1, -1, args.values)
            )
            query_loss = F.cross_entropy(
                selected.reshape(-1, args.values), batch.query_targets.reshape(-1)
            )
            valid = batch.transition_targets.ge(0)
            if valid.any() and args.ablation != "no-local":
                local_loss = F.cross_entropy(
                    transition_logits[valid], batch.transition_targets[valid]
                )
            else:
                local_loss = query_loss.new_zeros(())
            loss = query_loss + args.local_weight * local_loss
        else:
            query_logits = model(batch)
            selected = query_logits.gather(
                1, batch.query_lanes.unsqueeze(-1).expand(-1, -1, args.values)
            )
            query_loss = F.cross_entropy(
                selected.reshape(-1, args.values), batch.query_targets.reshape(-1)
            )
            local_loss = query_loss.new_zeros(())
            loss = query_loss

        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            accuracy = evaluate(
                model, args.task, args.lanes, args.values, args.operations,
                args.eval_batch, device, args.queries
            )
            best = max(best, accuracy)
            if first_above_ceiling < 0 and accuracy > untouched_ceiling:
                first_above_ceiling = step
            print(
                f"step={step:4d} loss={loss.item():.4f} "
                f"query={query_loss.item():.4f} local={local_loss.item():.4f} "
                f"accuracy={accuracy:.3f} ignore_ops={untouched_ceiling:.3f}"
            )

    elapsed = time.perf_counter() - start
    return {
        "architecture": args.ablation,
        "task": args.task,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "final_accuracy": accuracy,
        "best_accuracy": best,
        "ignore_operations_ceiling": untouched_ceiling,
        "first_step_above_ceiling": first_above_ceiling,
        "seconds": elapsed,
    }


@torch.no_grad()
def estimate_ignore_operations_ceiling(task: str, lanes: int, value_count: int,
                                       operation_steps: int, samples: int,
                                       device: torch.device,
                                       query_count: int) -> float:
    batch = generate_batch(
        samples, lanes, value_count, operation_steps, task, device, query_count
    )
    return batch.initial_values.eq(batch.final_values).float().mean().item()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("xor", "mixed"), default="xor")
    parser.add_argument(
        "--ablation", choices=("algebraic", "no-local", "continuous"),
        default="algebraic"
    )
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--values", type=int, default=16)
    parser.add_argument("--operations", type=int, default=6)
    parser.add_argument("--queries", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-batch", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--local-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    result = train(parse_args())
    print("\nsummary")
    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
