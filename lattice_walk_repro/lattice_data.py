"""Finite-horizon lattice-walk sampling for public training runs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import random
from typing import Iterable

import torch


STEP_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def _points(values: Iterable[Iterable[int]] | None, *, default: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    if values is None:
        return default
    return tuple((int(x), int(y)) for x, y in values)


@dataclass(frozen=True)
class LatticeWalkConfig:
    """Configuration for a lattice walk conditioned on endpoint intentions."""

    top: int
    n_ctx: int
    holes: tuple[tuple[int, int], ...] = ()
    intentions: tuple[tuple[int, int], ...] = ((0, 0),)

    @classmethod
    def from_run_config(cls, run_config: dict) -> "LatticeWalkConfig":
        process_config = run_config.get("process_config", {})
        model_config = run_config.get("model_config", {})
        return cls(
            top=int(process_config.get("top", 20)),
            n_ctx=int(model_config["n_ctx"]),
            holes=_points(process_config.get("holes"), default=()),
            intentions=_points(process_config.get("intentions"), default=((0, 0),)),
        )


class LatticeWalkSampler:
    """Sample prefixes from valid walks by dynamic-programming completion counts."""

    def __init__(self, config: LatticeWalkConfig, *, seed: int = 0) -> None:
        if config.n_ctx + 1 > config.top:
            raise ValueError(f"n_ctx + 1 must not exceed top: {config.n_ctx + 1} > {config.top}")
        if not config.intentions:
            raise ValueError("At least one endpoint intention is required")

        self.config = config
        self.holes = set(config.holes)
        self.intentions = set(config.intentions)
        self.rng = random.Random(seed)
        total = self._completion_count(0, 0, 0)
        if total <= 0:
            raise ValueError("The configured lattice walk has no valid completions")

    def sample_batch(self, batch_size: int, device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return next-token inputs and targets with shape ``[batch, n_ctx]``."""
        sequences = torch.empty((batch_size, self.config.n_ctx + 1), dtype=torch.long)
        for row in range(batch_size):
            sequences[row] = torch.tensor(self._sample_prefix(self.config.n_ctx + 1), dtype=torch.long)
        sequences = sequences.to(device)
        return sequences[:, :-1], sequences[:, 1:]

    def _sample_prefix(self, length: int) -> list[int]:
        x = y = t = 0
        moves: list[int] = []
        for _ in range(length):
            weights: list[int] = []
            for dx, dy in STEP_DIRECTIONS:
                weights.append(self._completion_count(x + dx, y + dy, t + 1))
            move = self._weighted_choice(weights)
            dx, dy = STEP_DIRECTIONS[move]
            x += dx
            y += dy
            t += 1
            moves.append(move)
        return moves

    def _weighted_choice(self, weights: list[int]) -> int:
        total = sum(weights)
        if total <= 0:
            raise RuntimeError("Encountered a prefix with no valid continuations")
        threshold = self.rng.randrange(total)
        cumulative = 0
        for idx, weight in enumerate(weights):
            cumulative += weight
            if threshold < cumulative:
                return idx
        return len(weights) - 1

    @lru_cache(maxsize=None)
    def _completion_count(self, x: int, y: int, t: int) -> int:
        if (x, y) in self.holes or t > self.config.top:
            return 0
        if not self._can_reach_any_intention(x, y, t):
            return 0
        if t == self.config.top:
            return int((x, y) in self.intentions)
        return sum(self._completion_count(x + dx, y + dy, t + 1) for dx, dy in STEP_DIRECTIONS)

    def _can_reach_any_intention(self, x: int, y: int, t: int) -> bool:
        remaining = self.config.top - t
        for tx, ty in self.intentions:
            distance = abs(tx - x) + abs(ty - y)
            if distance <= remaining and (remaining - distance) % 2 == 0:
                return True
        return False
