"""Recurrent next-token model for the lattice-walk experiments.

The submodule names ``rnn`` and ``output_layer`` match the released
checkpoints' ``state_dict`` keys (``rnn.weight_ih_l0``, ``output_layer.weight``,
...), so saved models load directly. ``forward_with_layer_states`` advances the
recurrence one position at a time because ``torch.nn.{RNN,GRU,LSTM}`` only
expose the top layer's full output sequence in a single call; the per-layer
hidden states at every position are gathered by stepping.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


_RNN_CLASSES: dict[str, type[nn.RNNBase]] = {
    "RNN": nn.RNN,
    "GRU": nn.GRU,
    "LSTM": nn.LSTM,
}


def _resolve_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    if value is None:
        return torch.float32
    dtype = getattr(torch, str(value).replace("torch.", ""), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported torch dtype {value!r}")
    return dtype


class RecurrentNextTokenModel(nn.Module):
    """One-hot tokens -> stacked recurrent core -> linear readout."""

    def __init__(self, rnn: nn.RNNBase, output_layer: nn.Linear) -> None:
        super().__init__()
        self.rnn = rnn
        self.output_layer = output_layer

    @property
    def vocab_size(self) -> int:
        return int(self.output_layer.out_features)

    def _encode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Map integer tokens to readout-compatible one-hot rows."""
        weight = self.output_layer.weight
        one_hot = F.one_hot(tokens.long(), num_classes=self.vocab_size)
        return one_hot.to(device=weight.device, dtype=weight.dtype)

    def _zero_state(self, batch: int, like: torch.Tensor):
        """Initial hidden (and cell, for LSTM) state matching ``self.rnn``."""
        directions = 2 if self.rnn.bidirectional else 1
        shape = (self.rnn.num_layers * directions, batch, self.rnn.hidden_size)
        h0 = like.new_zeros(shape)
        if isinstance(self.rnn, nn.LSTM):
            return h0, like.new_zeros(shape)
        return h0

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden_seq, _ = self.rnn(self._encode(tokens))
        return self.output_layer(hidden_seq)

    @torch.no_grad()
    def forward_with_layer_states(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return logits and every layer's hidden state at every position.

        ``layer_states`` has shape ``[num_layers, batch, positions, hidden]``;
        ``layer_states[k]`` is layer ``k``'s hidden state across the sequence.
        """
        self.to(tokens.device)
        encoded = self._encode(tokens)
        batch, positions, _ = encoded.shape

        # Roll the recurrence forward one step at a time, recording the hidden
        # state (the ``h`` component for LSTM) after each step, then stack.
        state = self._zero_state(batch, encoded)
        hidden_per_position = []
        for pos in range(positions):
            _, state = self.rnn(encoded[:, pos : pos + 1, :].contiguous(), state)
            hidden = state[0] if isinstance(state, tuple) else state
            hidden_per_position.append(hidden)
        layer_states = torch.stack(hidden_per_position, dim=2)

        logits = self.output_layer(self.rnn(encoded)[0])
        return logits, {"layer_states": layer_states, "logits": logits}


def build_recurrent_model(
    config: dict[str, Any], vocab_size: int, device: str | torch.device
) -> RecurrentNextTokenModel:
    """Build the recurrent model described by a saved run config."""
    model_config = config["model_config"]
    rnn_type = str(model_config.get("rnn_type", "LSTM")).upper()
    if rnn_type not in _RNN_CLASSES:
        raise ValueError(f"Unsupported rnn_type={rnn_type!r}")

    bidirectional = bool(model_config.get("bidirectional", False))
    hidden_size = int(model_config["hidden_size"])
    rnn = _RNN_CLASSES[rnn_type](
        input_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config.get("dropout", 0.0)),
        batch_first=True,
        bidirectional=bidirectional,
    )
    readout_in = hidden_size * (2 if bidirectional else 1)
    model = RecurrentNextTokenModel(rnn, nn.Linear(readout_in, vocab_size))
    return model.to(device=device, dtype=_resolve_dtype(model_config.get("dtype", torch.float32)))
