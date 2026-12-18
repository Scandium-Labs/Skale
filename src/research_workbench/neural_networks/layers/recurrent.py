"""Vanilla RNN, GRU and LSTM cells and sequence wrappers.

Sequence layout is batch-first: ``(batch, sequence, input_size)``.  The wrappers
return ``(outputs, state)``; for LSTM the state is ``(hidden, cell)``.

These are transparent teaching implementations.  They use Python loops over the
sequence and are not optimised for long sequences or large batches.
"""

from __future__ import annotations

import numpy as np

from ..module import Module
from ..tensor import Tensor
from .dense import Dense

__all__ = ["RNNCell", "GRUCell", "LSTMCell", "RNN"]


class RNNCell(Module):
    def __init__(self, input_size: int, hidden_size: int, seed: int | None = None) -> None:
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive")
        self.training = True
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        base = 0 if seed is None else int(seed)
        self.input_proj = Dense(input_size, hidden_size, seed=base)
        self.hidden_proj = Dense(hidden_size, hidden_size, seed=base + 1)

    def forward(self, x: Tensor, hidden: Tensor) -> Tensor:
        if x.data.ndim != 2 or x.data.shape[1] != self.input_size:
            raise ValueError(f"expected (batch, {self.input_size}), got {x.data.shape}")
        if hidden.data.ndim != 2 or hidden.data.shape[1] != self.hidden_size:
            raise ValueError(
                f"expected hidden (batch, {self.hidden_size}), got {hidden.data.shape}"
            )
        return (self.input_proj(x) + self.hidden_proj(hidden)).tanh()

    def get_config(self) -> dict:
        return {"input_size": self.input_size, "hidden_size": self.hidden_size}


class GRUCell(Module):
    def __init__(self, input_size: int, hidden_size: int, seed: int | None = None) -> None:
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive")
        self.training = True
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        base = 0 if seed is None else int(seed)
        self.input_proj = Dense(input_size, 3 * hidden_size, seed=base)
        self.hidden_proj = Dense(hidden_size, 3 * hidden_size, seed=base + 1)

    def forward(self, x: Tensor, hidden: Tensor) -> Tensor:
        input_gates = self.input_proj(x)
        hidden_gates = self.hidden_proj(hidden)
        size = self.hidden_size
        reset = (input_gates[:, :size] + hidden_gates[:, :size]).sigmoid()
        update = (input_gates[:, size : 2 * size] + hidden_gates[:, size : 2 * size]).sigmoid()
        candidate = (input_gates[:, 2 * size :] + reset * hidden_gates[:, 2 * size :]).tanh()
        return (1.0 - update) * hidden + update * candidate

    def get_config(self) -> dict:
        return {"input_size": self.input_size, "hidden_size": self.hidden_size}


class LSTMCell(Module):
    def __init__(self, input_size: int, hidden_size: int, seed: int | None = None) -> None:
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive")
        self.training = True
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        base = 0 if seed is None else int(seed)
        self.input_proj = Dense(input_size, 4 * hidden_size, seed=base)
        self.hidden_proj = Dense(hidden_size, 4 * hidden_size, seed=base + 1)

    def forward(  # type: ignore[override]
        self, x: Tensor, state: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, Tensor]:
        hidden, cell = state
        gates = self.input_proj(x) + self.hidden_proj(hidden)
        size = self.hidden_size
        input_gate = gates[:, :size].sigmoid()
        forget_gate = gates[:, size : 2 * size].sigmoid()
        candidate = gates[:, 2 * size : 3 * size].tanh()
        output_gate = gates[:, 3 * size :].sigmoid()
        new_cell = forget_gate * cell + input_gate * candidate
        new_hidden = output_gate * new_cell.tanh()
        return new_hidden, new_cell

    def get_config(self) -> dict:
        return {"input_size": self.input_size, "hidden_size": self.hidden_size}


class RNN(Module):
    """Sequence wrapper for RNN, GRU or LSTM cells."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        cell: str = "rnn",
        return_sequences: bool = True,
        seed: int | None = None,
    ) -> None:
        if cell not in {"rnn", "gru", "lstm"}:
            raise ValueError("cell must be 'rnn', 'gru' or 'lstm'")
        self.training = True
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.cell_type = cell
        self.return_sequences = bool(return_sequences)
        self.cell: RNNCell | GRUCell | LSTMCell
        if cell == "rnn":
            self.cell = RNNCell(input_size, hidden_size, seed=seed)
        elif cell == "gru":
            self.cell = GRUCell(input_size, hidden_size, seed=seed)
        else:
            self.cell = LSTMCell(input_size, hidden_size, seed=seed)

    def zero_state(self, batch_size: int) -> Tensor | tuple[Tensor, Tensor]:
        hidden = Tensor(np.zeros((batch_size, self.hidden_size)))
        if self.cell_type == "lstm":
            return hidden, Tensor(np.zeros((batch_size, self.hidden_size)))
        return hidden

    def forward(self, x: Tensor, initial_state=None):
        if x.data.ndim != 3 or x.data.shape[2] != self.input_size:
            raise ValueError(f"expected (batch, sequence, {self.input_size}), got {x.data.shape}")
        batch, sequence, _ = x.data.shape
        state = self.zero_state(batch) if initial_state is None else initial_state
        outputs: list[Tensor] = []
        for step in range(sequence):
            token = x[:, step, :]
            if self.cell_type == "lstm":
                lstm = self.cell
                if not isinstance(lstm, LSTMCell) or not isinstance(state, tuple):
                    raise RuntimeError("invalid LSTM state or cell")
                hidden, cell = lstm.forward(token, state)
                state = (hidden, cell)
                outputs.append(hidden)
            else:
                recurrent = self.cell
                if not isinstance(recurrent, (RNNCell, GRUCell)) or not isinstance(state, Tensor):
                    raise RuntimeError("invalid recurrent state or cell")
                state = recurrent.forward(token, state)
                outputs.append(state)
        output = Tensor.stack(outputs, axis=1) if self.return_sequences else outputs[-1]
        return output, state

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(input_shape) != 3:
            raise ValueError("RNN expects (batch, sequence, features)")
        if self.return_sequences:
            return (input_shape[0], input_shape[1], self.hidden_size)
        return (input_shape[0], self.hidden_size)

    def get_config(self) -> dict:
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "cell": self.cell_type,
            "return_sequences": self.return_sequences,
        }
