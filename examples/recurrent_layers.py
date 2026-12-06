"""Recurrent layers demo: vanilla RNN, GRU and LSTM."""

from __future__ import annotations

import numpy as np

from research_workbench.neural_networks import RNN, Tensor


def main() -> None:
    rng = np.random.default_rng(0)
    x_values = rng.normal(size=(2, 5, 8))
    for cell in ("rnn", "gru", "lstm"):
        model = RNN(input_size=8, hidden_size=16, cell=cell, seed=0)
        x = Tensor(x_values, requires_grad=True)
        output, state = model(x)
        (output**2).sum().backward()
        print(
            f"{cell:>3}: output={tuple(output.shape)} parameters={model.n_parameters} "
            f"gradient_finite={np.all(np.isfinite(x.grad))}"
        )

    model = RNN(8, 16, cell="lstm", return_sequences=False, seed=0)
    output, (hidden, cell_state) = model(Tensor(x_values))
    print("final-only:", output.shape, hidden.shape, cell_state.shape)


if __name__ == "__main__":
    main()
