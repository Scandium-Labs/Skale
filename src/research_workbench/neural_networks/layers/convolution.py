"""Convolution and pooling layers for 4-D ``(N, C, H, W)`` tensors.

The implementation uses explicit loops for clarity and correctness.  It is a
teaching/research implementation, not a performance convolution kernel.
"""

from __future__ import annotations

import numpy as np

from ..module import Module
from ..parameter import Parameter
from ..tensor import Tensor

__all__ = ["Conv2D", "MaxPool2D"]


def _pair(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    if isinstance(value, tuple | list):
        if len(value) != 2:
            raise ValueError(f"{name} must be an int or a pair")
        return int(value[0]), int(value[1])
    return int(value), int(value)


class Conv2D(Module):
    """2-D convolution with stride and zero padding.

    Weight shape is ``(out_channels, in_channels, kernel_h, kernel_w)`` and the
    forward value is

        y[n, oc, i, j] = sum_{ic, ki, kj} x[n, ic, i*s + ki, j*s + kj] * w[oc, ic, ki, kj] + b[oc].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        bias: bool = True,
        seed: int | None = None,
    ) -> None:
        if in_channels < 1 or out_channels < 1:
            raise ValueError("in_channels and out_channels must be positive")
        self.training = True
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding")
        if min(self.kernel_size) < 1 or min(self.stride) < 1 or min(self.padding) < 0:
            raise ValueError("kernel and stride must be positive; padding must be non-negative")
        rng = np.random.default_rng(seed)
        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        weight = rng.normal(
            0.0,
            np.sqrt(2.0 / max(fan_in, 1)),
            size=(out_channels, in_channels, *self.kernel_size),
        )
        self.weight = Parameter(weight, name="weight")
        self.bias = Parameter(np.zeros(out_channels), name="bias") if bias else None

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(input_shape) != 4:
            raise ValueError(f"Conv2D expects (N, C, H, W), got {input_shape}")
        _, _, height, width = input_shape
        out_h = (height + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        out_w = (width + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        return (input_shape[0], self.out_channels, out_h, out_w)

    def forward(self, x: Tensor) -> Tensor:
        if x.data.ndim != 4:
            raise ValueError(f"Conv2D expects a 4-D input, got shape {x.data.shape}")
        batch, channels, height, width = x.data.shape
        if channels != self.in_channels:
            raise ValueError(f"Conv2D expected {self.in_channels} input channels, got {channels}")
        padded = np.pad(
            x.data,
            (
                (0, 0),
                (0, 0),
                (self.padding[0], self.padding[0]),
                (self.padding[1], self.padding[1]),
            ),
            mode="constant",
        )
        out_h = (height + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        out_w = (width + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        out = np.zeros((batch, self.out_channels, out_h, out_w))
        kernel_h, kernel_w = self.kernel_size
        for n in range(batch):
            for oc in range(self.out_channels):
                for i in range(out_h):
                    row = i * self.stride[0]
                    for j in range(out_w):
                        column = j * self.stride[1]
                        window = padded[
                            n,
                            :,
                            row : row + kernel_h,
                            column : column + kernel_w,
                        ]
                        out[n, oc, i, j] = np.sum(window * self.weight.data[oc])
                if self.bias is not None:
                    out[n, oc] += self.bias.data[oc]
        children = (x, self.weight) if self.bias is None else (x, self.weight, self.bias)
        result = Tensor._wrap(out, children, "conv2d")
        if result.requires_grad:

            def _backward() -> None:
                if result.grad is None:
                    raise RuntimeError("backward called before gradient assignment")
                gradient = result.grad
                dw = np.zeros_like(self.weight.data)
                dx_padded = np.zeros_like(padded)
                db = np.zeros(self.out_channels) if self.bias is not None else None
                for n in range(batch):
                    for oc in range(self.out_channels):
                        for i in range(out_h):
                            row = i * self.stride[0]
                            for j in range(out_w):
                                column = j * self.stride[1]
                                g = gradient[n, oc, i, j]
                                dw[oc] += (
                                    g
                                    * padded[n, :, row : row + kernel_h, column : column + kernel_w]
                                )
                                dx_padded[
                                    n, :, row : row + kernel_h, column : column + kernel_w
                                ] += g * self.weight.data[oc]
                                if db is not None:
                                    db[oc] += g
                if self.weight.grad is None:
                    self.weight.grad = np.zeros_like(self.weight.data)
                self.weight.grad += dw
                if self.bias is not None and db is not None:
                    if self.bias.grad is None:
                        self.bias.grad = np.zeros_like(self.bias.data)
                    self.bias.grad += db
                if x.requires_grad:
                    dx = dx_padded[
                        :,
                        :,
                        self.padding[0] : self.padding[0] + height,
                        self.padding[1] : self.padding[1] + width,
                    ]
                    if x.grad is None:
                        x.grad = np.zeros_like(x.data)
                    x.grad += dx

            result._backward = _backward
        return result

    def get_config(self) -> dict:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "padding": self.padding,
            "bias": self.bias is not None,
        }


class MaxPool2D(Module):
    """Max pooling with stride (defaults to the kernel size) and zero padding."""

    def __init__(
        self,
        kernel_size: int | tuple[int, int] = 2,
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        self.training = True
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride if stride is not None else kernel_size, "stride")
        self.padding = _pair(padding, "padding")
        if min(self.kernel_size) < 1 or min(self.stride) < 1 or min(self.padding) < 0:
            raise ValueError("invalid pooling geometry")

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(input_shape) != 4:
            raise ValueError(f"MaxPool2D expects (N, C, H, W), got {input_shape}")
        _, _, height, width = input_shape
        out_h = (height + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        out_w = (width + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        return (input_shape[0], input_shape[1], out_h, out_w)

    def forward(self, x: Tensor) -> Tensor:
        if x.data.ndim != 4:
            raise ValueError(f"MaxPool2D expects a 4-D input, got shape {x.data.shape}")
        batch, channels, height, width = x.data.shape
        padded = np.pad(
            x.data,
            (
                (0, 0),
                (0, 0),
                (self.padding[0], self.padding[0]),
                (self.padding[1], self.padding[1]),
            ),
            mode="constant",
            constant_values=-np.inf,
        )
        out_h = (height + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        out_w = (width + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        out = np.zeros((batch, channels, out_h, out_w))
        flat_indices = np.zeros((batch, channels, out_h, out_w), dtype=np.int64)
        padded_shape = padded.shape
        for n in range(batch):
            for c in range(channels):
                for i in range(out_h):
                    row = i * self.stride[0]
                    for j in range(out_w):
                        column = j * self.stride[1]
                        window = padded[
                            n,
                            c,
                            row : row + self.kernel_size[0],
                            column : column + self.kernel_size[1],
                        ]
                        flat = int(np.argmax(window))
                        ki, kj = np.unravel_index(flat, window.shape)
                        out[n, c, i, j] = window[ki, kj]
                        flat_indices[n, c, i, j] = (
                            (n * padded_shape[1] + c) * padded_shape[2] * padded_shape[3]
                            + (row + ki) * padded_shape[3]
                            + (column + kj)
                        )
        result = Tensor._wrap(out, (x,), "maxpool2d")
        if result.requires_grad:

            def _backward() -> None:
                if result.grad is None:
                    raise RuntimeError("backward called before gradient assignment")
                dx_padded = np.zeros(padded_shape)
                flat_dx = dx_padded.reshape(-1)
                np.add.at(flat_dx, flat_indices.reshape(-1), result.grad.reshape(-1))
                dx = dx_padded[
                    :,
                    :,
                    self.padding[0] : self.padding[0] + height,
                    self.padding[1] : self.padding[1] + width,
                ]
                if x.grad is None:
                    x.grad = np.zeros_like(x.data)
                x.grad += dx

            result._backward = _backward
        return result

    def get_config(self) -> dict:
        return {
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "padding": self.padding,
        }
