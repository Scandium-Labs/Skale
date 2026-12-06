"""From-scratch neural network engine.

Public API::

    from research_workbench.neural_networks import Sequential, Dense, ReLU, Adam, MSELoss

    model = Sequential([Dense(2, 8), ReLU(), Dense(8, 1)])
"""

from .activations import (
    ELU,
    GELU,
    LeakyReLU,
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
    gelu,
    leaky_relu,
    relu,
    sigmoid,
    softmax,
    tanh,
)
from .graph import graph_description, topological_order
from .initializers import INITIALIZERS, get_initializer
from .layers import (
    BatchNorm1d,
    Conv2D,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    LayerNorm,
    MaxPool2D,
    MultiHeadAttention,
    PositionalEncoding,
    PositionwiseFeedForward,
    TransformerEncoder,
    TransformerEncoderBlock,
    scaled_dot_product_attention,
)
from .losses import (
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
    HingeLoss,
    HuberLoss,
    KLDivergenceLoss,
    MAELoss,
    MSELoss,
)
from .module import Module
from .optimizers import (
    SGD,
    AdaGrad,
    Adam,
    AdamW,
    Momentum,
    Optimizer,
    RMSProp,
    clip_grad_norm,
    get_optimizer,
)
from .parameter import Parameter
from .sequential import Sequential
from .targets import align_target, aligned_shape, prepare_targets
from .tensor import Tensor, grad_enabled, no_grad

__all__ = [
    "ELU",
    "GELU",
    "LeakyReLU",
    "ReLU",
    "Sigmoid",
    "Softmax",
    "Tanh",
    "gelu",
    "leaky_relu",
    "relu",
    "sigmoid",
    "softmax",
    "tanh",
    "graph_description",
    "topological_order",
    "INITIALIZERS",
    "get_initializer",
    "BatchNorm1d",
    "Dense",
    "Dropout",
    "Embedding",
    "Flatten",
    "LayerNorm",
    "Conv2D",
    "MaxPool2D",
    "MultiHeadAttention",
    "scaled_dot_product_attention",
    "PositionalEncoding",
    "PositionwiseFeedForward",
    "TransformerEncoder",
    "TransformerEncoderBlock",
    "BCELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "HingeLoss",
    "HuberLoss",
    "KLDivergenceLoss",
    "MAELoss",
    "MSELoss",
    "Module",
    "AdaGrad",
    "Adam",
    "AdamW",
    "Momentum",
    "Optimizer",
    "RMSProp",
    "SGD",
    "clip_grad_norm",
    "get_optimizer",
    "Parameter",
    "Sequential",
    "Tensor",
    "grad_enabled",
    "no_grad",
    "align_target",
    "aligned_shape",
    "prepare_targets",
]
