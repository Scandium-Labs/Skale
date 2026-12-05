"""Curated, offline concept explanations.

These are the deterministic fallback used when no AI provider is configured.
They explain the mathematics behind the workbench's implementations and are
intentionally concise; the documentation contains the longer derivations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["ConceptExplanation", "CONCEPTS", "get_explanation", "explain", "list_concepts"]


@dataclass(slots=True)
class ConceptExplanation:
    title: str
    definition: str
    mathematics: str
    intuition: str
    failure_modes: list[str] = field(default_factory=list)
    experiments: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)

    def to_text(self, level: str = "intro") -> str:
        lines = [self.title, "=" * len(self.title), "", self.definition, ""]
        if level != "definition":
            lines += ["Mathematics", "-" * 10, self.mathematics, ""]
            lines += ["Intuition", "-" * 8, self.intuition, ""]
        if self.failure_modes:
            lines += ["Failure modes", "-" * 13]
            lines += [f"  - {item}" for item in self.failure_modes]
            lines.append("")
        if self.experiments:
            lines += ["Experiments to run", "-" * 18]
            lines += [f"  - {item}" for item in self.experiments]
            lines.append("")
        if self.references:
            lines += ["References", "-" * 10]
            lines += [f"  - {item}" for item in self.references]
        return "\n".join(lines).rstrip()


CONCEPTS: dict[str, ConceptExplanation] = {
    "sigmoid": ConceptExplanation(
        title="Sigmoid (logistic) function",
        definition="A squashing function that maps any real number to (0, 1), used to turn a score into a probability for binary classification.",
        mathematics="σ(z) = 1 / (1 + e^{−z});  σ'(z) = σ(z)(1 − σ(z)). Implemented with the stable branch that never exponentiates a positive number.",
        intuition="Large positive scores approach 1, large negative scores approach 0. The derivative is largest at z = 0 and shrinks toward both tails, which is why very confident wrong predictions learn slowly.",
        failure_modes=[
            "Saturation: |z| large makes σ'(z) ≈ 0, so gradients vanish.",
            "Naive 1/(1+exp(−z)) overflows for z < −700; use the stable form.",
            "Using sigmoid outputs with mean squared error instead of cross-entropy weakens gradients.",
        ],
        experiments=[
            "Plot σ and σ' over [−10, 10] and mark the linear region.",
            "Compare gradient norms for logits of magnitude 1 vs 20.",
        ],
        references=["Goodfellow et al., Deep Learning (2016), ch. 6"],
    ),
    "cross_entropy": ConceptExplanation(
        title="Cross-entropy loss",
        definition="The negative log-likelihood of the observed labels under the model's predicted distribution. For binary labels it is binary cross-entropy; for one-hot labels it is categorical cross-entropy.",
        mathematics=(
            "Binary: L = −(1/n) Σ [y log p + (1−y) log(1−p)]. "
            "Multiclass: L = −(1/n) Σ_i log softmax(z_i)_{y_i}. "
            "Gradient with respect to logits is (p − y), which is clean and well-scaled."
        ),
        intuition="The loss punishes confident wrong predictions heavily. Its gradient does not saturate when the sigmoid or softmax does, unlike squared error on probabilities.",
        failure_modes=[
            "log(0) → −∞: clip probabilities or use log-sum-exp/logits formulations.",
            "Class imbalance changes the effective cost per class; consider class weights.",
            "Reporting unnormalised loss across batch sizes makes runs incomparable.",
        ],
        experiments=[
            "Compare BCE and MSE gradients at logits ±5.",
            "Train the same model with and without class weighting on an imbalanced split.",
        ],
        references=["Bishop, Pattern Recognition and Machine Learning (2006), §4.3"],
    ),
    "backpropagation": ConceptExplanation(
        title="Backpropagation",
        definition="Reverse-mode automatic differentiation of a scalar loss through a computation graph. It applies the chain rule from the output back to every parameter.",
        mathematics=(
            "For each node with inputs x and output y, store a local Jacobian ∂y/∂x. "
            "The backward pass multiplies the incoming gradient ∂L/∂y by that Jacobian and accumulates ∂L/∂x. "
            "For z = Wx + b, ∂L/∂W = (∂L/∂z) xᵀ and ∂L/∂b = ∂L/∂z."
        ),
        intuition="One forward pass records the graph; one backward pass reuses it. The cost is roughly the same as a second forward pass, independent of the number of parameters.",
        failure_modes=[
            "Forgetting to zero gradients accumulates stale updates.",
            "In-place operations can invalidate saved values needed by the backward pass.",
            "Broadcasting requires summing gradients back to the original shape.",
        ],
        experiments=[
            "Compare analytic gradients with central finite differences for a two-layer network.",
            "Inspect the graph node by node for a scalar expression.",
        ],
        references=[
            "Rumelhart et al. (1986)",
            "Baydin et al. (2018), Automatic differentiation in machine learning",
        ],
    ),
    "gradient_descent": ConceptExplanation(
        title="Gradient descent",
        definition="Iteratively move parameters opposite the gradient of the loss: θ ← θ − η∇L(θ).",
        mathematics="θ_{t+1} = θ_t − η ∇L(θ_t). For L = ½‖θ‖² the update is θ(1−η), so convergence requires 0 < η < 2 for this quadratic.",
        intuition="The gradient points uphill; stepping against it reduces the loss. The step size controls the trade-off between speed and stability.",
        failure_modes=[
            "η too large: oscillation or divergence.",
            "η too small: very slow convergence.",
            "Poor conditioning: the loss surface is steep in some directions and flat in others.",
        ],
        experiments=[
            "Sweep learning rates over [1e−4, 1] on a quadratic and record final loss.",
            "Compare batch, mini-batch and stochastic updates on the same objective.",
        ],
        references=["Boyd & Vandenberghe, Convex Optimization (2004)"],
    ),
    "adam": ConceptExplanation(
        title="Adam optimiser",
        definition="An adaptive optimiser that keeps exponentially decaying averages of the gradient (first moment) and squared gradient (second moment), with bias correction.",
        mathematics=(
            "m_t = β₁m_{t−1} + (1−β₁)g_t;  v_t = β₂v_{t−1} + (1−β₂)g_t²; "
            "m̂_t = m_t/(1−β₁ᵗ);  v̂_t = v_t/(1−β₂ᵗ);  θ ← θ − η m̂_t/(√v̂_t + ε)."
        ),
        intuition="Momentum smooths noisy directions; the second moment rescales each coordinate so that consistently small gradients still move. Bias correction prevents the first steps from being biased toward zero.",
        failure_modes=[
            "Weight decay in the gradient (L2) is not the same as AdamW's decoupled decay.",
            "Very large learning rates can still diverge.",
            "Adaptive methods may generalise differently from well-tuned SGD.",
        ],
        experiments=[
            "Compare Adam and SGD on Rosenbrock at matched learning rates.",
            "Compare Adam with L2 to AdamW on a small network.",
        ],
        references=["Kingma & Ba (2014)", "Loshchilov & Hutter (2019)"],
    ),
    "relu": ConceptExplanation(
        title="ReLU activation",
        definition="ReLU(x) = max(0, x), a piecewise-linear activation that is cheap and does not saturate for positive inputs.",
        mathematics="ReLU(x) = max(0, x); derivative is 1 for x > 0, 0 for x < 0, and undefined at 0 (implementations choose 0).",
        intuition="Positive activations pass through unchanged, so gradients do not shrink with magnitude. This speeds training but can permanently disable units whose inputs become negative.",
        failure_modes=[
            "Dead units: a large negative bias or step can make the unit output zero forever.",
            "Unbounded activations can contribute to exploding gradients.",
            "The kink at zero makes the loss non-smooth.",
        ],
        experiments=[
            "Measure the fraction of exactly-zero activations per layer during training.",
            "Compare ReLU, LeakyReLU and GELU on the same architecture.",
        ],
        references=["Nair & Hinton (2010)", "Glorot et al. (2011)"],
    ),
    "overfitting": ConceptExplanation(
        title="Overfitting",
        definition="A model fits training-specific noise rather than the underlying pattern, so validation performance diverges from training performance.",
        mathematics="Training loss continues to fall while validation loss rises or stops improving; the generalisation gap grows.",
        intuition="High-capacity models can memorise. Regularisation, more data, or a simpler model constrain the fit to patterns that transfer.",
        failure_modes=[
            "A single small validation split makes the gap noisy.",
            "Data leakage can make the gap look negative.",
            "Early stopping on the test set invalidates the test estimate.",
        ],
        experiments=[
            "Add weight decay and compare validation loss at a fixed epoch budget.",
            "Reduce capacity and check whether the gap closes.",
            "Use k-fold cross-validation to estimate variance.",
        ],
        references=["Hastie et al., The Elements of Statistical Learning (2009)"],
    ),
    "underfitting": ConceptExplanation(
        title="Underfitting",
        definition="The model is too simple, under-optimised, or missing information, so both training and validation performance stay poor.",
        mathematics="Training loss plateaus at a high value; increasing capacity or training time reduces it materially.",
        intuition="If the model cannot even fit the training data, the problem is capacity, optimisation, or features—not regularisation.",
        failure_modes=[
            "Confusing a slow optimiser with low capacity.",
            "Adding capacity when the learning rate is broken.",
            "Judging 'high' loss on an arbitrary scale without a baseline.",
        ],
        experiments=[
            "Train longer and inspect the loss slope.",
            "Compare a larger model on the same split.",
            "Check the loss of a trivial baseline (mean or majority class).",
        ],
        references=["Goodfellow et al., Deep Learning (2016), ch. 5"],
    ),
    "learning_rate": ConceptExplanation(
        title="Learning rate",
        definition="The step-size multiplier applied to the gradient update; the single most influential optimisation hyperparameter.",
        mathematics="θ_{t+1} = θ_t − η g_t. For a quadratic with curvature λ, stability requires η < 2/λ.",
        intuition="Too large overshoots and oscillates; too small crawls. Schedules trade a large early step for a small late step.",
        failure_modes=[
            "A rate that is fine for one layer scale is wrong for another.",
            "Adaptive optimisers change the effective per-parameter step.",
            "Warm-up matters for large models and small batches.",
        ],
        experiments=[
            "Sweep η on a log scale and plot final loss and epochs-to-target.",
            "Compare constant, cosine, and step-decay schedules.",
        ],
        references=["Bengio (2012), Practical recommendations for gradient-based training"],
    ),
    "dropout": ConceptExplanation(
        title="Dropout",
        definition="A stochastic regulariser that zeroes a fraction p of activations during training and rescales survivors by 1/(1−p).",
        mathematics="During training: a_i ← m_i a_i / (1−p), where m_i ~ Bernoulli(1−p). At inference: identity.",
        intuition="Dropout prevents co-adaptation by forcing the network to work with random subsets of units. It approximates an ensemble of subnetworks.",
        failure_modes=[
            "Leaving dropout on at inference adds noise and reduces accuracy.",
            "Dropout can slow convergence and interact poorly with batch normalisation.",
            "It is not a substitute for fixing leakage or label noise.",
        ],
        experiments=[
            "Sweep p ∈ {0, 0.1, 0.3, 0.5} with a fixed epoch budget.",
            "Compare training and validation curves for p=0 and p=0.3.",
        ],
        references=["Srivastava et al. (2014)"],
    ),
    "batch_normalisation": ConceptExplanation(
        title="Batch normalisation",
        definition="Normalise each feature across the batch to zero mean and unit variance, then apply learned scale and shift.",
        mathematics="x̂ = (x − μ_B)/√(σ_B² + ε);  y = γx̂ + β. Running statistics are used at inference.",
        intuition="Stabilises activation scale, allowing larger learning rates and reducing sensitivity to initialisation.",
        failure_modes=[
            "Small batches make batch statistics noisy.",
            "Train/eval mismatch if running statistics are not updated.",
            "It changes what 'batch size' means for regularisation.",
        ],
        experiments=[
            "Compare convergence with and without batch norm at the same learning rate.",
            "Inspect running mean/variance versus batch statistics.",
        ],
        references=["Ioffe & Szegedy (2015)"],
    ),
    "bias_variance": ConceptExplanation(
        title="Bias–variance trade-off",
        definition="Expected squared error decomposes into bias², variance, and irreducible noise.",
        mathematics="E[(y − f̂(x))²] = Bias(f̂(x))² + Var(f̂(x)) + σ².",
        intuition="Simple models have high bias and low variance; complex models have low bias and high variance. The best complexity depends on the data and sample size.",
        failure_modes=[
            "Tuning complexity on the test set.",
            "Ignoring variance across seeds.",
            "Assuming the trade-off is the only source of error (leakage and distribution shift are separate).",
        ],
        experiments=[
            "Sweep model capacity and plot train/validation error.",
            "Repeat runs across seeds and report variance.",
        ],
        references=["Geman et al. (1992)"],
    ),
    "pca": ConceptExplanation(
        title="Principal component analysis",
        definition="An orthogonal linear projection that maximises retained variance, computed from the SVD of the centred data matrix.",
        mathematics="Centre X, compute X = UΣVᵀ, project Z = XV_k. Explained variance of component j is σ_j²/(n−1).",
        intuition="PCA finds directions of greatest spread. It is unsupervised, so high-variance directions are not necessarily predictive.",
        failure_modes=[
            "Applying PCA before splitting can leak information.",
            "Unscaled features let large-unit features dominate.",
            "Assuming components are interpretable or class-relevant.",
        ],
        experiments=[
            "Compare PCA before and after standardisation.",
            "Plot cumulative explained variance and classification accuracy versus components.",
        ],
        references=["Jolliffe, Principal Component Analysis (2002)"],
    ),
    "kmeans": ConceptExplanation(
        title="K-means clustering",
        definition="Partition points into k clusters by alternating assignment to the nearest centroid and recomputation of centroids.",
        mathematics="Minimise J = Σ_k Σ_{x∈C_k} ‖x − μ_k‖². Lloyd's algorithm decreases J monotonically to a local optimum.",
        intuition="Each step cannot increase inertia, but the result depends on initialisation; k-means++ spreads initial centroids.",
        failure_modes=[
            "Assuming spherical, equal-variance clusters.",
            "Choosing k on the same data used for evaluation.",
            "Empty clusters and bad local minima.",
        ],
        experiments=[
            "Compare random and k-means++ initialisation over many seeds.",
            "Plot inertia and silhouette versus k.",
        ],
        references=["Arthur & Vassilvitskii (2007)"],
    ),
    "calibration": ConceptExplanation(
        title="Probability calibration",
        definition="Agreement between predicted probabilities and observed frequencies. A model can be accurate but overconfident.",
        mathematics="Expected calibration error = Σ_b (n_b/n)|acc(b) − conf(b)|. Brier score = mean (p − y)².",
        intuition="Reliability diagrams bin predictions by confidence and compare mean confidence to empirical accuracy.",
        failure_modes=[
            "Calibration measured on the test set after model selection.",
            "Calibration depends on the data distribution and can drift.",
            "Accuracy and calibration answer different questions.",
        ],
        experiments=[
            "Plot a reliability diagram before and after temperature scaling.",
            "Compare Brier score and ECE across models with similar accuracy.",
        ],
        references=["Guo et al. (2017), On Calibration of Modern Neural Networks"],
    ),
}


def list_concepts() -> list[str]:
    return sorted(CONCEPTS)


def get_explanation(topic: str) -> ConceptExplanation | None:
    key = topic.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "logistic": "sigmoid",
        "logistic_regression": "sigmoid",
        "bce": "cross_entropy",
        "crossentropy": "cross_entropy",
        "autodiff": "backpropagation",
        "backprop": "backpropagation",
        "sgd": "gradient_descent",
        "adamw": "adam",
        "batchnorm": "batch_normalisation",
        "batch_norm": "batch_normalisation",
        "bias_variance_tradeoff": "bias_variance",
        "bias_variance_trade_off": "bias_variance",
        "k_means": "kmeans",
    }
    return CONCEPTS.get(aliases.get(key, key))


def explain(topic: str, level: str = "intro") -> str:
    explanation = get_explanation(topic)
    if explanation is None:
        available = ", ".join(list_concepts())
        return f"No offline explanation for {topic!r}. Available topics: {available}."
    return explanation.to_text(level)
