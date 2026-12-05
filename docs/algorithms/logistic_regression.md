# Logistic regression, from question to diagnosis

This is the canonical learning structure used for every algorithm in the workbench.

## 1. Problem definition

Given features $\mathbf{x}\in\mathbb{R}^d$ and binary labels $y\in\{0,1\}$, estimate the conditional probability

$$
P(y=1\mid \mathbf{x}).
$$

## 2. Mathematical model

$$
z = \mathbf{w}^\top\mathbf{x} + b, \qquad
p = \sigma(z) = \frac{1}{1+e^{-z}}.
$$

The log-odds are linear in the features:

$$
\log\frac{p}{1-p} = z.
$$

## 3. Assumptions

- Observations are independent.
- The log-odds are linear in the supplied features.
- The decision boundary is a hyperplane.
- Labels are not systematically noisy (otherwise the fit is biased toward the noise).

## 4. Loss

Binary cross-entropy:

$$
L(\mathbf{w},b) = -\frac{1}{n}\sum_{i=1}^n \left[y_i\log p_i + (1-y_i)\log(1-p_i)\right] + \frac{\lambda}{2}\lVert\mathbf{w}\rVert^2.
$$

## 5. Derivation of the gradient

Let $g_i = \partial L/\partial z_i$. Differentiating the loss:

$$
g_i = p_i - y_i.
$$

Chain rule through $z_i = \mathbf{w}^\top\mathbf{x}_i+b$:

$$
\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{n}\sum_i (p_i-y_i)\mathbf{x}_i + \lambda\mathbf{w},
\qquad
\frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i-y_i).
$$

The implementation computes exactly this, with class weights and a stable sigmoid.

## 6. Step-by-step numerical example

Take $x=2$, $y=1$, current $w=3$, $b=1$:

1. $z = 3\cdot2+1=7$.
2. $p=\sigma(7)\approx0.9991$.
3. $p-y\approx-0.0009$.
4. $\partial L/\partial w \approx -0.0009\cdot2=-0.0018$.
5. With $\eta=0.1$: $w \leftarrow 3+0.00018$.

The confident correct prediction produces a tiny update. If $y=0$ instead, $p-y\approx0.9991$ and the update is large — this asymmetry is why cross-entropy is preferred over squared error on probabilities.

## 7. Implementation

```python
from research_workbench.models import LogisticRegression

model = LogisticRegression(
    learning_rate=0.5,
    epochs=500,
    l2=1e-4,
    class_weight="balanced",
    threshold=0.5,
).fit(X_train, y_train)

p = model.predict_proba(X_test)
```

Inspect:

```python
model.history_.losses          # loss curve
model.history_.gradient_norms   # gradient scale
model.equation()                # fitted coefficients
```

## 8. Visual explanation

```python
from research_workbench.visualization import plot_decision_boundary, plot_loss_curves

plot_decision_boundary(model, X_train, y_train)
plot_loss_curves(model.history_.losses)
```

## 9. Evaluation

```python
from research_workbench.evaluation import classification_report, confusion_matrix, roc_auc_score

print(classification_report(y_test, model.predict(X_test)))
print(confusion_matrix(y_test, model.predict(X_test)))
print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

Accuracy is misleading under class imbalance. Read per-class recall and macro-F1 first.

## 10. Diagnostics

```python
from research_workbench.diagnostics import ModelDiagnostics

analysis = ModelDiagnostics().analyze(
    train_loss=model.history_.losses,
    y_true=y_test,
    y_pred=model.predict(X_test),
)
print(analysis.show())
```

Typical findings:

- **Class imbalance** — high accuracy, near-zero minority recall.
- **Learning rate too high** — oscillating loss without a downward trend.
- **Possible leakage** — validation loss below training loss with suspicious overlap.

## 11. Common mistakes

1. Fitting the scaler on all data before splitting (leakage).
2. Reporting accuracy on imbalanced data.
3. Using `threshold=0.5` without checking the validation trade-off.
4. Forgetting that perfectly separable data has no finite MLE without regularisation.
5. Comparing models on different splits or different preprocessing.

## 12. Experiments to run

- Sweep the learning rate on a log scale; record epochs-to-convergence.
- Compare `l2=0` with `l2=1e-3` at a fixed epoch budget.
- Compare `class_weight=None` with `"balanced"` on an imbalanced split.
- Sweep the decision threshold and plot precision, recall and F1.
- Check calibration with a reliability diagram; compare Brier score and ECE.
