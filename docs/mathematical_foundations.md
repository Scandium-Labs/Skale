# Mathematical foundations

Every implementation follows these definitions. Where a numerical form differs from the textbook form, the stable form is documented.

## Calculus

Derivative (central difference):

$$
f'(x) \approx \frac{f(x+h)-f(x-h)}{2h}
$$

Gradient:

$$
\nabla f(\mathbf{x}) = \left[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right]
$$

Jacobian and Hessian:

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad
H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}
$$

A critical point is classified by the Hessian eigenvalues: all positive → local minimum, all negative → local maximum, mixed → saddle.

## Linear algebra

$$
\hat{\mathbf{y}} = X\mathbf{w} + b, \qquad
\mathbf{w} = (X^\top X)^{-1}X^\top \mathbf{y}
$$

With ridge penalty:

$$
\mathbf{w} = (X^\top X + \lambda I)^{-1}X^\top\mathbf{y}
$$

The intercept is never penalised in the implementation.

SVD:

$$
X = U\Sigma V^\top, \qquad \operatorname{rank}(X) = \#\{\sigma_i > \tau\}
$$

Condition number:

$$
\kappa(X) = \frac{\sigma_{\max}}{\sigma_{\min}}
$$

## Probability

$$
\mathrm{Var}(X) = \mathbb{E}[(X-\mathbb{E}X)^2], \qquad
\mathrm{Cov}(X,Y) = \mathbb{E}[(X-\mathbb{E}X)(Y-\mathbb{E}Y)]
$$

Bayes:

$$
P(H\mid E) = \frac{P(E\mid H)P(H)}{P(E)}
$$

Maximum likelihood:

$$
\hat{p}_{\text{Bernoulli}} = \frac{1}{n}\sum_i x_i, \qquad
\hat{\mu} = \bar{x},\quad \hat{\sigma}^2 = \frac{1}{n}\sum_i (x_i-\bar{x})^2
$$

## Numerical stability

Stable sigmoid:

$$
\sigma(x) = \begin{cases}
\dfrac{1}{1+e^{-x}} & x \ge 0 \\[4pt]
\dfrac{e^{x}}{1+e^{x}} & x < 0
\end{cases}
$$

Log-sum-exp:

$$
\log\sum_i e^{x_i} = m + \log\sum_i e^{x_i-m}, \qquad m = \max_i x_i
$$

Binary cross-entropy with logits:

$$
\mathcal{L} = \frac{1}{n}\sum_i \left[\max(z_i,0) - z_i y_i + \log(1+e^{-|z_i|})\right]
$$

Cross-entropy with log-softmax:

$$
\log \operatorname{softmax}(z)_k = z_k - m - \log\sum_j e^{z_j-m}
$$

## Loss functions

| Loss | Definition | Typical use |
| --- | --- | --- |
| MSE | $\frac{1}{n}\sum (\hat y-y)^2$ | regression |
| MAE | $\frac{1}{n}\sum \lvert\hat y-y\rvert$ | robust regression |
| Huber | quadratic for small errors, linear for large | regression with outliers |
| BCE | $-\frac{1}{n}\sum[y\log p+(1-y)\log(1-p)]$ | binary classification |
| Cross-entropy | $-\frac{1}{n}\sum_i \log p_{i,y_i}$ | multiclass |
| Hinge | $\frac{1}{n}\sum \max(0,1-y\hat y)$ | max-margin |
| KL | $\sum p\log(p/q)$ | distribution matching |

## Optimisation

$$
\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)
$$

Momentum:

$$
v_t = \mu v_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta v_t
$$

Adam:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
$$
$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
$$
$$
\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad
\hat v_t = \frac{v_t}{1-\beta_2^t}
$$
$$
\theta_{t+1} = \theta_t - \eta \frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

AdamW decouples weight decay: $\theta \leftarrow \theta - \eta\lambda\theta$ before the adaptive step.

## Metrics

$$
\text{precision} = \frac{TP}{TP+FP}, \qquad
\text{recall} = \frac{TP}{TP+FN}, \qquad
F_1 = \frac{2PR}{P+R}
$$

$$
R^2 = 1 - \frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}
$$

$$
\text{ECE} = \sum_b \frac{n_b}{n}\,\lvert \text{acc}(b) - \text{conf}(b)\rvert
$$

ROC AUC is computed with the Mann–Whitney rank identity, which avoids threshold sweeps and is exact for ties (0.5 credit).

## References

- Goodfellow, Bengio & Courville, *Deep Learning* (2016).
- Bishop, *Pattern Recognition and Machine Learning* (2006).
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009).
- Kingma & Ba, *Adam* (2014); Loshchilov & Hutter, *AdamW* (2019).
- Glorot & Bengio (2010); He et al. (2015) for initialisation.
