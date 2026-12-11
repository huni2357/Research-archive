# Dropout

## Summary
A regularization technique that randomly zeroes activations during training to reduce overfitting.

## Definition
Let $p$ be the drop probability. During training, for an input $x \in \mathbb{R}^d$, sample a mask $m_i \sim \text{Bernoulli}(1-p)$ independently for each entry and compute

$$y = \frac{m \odot x}{1-p}.$$

At inference time, dropout is the identity: $y = x$.

## Properties
- Unbiased: $\mathbb{E}[y_i] = x_i$. The $1/(1-p)$ factor (inverted dropout) keeps the expected activation the same between training and inference, so no rescaling is needed at test time.
- Regularization: randomly removing units prevents co-adaptation, i.e., units relying on specific other units. It can be viewed as training an implicit ensemble of subnetworks that share weights.
- Gradient: only the kept units ($m_i = 1$) receive gradient, scaled by $1/(1-p)$.
- Train/eval modes differ: dropout is active only during training, so it must be disabled at inference.
- In Transformer: $P_{drop} = 0.1$ (base model). It is applied to the output of each sub-layer before the residual addition and LayerNorm, and to the sum of the embeddings and positional encodings.
