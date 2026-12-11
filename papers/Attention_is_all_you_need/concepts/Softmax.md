# Softmax

## Summary
Converts a vector of raw scores into a probability distribution. In attention, it decides how much weight each token gets.

## Definition
For $z \in \mathbb{R}^n$,

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}.$$

## Properties
- Outputs are strictly positive and sum to 1, so the result is a probability distribution.
- Shift invariance: $\text{softmax}(z + c\mathbf{1}) = \text{softmax}(z)$. In practice, subtract $\max(z)$ before exponentiating for numerical stability.
- Order-preserving: larger inputs get larger probabilities.
- Gradient: with $s = \text{softmax}(z)$, $\dfrac{\partial s_i}{\partial z_j} = s_i(\delta_{ij} - s_j)$.
- Saturation: when the scores have large gaps, the output approaches one-hot and the gradient vanishes. This motivates the $1/\sqrt{d_k}$ scaling in attention.
