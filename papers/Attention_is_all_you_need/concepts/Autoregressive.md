# Autoregressive

## Summary
A way of generating a sequence one token at a time, where each new token is predicted from all the tokens generated so far. The Transformer decoder works this way, which is why it needs masking.

## Definition
A model is autoregressive if it factorizes the joint probability of a sequence $y = (y_1, \dots, y_T)$ by the chain rule:

$$p(y) = \prod_{t=1}^{T} p(y_t \mid y_1, \dots, y_{t-1}).$$

## Properties
- Generation is sequential: $y_t$ is sampled (or chosen) from $p(\cdot \mid y_{<t})$ and then fed back as input for step $t+1$. Generation stops when an end-of-sequence token is produced.
- Training is parallel (teacher forcing): the ground-truth prefix is given as input, and all positions are predicted at once. A causal mask prevents position $t$ from attending to positions $> t$, so training matches the left-to-right factorization.
- Inference is not parallel: generating $T$ tokens requires $T$ sequential forward passes.
- In Transformer: the decoder is autoregressive, with the target sequence shifted right by one position as input. The encoder is not autoregressive, since all source tokens are visible to each other.
