# Experiment 01: Scaled Dot-Product Attention

## Objective
- understand why the dot product is divided by $\sqrt{d_k}$ in scaled dot-product attention
- check whether $\mathrm{Var}(q \cdot k) = d_k$ when $q$ and $k$ are sampled from a standard normal distribution
- check how softmax output changes with and without scaling as $d_k$ and the number of keys $n$ grow

## Implementation
- used NumPy and Matplotlib
- implemented softmax by subtracting the max value for numerical stability
- implemented the attention function and checked the output shapes
- Experiment 1: sampled $q$ and $k$ from a standard normal distribution for $d_k$ from 4 to 1024, then measured the variance of the dot product with and without scaling
- Experiment 2: computed the maximum softmax probability of one query against $n$ keys ($n$ = 10 to 1000), with and without scaling
  - averaged over 100 trials for each $(n, d_k)$

## Results

## Discussion

## Conclusion
