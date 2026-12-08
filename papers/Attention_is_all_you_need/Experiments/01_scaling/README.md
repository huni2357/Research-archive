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
- the attention function returned the expected output and weight shapes
- the sum of attention weights for each query was approximately 1

### Experiment 1: Dot Product Variance
- without scaling, the variance increased proportionally to $d_k$
- with scaling, the variance remained approximately 1 regardless of $d_k$
- the experimental results were consistent with the theoretical variance

### Experiment 2: Softmax Saturation
- without scaling, the maximum softmax probability approached 1 as $d_k$ increased
- with scaling, the maximum probability remained relatively stable across different dimensions
- increasing the number of keys generally reduced the average maximum probability
- scaling reduced softmax saturation across all tested key counts

## Discussion

## Conclusion
