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

### Observations
- without scaling, the maximum softmax probability approached 1 as $d_k$ increased
  - this means the query attended almost entirely to a single key
- with scaling, the maximum probability stayed almost constant across $d_k$, however the scaled result still depended on $n$
  - $n$ = 10, 100, 1000 gave about 0.30, 0.08, 0.02

### Why this happens
- each raw logit $q \cdot k$ has variance $d_k$, so its standard deviation is $\sqrt{d_k}$
- as $d_k$ grows, the gaps between logits grow, and the exponential in softmax amplifies these gaps
- scaling by $1/\sqrt{d_k}$ keeps each logit at roughly $\mathcal{N}(0, 1)$, so the output no longer depends on $d_k$
- the dependence on $n$ comes from the maximum of $n$ standard normal samples, which grows roughly like $\sqrt{2 \ln n}$
  - the largest logit pulls further away from the others as $n$ grows, so the ratio to $1/n$ keeps increasing
  - but this growth is slow, so the absolute maximum probability still decreases with $n$

## Conclusion
- scaling by $1/\sqrt{d_k}$ keeps the variance of each logit at about 1, so softmax behaves the same regardless of $d_k$
- without scaling, softmax saturates and attention collapses onto a single key as $d_k$ grows
- the remaining dependence on $n$ is not removed by scaling, since it comes from the number of keys, not the dimension
