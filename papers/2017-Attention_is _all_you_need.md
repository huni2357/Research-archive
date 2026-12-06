# Attention Is All You Need

## Paper Information
- Authors: Vaswani et al.
- Published: NeurIPS 2017
- Paper: https://arxiv.org/abs/1706.03762
- Status: Reading
- Keywords: Transformer, Attention, NLP

## Abstract

## 1. Introduction

## 2. Background

## 3. Model Architecture

### 3.1 Encoder and Decoder Stacks

#### Encoder
- N = 6 layers
- 2 identical sub-layers
  - multi-head self-attention mechanism
  - positionwise fully connected feed-forward network
- produce output of 512 dimension
  
#### Decoder
- N = 6 layers
- inserts the third sub-layer
  - multi-head attention over output of encoder stack
  - masked self-attention 

### 3.2 Attention
- Attention function maps query and set of key-value pair to output

#### Scaled Dot-Product Attention
- input consists of queries and key matrix $K$ of dimension $d_k$, and value matrix $V$ of dimension $d_v$
- $Attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$
  - We scale the dot products by $\frac{1}{\sqrt{d_k}}$ because of variance growth for dot products

#### Multi-Head Attention
- Instead of performing single attention, linearly project the queries, keys, and values h times to each dimensions, then concatenated and projected
```math
\begin{aligned}
\mathrm{MultiHead}(Q,K,V)
&= \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W^O \\
\mathrm{head}_i
&= \mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)
\end{aligned}
```
- the total computational cost is similar to single head attention

#### Applications of Attention
- during encoder-decoder attention layer, allow decoders to attend over all position in input sequence
- during encoder, allow each encoder to attend all position
- during decoder, allow each decoder to attend positions up and including

### 3.3 Position-wise Feed-Forward Networks
- each layers in encoder and decoder contatins FFN(Feed-Forward Network)
  
$$
FFN(x) =\max(0,xW_1+b_1)W_2+b_2
$$
- consists of two linear transformation with ReLU( = max(0,x)) activation

### 3.4 Embeddings and Softmax
- Embedding convert input token and output token to vector of dimension $d_model$
- the two embedding layer, linear transformations use same weight matrix

### 3.5 Positional Encoding
- Positional encoding gives information about position of token in sequence
```math
\begin{aligned}
PE_{(pos,2i)}
&=\sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)\\
PE_{(pos,2i+1)}
&=\cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\end{aligned}
```
- For fixed k, $PE_{pos+k}$ can be obtained linearly from $PE_{pos}$

## 4. Why Self-Attention
- compare self-attention with recurrent and convolutional layers based on three criteria
  - computational complexity per layer
  - number of sequential operations
  - maximum path length
- self-attention has lower computational complexity than recurrent layers when $n < d$
- allows parallel computation with $O(1)$ sequential operations
- short maximum path length makes it easier to learn long-range dependencies
- restricted self-attention reduces computational complexity from $O(n^2d)$ to $O(rnd)$, but increases maximum path length to $O(n/r)$
- attention heads can capture different syntactic and semantic relationships
## 5. Training

## 6. Results

## 7. Conclusion

---

## Mathematical Analysis

## Key Contributions

## Limitations

## My Thoughts

## Research Questions

## Further Reading
