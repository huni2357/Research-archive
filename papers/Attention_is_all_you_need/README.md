# Attention Is All You Need

## Paper Information
- Authors: Vaswani et al.
- Published: NeurIPS 2017
- Paper: https://arxiv.org/abs/1706.03762
- Keywords: Transformer, Attention, NLP
 
## Abstract
- The paper proposes transformer, an architecture based entirely on attention mechanisms without recurrence or convolution
- enables greater parallelization and significantly reduces training time
- demonstrates generalization to English constituency parsing
  
## 1. Introduction
- Recurrent models process tokens sequentially, precluding parallelization
- attention mechanisms capture dependencies regardless of distance between tokens
- enables greater parallelization and reduces training time

## 2. Background
- convolutional models (ConvS2S, ByteNet) require more operations to relate distant positions as distance grows
- Transformer reduces this to a constant number of operations, at the cost of reduced effective resolution
  - counteracted by Multi-Head Attention
- self-attention relates different positions within a single sequence
- Transformer is the first transduction model relying entirely on self-attention

## 3. Model Architecture

### 3.1 Encoder and Decoder Stacks

#### Encoder
- N = 6 layers
- 2 identical sub-layers
  - multi-head self-attention mechanism
  - position wise fully connected feed-forward network
- produce output of 512 dimension
- Output of each sub-layer is $LayerNorm(x + Sublayer(x))$
  
#### Decoder
- N = 6 layers
- inserts the third sub-layer, so total of 3 sub-layers
  - multi-head attention over output of encoder stack
  - masked self-attention
- Output of each sub-layer is $LayerNorm(x + Sublayer(x))$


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
- during encoder, allow each position to attend all position
- during decoder, allow each position to attend positions up and including

### 3.3 Position-wise Feed-Forward Networks
- each layers in encoder and decoder contains FFN(Feed-Forward Network)
  
$$
FFN(x) =\max(0,xW_1+b_1)W_2+b_2
$$
- consists of two linear transformation with ReLU( = max(0,x)) activation

### 3.4 Embeddings and Softmax
- Embedding convert input token and output token to vector of dimension $d_{\text{model}}$.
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

| Layer | Complexity / layer | Sequential ops | Max path length |
|---|---|---|---|
| Self-Attention | O(n²d) | O(1) | O(1) |
| Recurrent | O(nd²) | O(n) | O(n) |
| Convolutional | O(knd²) | O(1) | O(logₖ n) |
| Restricted Self-Attention | O(rnd) | O(1) | O(n/r) |

## 5. Training
### 5.1 Training Data and Batching
- WMT 2014 English-German and English-French datasets
- each batch contains approximately 25,000 source and 25,000 target tokens

### 5.2 Hardware and Schedule
- 8 NVIDIA P100 GPUs
- base model: 100,000 steps (12 hours)
- big model: 300,000 steps (3.5 days)

### 5.3 Optimizer
- Adam optimizer with $\beta_1=0.9$, $\beta_2=0.98$, $\epsilon=10^{-9}$

```math
\mathrm{lrate}
=d_{\mathrm{model}}^{-0.5}
\cdot\min(t^{-0.5},tw^{-1.5})
```

- learning rate increases linearly during warmup steps ($w=4000$)
- decreases proportionally to the inverse square root of step number afterward

### 5.4 Regularization
- residual dropout with $P_{drop}=0.1$ for the base model
- label smoothing with $\epsilon_{ls}=0.1$
- label smoothing worsens perplexity but improves accuracy and BLEU score
  
## 6. Results
### 6.1 Machine Translation
- Transformer achieves higher BLEU scores with lower training cost
- Transformer (big): 28.4 BLEU on EN-DE and 41.8 on EN-FR (Table 2)

### 6.2 Model Variations
- single-head attention and too many heads reduce performance
- reducing attention key dimension $d_k$ hurts model quality
- larger models generally perform better
- dropout helps prevent overfitting
- sinusoidal and learned positional encodings produce similar results

### 6.3 English Constituency Parsing
- evaluates generalization to tasks other than machine translation
- Transformer performs well with both large and limited training data

## 7. Conclusion
- Transformer is based on attention mechanisms without recurrence or convolution
- achieves better translation performance with shorter training time
- future research directions
  - extend Transformer to images, audio, and video
  - investigate local and restricted attention
  - reduce sequential operations during generation

## Key Contributions
- Presentation of the transformer model based only on attention mechanisms
- Faster training compared to recurrent or convolutional layer

## My Thoughts
- I found it interesting that replacing recurrence with attention enables parallel computation.
- I wonder how model architectures are related to hardware performance.

## Research Questions
* Why did the authors choose N = 6 for both the encoder and decoder?
* How does attention learn syntactic and semantic relationships between tokens?
* Why was recurrence dominant before Transformer, despite existing parallel processing techniques?
* Can model architectures be optimized for specific GPU architectures?
* Does Transformer work equally well for languages with different word order or writing systems, such as Korean, Chinese, and Japanese?
* Can attention be computed only between related tokens (e.g. "a" and "tree") instead of all token pairs, to reduce computation?
* How much power and memory does attention need for long sequences

## Further Reading


## Concepts
- [Softmax](concepts/Softmax.md)
- [ReLU](concepts/ReLU.md)
- [Embedding](concepts/Embedding.md)
- [Dropout](concepts/Dropout.md)
- [Autoregressive](concepts/Autoregressive.md)
