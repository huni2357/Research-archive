# Embedding

## Summary
Maps each discrete token (an integer index) to a learnable dense vector, which is how text enters the network.

## Definition
Let $V$ be the vocabulary size and $d$ the embedding dimension. An embedding layer has a learnable matrix $E \in \mathbb{R}^{V \times d}$ and maps a token index $t \in \{1, \dots, V\}$ to the $t$-th row:

$$\text{Embed}(t) = E_{t,:} = e_t^\top E,$$

where $e_t \in \mathbb{R}^V$ is the one-hot vector of $t$.

## Properties
- A lookup table: it is a linear map applied to a one-hot vector, but implemented as row indexing, so it costs $O(d)$ per token instead of $O(Vd)$.
- Learned: the rows of $E$ are trained by backpropagation, and only the rows of tokens that appear in the batch receive gradient.
- Shape: a sequence of $n$ token indices becomes a matrix in $\mathbb{R}^{n \times d}$.
- Parameter count: $V \cdot d$.
- In Transformer: $d = d_{\text{model}} = 512$, and the embedding is multiplied by $\sqrt{d_{\text{model}}}$.
- Weight tying: the input embedding, the output embedding, and the pre-softmax linear layer share the same matrix $E$.
- Embeddings carry no order information, so positional encodings are added to them.
