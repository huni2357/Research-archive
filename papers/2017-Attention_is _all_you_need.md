# Attention Is All You Need

## Paper Information
- Authors: Vaswani et al.
- Published: NeurIPS 2017
- Paper: https://arxiv.org/abs/1706.03762
- Status: Reading
- Keywords: Transformer, Attention, NLP

## Reading Progress
- [ ] Abstract
- [ ] 1. Introduction
- [ ] 2. Background
- [ ] 3. Model Architecture
- [ ] 4. Why Self-Attention
- [ ] 5. Training
- [ ] 6. Results
- [ ] 7. Conclusion

---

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
- $Attention(Q,K,V) = softmax(QK^T/sqrt(d_k))V$
- 

#### Multi-Head Attention

#### Applications of Attention

### 3.3 Position-wise Feed-Forward Networks

### 3.4 Embeddings and Softmax

### 3.5 Positional Encoding

## 4. Why Self-Attention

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
