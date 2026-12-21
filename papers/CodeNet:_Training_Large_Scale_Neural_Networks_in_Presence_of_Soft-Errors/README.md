# CodeNet: Training Large Scale Neural Networks in Presence of Soft-Errors

## Paper Information

- **Authors:** Sanghamitra Dutta, Ziqian Bai, Tze Meng Low, Pulkit Grover
- **Published:** arXiv, 2019
- **Paper:** https://arxiv.org/abs/1903.01042
- **Keywords:** Coded Computing, Distributed Training, Fault Tolerance, Soft Errors, MDS Codes

---

## Abstract

- CodeNet proposes a coding-based approach to fault-tolerant distributed neural network training.
- Detects and corrects soft errors by encoding the weight matrix of each layer separately.
- Reduces computational redundancy compared to conventional replication.
- Maintains encoded weight matrices throughout training without re-encoding them from scratch after every iteration.

## 1. Introduction

- Large-scale neural network training requires distributed computation across multiple processors.
- Soft errors can corrupt intermediate computational results without interrupting execution.
- Conventional fault-tolerance techniques introduce additional computational and storage overhead.

### 1.1 Limitations of Existing Methods

#### Replication

- Performs identical computations on multiple processors.
- Detects errors by comparing computational results.
- Requires additional computational resources and memory.
- Two replicas alone cannot determine which result is correct when a mismatch occurs.

#### Checkpointing

- Periodically saves the current training state.
- Restores the previous checkpoint when an unrecoverable error occurs.
- Increases training time due to rollback and recomputation.

### 1.2 CodeNet

- Introduces redundancy through linear combinations of weight matrices.
- Detects and corrects errors using the mathematical relationships between encoded computational results.
- Allows training to continue without rollback when errors are within the correction capacity.

---

## 2. Matrix Partitioning and Encoding

### 2.1 Matrix Partitioning

- Divides a large weight matrix into smaller submatrices.
- Assigns each submatrix to an individual processor.
- Reduces memory usage and computational workload per processor.
- Enables parallel computation.

$$
W=
\begin{pmatrix}
W_{00} & W_{01}\\
W_{10} & W_{11}
\end{pmatrix}
$$

| Property | Single Processor | Four Processors |
|---|---:|---:|
| Total original weights | 1,000,000 | 1,000,000 |
| Weights per processor | 1,000,000 | 250,000 |
| Multiplications per processor | 1,000,000 | 250,000 |

- Additional parity blocks require extra storage.
- Actual execution time depends on communication and synchronization overhead.

### 2.2 Encoding

- Generates additional weight matrices through linear combinations.
- Encodes weight matrices before computation.
- Uses Maximum Distance Separable (MDS) codes for error correction.

Consider a simplified encoding example.

$$
W_3=W_1+W_2
$$

Using the distributive property of matrix multiplication,

$$
\begin{aligned}
y_1 &= W_1x\\
y_2 &= W_2x\\
y_3 &= (W_1+W_2)x\\
&= W_1x+W_2x\\
&= y_1+y_2
\end{aligned}
$$

If the first computational result is missing, it can be recovered using

$$
y_1=y_3-y_2
$$

- Recovery is possible without recomputing the original matrix-vector product.
- A single parity equation cannot identify an unknown error location by itself.
- Additional independent parity equations enable error correction.

---

## 3. Training with Coded Weights

### 3.1 Feedforward

- Divides the input vector into smaller vectors corresponding to the partitioned weight matrix.
- Each processor independently performs a matrix-vector multiplication.
- Partial results are summed across processors in the same row.

$$
x=
\begin{pmatrix}
x_0\\
x_1
\end{pmatrix}
$$

$$
\begin{aligned}
Wx
&=
\begin{pmatrix}
W_{00} & W_{01}\\
W_{10} & W_{11}
\end{pmatrix}
\begin{pmatrix}
x_0\\
x_1
\end{pmatrix}\\
&=
\begin{pmatrix}
W_{00}x_0+W_{01}x_1\\
W_{10}x_0+W_{11}x_1
\end{pmatrix}
\end{aligned}
$$

#### Error Detection and Correction

- Error detection and correction occur after matrix-vector multiplication and before nonlinear activation.
- Nonlinear activation functions generally do not preserve linear coding relationships.

For example,

$$
\operatorname{ReLU}(-3+5)=2
$$

$$
\operatorname{ReLU}(-3)+\operatorname{ReLU}(5)=5
$$

Therefore, in general,

$$
f(W_1x+W_2x)\neq f(W_1x)+f(W_2x)
$$

### 3.2 Backpropagation

- Computes the backward matrix-vector product.
- Partial results are summed across processors in the same column.

$$
\begin{aligned}
\delta^TW
&=
\begin{pmatrix}
\delta_0^T & \delta_1^T
\end{pmatrix}
\begin{pmatrix}
W_{00} & W_{01}\\
W_{10} & W_{11}
\end{pmatrix}\\
&=
\begin{pmatrix}
\delta_0^TW_{00}+\delta_1^TW_{10}
&
\delta_0^TW_{01}+\delta_1^TW_{11}
\end{pmatrix}
\end{aligned}
$$

| Stage | Operation | Aggregation |
|---|---|---|
| Feedforward | $Wx$ | Same row |
| Backpropagation | $\delta^TW$ | Same column |

- Both row-wise and column-wise encoding are required to protect the two computation stages.

### 3.3 Weight Update

- Neural network training continuously updates weight matrices.
- Re-encoding the entire weight matrix after every iteration would introduce significant overhead.
- CodeNet maintains the encoded structure through rank-one updates.

Using the gradient descent convention,

$$
W'=W-\eta\delta x^T
$$

Suppose

$$
W_3=W_1+W_2
$$

After updating the original weight matrices,

$$
\begin{aligned}
W_1' &= W_1-\eta\delta_1x^T\\
W_2' &= W_2-\eta\delta_2x^T
\end{aligned}
$$

The encoded weight matrix can be updated directly.

$$
\begin{aligned}
W_3'
&=W_1'+W_2'\\
&=W_1+W_2-\eta(\delta_1x^T+\delta_2x^T)\\
&=W_3-\eta(\delta_1+\delta_2)x^T
\end{aligned}
$$

- The encoded weight matrix can be updated using linear combinations of vectors.
- Eliminates the need to reconstruct and re-encode the entire weight matrix.
- Reduces communication requirements by exploiting the outer-product structure of gradients.

| Data | Number of Elements | Complexity |
|---|---:|---:|
| Gradient matrix | $n^2$ | $O(n^2)$ |
| Three vectors | $3n$ | $O(n)$ |

---

## 4. Error Models and Scalability

### 4.1 Error Models

#### Error Model 1 — Worst-Case Model

- Errors can occur during computationally intensive operations.
  - Feedforward matrix-vector multiplication (O1)
  - Backpropagation matrix-vector multiplication (O2)
  - Weight update (O3)
- Assumes a bounded number of errors.
- Assumes reliable encoding, error detection, and decoding.

#### Error Model 2 — Probabilistic Model

- Errors can occur during other operations, including encoding and decoding.
- Models erroneous outputs using continuous random additive noise.
- Introduces additional verification steps to detect errors during error handling.
- Allows detection beyond the correction capacity with probability one under the paper's assumptions.

### 4.2 Error Detection and Recovery

- Checks computational results after O1 and O2.
- Errors introduced during O3 may be detected during the following feedforward stage.
- Corrects recoverable errors and continues training.
- Returns to the previous checkpoint when errors are detected but cannot be corrected.

### 4.3 Number of Processors

Let $P=mn$ denote the number of original processors.

CodeNet requires

$$
\hat{P}=P+2(m+n)t
$$

where $t$ denotes the target error correction capacity.

For a square processor arrangement,

$$
m=n=\sqrt{P}
$$

$$
\hat{P}=P+4t\sqrt{P}
$$

For single-error correction,

$$
\hat{P}=P+4\sqrt{P}
$$

Conventional replication requires

$$
P_{\text{replication}}=2P
$$

| Original Processors | Replication | CodeNet | CodeNet Overhead |
|---:|---:|---:|---:|
| 4 | 8 | 12 | 200% |
| 16 | 32 | 32 | 100% |
| 100 | 200 | 140 | 40% |
| 10,000 | 20,000 | 10,400 | 4% |
| 1,000,000 | 2,000,000 | 1,004,000 | 0.4% |

### 4.4 Scalability

The relative overhead of CodeNet is

$$
\frac{\hat{P}-P}{P}
=\frac{4}{\sqrt{P}}
$$

Therefore,

$$
\lim_{P\to\infty}\frac{4}{\sqrt{P}}=0
$$

- The relative redundancy decreases as the number of processors increases.
- CodeNet requires fewer processors than two-copy replication when $P>16$ under the assumptions above.
- The scalability advantage becomes more significant in large distributed systems.

---

## 5. Experiments

### 5.1 Experimental Setup

- Dataset: MNIST
- Model: Three-layer DNN
- Hardware: Amazon EC2 instances
- Original processor grid: $5\times4$
- CodeNet: 38 processors
- Replication: 40 processors
- Error probability: $3\times10^{-4}$ per processor per major computational step
- Training iterations: 2,000

### 5.2 Results

The following results are reported in Table I of the original paper.

| Strategy | Checkpoint Period | Accuracy | Runtime (s) |
|---|---:|---:|---:|
| **CodeNet** | 200 | **89%** | **2,322** |
| Replication | 10 | 89% | 18,453 |
| Replication | 20 | 89% | 14,140 |
| Replication | 30 | 89% | 19,238 |
| Uncoded | N/A | <50% | 730 |

- CodeNet achieves the best accuracy-runtime trade-off in the reported experiment.
- CodeNet is approximately 6.1 times faster than the fastest tested replication configuration at the same accuracy.
- Uncoded computation achieves the shortest runtime but suffers from severe accuracy degradation.
- Frequent checkpointing and rollback introduce significant computational overhead.

---

## 6. Conclusion

- CodeNet enables fault-tolerant distributed neural network training through coded computation.
- Linear encoding enables error detection and correction during matrix operations.
- Rank-one weight updates preserve the encoded structure throughout training.
- Computational redundancy becomes relatively smaller as the system scales.
- CodeNet reduces the need for rollback and recomputation.

---

## Key Contributions

- Layer-wise encoding for distributed neural network training.
- Error correction during both feedforward and backpropagation.
- Efficient updates of encoded weight matrices.
- Lower relative redundancy in large-scale distributed systems.
- Decentralized fault tolerance without a central decoder.

## Limitations

- Additional computational and communication overhead.
- Limited error correction capacity.
- Checkpointing is still required for some unrecoverable errors.
- Scalability advantages may be limited in small distributed systems.
- Probabilistic error detection guarantees depend on the assumed error distribution.

## My Thoughts

- Before reading CodeNet, I had considered assigning overlapping
  computational tasks to multiple satellites for cross-verification.
  Since this approach seemed relatively straightforward, I expected
  that a more systematic method had already been explored.

- I was particularly interested in how syndrome decoding can
  identify the location and magnitude of a computational error.

- Applying worst-case error bounds repeatedly across DNN layers
  may lead to overly conservative estimates of error propagation.

- I think error tolerance and verification frequency should be
  dynamically adjusted according to the potential impact of errors
  on the final inference result and the operating environment.

- Layer-wise verification may introduce significant communication
  and synchronization overhead in distributed systems, particularly
  in satellite constellations with limited energy budgets and
  strict computational deadlines.

## Research Questions

- How can tighter bounds on error propagation across DNN layers
  be derived without becoming excessively conservative?

- Can the impact of intermediate computational errors on the
  final classification result be estimated during inference?

- Can error tolerance, verification frequency, and redundancy
  be dynamically adjusted according to radiation exposure,
  energy availability, and computational deadlines?

- How does communication latency affect the performance of
  CodeNet in distributed systems with time-varying network
  conditions?

- Can the architectural characteristics of CNNs and RNNs,
  such as weight sharing, be exploited to improve the efficiency
  of coded computation?

## Further Reading

- [FT-CNN: Algorithm-Based Fault Tolerance for Convolutional Neural Networks](https://arxiv.org/abs/2003.12203)
- [CoCoI: Distributed Coded Inference System for Straggler Mitigation](https://arxiv.org/abs/2501.06856)
- [Syndrome Decoding for Silent Data Corruption in Quantized Integer GPU Arithmetic](https://arxiv.org/abs/2609.19743)
