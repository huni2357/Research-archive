# CodeNet: Training Large Scale Neural Networks in Presence of Soft-Errors

## Paper Information

- **Authors:** Sanghamitra Dutta, Ziqian Bai, Tze Meng Low, Pulkit Grover
- **Preprint:** [arXiv:1903.01042](https://arxiv.org/abs/1903.01042) (2019) · [PDF](https://arxiv.org/pdf/1903.01042)
- **Keywords:** Coded Computing, Distributed Training, Fault Tolerance, Soft Errors, MDS Codes

---

## Abstract

CodeNet protects distributed neural network training against silent computational errors. Each layer stores coded weight blocks alongside the original blocks. When an error falls within the code's correction capacity, the workers can recover the output and continue training from the current iteration.

[Worked example](#421-syndrome-decoding) · [Experiments](#5-experiments) · [My Thoughts](#my-thoughts) · [Research Questions](#research-questions)

## 1. Introduction

When a layer's weights span several processors, a single incorrect partial product can affect the next layer even if every processor completes its task. The challenge is to detect the error, recover the output, and keep the stored weights consistent as training changes them.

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

CodeNet assigns extra workers linear combinations of weight blocks. Each worker computes its own result, so the others can check it using the same linear relationships. The workers exchange partial sums and parity checks without relying on a central decoder.

---

## 2. Matrix Partitioning and Encoding

### 2.1 Matrix Partitioning

- Splits a weight matrix into an $m \times n$ grid of blocks. The example below uses $m=n=2$.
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

The table counts one dense matrix-vector product before adding parity blocks. Actual runtime also depends on communication and synchronization.

### 2.2 Encoding

Suppose two workers store equal-sized blocks $W_1$ and $W_2$ and share the same input $x$. Before the input arrives, a third worker stores $W_3=W_1+W_2$. It can now compute $y_3$ independently of the other two workers.

$$
\begin{aligned}
y_1 &= W_1x, \qquad y_2 = W_2x \\
y_3 &= (W_1+W_2)x = y_1+y_2
\end{aligned}
$$

If $y_1$ is missing, its position is known. This is an **erasure**, and $y_1=y_3-y_2$ recovers it without repeating the matrix-vector product.

If all three results arrive and $y_3 \ne y_1+y_2$, the mismatch alone cannot tell us which worker returned the wrong value. With a fourth result $y_4=y_1-y_2$, the two checks together can locate and correct one corrupted output.

For an $(n_c,k)$ maximum distance separable (MDS) code, any $k$ correct outputs determine the $k$ original results. In exact arithmetic, the code can recover up to $n_c-k$ known erasures or correct up to $\lfloor(n_c-k)/2\rfloor$ errors at unknown positions. Here $n_c$ counts coded outputs including the original results.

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

If the workers apply ReLU before checking the sum, even correct outputs can fail the check.

$$
\operatorname{ReLU}(-3+5)=2 \ne 5=\operatorname{ReLU}(-3)+\operatorname{ReLU}(5)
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

For single-error correction, CodeNet adds two parity rows for the forward pass and two parity columns for the backward pass. In the paper's [worked example](https://arxiv.org/pdf/1903.01042#page=19), the workers store the following blocks.

$$
\begin{pmatrix}
A & B & A+B & A+2B \\
C & D & C+D & C+2D \\
A+C & B+D & \times & \times \\
A-C & B-D & \times & \times
\end{pmatrix}
$$

Here $A,B,C,D$ stand for $W_{00},W_{01},W_{10},W_{11}$ respectively. Each $\times$ marks an unused position. The four base workers and eight parity workers give 12 workers in total. The four outputs in the forward check are **row sums**, each combining two workers.

### 3.3 Weight Update

- Neural network training continuously updates weight matrices.
- Re-encoding the entire weight matrix after every iteration would introduce significant overhead.
- CodeNet maintains the encoded structure through rank-one updates.

For a single training example, let $\delta$ denote the gradient of the loss with respect to the pre-activation. Using the gradient descent sign convention,

$$
W'=W-\eta\delta x^T
$$

Suppose $W_1$ and $W_2$ are blocks in the same column, so they share $x$. The parity worker stores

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

The parity worker uses $x$ and $\delta_1+\delta_2$ from the forward and backward stages. Once it has those vectors, the update requires no additional communication. For an $r\times c$ block, the two vectors contain $r+c$ entries. Updating the block itself still takes $O(rc)$ arithmetic operations.

---

## 4. Error Models and Scalability

### 4.1 Error Models

The [two models](https://arxiv.org/pdf/1903.01042#page=9) differ in which operations can fail and what the decoder can guarantee.

| Assumption | Model 1 (worst case) | Model 2 (probabilistic) |
|---|---|---|
| Vulnerable operations | Forward product (O1), backward product (O2), weight update (O3) | All primary operations, including encoding, checking and decoding |
| Error model | At most $t_1,t_2,t_3$ faulty nodes in O1, O2, O3 respectively, with arbitrary error values | No fixed count limit. Faulty outputs contain continuous random additive noise. |
| Trusted operations | Encoding, checking and decoding | Two additional verification steps that check agreement among workers |

Both models assume reliable checkpointing. Under Model 2, the paper proves detection with probability one even beyond the correction capacity. That guarantee depends on the continuous noise assumptions. Discrete bit flips can produce error patterns that those assumptions exclude.

### 4.2 Error Detection and Recovery

Each layer checks its results twice per iteration. A forward check follows the row sums and precedes activation. A backward check follows the column sums. There is no immediate check after the weight update. A faulty update can surface in the next iteration when that worker first produces an output for the layer, during either O1 or O2 ([Section II-B](https://arxiv.org/pdf/1903.01042#page=8)).

#### 4.2.1 Syndrome Decoding

To see how the paper's [parity checks](https://arxiv.org/pdf/1903.01042#page=21) work, take one coordinate from each forward row sum. The numbers below illustrate the calculation. Let $a$ and $b$ be the two correct data values. The first two workers in each column store the original blocks. The next two store their sum and difference, so the four correct row outputs have the form $(a,b,a+b,a-b)^T$.

$$
G=\begin{pmatrix}
1 & 0 \\
0 & 1 \\
1 & 1 \\
1 & -1
\end{pmatrix},
\qquad
H=\begin{pmatrix}
1 & 1 & -1 & 0 \\
1 & -1 & 0 & -1
\end{pmatrix}
$$

I use column vectors, so $G$ is the transpose of the paper's row-code generator. Since $HG=0$, multiplying the received vector $y$ by $H$ cancels the correct values and leaves only the effect of the error $e$.

$$
y=G\begin{pmatrix}a\\b\end{pmatrix}+e,\qquad
s=Hy=He
$$

If exactly one entry changes by $\epsilon$, the syndrome $s$ equals $\epsilon$ times the corresponding column of $H$. No two columns are proportional, so the syndrome identifies the position and the signed change in exact arithmetic.

| Corrupted output | Syndrome $(s_1,s_2)$ |
|---|---|
| First data value | $(\epsilon,\epsilon)$ |
| Second data value | $(\epsilon,-\epsilon)$ |
| Sum parity | $(-\epsilon,0)$ |
| Difference parity | $(0,-\epsilon)$ |

Suppose the workers return $(10,50,52,-32)^T$.

$$
s=\begin{pmatrix}
10+50-52\\
10-50-(-32)
\end{pmatrix}
=\begin{pmatrix}8\\-8\end{pmatrix}
$$

The second output is too large by 8. Its corrected value is $50-8=42$. The two parity outputs confirm the result since $10+42=52$ and $10-42=-32$.

**Why the single-error assumption matters.** If both data values increase by 1, the syndrome is $(2,0)$. A decrease of 2 in the sum parity produces the same syndrome. The check detects an inconsistency in both cases. A decoder that assumes one error could change a correct parity value and leave both data errors in place.

#### 4.2.2 Regeneration

The second forward output block is $Cx_0+Dx_1$. Its syndrome locates the corrupted **row sum**. Either worker in that row could have caused the error. Correcting the sum also leaves any corrupted weights in memory.

CodeNet [regenerates the stored state](https://arxiv.org/pdf/1903.01042#page=29) of both suspect workers. For example, healthy workers holding $A$, $B$ and the sum parities can supply the blocks needed to reconstruct the weights.

$$
C=(A+C)-A,\qquad D=(B+D)-B
$$

The workers also recover their input vectors from healthy peers in the same columns. Regeneration moves matrix blocks between workers, so a successful repair still costs communication time. If the system detects an error it cannot correct, it restores the last reliable checkpoint.

### 4.3 Number of Processors

Let $P=mn$ be the number of base workers. Each check must also cover errors from the previous update. [Theorem 1](https://arxiv.org/pdf/1903.01042#page=11) budgets $t_1+t_3$ faulty workers at the forward check and $t_2+t_3$ at the backward check.

$$
\hat P=mn+2n(t_1+t_3)+2m(t_2+t_3)
$$

When both budgets equal $t$, CodeNet adds $2t$ rows of $n$ workers and $2t$ columns of $m$ workers. With a square grid, $m=n=\sqrt P$.

$$
\hat P=P+2t(m+n)=P+4t\sqrt P
$$

The table compares single-error correction ($t=1$) with the paper's two-copy replication baseline ($2P$ workers). Replication detects a disagreement and rolls back. CodeNet can correct one error within the affected layer.

| Original Processors | Replication | CodeNet | CodeNet Overhead |
|---:|---:|---:|---:|
| 4 | 8 | 12 | 200% |
| 16 | 32 | 32 | 100% |
| 100 | 200 | 140 | 40% |
| 10,000 | 20,000 | 10,400 | 4% |
| 1,000,000 | 2,000,000 | 1,004,000 | 0.4% |

### 4.4 Scalability

For a square grid and a fixed correction budget $t$, the ratio of extra workers to base workers decreases as $P$ grows.

$$
\frac{\hat P-P}{P}=\frac{4t}{\sqrt P}\longrightarrow 0
\quad\text{as } P\to\infty
$$

For $t=1$, CodeNet uses fewer workers than two-copy replication when $P+4\sqrt P<2P$, or $P>16$. The two designs tie at 16 base workers. This crossover describes worker counts. Runtime also depends on communication, checkpoint costs and the frequency of recovery.

---

## 5. Experiments

### 5.1 Experimental Setup

The authors trained a three-layer network on MNIST for 2,000 iterations on Amazon EC2. Each weight matrix used a $5\times4$ base grid. CodeNet used 38 workers and replication used 40, with the same weight storage per worker.

**Fault injection.** In [Section III-D](https://arxiv.org/pdf/1903.01042#page=15), each worker had a fault probability of $3\times10^{-4}$ during each of O1, O2 and O3. On a fault, the authors added a sparse random matrix to that worker's stored weight block. Its density was $0.005$ and its nonzero values were drawn uniformly from $[-5,5]$.

The probability $3\times10^{-4}$ describes how often a worker experiences a fault. The density $0.005$ means that a fault changes about 0.5% of that block's entries. Neither is a per-bit flip probability.

### 5.2 Results

The following measurements come from the authors' [Table I](https://arxiv.org/pdf/1903.01042#page=14). Checkpoint periods are in training iterations.

| Strategy | Checkpoint Period | Accuracy | Runtime (s) |
|---|---:|---:|---:|
| **CodeNet** | 200 | **89%** | **2,322** |
| Replication | 10 | 89% | 18,453 |
| Replication | 20 | 89% | 14,140 |
| Replication | 30 | 89% | 19,238 |
| Uncoded | N/A | &lt;50% | 730 |

At 89% accuracy, CodeNet finished in 2,322 seconds. The fastest replication run took 14,140 seconds, giving a speedup of $14{,}140/2{,}322 \approx 6.1$. The uncoded run finished first but achieved less than 50% accuracy.

### 5.3 Interpreting the Speedup

A mismatch forced the replication baseline to reload a checkpoint and repeat work. CodeNet could correct a single error within the current layer. The two runs also used different checkpoint periods (200 versus 20 iterations). [Figure 4](https://arxiv.org/pdf/1903.01042#page=16) compares the complete training strategies, so the timing alone cannot isolate the contribution of each change.

---

## 6. Conclusion

CodeNet saves training work when workers can repair a layer and avoid a rollback. For satellite inference the weights stay fixed, so the cost comparison changes. How much time and energy does checking and recovering an output save compared with recomputing the affected layer?

## Limitations

- **Fault model.** The experiment perturbs real-valued weights. In an INT8 model, flipping the sign bit and flipping the least significant bit of the same weight produce very different errors.
- **Scale.** A four-worker forward code can protect two data outputs. The full training scheme also needs parity for the backward pass, so its worker counts do not transfer directly to a four-satellite deployment.
- **Communication.** The paper [models communication costs](https://arxiv.org/pdf/1903.01042#page=51), including startup latency and cost per item. The EC2 measurements leave open how time-varying inter-satellite links affect synchronization and regeneration.

---

## My Thoughts

- Before reading CodeNet, I had considered giving three satellites overlapping tasks, with each task running twice. The idea seemed straightforward enough that I expected someone had already explored a more systematic approach. If two answers differed, I would still have to decide which one to trust. What caught my attention in CodeNet was how two parity checks together can locate a single corrupted output and measure the error.

- I wondered what would happen if I let a small error pass through a layer. A bound that assumes the worst possible amplification at every subsequent layer could be too conservative to tell me whether the predicted class would change.

- On a satellite, every check takes time and energy. I would like to adjust both the error tolerance and the frequency of checks as the risk to the prediction and the remaining time and energy change. The ReLU example above raises a practical problem for that idea. If I skip a check, the same parity relation may no longer hold after activation.

## Research Questions

**Main question.** Can four satellites running quantized inference adapt their checks and redundancy to save energy and miss fewer deadlines while maintaining classification accuracy under weight bit flips? I would compare this approach with fixed redundancy and a check at every layer.

- How can I bound the effect of an intermediate error on the final class scores without accumulating overly conservative estimates across layers? Can that bound help decide when to tolerate an error?
- When should the fourth satellite join the computation to switch from $(3,2)$ detection to $(4,2)$ correction as radiation exposure, available energy and time to deadline change?
- If I skip a layer check, what can I still verify after a nonlinear activation?
- At what inter-satellite latency does recovery cost more time than recomputing the affected layer?
- Can shared weights across spatial positions in CNNs or time steps in RNNs reduce the cost of verification?

## Further Reading

- [FT-CNN: Algorithm-Based Fault Tolerance for Convolutional Neural Networks](https://arxiv.org/abs/2003.12203)
- [CoCoI: Distributed Coded Inference System for Straggler Mitigation](https://arxiv.org/abs/2501.06856)
- [Syndrome Decoding for Silent Data Corruption in Quantized Integer GPU Arithmetic](https://arxiv.org/abs/2609.19743)
