# Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference

## Paper Information
- Authors: Jacob et al. (Google)
- Published: CVPR 2018
- Paper: https://arxiv.org/abs/1712.05877
- Keywords: Quantization, Integer Arithmetic, Efficient Inference, Edge AI

## Abstract

## 1. Introduction
- current CNNs are too heavy for mobile devices, so efficient on-device inference is needed
- approaches fall into two categories
  - design efficient network architectures (MobileNet, SqueezeNet, ShuffleNet, DenseNet)
  - quantize weights and/or activations from 32-bit float to lower bit-depth representations
    
- prior quantization approaches have two problems
  - evaluated on over-parameterized baselines (AlexNet, VGG, GoogleNet)
    - these are easy to compress, so the results are only proof-of-concept
    - a more meaningful challenge is to quantize already efficient architectures like MobileNet
      
  - no verifiable efficiency improvements on real hardware
    - weight-only quantization reduces storage, but computation is still done in float
    - bit-shift networks help only on custom hardware, since multiply-add on common hardware is as cheap as addition
    - once both weights and activations are 8-bit, multiplication is already cheap
    - speedups were rarely measured on real devices
    - 1-bit approaches lose too much accuracy
      
- this paper quantizes both weights and activations to 8-bit integers, so that inference uses integer-only arithmetic
  - accuracy loss is minimized by a training procedure that simulates quantization
  - goal: improve the latency-vs-accuracy tradeoff, measured on real hardware (ARM CPUs)

## 2. Quantized Inference
- quantization scheme maps integer $q$ to real number $r$
- integer-only arithmetic during inference, floating-point arithmetic during training
- both use the same scheme, so the results are almost same

### 2.1 Quantization Scheme
- $r = S(q - Z)$
  - $q$ : quantized integer (uint8)
  - $S$ : scale, positive real number
  - $Z$ : zero-point, integer that represents real 0
- one $S$ and $Z$ for each weight array and activation array
- $Z$ makes real 0 exactly representable, because 0 appears a lot (ReLU, padding)
- real to integer : $q = \mathrm{round}(r/S) + Z$, clamped to $[0, 255]$
  - rounding error is at most $S/2$

### 2.2 Integer-Arithmetic-Only Matrix Multiplication
- compute $r_3 = r_1 r_2$ with only $q_1$ and $q_2$
- put $r = S(q - Z)$ into the matrix multiplication

```math
r_3^{(i,k)} = \sum_j r_1^{(i,j)} r_2^{(j,k)}
```

```math
q_3^{(i,k)} = Z_3 + M \sum_j (q_1^{(i,j)} - Z_1)(q_2^{(j,k)} - Z_2), \qquad M = \frac{S_1 S_2}{S_3}
```

- sum is all integers, accumulated in int32
- $M$ is the only real number, but it can be computed before inference
- $0 < M < 1$, so $M = 2^{-n} M_0$ with $M_0$ in $[0.5, 1)$
  - $M_0$ : stored as int32 fixed-point, so integer multiplication
  - $2^{-n}$ : bit shift

### 2.3 Efficient Handling of Zero-Points
- computing $(q_1 - Z_1)(q_2 - Z_2)$ directly needs $2N^3$ subtractions
- expand the product

```math
q_3^{(i,k)} = Z_3 + M\left( N Z_1 Z_2 - Z_1 a_2^{(k)} - Z_2 \bar{a}_1^{(i)} + \sum_j q_1^{(i,j)} q_2^{(j,k)} \right)
```

```math
\bar{a}_1^{(i)} = \sum_j q_1^{(i,j)}, \qquad a_2^{(k)} = \sum_j q_2^{(j,k)}
```

- row sum of $q_1$ and column sum of $q_2$
  - only $O(N^2)$, while main term is $O(N^3)$
- main term is just uint8 matrix multiplication, so can use existing libraries (gemmlowp)

### 2.4 Implementation of a Typical Fused Layer
A layer computes $y = Wx + b$ and then applies an activation function. 2.2 and 2.3 cover $Wx$, and this section adds the bias and activation to the same integer pipeline.

The bias is stored as int32 with scale $S_1 S_2$ and zero-point 0. Since this is the same scale as the int32 accumulator, the bias can be added directly. It uses higher precision because a bias error affects every output value.

After adding the bias, the result is multiplied by $M$, $Z_3$ is added, and the value is clamped to uint8. ReLU6 is just clamping, so it is merged into this last step. As a result, the whole layer uses only integer arithmetic.

## 3. Training with Simulated Quantization

## 4. Experiments

## 5. Conclusion

## Key Contributions

## My Thoughts

## Research Questions

## Further Reading

## Concepts
