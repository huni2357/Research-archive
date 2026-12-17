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
- post-training quantization does not work well for small models like MobileNet
  - weight ranges differ a lot between channels, so small channels lose precision
  - one outlier weight makes the range too wide, so other weights become inaccurate
- simulate quantization in the forward pass during training
  - model learns with quantization error and adapts to it
  - backpropagation and weight updates are still done in float32

```math
q(r; a, b, n) = \mathrm{round}\left(\frac{\mathrm{clamp}(r; a, b) - a}{s}\right) s + a, \qquad s = \frac{b - a}{n - 1}
```

- $[a, b]$ : quantization range
- $n = 256$ for 8-bit
- result is still float, but restricted to quantized values
- inserted where quantization happens during inference
  - weights : before multiplication with input
  - activations : after activation function or after bypass connection
- after training, weights are converted to real integers once, and inference uses only integer arithmetic

### 3.1 Learning Quantization Ranges
- weights : $a = \min w$, $b = \max w$
  - values are known directly, so min and max can be used
- activations change with every input, but $S$ and $Z$ must be fixed before inference
  - ranges are collected during training with EMA

```math
b_{new} = \alpha \, b_{old} + (1 - \alpha) \max(\text{batch})
```

- $\alpha$ is close to 1, so the range changes slowly over many steps
  - one outlier batch does not make the range too wide
- activation quantization is disabled at the start of training, because ranges change too fast
- $a$ and $b$ are slightly adjusted so that 0 is exactly representable
- values outside the range are clamped during inference

### 3.2 Batch Normalization Folding
- batch normalization (BN) normalizes the conv output, then scales and shifts with learned $\gamma$ and $\beta$

```math
y = \gamma \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
```

- training : $\mu$ and $\sigma$ from the current batch
- inference : $\mu$ and $\sigma$ are fixed (EMA), so BN is just a constant multiply and add
- folding : merge BN into the conv weights and bias, so conv and BN become one operation

```math
w_{fold} = \frac{\gamma w}{\sqrt{EMA(\sigma_B^2) + \epsilon}}
```

- inference uses $w_{fold}$, so $w_{fold}$ is what gets quantized, not $w$
- during training, BN is folded into the weights before simulated quantization
  - quantization error during training matches the one during inference
  - 
## 4. Experiments
- two parts
  - 4.1 : accuracy of quantized training on large networks
  - 4.2 : latency-vs-accuracy tradeoff on real hardware (Qualcomm Snapdragon)

### 4.1 Large Networks
- ResNet on ImageNet : accuracy within 2% of float
  - ResNet-50 : 76.4% (float) vs 74.9% (8-bit)
  - better than other quantization methods with lower bit weights (TWN, FGQ, BWN)
- Inception v3 : ReLU6 loses less accuracy than ReLU
  - ReLU6 bounds activations to [0, 6], so easier to quantize

### 4.2 MobileNets and Real Hardware
- at the same latency, integer MobileNet is more accurate than float
  - about 10% higher accuracy at 33ms (30 fps) on Snapdragon 835 LITTLE core
- smaller gain on Snapdragon 821, because its float arithmetic is better optimized
  - the benefit depends on the hardware
- object detection (COCO) : up to 50% less runtime with about 1.8% relative accuracy loss
- face detection : almost 2x faster with about 2% precision drop

### Bit Depth Ablation
- 8-bit and 7-bit are almost same as float
- 4-bit shows large accuracy drop
- weights are more sensitive to low bit depth than activations
- with the same total bits, same bit depth for weights and activations works best

## 5. Conclusion
- integer-only quantization scheme with simulated quantization training
- about 4x smaller model and faster inference on ARM CPUs
- better latency-vs-accuracy tradeoff, real-time vision possible on low-end phones

## Key Contributions
- integer-only inference keeps accuracy close to float, even on mobile devices or other resource-limited environments
- training with simulated quantization, so the model adapts to quantization error
- verified with real on-device measurements, not only theoretical speedup

## My Thoughts
- interesting that the accuracy drop is only about 2%
- inference uses integers, but training is not done in integers
- fake quantization seems like a useful technique I want to use in future work

## Research Questions
- the speedup from quantization depends on hardware (smaller on Snapdragon 821, where float is better optimized)
  - which hardware characteristics decide how large the gain is?
  - space processors are conservative and may have weak float units, so would the gain be larger there?
- accuracy is almost the same at 8-bit and 7-bit, but drops sharply at 4-bit
  - each bit removed halves the number of levels (8-bit: 256, 4-bit: 16)
  - where exactly does the drop start?
  - why are weights more sensitive to low bit depth than activations?
- if hardware does not support 4-bit operations, does lower bit depth still give any speedup?
  - the best bit depth may depend on both accuracy and hardware support
- is int8 more robust to bit flips (e.g. radiation) than float32?
  - int8 has 4x fewer bits exposed
  - int8 errors are bounded, while a float exponent flip can make a value explode (e.g. infinity)
  - but each bit in int8 matters more, and efficient models have less redundancy
- if 0.31 and 0.32 both become 0.3 in the forward pass, how does training tell them apart?
  - float weights are kept and small updates accumulate until the value crosses to the next level
  - backward ignores rounding (straight-through estimator), how accurate is this approximation?

## Further Reading

## Concepts
