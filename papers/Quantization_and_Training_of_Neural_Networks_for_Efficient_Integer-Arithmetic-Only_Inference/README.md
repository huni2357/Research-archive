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

## 3. Training with Simulated Quantization

## 4. Experiments

## 5. Conclusion

## Key Contributions

## My Thoughts

## Research Questions

## Further Reading

## Concepts
