# Research Archive

Notes, experiments, and questions from my study toward research in **Aerospace Edge AI**.

## About
- Undergraduate student, AI Systems (planning a double major in Electrical and Electronic Engineering)
- Interests
  - efficient inference for resource-limited hardware (quantization, model compression)
  - HW/SW co-design for onboard space systems
  - fault-tolerant computing under radiation

## Papers
| Paper | Topic | Status |
|---|---|---|
| [Attention Is All You Need](papers/Attention_is_all_you_need/) | Transformer | Done |
| [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](papers/Quantization_and_Training_of_Neural_Networks_for_Efficient_Integer-Arithmetic-Only_Inference/) | Quantization | Done |

## Experiments
| Experiment | Description |
|---|---|
| [01 Scaled Dot-Product Attention](papers/Attention_is_all_you_need/Experiments/01_scaling/) | why the dot product is divided by $\sqrt{d_k}$ (variance and softmax saturation) |

## Textbooks
| Book | Status |
|---|---|
| [Mathematics for Machine Learning](Textbooks/Mathematics_for_machine_learning/) | In progress (Ch. 6) |

## Research Ideas
- how does the speedup from quantization depend on hardware, especially conservative space processors?
- is int8 more robust to radiation-induced bit flips than float32?
- see Research Questions in each paper note for details
