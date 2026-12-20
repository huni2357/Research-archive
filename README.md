# Research Archive

Notes, experiments, and questions from my study toward research in **Aerospace Edge AI**.

## About
- Undergraduate student, AI Systems (planning a double major in Electrical and Electronic Engineering)
- Interests
  - efficient inference for resource-limited hardware (quantization, model compression)
  - HW/SW co-design for onboard space systems
  - fault-tolerant computing under radiation

## Current Focus
- reliability of quantized DNN inference on satellites under radiation-induced bit flips
- reading path: Quantization → Error Propagation → Orbital Edge Computing → Coded Computing

## Papers
| Paper | Venue | Topic | Status |
|---|---|---|---|
| [Attention Is All You Need](papers/Attention_is_all_you_need/) | NeurIPS 2017 | Transformer | Done |
| [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](papers/Quantization_and_Training_of_Neural_Networks_for_Efficient_Integer-Arithmetic-Only_Inference/) | CVPR 2018 | Quantization | Done |
| [Understanding Error Propagation in DNN Accelerators and Applications](papers/Understanding_Error_Propagation_in_DNN_Accelerators_and_Applications/) | SC 2017 | Fault Tolerance | In progress (Sec. 4.5) |
| [Orbital Edge Computing: Nanosatellite Constellations as a New Class of Computer System](papers/%20Orbital_Edge_Computing:_Nanosatellite_Constellations_as_a_New_Class_of_Computer%20System/) | ASPLOS 2020 | Space Systems | Done |
| [CodeNet: Training Large Scale Neural Networks in Presence of Soft-Errors](papers/CodeNet:_Training_Large_Scale_Neural_Networks_in_Presence_of_Soft-Errors/) | arXiv 2019 | Coded Computing | Done |

## Experiments
| Experiment | Description | Status |
|---|---|---|
| [01 Scaled Dot-Product Attention](papers/Attention_is_all_you_need/Experiments/01_scaling/) | why the dot product is divided by $\sqrt{d_k}$ (variance and softmax saturation) | Done |

## Textbooks
| Book | Status |
|---|---|
| [Mathematics for Machine Learning](Textbooks/Mathematics_for_machine_learning/) | In progress (Ch. 6) |

## Research Ideas
- is int8 more robust to radiation-induced bit flips than float32?
  - check Li et al. (SC17) Sec. 4.5 on data types first
- how does the speedup from quantization depend on hardware, especially conservative space processors?
- if OEC satellites have soft errors, how much downlinked data is wrong without anyone knowing?
- can coded computation be applied to distributed DNN inference in satellite constellations?
- see Research Questions in each paper note for details

## Study Methodology
- Read research papers and examine their mathematical foundations.
- Verify my understanding through discussions and derivations.
- Identify limitations and formulate research questions.
- Reproduce selected methods through computational experiments.

## AI Assistance

I use AI tools as study and research assistants to support
technical discussions, mathematical verification, English
editing, and the organization of my notes.

I review the generated content and take responsibility for
the accuracy and interpretation of these notes.
