# Triton-MoE: High-Performance LLaDA MoE Optimization
[![Paper](https://img.shields.io/badge/Paper-PDF-orange.svg)]([https://doi.org/10.5281/zenodo.19116471])
[![Triton](https://img.shields.io/badge/Kernel-Triton-blue.svg)](https://github.com/openai/triton)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

This repository provides a hardware-aware, **2D-fused Triton kernel** implementation for **LLaDA (Large Language Diffusion Assistant)** Mixture-of-Experts (MoE) layers. By transitioning from host-bound native execution to a GPU-compute-bound regime, this optimization addresses the "skinny matrix" bottleneck in sparse diffusion inference.

## 🚀 Performance Breakthroughs

Our benchmarks on **NVIDIA A100-SXM4-40GB** demonstrate a paradigm shift in execution efficiency:

*   **6× Throughput Increase**: Peak throughput exceeds **300 tokens/s**, bypassing the ~50 tokens/s limitation of overhead-saturated native implementations.
*   **Linear Latency Scaling**: Achieved a near-linear scaling profile ($R^2 = 0.978$) compared to the near-zero correlation ($R^2 \approx 0.003$) of native methods.
*   **20× Dispatch Cost Reduction**: Reduced fixed intercept costs ($b$) from **8.385** (native) to **0.414** (Triton).
*   **Deep Kernel Fusion**: Intermediate activations are maintained within registers and SRAM throughout the $X \to W_1 \to \text{SiLU} \to W_2$ pipeline, ensuring a stable **~14 GiB** VRAM footprint with negligible fluctuations ($<1\%$).

## 📊 Hardware Profiling Analysis

The transition from the CPU-bound execution of native realizations to the GPU-compute-bound execution of our Triton-patched kernel is substantiated by the following metrics:

| Metric | Native Realization | Triton-Patched (Ours) | Improvement |
| :--- | :--- | :--- | :--- |
| **GPU Utilization** | 11.47% | **51.03%** | **4.45×** |
| **Est. SM Efficiency** | 4.75% | **47.92%** | **10.1×** |
| **CPU Dispatch Overhead** | ~67% of step time | **32% of step time** | **2.1× Reduction** |
| Scaling Correlation | $R^2 = 0.0026$ | **$R^2 = 0.9784$** | **Linear Scaling** |

### ⚡ Performance Results at a Glance

*   **Speedup:** **6×** improvement in peak throughput (>300 tokens/s).
*   **Latency:** **~500 ms** baseline for short sequences (vs. ~8.4s native).
*   **Dispatch Cost:** **20×** reduction in fixed overhead ($b \approx 0.414$ vs. $8.385$).
*   **Execution Profile:** **51%+** of time spent on active GPU kernels (vs. <12% native).
*   **Host Overhead:** Reduced CPU dispatch from **67%** to **32%** (2.1× reduction).
*   **VRAM Stability:** Constant **~14 GiB** footprint with negligible fluctuations ($\Delta \approx 100$ MiB).
*   **Accuracy:** Maintained **~50--60%** GSM8K reasoning performance.

## 🛠️ Key Features

*   **2D Fused Kernel**: Parallelizes across the expert's intermediate dimension ($d_{inter}$), optimizing for sparse, short-sequence generation scenarios.
*   **Hardware-Native Sync**: Utilizes `tl.atomic_add` in FP32 precision for expert accumulation, neutralizing Python-level loop bottlenecks.
*   **In-place Patching**: Seamlessly replaces `LLaDAMoESparseMoeBlock` in Hugging Face models via `optimize_llada_moe`.
*   **Numerical Stability**: Maintains reasoning accuracy ($\sim$50--60% on GSM8K) by utilizing high-precision accumulation before a final BF16 cast.

## 📦 Installation

```bash
pip install torch triton transformers packaging
```

> [!NOTE]
> This optimization is specifically tested with `transformers==4.57.6` and `torch >= 2.0`.

## 💻 Usage

```python
from transformers import AutoModel
from llada_moe_patching_triton import optimize_llada_moe

#load-model
model = AutoModel.from_pretrained("inclusionAI/LLaDA-MoE-7B", trust_remote_code=True).cuda()

#patching
model = optimize_llada_moe(model)

#after that model was patched
```

## 🔬 How it Works

*   **Weight Repacking**: Extracts weights from individual expert modules and packs them into consolidated `nn.Parameter` tensors (`w_gate_up` and `w_down`).
*   **Memory Management**: Zeroes out original weight storage to reclaim VRAM immediately, ensuring the footprint remains strictly identical to the baseline (~14 GiB).
*   **Kernel Fusion**: Utilizes a custom Triton kernel to handle MoE routing, gated activations (SiLU), and output projection in a single memory-efficient pass.
*   **Host-to-Device Transition**: Moves the "bottleneck" from the Python interpreter to the GPU compute units, as evidenced by the shift from $R^2 \approx 0$ to $R^2 \approx 0.98$ on latency-vs-length plots.

## 🗺️ Roadmap

- [ ] **Hopper/Blackwell Support**: Leveraging Tensor Memory Accelerator (TMA) and specialized Tensor Core instructions (H100/B200).
- [ ] **CUDA Graph Integration**: Further mitigating the remaining 32% host-side overhead to reach 0-5% dispatch latency.

## 📚 References (BibTeX)

If you use this work in your research, please cite:

```bibtex
@software{llada_moe_triton,
  author = {A.D. Manakonov},
  title = {Triton-MoE: High-Performance LLaDA MoE Optimization},
  year = {2025},
  url = {https://github.com/magomeda228/llada-moe-triton}
}
```
