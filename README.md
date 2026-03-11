# Triton-MoE: High-Performance LLaDA MoE Optimization

This repository provides a Triton-based optimization for LLaDA (Large Language Diffusion Assistant) Mixture-of-Experts (MoE) layers. It replaces the standard `LLaDAMoESparseMoeBlock` with a fused Triton kernel implementation that significantly reduces VRAM usage and improves inference efficiency.

## Features

- **🚀 Fused Triton Kernel**: Combines Gate, Up, and Down projections into a single, high-performance kernel.
- **📉 Reduced VRAM Footprint**: Optimizes weight storage by packing expert weights into contiguous tensors and freeing original redundant buffers.
- **🛠️ Seamless Integration**: Easy-to-use `optimize_llada_moe` function to patch Hugging Face models in-place.
- **⚡ Performance-Oriented**: Includes autotuning for the Triton kernel to find the best configuration for your hardware.

## Installation

Ensure you have the following dependencies installed:

```bash
pip install torch triton transformers packaging
```

*Note: This optimization is specifically tested with `transformers==4.57.6`.*

## Usage

You can easily apply the optimization to an existing LLaDA model:

```python
from transformers import AutoModelForCausalLM
from llada_moe_patching_less_vram_triton import optimize_llada_moe
# or
# from llada-moe-patching-triton import optimize_llada_moe

# Load your LLaDA model
model = AutoModelForCausalLM.from_pretrained("path-to-your-llada-model", trust_remote_code=True)

# Patch the MoE layers
model = optimize_llada_moe(model)

# Continue with inference
# ...
```

## How it Works

The optimization works by:
1.  **Weight Repacking**: Extracting weights from individual expert modules and packing them into consolidated `nn.Parameter` tensors (`w_gate_up` and `w_down`).
2.  **Memory Freeing**: Zeroing out the original weight storage to reclaim VRAM immediately.
3.  **Kernel Fusion**: Utilizing a custom Triton kernel that handles the MoE routing, gated activation (SiLU/SwiGLU style), and output projection in a memory-efficient manner.
4.  **In-place Patching**: Recursively searching through the model for MoE blocks and replacing them with the optimized `FastLLaDAMoE` implementation.

## Files

- `llada-moe-patching-less-vram-triton.py`: Implementation containing the Triton kernel and the `FastLLaDAMoE` module with less memory.
- `llada-moe-patching-triton.py`: Placeholder for alternative implementations with gc collect and cuda cache clean.

## Requirements

- NVIDIA GPU with CUDA support.
- `triton` library.
- `torch >= 2.0`.
- `transformers == 4.57.6` (Recommended).

## Disclaimer

This optimization disables gradients for the expert weights (sets `requires_grad=False`). It is primarily intended for **inference** and may require adjustments for fine-tuning. 
