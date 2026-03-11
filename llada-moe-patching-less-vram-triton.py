import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl

from packaging import version
import warnings
import transformers

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 64,  'BLOCK_INTER': 128, 'BLOCK_K': 64, 'BLOCK_N': 64}, num_stages=3, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_INTER': 128, 'BLOCK_K': 64, 'BLOCK_N': 64}, num_stages=3, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_INTER': 64,  'BLOCK_K': 64, 'BLOCK_N': 128}, num_stages=4, num_warps=4),
    ],
    key=['num_tokens'],
    reset_to_zero=['out_ptr']
)
@triton.jit
def fast_fused_llada_moe_kernel(
    x_ptr, w1_ptr, w2_ptr, out_ptr,
    token_idx_ptr, expert_offsets_ptr, router_weights_ptr,

    stride_x_m, stride_x_k,
    stride_w1_e, stride_w1_k, stride_w1_n,
    stride_w2_e, stride_w2_k, stride_w2_n,
    stride_out_m, stride_out_n,

    num_tokens,
    HIDDEN_DIM: tl.constexpr,
    INTER_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_INTER: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    pid_expert = tl.program_id(0)
    pid_inter = tl.program_id(1)

    start_idx = tl.load(expert_offsets_ptr + pid_expert)
    end_idx = tl.load(expert_offsets_ptr + pid_expert + 1)
    actual_tokens = end_idx - start_idx

    if actual_tokens == 0:
        return

    start_inter = pid_inter * BLOCK_INTER
    offs_inter = start_inter + tl.arange(0, BLOCK_INTER)
    mask_inter = offs_inter < INTER_DIM

    w1_base = w1_ptr + pid_expert * stride_w1_e
    w2_base = w2_ptr + pid_expert * stride_w2_e

    for start_m in range(0, actual_tokens, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < actual_tokens

        physical_idx = tl.load(token_idx_ptr + start_idx + offs_m, mask=mask_m, other=0)
        router_w = tl.load(router_weights_ptr + start_idx + offs_m, mask=mask_m, other=0.0)

        acc_gate = tl.zeros((BLOCK_M, BLOCK_INTER), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_M, BLOCK_INTER), dtype=tl.float32)

        #action 1:calculate Hidden = (x @ W1_gate * sigmoid(x @ W1_gate)) * (x @ W1_up) for our expert
        for k in range(0, HIDDEN_DIM, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            mask_k = offs_k < HIDDEN_DIM

            x_ptrs = x_ptr + (physical_idx[:, None] * stride_x_m + offs_k[None, :] * stride_x_k)
            x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

            w1_gate_ptrs = w1_base + offs_k[:, None] * stride_w1_k + offs_inter[None, :] * stride_w1_n
            w1_up_ptrs   = w1_base + offs_k[:, None] * stride_w1_k + (offs_inter[None, :] + INTER_DIM) * stride_w1_n

            w1_gate = tl.load(w1_gate_ptrs, mask=mask_k[:, None] & mask_inter[None, :], other=0.0)
            w1_up   = tl.load(w1_up_ptrs,   mask=mask_k[:, None] & mask_inter[None, :], other=0.0)

            #false for better accuracy, True for more fastness
            acc_gate += tl.dot(x, w1_gate, allow_tf32=True)
            acc_up   += tl.dot(x, w1_up, allow_tf32=True)

        gate_sig = tl.sigmoid(acc_gate)
        hidden = (acc_gate * gate_sig) * acc_up

        #use weights of router directly on hidden
        #(hidden * router) @ w2 == (hidden @ w2) * router.
        hidden = hidden * router_w[:, None]
        hidden = hidden.to(w2_ptr.dtype.element_ty)

        #action 2: calculate output = Hidden @ W2
        for n in range(0, HIDDEN_DIM, BLOCK_N):
            offs_n = n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < HIDDEN_DIM

            w2_ptrs = w2_base + offs_inter[:, None] * stride_w2_k + offs_n[None, :] * stride_w2_n
            w2 = tl.load(w2_ptrs, mask=mask_inter[:, None] & mask_n[None, :], other=0.0)

            acc_out = tl.dot(hidden, w2, allow_tf32=True)

            #atomic add
            out_ptrs = out_ptr + physical_idx[:, None] * stride_out_m + offs_n[None, :] * stride_out_n
            tl.atomic_add(
                out_ptrs,
                acc_out.to(out_ptr.dtype.element_ty),
                mask=mask_m[:, None] & mask_n[None, :]
            )
class FastLLaDAMoE(nn.Module):
    def __init__(self, original_block):
        super().__init__()
        self.num_experts = original_block.num_experts
        self.top_k = original_block.top_k
        self.hidden_dim = original_block.gate.in_features
        self.inter_dim = original_block.experts[0].gate_proj.out_features

        self.gate = original_block.gate
        self.expert_bias = original_block.expert_bias

        device = original_block.experts[0].gate_proj.weight.device
        dtype = original_block.experts[0].gate_proj.weight.dtype

        #delete weights dublicates
        w1_shape = (self.num_experts, self.hidden_dim, self.inter_dim * 2)
        w2_shape = (self.num_experts, self.inter_dim, self.hidden_dim)

        w1_tensor = torch.empty(w1_shape, dtype=dtype, device=device)
        w2_tensor = torch.empty(w2_shape, dtype=dtype, device=device)

        #copy weights to new tensors and delete old ones
        for i in range(self.num_experts):
            exp = original_block.experts[i]

            #copy weights to new tensors
            w1_tensor[i, :, :self.inter_dim] = exp.gate_proj.weight.data.t()
            w1_tensor[i, :, self.inter_dim:] = exp.up_proj.weight.data.t()
            w2_tensor[i, :, :] = exp.down_proj.weight.data.t()

            exp.gate_proj.weight.untyped_storage().resize_(0)
            exp.up_proj.weight.untyped_storage().resize_(0)
            exp.down_proj.weight.untyped_storage().resize_(0)

        #saving new tensors as parameters without gradients
        warnings.warn(
            f"Warning: This optimization turn off gradients for expert weights: w_gate_up w_down"
        )
        self.w_gate_up = nn.Parameter(w1_tensor, requires_grad=False)
        self.w_down = nn.Parameter(w2_tensor, requires_grad=False)

        original_block.experts = None

    def forward(self, hidden_states):
        bsz, seq_len, hidden_dim = hidden_states.shape
        x = hidden_states.view(-1, hidden_dim)

        router_logits = self.gate(x)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        if self.expert_bias is not None:
            routing_weights = routing_weights + self.expert_bias

        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights = routing_weights.to(x.dtype)

        token_ids = torch.arange(bsz * seq_len, device=x.device).repeat_interleave(self.top_k)
        expert_ids = selected_experts.view(-1)
        flat_weights = routing_weights.view(-1)

        sorted_experts, sort_idx = torch.sort(expert_ids)
        sorted_token_ids = token_ids[sort_idx]
        sorted_weights = flat_weights[sort_idx]

        expert_counts = torch.bincount(sorted_experts, minlength=self.num_experts)
        offsets = torch.zeros(self.num_experts + 1, dtype=torch.int32, device=x.device)
        offsets[1:] = expert_counts.cumsum(dim=0).to(torch.int32)

        N = bsz * seq_len
        final_output_fp32 = torch.zeros((N, hidden_dim), dtype=torch.float32, device=x.device)

        grid = lambda META: (
            self.num_experts,
            triton.cdiv(self.inter_dim, META['BLOCK_INTER'])
        )

        fast_fused_llada_moe_kernel[grid](
            x, self.w_gate_up, self.w_down, final_output_fp32,
            sorted_token_ids, offsets, sorted_weights,

            x.stride(0), x.stride(1),
            self.w_gate_up.stride(0), self.w_gate_up.stride(1), self.w_gate_up.stride(2),
            self.w_down.stride(0), self.w_down.stride(1), self.w_down.stride(2),
            final_output_fp32.stride(0), final_output_fp32.stride(1),

            num_tokens=N * self.top_k,
            HIDDEN_DIM=self.hidden_dim,
            INTER_DIM=self.inter_dim
        )
        return final_output_fp32.to(x.dtype).view(bsz, seq_len, hidden_dim)


def optimize_llada_moe(model):

    required_version = "4.57.6"
    current_version = transformers.__version__
    
    if version.parse(current_version) != version.parse(required_version):
        warnings.warn(
            f"Warning: This optimization is tested on transformers=={required_version}. "
            f"You are using {current_version}. Use at your own risk."
        )

    print("Moe optimization started...")
    count = 0

    for name, module in model.named_modules():
        if module.__class__.__name__ == 'LLaDAMoESparseMoeBlock':
            fast_block = FastLLaDAMoE(module).to(module.gate.weight.device).to(module.gate.weight.dtype)
            parent_name = name.rsplit('.', 1)[0] if '.' in name else ''
            if parent_name:
                parent = model.get_submodule(parent_name)
                child_name = name.rsplit('.', 1)[1]
            else:
                parent = model
                child_name = name

            setattr(parent, child_name, fast_block)
            count += 1
    print(f"Count: {count}")
    print("Forward was patched. Moe optimization finished.")

    return model
