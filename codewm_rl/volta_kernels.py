"""Keep Qwen3.5 training off Triton's Ampere-only MMA kernels.

flash-linear-attention's gated-delta kernels compile an MMA layout conversion
that aborts on Volta (V100, sm_70). Transformers prefers that package over its
own PyTorch reference. Hiding the FLA entry points before the Qwen modeling
module is imported makes the decorator keep the reference implementation.
"""

from __future__ import annotations


def use_reference_linear_attention() -> bool:
    """Force the PyTorch gated-delta reference on pre-Ampere GPUs.

    Must run before ``transformers.models.qwen3_5`` is imported. Returns True
    when the fast kernels were hidden.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(0)
    if major >= 8:
        return False
    try:
        import fla.ops.gated_delta_rule as gdr
    except Exception:
        return False
    # Training replays the full sequence through the chunk kernel, whose backward
    # hits an Ampere-only Triton MMA conversion on V100. Decode uses the fused
    # recurrent kernel, which already runs on this GPU, so leave that one in place.
    setattr(gdr, "chunk_gated_delta_rule", None)
    return True
