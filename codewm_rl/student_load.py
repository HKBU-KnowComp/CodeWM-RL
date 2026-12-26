"""How the Qwen student is loaded on the V100s.

Decided by runs/v2/audit/dtype_probe/ (job 14475, 2026-10-16):

- fp16 with the PyTorch gated-delta reference: finite logits, greedy decode
  starts with a WorldModel class. Peak about 12 GiB at 3660 prompt tokens.
- fp32 with the same reference: also finite, same decode, peak about 24 GiB.
- bf16: Triton emits sm_80 PTX and aborts (V100 is sm_70).
- fp16 without the reference: every logit is NaN and the decode is ``!``.

Inference stays fp16. Every load hides the flash-linear-attention chunk kernel
before transformers imports the Qwen module.
"""

from __future__ import annotations

DTYPE_NAME = "float16"


def prepare_student_kernels() -> bool:
    """Hide the Ampere-only chunk kernel. Call before importing Qwen."""
    from codewm_rl.volta_kernels import use_reference_linear_attention
    return bool(use_reference_linear_attention())


def student_dtype():
    import torch
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


# Qwen names first; Phi-3/4 fuse q/k/v and gate/up into qkv_proj and gate_up_proj.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv_proj", "gate_up_proj"]


def load_student_model(base: str, **kwargs):
    """Load a student backbone: Qwen3.5 checkpoints are image-text-to-text, others plain causal LMs."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    # Native classes only: Phi-4-mini's bundled modeling_phi3.py imports names newer transformers removed.
    cfg = AutoConfig.from_pretrained(base)
    cls = AutoModelForImageTextToText if type(cfg) in AutoModelForImageTextToText._model_mapping else AutoModelForCausalLM
    return cls.from_pretrained(base, dtype=student_dtype(), **kwargs)


def fence_closed(text: str) -> bool:
    """True once the assistant has closed the single code fence.

    ``text`` must be the whole completion: a rationale before the code ends on
    the bare opening ``` before the language tag arrives, so a fence only
    closes once an earlier one has opened. Used to stop generation and to tell
    a finished program from one cut off by max_new.
    """
    s = (text or "").rstrip()
    if not s.endswith("```"):
        return False
    return s.count("```") >= 2


def fence_stopping(tok, prompt_len: int):
    """Stop a row when the new tokens end on a closing ``` fence."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class FenceStop(StoppingCriteria):
        def __call__(self, input_ids, scores=None, **kwargs):
            import torch
            flags = []
            for row in input_ids:
                gen = row[int(prompt_len):]
                if int(gen.shape[0]) < 8:
                    flags.append(False)
                    continue
                flags.append(fence_closed(tok.decode(gen.tolist(), skip_special_tokens=True)))
            return torch.tensor(flags, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([FenceStop()])


def assert_text_decode(text: str) -> None:
    """Reject the all-punctuation decode that NaN logits produce.

    An empty completion is left alone: that is the model stopping, not a
    broken sampler. CJK counts as letters, so a Chinese preface still passes.
    """
    sample = text[:80]
    if sample and not any(ch.isalpha() for ch in sample):
        raise RuntimeError(f"degenerate decode (no letters in the first 80 chars): {sample!r}")
