"""Unsloth LLM loader for Qwen3 (`FastLanguageModel`) and Gemma 4 (`FastModel`)."""
from __future__ import annotations

import os
from typing import Optional, Tuple

_DEFAULT_MODEL = "unsloth/Qwen3-8B"


def _is_gemma4(model_name: str) -> bool:
    return "gemma-4" in model_name.lower() or "gemma4" in model_name.lower()


def get_text_tokenizer(tok):
    """Return the underlying text tokenizer whether `tok` is a Processor or Tokenizer."""
    return getattr(tok, "tokenizer", tok)


def load_model(
    model_name: str = _DEFAULT_MODEL,
    max_seq_length: int = 4096,
    load_in_4bit: Optional[bool] = None,
    lora_r: int = 32,
    lora_alpha: int = 64,
    fast_inference: bool = False,
    gpu_memory_utilization: float = 0.75,
    attach_lora: bool = True,
    seed: int = 42,
) -> Tuple[object, object]:
    """Load an Unsloth LLM and optionally attach LoRA adapters (`attach_lora=False` for baseline)."""
    if fast_inference:
        os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")

    import torch
    # Unsloth must be imported before transformers/trl/peft for kernel patching:
    # https://docs.unsloth.ai/get-started/fine-tuning-llms-guide
    import unsloth  # noqa: F401

    is_gemma = _is_gemma4(model_name)
    if load_in_4bit is None:
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / 1e9
            if torch.cuda.is_available()
            else 0.0
        )
        load_in_4bit = (not is_gemma) and (vram_gb < 50.0) and (
            "8b" in model_name.lower() or "7b" in model_name.lower()
        )

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None

    if is_gemma:
        # Gemma 4 triggers extra Dynamo guards in Unsloth; raise limit per official recipe:
        # https://github.com/unslothai/notebooks/blob/main/nb/Gemma4_(E4B)-Text.ipynb
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.recompile_limit = max(64, getattr(torch._dynamo.config, "recompile_limit", 8))
        from unsloth import FastModel

        model, tok = FastModel.from_pretrained(
            model_name=model_name,
            dtype=dtype,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            full_finetuning=False,
        )
        if attach_lora:
            model = FastModel.get_peft_model(
                model,
                finetune_vision_layers=False,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=seed,
            )
    else:
        from unsloth import FastLanguageModel

        load_kwargs = dict(
            model_name=model_name,
            dtype=dtype,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            fast_inference=fast_inference,
        )
        if fast_inference:
            load_kwargs["max_lora_rank"] = lora_r
            load_kwargs["gpu_memory_utilization"] = gpu_memory_utilization

        model, tok = FastLanguageModel.from_pretrained(**load_kwargs)
        if attach_lora:
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=seed,
            )

    text_tok = get_text_tokenizer(tok)
    text_tok.padding_side = "left"
    if text_tok.pad_token is None:
        text_tok.pad_token = text_tok.eos_token
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    if hasattr(tok, "pad_token") and tok.pad_token is None and hasattr(tok, "eos_token"):
        tok.pad_token = tok.eos_token

    return model, tok
