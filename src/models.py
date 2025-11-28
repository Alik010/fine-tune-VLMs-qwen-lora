"""
Model loading and utility helpers.
"""
from __future__ import annotations

import gc
import time
from typing import Tuple

import torch
from transformers import (
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
)
from peft import LoraConfig, get_peft_model

from .config import (
    BITSANDBYTES_CONFIG,
    DEVICE,
    LORA_ALPHA,
    LORA_BIAS,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    LORA_TASK_TYPE,
    MAX_SEQ_LEN,
    MODEL_SOURCE,
)


def load_model_and_processor(
    use_cache: bool = False,
    use_quantization: bool | None = None,
) -> Tuple[Qwen2VLForConditionalGeneration, Qwen2VLProcessor]:
    """
    Load Qwen2-VL model and its processor from a local or remote source.
    """
    if use_quantization is None:
        use_quantization = DEVICE == "cuda"

    print(f"Loading base model from: {MODEL_SOURCE}")

    if use_quantization:
        print("Using 4-bit quantization (bitsandbytes).")
        bnb_config = BitsAndBytesConfig(**BITSANDBYTES_CONFIG)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_SOURCE,
            device_map="auto",
            quantization_config=bnb_config,
            use_cache=use_cache,
        )
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_SOURCE,
            use_cache=use_cache,
        )

    processor = Qwen2VLProcessor.from_pretrained(MODEL_SOURCE)
    processor.tokenizer.padding_side = "right"

    return model, processor


def setup_lora(model: Qwen2VLForConditionalGeneration):
    """
    Attach LoRA adapters to the base model.
    """
    print(f"Base parameters: {model.num_parameters()}")

    peft_config = LoraConfig(
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        r=LORA_R,
        bias=LORA_BIAS,
        target_modules=LORA_TARGET_MODULES,
        task_type=LORA_TASK_TYPE,
    )

    peft_model = get_peft_model(model, peft_config)
    peft_model.print_trainable_parameters()

    return peft_model, peft_config


def generate_text(model, processor, sample_data):
    """
    Run generation on a formatted sample.
    """
    text = processor.apply_chat_template(
        sample_data[0:2],
        tokenize=False,
        add_generation_prompt=True,
    )

    print(f"Prompt:\n{text}\n{'-' * 30}")

    image_inputs = sample_data[1]["content"][0]["image"]
    inputs = processor(text=[text], images=image_inputs, return_tensors="pt")
    inputs = inputs.to(DEVICE)

    generated_ids = model.generate(**inputs, max_new_tokens=MAX_SEQ_LEN)
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)

    actual_answer = sample_data[2]["content"][0]["text"]
    return output_text[0], actual_answer


def clear_memory():
    """
    Release CUDA memory and run garbage collection.
    """
    time.sleep(1)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    time.sleep(1)
    gc.collect()

    if torch.cuda.is_available():
        print(f"GPU allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    else:
        print("CPU mode - no GPU memory allocated.")


__all__ = [
    "load_model_and_processor",
    "setup_lora",
    "generate_text",
    "clear_memory",
]

