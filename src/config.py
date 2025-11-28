"""
Configuration module for the src package.
"""
from __future__ import annotations

import os
from pathlib import Path
import torch

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_CACHE_DIR = DATA_DIR / "hf_cache"
OUTPUT_DIR = PROJECT_ROOT / "output"

for _dir in (DATA_DIR, DATA_CACHE_DIR, OUTPUT_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Model configuration
# -----------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"
MODEL_PATH = os.getenv("QWEN_MODEL_PATH")
MODEL_SOURCE = MODEL_PATH if MODEL_PATH else MODEL_ID

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_MESSAGE = """You are a highly advanced Vision Language Model (VLM), specialized in analyzing, describing, and interpreting visual data.
Your task is to process and extract meaningful insights from images, videos, and visual patterns,
leveraging multimodal understanding to provide accurate and contextually relevant information."""

# -----------------------------------------------------------------------------
# Dataset configuration
# -----------------------------------------------------------------------------
DATASET_NAME = "HuggingFaceM4/ChartQA"
TRAIN_SPLIT = "train[:1%]"
VAL_SPLIT = "val[:1%]"
TEST_SPLIT = "test[:1%]"
DATASET_KWARGS = {"skip_prepare_dataset": True}
REMOVE_UNUSED_COLUMNS = False

# -----------------------------------------------------------------------------
# Training hyperparameters
# -----------------------------------------------------------------------------
EPOCHS = 1
BATCH_SIZE = 1
GRADIENT_CHECKPOINTING = True
USE_REENTRANT = False
OPTIM = "paged_adamw_32bit"
LEARNING_RATE = 2e-5
LOGGING_STEPS = 50
EVAL_STEPS = 50
SAVE_STEPS = 50
EVAL_STRATEGY = "steps"
SAVE_STRATEGY = "steps"
METRIC_FOR_BEST_MODEL = "eval_loss"
LOAD_BEST_MODEL_AT_END = True
MAX_GRAD_NORM = 1
WARMUP_STEPS = 0
MAX_SEQ_LEN = 128

# -----------------------------------------------------------------------------
# LoRA configuration
# -----------------------------------------------------------------------------
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
LORA_R = 8
LORA_BIAS = "none"
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LORA_TASK_TYPE = "CAUSAL_LM"

# -----------------------------------------------------------------------------
# Quantization configuration
# -----------------------------------------------------------------------------
BITSANDBYTES_CONFIG = {
    "load_in_4bit": True,
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": torch.bfloat16,
}

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "DATA_CACHE_DIR",
    "OUTPUT_DIR",
    "MODEL_ID",
    "MODEL_SOURCE",
    "DEVICE",
    "SYSTEM_MESSAGE",
    "DATASET_NAME",
    "TRAIN_SPLIT",
    "VAL_SPLIT",
    "TEST_SPLIT",
    "DATASET_KWARGS",
    "REMOVE_UNUSED_COLUMNS",
    "EPOCHS",
    "BATCH_SIZE",
    "GRADIENT_CHECKPOINTING",
    "USE_REENTRANT",
    "OPTIM",
    "LEARNING_RATE",
    "LOGGING_STEPS",
    "EVAL_STEPS",
    "SAVE_STEPS",
    "EVAL_STRATEGY",
    "SAVE_STRATEGY",
    "METRIC_FOR_BEST_MODEL",
    "LOAD_BEST_MODEL_AT_END",
    "MAX_GRAD_NORM",
    "WARMUP_STEPS",
    "MAX_SEQ_LEN",
    "LORA_ALPHA",
    "LORA_DROPOUT",
    "LORA_R",
    "LORA_BIAS",
    "LORA_TARGET_MODULES",
    "LORA_TASK_TYPE",
    "BITSANDBYTES_CONFIG",
]

