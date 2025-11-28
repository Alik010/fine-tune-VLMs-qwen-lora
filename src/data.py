"""
Data loading and preprocessing utilities.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from datasets import DownloadMode, load_dataset
from transformers import ProcessorMixin

from .config import (
    DATA_CACHE_DIR,
    DATASET_KWARGS,
    DATASET_NAME,
    SYSTEM_MESSAGE,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
)


def _format_sample(sample: Dict) -> List[Dict]:
    """
    Format a single sample into the chat template format required by Qwen2-VL.
    """
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_MESSAGE}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": sample["query"]},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": sample["label"][0]}],
        },
    ]


def load_and_prepare_datasets() -> Tuple[List, List, List]:
    """
    Load datasets from Hugging Face (cached locally) and format them.
    """
    print(f"Loading dataset '{DATASET_NAME}' into cache: {DATA_CACHE_DIR}")
    train_ds, eval_ds, test_ds = load_dataset(
        DATASET_NAME,
        split=[TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT],
        cache_dir=str(DATA_CACHE_DIR),
        download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS,
    )

    print(f"Train samples: {len(train_ds)} | Eval: {len(eval_ds)} | Test: {len(test_ds)}")

    train_dataset = [_format_sample(sample) for sample in train_ds]
    eval_dataset = [_format_sample(sample) for sample in eval_ds]
    test_dataset = [_format_sample(sample) for sample in test_ds]

    return train_dataset, eval_dataset, test_dataset


def create_collate_fn(processor: ProcessorMixin) -> Callable:
    """
    Create a collate function for batching vision-language data.
    """

    def collate_fn(examples: List[List[Dict]]) -> Dict:
        texts = [
            processor.apply_chat_template(example, tokenize=False) for example in examples
        ]
        image_inputs = [example[1]["content"][0]["image"] for example in examples]

        batch = processor(text=texts, images=image_inputs, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        batch["labels"] = batch["input_ids"]

        return batch

    return collate_fn


__all__ = [
    "load_and_prepare_datasets",
    "create_collate_fn",
]

