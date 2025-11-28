"""
Training utilities for fine-tuning Qwen2-VL.
"""
from __future__ import annotations

from trl import SFTConfig, SFTTrainer

from .config import (
    BATCH_SIZE,
    DATASET_KWARGS,
    EPOCHS,
    EVAL_STEPS,
    EVAL_STRATEGY,
    GRADIENT_CHECKPOINTING,
    LEARNING_RATE,
    LOAD_BEST_MODEL_AT_END,
    LOGGING_STEPS,
    MAX_GRAD_NORM,
    MAX_SEQ_LEN,
    METRIC_FOR_BEST_MODEL,
    OPTIM,
    OUTPUT_DIR,
    REMOVE_UNUSED_COLUMNS,
    SAVE_STEPS,
    SAVE_STRATEGY,
    USE_REENTRANT,
    WARMUP_STEPS,
)


def build_training_args() -> SFTConfig:
    """
    Create SFTConfig with project defaults.
    """
    return SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs={"use_reentrant": USE_REENTRANT},
        learning_rate=LEARNING_RATE,
        logging_steps=LOGGING_STEPS,
        eval_steps=EVAL_STEPS,
        eval_strategy=EVAL_STRATEGY,
        save_strategy=SAVE_STRATEGY,
        save_steps=SAVE_STEPS,
        metric_for_best_model=METRIC_FOR_BEST_MODEL,
        load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
        max_grad_norm=MAX_GRAD_NORM,
        warmup_steps=WARMUP_STEPS,
        dataset_kwargs=DATASET_KWARGS,
        max_length=MAX_SEQ_LEN,
        remove_unused_columns=REMOVE_UNUSED_COLUMNS,
        optim=OPTIM,
        report_to="none",
    )


def create_trainer(
    model,
    processor,
    train_dataset,
    eval_dataset,
    collate_fn,
    peft_config,
) -> SFTTrainer:
    """
    Initialize SFTTrainer instance.
    """
    training_args = build_training_args()

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
        peft_config=peft_config,
        processing_class=processor.tokenizer,
    )
    return trainer


__all__ = ["build_training_args", "create_trainer"]

