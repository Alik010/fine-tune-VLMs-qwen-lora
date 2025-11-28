"""
Entry point for fine-tuning Qwen2-VL with LoRA adapters.
"""
import os
import warnings

from src.config import DEVICE, OUTPUT_DIR, BATCH_SIZE, EPOCHS
from src.data import load_and_prepare_datasets, create_collate_fn
from src.models import load_model_and_processor, setup_lora, clear_memory
from src.training import create_trainer

os.environ["WANDB_DISABLED"] = "true"
warnings.filterwarnings("ignore")


def main() -> None:
    print(f"Using device: {DEVICE}")
    print(f"Checkpoints will be stored in: {OUTPUT_DIR}")

    train_dataset, eval_dataset, _ = load_and_prepare_datasets()
    num_steps = max(1, (len(train_dataset) // BATCH_SIZE) * EPOCHS)
    print(f"Training samples: {len(train_dataset)} | Steps per epoch: {num_steps}")

    model, processor = load_model_and_processor(use_cache=False)
    model, peft_config = setup_lora(model)
    collate_fn = create_collate_fn(processor)

    trainer = create_trainer(
        model=model,
        processor=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        collate_fn=collate_fn,
        peft_config=peft_config,
    )

    print("-" * 30)
    print("Initial evaluation")
    metric = trainer.evaluate()
    print(metric)
    print("-" * 30)

    print("Starting training...")
    trainer.train()
    print("-" * 30)

    print(f"Saving model to {OUTPUT_DIR} ...")
    trainer.save_model(str(OUTPUT_DIR))
    print("Model saved successfully.")

    print("Clearing memory ...")
    clear_memory()
    print("Training pipeline finished.")


if __name__ == "__main__":
    main()

