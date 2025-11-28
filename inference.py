"""
Run inference with a fine-tuned Qwen2-VL checkpoint.
"""
import argparse
import os
import warnings

from src.config import DEVICE, OUTPUT_DIR
from src.data import load_and_prepare_datasets
from src.models import load_model_and_processor, generate_text, clear_memory

os.environ["WANDB_DISABLED"] = "true"
warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for fine-tuned Qwen2-VL model.")
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Index of the test sample to visualize.",
    )
    return parser.parse_args()


def main(sample_index: int = 0) -> None:
    print(f"Using device: {DEVICE}")
    print(f"Loading fine-tuned adapter from: {OUTPUT_DIR}")

    model, processor = load_model_and_processor(use_cache=True)
    print(f"Base parameters before adapter: {model.num_parameters()}")
    model.load_adapter(str(OUTPUT_DIR))
    print(f"Parameters after adapter: {model.num_parameters()}")

    _, _, test_dataset = load_and_prepare_datasets()
    sample_data = test_dataset[sample_index]

    question = sample_data[1]["content"][1]["text"]
    print("\n" + "=" * 60)
    print(f"Sample #{sample_index} question:\n{question}")
    print("=" * 60)

    generated_text, actual_answer = generate_text(model, processor, sample_data)

    print("\n" + "=" * 60)
    print("Generated Answer:", generated_text)
    print("Ground Truth:", actual_answer)
    print("=" * 60)

    print("\nClearing memory ...")
    clear_memory()
    print("Inference finished.")


if __name__ == "__main__":
    args = parse_args()
    main(sample_index=args.sample_index)

