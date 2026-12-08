import argparse
from pathlib import Path

import torch
from transformers import set_seed

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset, register_auto_classes
from pixel.trainer import training_args


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train Pixel on a UTF-8 text file.")
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output_dir", default="./pixel-checkpoint")
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--hidden_size", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    try:
        dataset = TextDataset(args.text, args.block_size)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    register_auto_classes()
    set_seed(args.seed)
    config = PixelConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        intermediate_size=4 * args.hidden_size,
        max_position_embeddings=args.block_size,
    )
    model = PixelForCausalLM(config)
    options = training_args(
        args.output_dir,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=args.seed,
    )
    trainer = PixelTrainer(model=model, args=options, train_dataset=dataset)
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
