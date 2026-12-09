"""Plain-text byte-CE adaptation of a locally converted Gemma/Pixel checkpoint.

This baseline does not implement teacher-distribution distillation, BOS/EOS, or
instruction tuning. Freezing the backbone still requires activation gradients.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import transformers

from pixel.data import TextDataset
from pixel.gemma_pixel import GemmaPixelForCausalLM


def collate_rows(rows):
    pixels = torch.stack([row["pixel_values"] for row in rows]).long()
    labels = torch.stack([row["labels"] for row in rows])
    attention_mask = labels.ne(-100).any(dim=-1)
    # The first triplet provides context; it is not itself a prediction target.
    attention_mask[:, 0] = True
    return {"pixel_values": pixels, "labels": labels, "attention_mask": attention_mask.long()}


def _on_device(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


@torch.no_grad()
def evaluate_bytes(model, dataset, *, batch_size=1, device="cpu"):
    """Aggregate NLL over actual target bytes, excluding all padding."""
    was_training = model.training
    model.eval()
    total_nll, total_bytes = 0.0, 0
    try:
        for start in range(0, len(dataset), batch_size):
            rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            batch = _on_device(collate_rows(rows), device)
            target_bytes = int(batch["labels"][:, 1:].ne(-100).sum().item())
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite evaluation loss")
            total_nll += float(loss) * target_bytes
            total_bytes += target_bytes
    finally:
        model.train(was_training)
    if total_bytes == 0:
        raise ValueError("Evaluation has no target bytes")
    return {"bits_per_byte": total_nll / total_bytes / math.log(2),
            "target_bytes": total_bytes}


def train_interface(model, dataset, *, steps=100, batch_size=1, learning_rate=1e-3,
                    seed=42, device="cpu", unfreeze_backbone=False, progress=None):
    """Optimize new interfaces by default; explicit opt-in trains the backbone."""
    if steps < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("steps, batch_size, and learning_rate must be positive")
    if unfreeze_backbone:
        model.unfreeze_backbone()
    else:
        model.freeze_backbone()
    model.to(device)
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    history = []
    model.train()
    for step in range(1, steps + 1):
        indices = torch.randint(len(dataset), (batch_size,), generator=sampler).tolist()
        batch = _on_device(collate_rows([dataset[i] for i in indices]), device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            point = {"step": step, "batch_bits_per_byte": float(loss.detach()) / math.log(2)}
            history.append(point)
            if progress is not None:
                progress(point)
    model.config.adaptation_status = "byte_ce_adapted_unvalidated"
    return history


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_adaptation(*, model_path, train_file, output, eval_file=None, steps=100,
                   block_pixels=128, batch_size=1, learning_rate=1e-3, seed=42,
                   device="cpu", dtype="auto", unfreeze_backbone=False, progress=None):
    model_path, output = Path(model_path), Path(output)
    if not model_path.is_dir():
        raise ValueError("--model must be a local converted checkpoint directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    if output.resolve() == model_path.resolve():
        raise ValueError("Output must differ from the input checkpoint")
    if dtype not in {"auto", "float32", "bfloat16", "float16"}:
        raise ValueError("Unsupported dtype")
    train_sha = _file_sha256(train_file)
    eval_sha = _file_sha256(eval_file) if eval_file else None
    if eval_sha == train_sha:
        raise ValueError("Evaluation text must differ from training text")
    train_data = TextDataset(Path(train_file), block_size=block_pixels)
    eval_data = TextDataset(Path(eval_file), block_size=block_pixels) if eval_file else None
    model = GemmaPixelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=dtype if dtype == "auto" else getattr(torch, dtype),
    ).to(device)
    if block_pixels > model.config.text_config.max_position_embeddings:
        raise ValueError("block-pixels exceeds the configured maximum positions")
    initial_train = evaluate_bytes(model, train_data, batch_size=batch_size, device=device)
    initial_eval = (evaluate_bytes(model, eval_data, batch_size=batch_size, device=device)
                    if eval_data is not None else None)
    history = train_interface(
        model, train_data, steps=steps, batch_size=batch_size, learning_rate=learning_rate,
        seed=seed, device=device, unfreeze_backbone=unfreeze_backbone, progress=progress,
    )
    final_train = evaluate_bytes(model, train_data, batch_size=batch_size, device=device)
    final_eval = (evaluate_bytes(model, eval_data, batch_size=batch_size, device=device)
                  if eval_data is not None else None)
    report = {
        "objective": "plain_text_next_triplet_byte_cross_entropy",
        "adaptation_status": model.config.adaptation_status,
        "source_checkpoint": str(model_path), "seed": seed, "steps": steps,
        "batch_size": batch_size, "block_pixels": block_pixels,
        "learning_rate": learning_rate, "device": str(device), "dtype": str(model.dtype),
        "backbone_frozen": not unfreeze_backbone,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_sha256": train_sha, "eval_sha256": eval_sha,
        "train_windows": len(train_data),
        "eval_windows": len(eval_data) if eval_data is not None else 0,
        "initial_train": initial_train, "final_train": final_train,
        "initial_eval": initial_eval, "final_eval": final_eval,
        "history": history, "torch": torch.__version__, "transformers": transformers.__version__,
        "limitations": ["no_quality_retention_claim", "no_BOS_EOS_or_chat_template",
                        "no_teacher_distribution_distillation", "no_optimizer_resume_state"],
    }
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    (output / "adaptation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--eval-file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--block-pixels", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="Only use an explicitly selected device")
    parser.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    args = vars(parser.parse_args())
    args["model_path"] = args.pop("model")
    report = run_adaptation(**args, progress=lambda point: print(json.dumps(point), flush=True))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
