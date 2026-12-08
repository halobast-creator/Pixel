"""Train and evaluate an offline Pixel completion model for Japanese work records."""

import argparse
import json
import platform
from pathlib import Path

import torch
import transformers

from pixel import PixelConfig, PixelForCausalLM, encode_text
from pixel.suggest import rank_candidates


OPERATIONS = ("清掃", "点検", "交換", "調整")
STEPS = 400
BATCH_SIZE = 24
LEARNING_RATE = 0.002


def records():
    train, test = [], []
    for machine in range(1, 25):
        for index, operation in enumerate(OPERATIONS):
            prompt = f"設備{machine:02d}｜入力：{operation}｜記録案："
            row = (prompt, operation + "実施。")
            # Hold out one operation per machine, balanced over operations.
            (test if index == (machine - 1) % len(OPERATIONS) else train).append(row)
    return train, test


def training_tensors(rows):
    values, labels = [], []
    for prompt, suffix in rows:
        pixels = encode_text(prompt + suffix)
        targets = torch.full_like(pixels, -100, dtype=torch.long)
        start = len(prompt.encode("utf-8"))
        end = start + len(suffix.encode("utf-8"))
        targets.view(-1)[start:end] = pixels.view(-1)[start:end]
        values.append(pixels)
        labels.append(targets)
    return torch.stack(values), torch.stack(labels)


def evaluate(model, rows, choices=None):
    predictions = []
    for prompt, expected in rows:
        # The four target labels each occupy exactly five RGB triplets.
        result = model.generate_text(prompt, max_new_pixels=5, greedy=True)
        prediction = dict(prompt=prompt, expected=expected, predicted=result[len(prompt):])
        if choices is not None:
            prediction["suggested"] = rank_candidates(model, prompt, choices)[0][0]
        predictions.append(prediction)
    return predictions


def exact_matches(predictions):
    return sum(row["expected"] == row["predicted"] for row in predictions)


def run(seed, train, test, choices, checkpoint):
    torch.manual_seed(seed)
    values, labels = training_tensors(train)
    config = PixelConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=128, max_position_embeddings=values.shape[1])
    model = PixelForCausalLM(config).cpu()
    untrained = exact_matches(evaluate(model, test))
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    for _ in range(STEPS):
        batch = torch.randint(len(train), (BATCH_SIZE,))
        optimizer.zero_grad(set_to_none=True)
        loss = model(pixel_values=values[batch], labels=labels[batch]).loss
        loss.backward()
        optimizer.step()
    if checkpoint is not None:
        model.save_pretrained(checkpoint)
        model = PixelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    predictions = evaluate(model, test, choices)
    return dict(seed=seed, untrained_correct=untrained, correct=exact_matches(predictions),
                suggested_correct=sum(r["suggested"] == r["expected"] for r in predictions),
                parameters=sum(p.numel() for p in model.parameters()), predictions=predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new or empty output directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be empty to avoid overwriting an earlier run")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, test = records()
    choices = list(dict.fromkeys(suffix for _, suffix in train))
    (args.output / "choices.json").write_text(
        json.dumps(choices, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    runs = []
    for i, seed in enumerate(args.seeds):
        result = run(seed, train, test, choices, args.output / "checkpoint" if i == 0 else None)
        runs.append(result)
        print(f"seed {seed}: {result['correct']} / {len(test)} exact suffixes", flush=True)
    # Transparent baselines for this deliberately deterministic corpus.
    def operation(prompt):
        return prompt.split("入力：", 1)[1].split("｜", 1)[0]
    by_operation = {operation(prompt): suffix for prompt, suffix in train}
    counts = {suffix: sum(s == suffix for _, s in train) for suffix in by_operation.values()}
    most_frequent = max(counts, key=counts.get)
    metrics = dict(train_rows=len(train), heldout_rows=len(test),
                   most_frequent_correct=sum(s == most_frequent for _, s in test),
                   lookup_correct=sum(by_operation[operation(p)] == s for p, s in test),
                   steps=STEPS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
                   checkpoint_seed=args.seeds[0], device="cpu", threads=torch.get_num_threads(),
                   python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, runs=runs)
    (args.output / "results.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
