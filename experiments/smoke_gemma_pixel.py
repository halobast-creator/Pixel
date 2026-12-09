"""Exercise true Gemma4 -> RGB conversion and learning on a tiny CPU model.

The source is RANDOMLY INITIALIZED. This tests mechanics, not E4B capability,
knowledge retention, speedup, compression quality, or real-model convergence.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from experiments.adapt_gemma_pixel import run_adaptation
from pixel.gemma_conversion import convert_gemma_checkpoint
from pixel.gemma_pixel import GemmaPixelForCausalLM


def tiny_gemma_config():
    return Gemma4TextConfig(
        vocab_size=37, vocab_size_per_layer_input=37, hidden_size=32,
        hidden_size_per_layer_input=8, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=16, max_position_embeddings=128,
        rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                         "full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
        bos_token_id=None, eos_token_id=None, pad_token_id=0, use_cache=False,
    )


@torch.no_grad()
def generate_aligned_sample(model, prompt="今日は", new_pixels=6):
    """Fixed-length, triplet-aligned probe, with strict UTF-8 validation."""
    raw = prompt.encode("utf-8")
    if not raw or len(raw) % 3:
        raise ValueError("This probe requires a nonempty triplet-aligned prompt")
    values = torch.tensor(list(raw), dtype=torch.long).view(1, -1, 3)
    model.eval()
    for _ in range(new_pixels):
        prediction = model(pixel_values=values).logits[:, -1].argmax(dim=-1)
        values = torch.cat((values, prediction.unsqueeze(1)), dim=1)
    generated = bytes(values.flatten().tolist())
    try:
        decoded = generated.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        decoded = None
    return {"prompt": prompt, "new_pixels": new_pixels, "bytes_hex": generated.hex(),
            "valid_utf8": decoded is not None, "text": decoded,
            "stopping": "fixed_triplet_count_no_EOS"}


def run_smoke(output, *, steps=80, seed=42):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Smoke output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    config = tiny_gemma_config()
    source = Gemma4TextModel(config).float().eval()
    source.save_pretrained(output / "source", safe_serialization=True)
    manifest = convert_gemma_checkpoint(output / "source", output / "converted",
                                        seed=seed, dtype="float32")
    converted = GemmaPixelForCausalLM.from_pretrained(output / "converted", local_files_only=True)
    replaced = {"embed_tokens.weight", "embed_tokens_per_layer.weight"}
    retained = {name: value for name, value in source.state_dict().items() if name not in replaced}
    exact_transfer = all(torch.equal(value, converted.backbone.state_dict()[name])
                         for name, value in retained.items())
    if not exact_transfer:
        raise AssertionError("A retained Gemma tensor changed during transfer")
    frozen_before = {name: value.clone() for name, value in converted.backbone.state_dict().items()}
    probe = torch.tensor([[[65, 66, 67], [228, 187, 138], [230, 151, 165]]])
    with torch.no_grad():
        before_logits = converted.eval()(pixel_values=probe).logits.clone()
    train_file, eval_file = output / "train.txt", output / "heldout.txt"
    train_file.write_text("今日は晴れです。明日も晴れです。\n" * 4, encoding="utf-8")
    eval_file.write_text("今日は雨です。明日も雨です。\n" * 2, encoding="utf-8")
    report = run_adaptation(
        model_path=output / "converted", train_file=train_file, eval_file=eval_file,
        output=output / "adapted", steps=steps, block_pixels=24, batch_size=2,
        learning_rate=0.005, seed=seed, device="cpu", dtype="float32",
    )
    adapted = GemmaPixelForCausalLM.from_pretrained(output / "adapted", local_files_only=True).eval()
    frozen_exact = all(torch.equal(value, adapted.backbone.state_dict()[name])
                       for name, value in frozen_before.items())
    if not frozen_exact:
        raise AssertionError("Frozen backbone changed during interface adaptation")
    with torch.no_grad():
        after_logits = adapted(pixel_values=probe).logits
    learned = report["final_train"]["bits_per_byte"] < report["initial_train"]["bits_per_byte"]
    if not learned or torch.equal(before_logits, after_logits):
        raise AssertionError("New RGB interfaces did not learn on the tiny corpus")
    # Keep the committed report independent of the local experiment directory.
    report["source_checkpoint"] = "tiny_random_gemma4_converted"
    result = {
        "scope": "CPU mechanics test; source weights random; not a real E4B evaluation",
        "source_initialization": "random",
        "source_dimensions": {"layers": 4, "hidden_size": 32, "per_layer_width": 8,
                              "kv_shared_layers": 2},
        "exact_retained_tensor_transfer": exact_transfer,
        "retained_tensor_count": len(retained),
        "retained_parameters": sum(value.numel() for value in retained.values()),
        "frozen_backbone_unchanged_after_training": frozen_exact,
        "new_interfaces_learned": learned,
        "converted_total_parameters": sum(p.numel() for p in converted.parameters()),
        "conversion_target": manifest.get("target", {}),
        "adaptation": report, "generation_probe": generate_aligned_sample(adapted),
    }
    (output / "smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    print(json.dumps(run_smoke(args.output, steps=args.steps, seed=args.seed),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
