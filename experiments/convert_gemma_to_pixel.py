"""Replace local Gemma 4 vocabulary interfaces with unadapted RGB interfaces."""

import argparse
import json

from pixel.gemma_conversion import convert_gemma_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Local HF Safetensors directory; not GGUF")
    parser.add_argument("--output", required=True, help="New output directory that does not yet exist")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["bfloat16", "float32", "float16"], default="bfloat16")
    args = parser.parse_args()
    manifest = convert_gemma_checkpoint(args.source, args.output, seed=args.seed, dtype=args.dtype)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
