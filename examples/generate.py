import argparse

import torch

from pixel import PixelForCausalLM, register_auto_classes


def main():
    parser = argparse.ArgumentParser(description="Continue a UTF-8 prompt with a Pixel checkpoint.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Hello", help="At least three UTF-8 bytes for generation")
    parser.add_argument("--max_new_pixels", type=int, default=64, help="Append this many triplets' worth of bytes")
    parser.add_argument("--greedy", action="store_true", help="Choose the highest-scoring byte in each channel")
    args = parser.parse_args()
    if args.max_new_pixels < 0:
        parser.error("--max_new_pixels must be non-negative")
    if args.max_new_pixels and len(args.prompt.encode("utf-8")) < 3:
        parser.error("--prompt needs at least three UTF-8 bytes for generation")
    register_auto_classes()
    model = PixelForCausalLM.from_pretrained(args.model).to("cuda" if torch.cuda.is_available() else "cpu")
    print(model.generate_text(args.prompt, max_new_pixels=args.max_new_pixels, greedy=args.greedy))


if __name__ == "__main__":
    main()
