"""Minimal local Gemma chat script using Transformers pipeline."""

from __future__ import annotations

import argparse

import torch
from transformers import pipeline


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for local Gemma generation.

    Returns:
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Run a minimal local Gemma generation example.")
    parser.add_argument(
        "--model-id",
        type=str,
        default="google/gemma-3-4b-it",
        help="Hugging Face model id to load locally.",
    )
    parser.add_argument(
        "--system-message",
        type=str,
        default="You are a helpful assistant.",
        help="System instruction used by the chat template.",
    )
    parser.add_argument(
        "--user-message",
        type=str,
        default="Who are you?",
        help="User message for the chat prompt.",
    )
    parser.add_argument(
        "--image-url",
        type=str,
        default="",
        help="Optional image URL for multimodal prompts.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="Maximum number of new tokens to generate.",
    )
    return parser.parse_args()


def main() -> None:
    """Run a simple local chat generation with a Gemma model."""
    args = parse_args()

    pipe = pipeline(
        "image-text-to-text",
        model=args.model_id,
        device="cuda",
        torch_dtype=torch.bfloat16,
    )

    user_content: list[dict[str, str]] = []
    if args.image_url:
        user_content.append({"type": "image", "url": args.image_url})
    user_content.append({"type": "text", "text": args.user_message})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": args.system_message}]},
        {"role": "user", "content": user_content},
    ]

    outputs = pipe(text=messages, max_new_tokens=args.max_new_tokens)
    print(outputs[0]["generated_text"][-1]["content"])


if __name__ == "__main__":
    main()
