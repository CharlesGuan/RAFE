from __future__ import annotations

import argparse

from openai import OpenAI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Send one prompt to a locally served RAFE model.")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="default")
    parser.add_argument(
        "--prompt",
        default=(
            "Audit the current evidence versus historical context for the factor "
            "'demand_softness' and return sentiment_label plus confidence_score as JSON."
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    client = OpenAI(api_key="EMPTY", base_url=args.base_url)
    resp = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": True},
            "separate_reasoning": False,
        },
    )
    message = resp.choices[0].message
    print("reasoning:")
    print(message.reasoning_content or "")
    print()
    print("content:")
    print(message.content or "")


if __name__ == "__main__":
    main()

