#!/usr/bin/env python
"""
A/B Test Comparison Script (06_ab_test.py)
=================================================
Compares responses from base model vs fine-tuned model
side-by-side on the same inputs. Useful for qualitative assessment.

Usage:
    python scripts/06_ab_test.py --base Qwen/Qwen2.5-7B-Instruct --finetuned ./outputs/models/merged_hf
    python scripts/06_ab_test.py --base-model ./base --finetuned ./merged --questions data/sample_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.loader import DataLoader
from src.inference.model_loader import ModelLoader
from src.inference.chat_engine import ChatEngine
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="A/B Test: Compare base vs fine-tuned model side-by-side",
    )

    parser.add_argument("--base", "-b", type=str, required=True,
                        help="Base model path or HuggingFace ID")
    parser.add_argument("--finetuned", "-f", type=str, required=True,
                        help="Fine-tuned/merged model path")
    parser.add_argument("--questions", "-q", type=str, default=None,
                        help="JSONL file with questions (uses 'instruction' field)")
    parser.add_argument("--num-questions", "-n", type=int, default=5,
                        help="Number of questions to compare (default: 5)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", "-o", type=str, default="./outputs/reports/ab_test_results.json",
                        help="Output file for A/B test results")

    return parser.parse_args()


def load_questions(path: Optional[str], num: int) -> List[Dict[str, Any]]:
    """Load question prompts from file or use defaults."""
    if path and Path(path).exists():
        loader = DataLoader()
        data = loader.load(path)
        return data[:num]

    # Default questions for A/B testing
    DEFAULT_QUESTIONS = [
        {"instruction": "解释什么是机器学习？请用简洁的语言回答。"},
        {"instruction": "什么是过拟合？如何防止过拟合？"},
        {"instruction": "解释Transformer模型中的自注意力机制。"},
        {"instruction": "什么是LoRA低秩适配？它的优势是什么？"},
        {"instruction": "请比较深度学习和传统机器学习的区别。"},
        {"instruction": "什么是RLHF？它在大模型训练中起什么作用？"},
        {"instruction": "解释量化(Quantization)对大模型推理的意义。"},
        {"instruction": "如何评估大语言模型的效果？列举主要指标。"},
        {"instruction": "什么是Prompt Engineering？给出3个常用技巧。"},
        {"instruction": "解释Python中的装饰器(Decorator)概念并给示例。"},
    ]

    return DEFAULT_QUESTIONS[:num]


def main() -> None:
    """Execute A/B comparison test."""
    args = parse_args()
    logger = get_logger("ab_test")

    logger.info("=" * 70)
    logger.info("A/B Model Comparison Test")
    logger.info("=" * 70)
    logger.info(f"Base Model:      {args.base}")
    logger.info(f"Fine-tuned Model:{args.finetuned}")

    # Load questions
    questions = load_questions(args.questions, args.num_questions)
    logger.info(f"Questions:       {len(questions)}")

    # Load models
    logger.info("\nLoading base model...")
    ml = ModelLoader(trust_remote_code=True)
    try:
        base_model = ml.load_fp16(args.base)
    except Exception:
        base_model = ml.load_int4(args.base)

    base_tok = ml.load_tokenizer(args.base)

    logger.info("Loading fine-tuned model...")
    try:
        ft_model = ml.load_fp16(args.finetuned)
    except Exception:
        ft_model = ml.load_int4(args.finetuned)

    ft_tok = ml.load_tokenizer(args.finetuned)

    # Create chat engines
    base_chat = ChatEngine(base_model, base_tok)
    ft_chat = ChatEngine(ft_model, ft_tok)

    # Run A/B comparison
    results: List[Dict[str, Any]] = []

    print("\n" + "=" * 70)
    print("A/B COMPARISON RESULTS")
    print("=" * 70)

    for i, q in enumerate(questions):
        instruction = q.get("instruction", q.get("question", q.get("input", "")))
        if not instruction:
            continue

        print(f"\n--- Question {i + 1}/{len(questions)} ---")
        print(f"Q: {instruction[:120]}{'...' if len(instruction) > 120 else ''}\n")

        # Generate from base model
        print("[Base Model] Generating...")
        base_resp = base_chat.chat(
            user_input=instruction,
            temperature=args.temperature,
            max_new_tokens=args.max_tokens,
        )
        base_text = base_resp if isinstance(base_resp, str) else ""
        print(f"A: {base_text[:200]}{'...' if len(base_text) > 200 else ''}\n")

        # Generate from fine-tuned model
        print("[Fine-Tuned] Generating...")
        ft_resp = ft_chat.chat(
            user_input=instruction,
            temperature=args.temperature,
            max_new_tokens=args.max_tokens,
        )
        ft_text = ft_resp if isinstance(ft_resp, str) else ""
        print(f"B: {ft_text[:200]}{'...' if len(ft_text) > 200 else ''}\n")

        results.append({
            "question_id": i + 1,
            "question": instruction,
            "base_response": base_text,
            "finetuned_response": ft_text,
        })

    # Save results
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 70}")
    logger.success(f"A/B Test Complete! Results saved to: {out_path}")
    logger.success(f"Total comparisons: {len(results)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
