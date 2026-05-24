from __future__ import annotations

import argparse
import json
import random 
import re
from pathlib import Path
from typing import Any

import yaml

from hw.constants import CHOICES


def normalize_text(text: str) -> str:
    """Simple normalization for free-form answers."""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_mc_answer(text: str, choices: tuple[str, ...] = CHOICES) -> str | None:
    text = text.strip()
    # 1. Try pattern "answer is/answer: X" or "answer X"
    m = re.search(r'answer\s*(?:is|:)?\s*([A-E])[.\s]*$', text, re.IGNORECASE)
    if m:
        letter = m.group(1).upper()
        if letter in choices:
            return letter
    # 2. Try pattern "(X)" or "X." or "X" as the last character
    m = re.search(r'\(([A-E])\)', text)
    if m:
        letter = m.group(1).upper()
        if letter in choices:
            return letter
    # 3. Last resort: any single letter that is the last word (maybe followed by dot)
    words = text.split()
    if words:
        last_word = words[-1].rstrip('.').strip('()')
        if last_word.upper() in choices:
            return last_word.upper()
    # 4. Fallback: any choice letter present
    for ch in choices:
        if ch in text.upper():
            return ch
    return None


def build_benchmark_prompt(question: str, options: list[str]) -> str:
    """Build prompt for multiple-choice visual math evaluation."""
    options_text = "\n".join(options)
    return (
        "Реши визуально-математическую задачу. "
        "Выбери один вариант ответа и в конце напиши только букву.\n\n"
        f"Вопрос: {question}\n"
        f"Варианты:\n{options_text}\n"
        "Ответ:"
    )


def compute_accuracy(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute overall and per-subject accuracy from prediction rows."""
    if not rows:
        return {"overall": 0.0}

    total = len(rows)
    correct = sum(int(r.get("prediction") == r.get("answer")) for r in rows)
    metrics = {"overall": correct / total}

    subjects = sorted({r.get("subject", "unknown") for r in rows})
    for subject in subjects:
        sub_rows = [r for r in rows if r.get("subject", "unknown") == subject]
        sub_correct = sum(int(r.get("prediction") == r.get("answer")) for r in sub_rows)
        metrics[f"subject/{subject}"] = sub_correct / max(1, len(sub_rows))
    return metrics


def run_benchmark(config: dict[str, Any], toy: bool = False) -> dict[str, float]:
    """Минимальная реализация для smoke-проверки benchmark pipeline."""
    from hw.dataset import MathVQADataset

    if toy:
        manifest_path = "assets/toy_math_vqa/manifest.jsonl"
        # В toy-наборе все примеры имеют split=train, поэтому используем train
        split = "train"
        max_samples = 10
    else:
        # Для не-toy режима (не требуется в треке A, но пусть будет заготовка)
        manifest_path = config.get("data", {}).get("eval_manifest", "")
        split = config.get("data", {}).get("eval_split", "test")
        max_samples = config.get("benchmark", {}).get("max_samples", 10)

    dataset = MathVQADataset(manifest_path, split=split, max_samples=max_samples)
    rows = []
    for sample in dataset:
        # Заглушка генерации — случайный выбор из A/B/C/D
        predicted_letter = random.choice(["A", "B", "C", "D"])
        rows.append({
            "id": sample.id,
            "prediction": predicted_letter,
            "answer": sample.answer,
            "subject": sample.subject,
        })

    metrics = compute_accuracy(rows)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    # Сохранение предсказаний, если указан output_path
    output_path = config.get("benchmark", {}).get("output_path")
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    metrics = run_benchmark(config, toy=args.toy)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
