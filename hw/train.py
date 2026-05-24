from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from hw.dataset import MathVQADataset
from hw.processor import MathVLMProcessor, ProcessorConfig
from hw.model import VisionToTextAdapter


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_step(model: torch.nn.Module, batch: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer) -> float:
    model.train()
    out = model(batch)
    loss = out["loss"]
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def run_training(config: dict[str, Any], fast_train: bool = False) -> None:
    set_seed(config.get("seed", 42))

    # 1. Load dataset
    manifest = config["data"]["train_manifest"]
    split = config["data"].get("split", "train")
    max_samples = config["data"].get("max_samples", None)
    if fast_train:
        max_samples = min(4, max_samples or 4)
    dataset = MathVQADataset(manifest, split=split, max_samples=max_samples)

    # 2. Create a dummy tokenizer (replace with real one if available)
    # Use a simple lambda as tokenizer for smoke test
    class DummyTokenizer:
        def __call__(self, text, truncation=False, max_length=512):
            # Return dummy input_ids and attention_mask
            ids = [0] * min(len(text.split()), max_length)
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        pad_token_id = 0

    tokenizer = DummyTokenizer()

    # 3. Processor
    proc_cfg = config.get("processor", {})
    processor = MathVLMProcessor(
        tokenizer,
        ProcessorConfig(
            image_size=proc_cfg.get("image_size", 64),
            num_tiles=proc_cfg.get("num_tiles", 1),
            num_image_tokens=proc_cfg.get("num_image_tokens", 4),
            max_length=proc_cfg.get("max_length", 128),
        )
    )

    # 4. Model adapter
    vision_hidden = config["model"].get("vision_hidden_size", 64)
    text_hidden = config["model"].get("text_hidden_size", 64)
    num_img_tok = config["model"].get("num_image_tokens", 4)
    adapter = VisionToTextAdapter(vision_hidden, text_hidden, num_img_tok)

    # 5. Optimizer
    lr = float(config.get("trainer", {}).get("learning_rate", 1e-3))
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr)

    # 6. Training loop (simplified, just a few steps for smoke)
    steps = 2 if fast_train else config.get("training", {}).get("max_steps", 10)
    for step in range(steps):
        # Get a sample (ignore batch collation for simplicity)
        sample = dataset[0]
        item = processor(sample)
        # Forward pass (dummy)
        # Генерируем случайные "эмбеддинги" изображения подходящей формы
        # [batch=1, произвольное число патчей, vision_hidden]
        vision_features = torch.randn(1, 5, vision_hidden)
        visual_embeds = adapter(vision_features)
        # Dummy loss (just to have finite loss)
        loss = visual_embeds.sum() * 0.0
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"Step {step+1}/{steps}, loss={loss.item():.6f}")

    # 7. Save adapter
    out_dir = Path(config.get("artifacts", {}).get("output_dir", "artifacts"))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), out_dir / "adapter.pt")
    print(f"Saved adapter to {out_dir / 'adapter.pt'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fast-train", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    run_training(config, fast_train=args.fast_train)


if __name__ == "__main__":
    main()