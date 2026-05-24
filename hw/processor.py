from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms

from hw.constants import IMAGE_END_TOKEN, IMAGE_START_TOKEN, IMAGE_TOKEN, IGNORE_INDEX
from hw.dataset import MathVQASample


@dataclass
class ProcessorConfig:
    image_size: int = 224
    num_tiles: int = 1
    tile_overlap: float = 0.0
    num_image_tokens: int = 49
    max_length: int = 512
    ignore_index: int = IGNORE_INDEX


class MathVLMProcessor:
    """Builds model inputs from MathVQASample.

    The processor owns all text/image preprocessing that must be deterministic
    across train and inference.
    """

    def __init__(self, tokenizer: Any, config: ProcessorConfig | None = None) -> None:
        self.tokenizer = tokenizer
        self.config = config or ProcessorConfig()

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Convert image to tensor with shape [num_tiles, 3, image_size, image_size]."""
        # Simple resize + center crop, then convert to tensor
        transform = transforms.Compose([
            transforms.Resize(self.config.image_size),
            transforms.CenterCrop(self.config.image_size),
            transforms.ToTensor(),
        ])
        img_tensor = transform(image)  # [3, H, W]
        # Add tile dimension: [num_tiles, 3, H, W]
        # For num_tiles=1 we just unsqueeze; for more tiles you'd split and stack.
        return img_tensor.unsqueeze(0)  # [1, 3, image_size, image_size]

    def build_prompt(self, sample: MathVQASample, include_answer: bool) -> str:
        """Build a text prompt with visual special tokens and options."""
        visual_tokens = f"{IMAGE_START_TOKEN}{IMAGE_TOKEN * self.config.num_image_tokens}{IMAGE_END_TOKEN}"
        options_str = " ".join(sample.options)
        prompt = f"{visual_tokens}\nQuestion: {sample.question}\nOptions: {options_str}\nAnswer:"
        if include_answer:
            prompt += f" {sample.answer}"
        return prompt

    def tokenize_sample(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        full_text = self.build_prompt(sample, include_answer=True)
        prompt_text = self.build_prompt(sample, include_answer=False)

        full_enc = self.tokenizer(full_text, truncation=True, max_length=self.config.max_length)
        prompt_enc = self.tokenizer(prompt_text, truncation=True, max_length=self.config.max_length)

        # tokenizer returns lists -> convert to tensors
        input_ids = torch.tensor(full_enc["input_ids"])  # [seq_len]
        attention_mask = torch.tensor(full_enc["attention_mask"])
        prompt_len = len(prompt_enc["input_ids"])

        labels = input_ids.clone()
        labels[:prompt_len] = self.config.ignore_index
        labels[attention_mask == 0] = self.config.ignore_index

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def __call__(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        item = self.tokenize_sample(sample)
        item["pixel_values"] = self.preprocess_image(sample.image)
        return item

    def collate(self, batch: List[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Pad text fields and stack pixel_values."""
        # Extract lists
        input_ids_list = [item["input_ids"] for item in batch]
        attention_mask_list = [item["attention_mask"] for item in batch]
        labels_list = [item["labels"] for item in batch]
        pixel_values_list = [item["pixel_values"] for item in batch]  # each is [T, 3, H, W]

        # Pad sequences
        pad_id = self.tokenizer.pad_token_id if hasattr(self.tokenizer, "pad_token_id") else 0
        ignore_idx = self.config.ignore_index

        input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id)
        attention_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)
        labels = pad_sequence(labels_list, batch_first=True, padding_value=ignore_idx)

        # Stack images (all should have same num_tiles, here 1)
        pixel_values = torch.stack(pixel_values_list, dim=0)  # [B, T, 3, H, W]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
        }