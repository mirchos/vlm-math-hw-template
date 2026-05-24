from __future__ import annotations

import torch
import torch.nn as nn


class VisionToTextAdapter(nn.Module):
    def __init__(self, vision_hidden_size, text_hidden_size, num_image_tokens):
        super().__init__()
        self.vision_hidden_size = vision_hidden_size
        self.text_hidden_size = text_hidden_size
        self.num_image_tokens = num_image_tokens
        # Project each vision token to K*D2, then pool over T
        self.proj = nn.Sequential(
            nn.LayerNorm(vision_hidden_size),
            nn.Linear(vision_hidden_size, num_image_tokens * text_hidden_size),
            nn.GELU(),
        )
        self.final_proj = nn.Linear(num_image_tokens * text_hidden_size, num_image_tokens * text_hidden_size)

    def forward(self, vision_features):
        # vision_features: [B, T, D]
        x = self.proj(vision_features)          # [B, T, K*D2]
        x = x.mean(dim=1)                       # pool over T -> [B, K*D2]
        x = self.final_proj(x)                  # [B, K*D2]
        return x.view(-1, self.num_image_tokens, self.text_hidden_size)

def merge_visual_embeddings(
    input_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    visual_embeds: torch.Tensor,
    image_token_id: int,
) -> torch.Tensor:
    """Replace embeddings at <image> token positions with visual embeddings."""
    merged = input_embeds.clone()
    mask = (input_ids == image_token_id)  # [B, L]
    for b in range(merged.size(0)):
        positions = mask[b].nonzero(as_tuple=True)[0]  # indices of image tokens
        merged[b, positions] = visual_embeds[b]
    return merged