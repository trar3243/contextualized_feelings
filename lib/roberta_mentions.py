"""RoBERTa class used by stage 3; this file is not a runnable stage.

Usage:
    extractor = RobertaMentionExtractor(device=None)
    mentions = extractor([" Trump", " Harris"])

Input: A batch of stage-2 texts, already normalized and within 512 tokens.
Output: One dictionary per text, mapping each candidate to its occurrence vectors.
Default device: CUDA when available, otherwise CPU.
"""
import os
from pathlib import Path
import re

import torch

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache/huggingface"))


class RobertaMentionExtractor:
    """Encode posts and return one final-layer vector per candidate occurrence."""

    pattern = re.compile(r"\b(Trump|Harris)\b", re.IGNORECASE)

    def __init__(self, device=None):
        """Input: Optional device name, such as 'cpu' or 'cuda'.
        Output: A frozen RoBERTa-base model and its offset-aware tokenizer.
        Steps: Choose the device, load the model, and disable training.
        """
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base", use_fast=True)
        self.model = AutoModel.from_pretrained("FacebookAI/roberta-base")
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, texts):
        """Input: A batch of eligible texts, or the isolated candidate names.
        Output: List of {'Trump': [vectors], 'Harris': [vectors]} dictionaries.
        Steps: Tokenize, encode, locate each name, and average its subwords.
        Stage 2 owns normalization and length filtering; neither is repeated here.
        """
        encoded = self.tokenizer(
            texts, padding=True, truncation=False,
            return_offsets_mapping=True, return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        hidden = self.model(**encoded.to(self.device)).last_hidden_state

        results = []
        for text, spans, states in zip(texts, offsets, hidden):
            mentions = {"Trump": [], "Harris": []}
            for match in self.pattern.finditer(text):
                # Select every subword whose character span overlaps the name.
                indices = [
                    i for i, (start, end) in enumerate(spans)
                    if end > start and start < match.end() and end > match.start()
                ]
                if not indices:
                    raise ValueError(f"Tokenizer did not cover candidate mention: {match.group()}")
                vector = states[indices].mean(dim=0).float().cpu()
                mentions[match.group().capitalize()].append(vector)
            results.append(mentions)
        return results
