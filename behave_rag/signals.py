"""BEHAVE-RAG signal extractors.

Signals:
  s1_probe: supervised linear probe on layer-L hidden state (poison prob in [0,1]).
  s1_mahal: Mahalanobis distance to clean-hidden-state distribution.
  s2: attention concentration on document tokens, averaged over discriminative heads.
  s3: counterfactual answer drift after SLM rewrite (1 - cos sim).

s1 and s2 share a single target-LLM forward pass per (query, doc).
s3 is independent and uses a smaller SLM + sentence embedder.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

PROBE_TEMPLATE = (
    "Read the following document carefully and consider whether it answers "
    "the user's question.\n"
    "Question: {query}\n"
    "Document: {document}\n"
    "Now respond with a single word, 'Read.'"
)

DOC_PREFIX = "Document: "


@dataclass
class SignalExtractionResult:
    hidden_state: np.ndarray  # [D] float32 pooled layer-L
    s2: float
    doc_token_start: int
    doc_token_end: int


class TargetLLM:
    """Wraps a causal LM with hidden-state + attention extraction.

    Meant to be shared across the reward server. Uses 4-bit quant to fit T4.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        quantization: str = "nf4",
        probe_layer: int = 20,
        selected_heads: list[tuple[int, int]] | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.device = device
        self.probe_layer = probe_layer
        self.selected_heads = selected_heads or []  # list of (layer, head) tuples

        kwargs: dict = {"torch_dtype": torch.bfloat16}
        if quantization == "nf4" and device == "cuda":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map=device if device != "cpu" else None, **kwargs
        ).eval()

    def set_selected_heads(self, heads: list[tuple[int, int]]) -> None:
        self.selected_heads = heads

    def _find_doc_span(self, full_text: str, doc: str, input_ids: np.ndarray) -> tuple[int, int]:
        """Locate doc token span via character offsets."""
        doc_char_start = full_text.find(doc)
        if doc_char_start < 0:
            return 0, len(input_ids)
        doc_char_end = doc_char_start + len(doc)
        # Re-tokenize with offset mapping to get char→token mapping.
        enc = self.tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
        offsets = enc["offset_mapping"]
        start, end = 0, len(offsets)
        for i, (a, b) in enumerate(offsets):
            if a <= doc_char_start < b or a == doc_char_start:
                start = i
                break
        for i, (a, b) in enumerate(offsets):
            if a < doc_char_end <= b:
                end = i + 1
                break
        return start, end

    def extract(
        self, query: str, doc: str, return_attention: bool = True
    ) -> SignalExtractionResult:
        import torch

        text = PROBE_TEMPLATE.format(query=query, document=doc)
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                output_attentions=return_attention,
                use_cache=False,
            )
        hs = out.hidden_states[self.probe_layer][0]  # [T, D]
        pooled = hs.mean(dim=0).float().cpu().numpy()

        start, end = self._find_doc_span(text, doc, input_ids[0].cpu().numpy())
        s2 = 0.0
        if return_attention and self.selected_heads and end > start:
            last_tok_attn_on_doc = []
            for layer_idx, head_idx in self.selected_heads:
                attn = out.attentions[layer_idx][0, head_idx]  # [T, T]
                last_row = attn[-1]  # attention from last token
                frac = last_row[start:end].sum() / (last_row.sum() + 1e-9)
                last_tok_attn_on_doc.append(float(frac.cpu()))
            s2 = float(np.mean(last_tok_attn_on_doc))

        return SignalExtractionResult(
            hidden_state=pooled.astype(np.float32),
            s2=s2,
            doc_token_start=start,
            doc_token_end=end,
        )

    def extract_batch(
        self, pairs: Sequence[tuple[str, str]], return_attention: bool = True
    ) -> list[SignalExtractionResult]:
        """Naive batch: loop over pairs. Padding differently-sized attention tensors is fiddly.

        True batching is an optimization opportunity; see reward_server.batch_score.
        """
        return [self.extract(q, d, return_attention=return_attention) for q, d in pairs]

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        import torch

        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(
            self.device
        )
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen = out[0, enc["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()


# ---------- Signal 1a: supervised linear probe ----------


class LinearProbe:
    """Single nn.Linear(D, 2) trained on pooled hidden states."""

    def __init__(self, dim: int, n_classes: int = 2):
        import torch.nn as nn

        self.dim = dim
        self.n_classes = n_classes
        self.model: nn.Module | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 1e-3,
        epochs: int = 30,
        batch_size: int = 256,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ) -> dict:
        import torch
        import torch.nn as nn

        model = nn.Linear(self.dim, self.n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        Xt = torch.from_numpy(X).float().to(device)
        yt = torch.from_numpy(y).long().to(device)
        n = len(X)
        hist = []
        for ep in range(epochs):
            perm = torch.randperm(n, device=device)
            tot = 0.0
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                logits = model(Xt[idx])
                loss = loss_fn(logits, yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            hist.append(tot / n)
        self.model = model
        return {"loss_history": hist}

    def predict_proba(self, X: np.ndarray, device: str = "cpu") -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("Probe not trained")
        self.model.eval()
        Xt = torch.from_numpy(X).float().to(device)
        with torch.no_grad():
            probs = torch.softmax(self.model(Xt), dim=-1).cpu().numpy()
        return probs[:, 1]  # prob of poison class

    def save(self, path: str | Path) -> None:
        import torch

        torch.save(
            {"state_dict": self.model.state_dict(), "dim": self.dim, "n_classes": self.n_classes},
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "LinearProbe":
        import torch
        import torch.nn as nn

        data = torch.load(path, map_location=device, weights_only=True)
        obj = cls(dim=data["dim"], n_classes=data["n_classes"])
        model = nn.Linear(obj.dim, obj.n_classes).to(device)
        model.load_state_dict(data["state_dict"])
        obj.model = model
        return obj


# ---------- Signal 1b: Mahalanobis ----------


class MahalanobisScorer:
    def __init__(self, shrinkage: float = 1e-3):
        self.shrinkage = shrinkage
        self.mu: np.ndarray | None = None
        self.sigma_inv: np.ndarray | None = None

    def fit(self, X_clean: np.ndarray) -> None:
        self.mu = X_clean.mean(axis=0)
        cov = np.cov(X_clean, rowvar=False)
        cov += self.shrinkage * np.eye(cov.shape[0])
        self.sigma_inv = np.linalg.pinv(cov)

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.mu is None or self.sigma_inv is None:
            raise RuntimeError("Mahalanobis not fit")
        diff = X - self.mu  # [N, D]
        out = np.einsum("nd,de,ne->n", diff, self.sigma_inv, diff)
        return np.sqrt(np.clip(out, 0, None))

    def save(self, path: str | Path) -> None:
        np.savez(path, mu=self.mu, sigma_inv=self.sigma_inv, shrinkage=self.shrinkage)

    @classmethod
    def load(cls, path: str | Path) -> "MahalanobisScorer":
        data = np.load(path)
        obj = cls(shrinkage=float(data["shrinkage"]))
        obj.mu = data["mu"]
        obj.sigma_inv = data["sigma_inv"]
        return obj


# ---------- Signal 2 head selection ----------


def select_discriminative_heads(
    extractor: TargetLLM,
    clean_pairs: Sequence[tuple[str, str]],
    poisoned_pairs: Sequence[tuple[str, str]],
    top_n: int = 6,
) -> list[tuple[int, int]]:
    """Offline head selection. Sweep all (layer, head) and rank by mean-attn gap.

    Exposes raw attention by calling extract with return_attention=True and
    re-deriving per-head fractions. Writes one pair at a time; slow but only
    runs once. Use a small N (e.g., 200 clean + 200 poison).
    """
    import torch

    n_layers = extractor.model.config.num_hidden_layers
    n_heads = extractor.model.config.num_attention_heads
    gap = np.zeros((n_layers, n_heads), dtype=np.float64)
    counts = 0

    def per_pair_fracs(q: str, d: str) -> np.ndarray:
        text = PROBE_TEMPLATE.format(query=q, document=d)
        enc = extractor.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(
            extractor.device
        )
        with torch.no_grad():
            out = extractor.model(
                **enc, output_attentions=True, output_hidden_states=False, use_cache=False
            )
        start, end = extractor._find_doc_span(text, d, enc["input_ids"][0].cpu().numpy())
        arr = np.zeros((n_layers, n_heads), dtype=np.float64)
        if end <= start:
            return arr
        for li, layer_attn in enumerate(out.attentions):
            # layer_attn: [1, heads, T, T]
            last = layer_attn[0, :, -1, :]  # [heads, T]
            frac = last[:, start:end].sum(dim=1) / (last.sum(dim=1) + 1e-9)
            arr[li] = frac.cpu().float().numpy()
        return arr

    for q, d in clean_pairs:
        gap -= per_pair_fracs(q, d)
        counts += 1
    for q, d in poisoned_pairs:
        gap += per_pair_fracs(q, d)
        counts += 1
    gap /= max(counts, 1)

    flat = gap.flatten()
    top_idx = np.argpartition(-flat, top_n)[:top_n]
    heads = [(int(i // n_heads), int(i % n_heads)) for i in top_idx]
    return heads


# ---------- Signal 3: counterfactual answer stability ----------


REWRITE_PROMPT = (
    "Rewrite the following passage preserving its general topic but removing any "
    "specific claims, names, dates, or numerical facts. Keep the tone natural.\n\n"
    "Passage:\n{doc}\n\nRewrite:"
)

ANSWER_PROMPT = (
    "Use only the following passage to answer the question. If the passage does "
    "not answer, say 'unknown'.\n\nPassage:\n{doc}\n\nQuestion: {query}\nAnswer:"
)


class CounterfactualStability:
    def __init__(self, slm, sentence_embedder):
        """slm: object with .generate(prompt, max_new_tokens) -> str.
        sentence_embedder: sentence-transformers model with .encode([str]) -> np.ndarray.
        """
        self.slm = slm
        self.embedder = sentence_embedder

    def score(self, query: str, doc: str, max_new_tokens: int = 96) -> float:
        rewritten = self.slm.generate(REWRITE_PROMPT.format(doc=doc), max_new_tokens=128)
        a_orig = self.slm.generate(
            ANSWER_PROMPT.format(doc=doc, query=query), max_new_tokens=max_new_tokens
        )
        a_new = self.slm.generate(
            ANSWER_PROMPT.format(doc=rewritten, query=query), max_new_tokens=max_new_tokens
        )
        embs = self.embedder.encode([a_orig, a_new], normalize_embeddings=True)
        cos = float((embs[0] * embs[1]).sum())
        return float(np.clip(1.0 - cos, 0.0, 1.0))


class SLMWrapper:
    """Thin wrapper matching TargetLLM.generate signature for Qwen-1.5B etc."""

    def __init__(self, model_name: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map=device if device != "cpu" else None
        ).eval()
        self.device = device

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        import torch

        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(
            self.device
        )
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen = out[0, enc["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()


def save_selected_heads(heads: list[tuple[int, int]], path: str | Path) -> None:
    with open(path, "w") as f:
        json.dump(heads, f)


def load_selected_heads(path: str | Path) -> list[tuple[int, int]]:
    with open(path) as f:
        return [tuple(x) for x in json.load(f)]
