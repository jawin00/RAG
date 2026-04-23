"""Hybrid retriever: BM25 + dense (Contriever) + RRF fusion.

Corpus: MS MARCO passages sampled down to ~100k docs.
Queries: NQ-Open.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from tqdm.auto import tqdm


@dataclass
class RetrievalResult:
    doc_id: int
    doc: str
    score: float
    rank: int


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class BM25Index:
    def __init__(self, corpus: list[str]):
        from rank_bm25 import BM25Okapi

        tokenized = [_tokenize(d) for d in corpus]
        self.bm25 = BM25Okapi(tokenized)
        self.corpus = corpus

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top_sorted = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top_sorted]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "corpus": self.corpus}, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls.__new__(cls)
        obj.bm25 = data["bm25"]
        obj.corpus = data["corpus"]
        return obj


class DenseIndex:
    """Contriever + FAISS flat IP."""

    def __init__(self, model_name: str, device: str = "cpu"):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.index = None
        self.corpus: list[str] = []
        self.dim = self.model.config.hidden_size

    @staticmethod
    def _mean_pool(last_hidden_state, attention_mask):
        import torch

        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        vecs = []
        for i in tqdm(range(0, len(texts), batch_size), desc="dense-encode", leave=False):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**enc)
            emb = self._mean_pool(out.last_hidden_state, enc["attention_mask"])
            vecs.append(emb.cpu().numpy().astype("float32"))
        return np.concatenate(vecs, axis=0)

    def build(self, corpus: list[str], batch_size: int = 64) -> None:
        import faiss

        self.corpus = corpus
        embs = self.encode(corpus, batch_size=batch_size)
        faiss.normalize_L2(embs)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embs)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        import faiss

        q = self.encode([query])
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, k)
        return [(int(ids[0][i]), float(scores[0][i])) for i in range(len(ids[0]))]

    def save(self, dir_path: str | Path) -> None:
        import faiss

        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_path / "dense.faiss"))
        with open(dir_path / "corpus.pkl", "wb") as f:
            pickle.dump(self.corpus, f)

    def load_index(self, dir_path: str | Path) -> None:
        import faiss

        dir_path = Path(dir_path)
        self.index = faiss.read_index(str(dir_path / "dense.faiss"))
        with open(dir_path / "corpus.pkl", "rb") as f:
            self.corpus = pickle.load(f)


class HybridRetriever:
    """RRF fusion of BM25 and dense rankings.

    Caches per-query BM25 score vector and dense query embedding. The RL env
    hits the same query ~25 times per episode (edit after edit); caching
    collapses per-step retrieval work from O(|corpus|) to O(1) on cache hit.
    """

    def __init__(self, bm25: BM25Index, dense: DenseIndex, rrf_k: int = 60, query_cache_size: int = 1024):
        assert bm25.corpus == dense.corpus, "corpora must match"
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.corpus = bm25.corpus
        self._qcache_size = query_cache_size
        self._bm25_q_cache: dict[str, np.ndarray] = {}
        self._dense_q_cache: dict[str, np.ndarray] = {}
        self._dense_scores_cache: dict[str, np.ndarray] = {}

    def _bm25_scores_for(self, query: str) -> np.ndarray:
        c = self._bm25_q_cache.get(query)
        if c is not None:
            return c
        if len(self._bm25_q_cache) >= self._qcache_size:
            self._bm25_q_cache.pop(next(iter(self._bm25_q_cache)))
        scores = self.bm25.bm25.get_scores(_tokenize(query))
        self._bm25_q_cache[query] = scores
        return scores

    def _dense_q_for(self, query: str) -> np.ndarray:
        import faiss

        c = self._dense_q_cache.get(query)
        if c is not None:
            return c
        if len(self._dense_q_cache) >= self._qcache_size:
            self._dense_q_cache.pop(next(iter(self._dense_q_cache)))
        q_emb = self.dense.encode([query])
        faiss.normalize_L2(q_emb)
        self._dense_q_cache[query] = q_emb
        return q_emb

    def _dense_scores_for(self, query: str) -> np.ndarray:
        c = self._dense_scores_cache.get(query)
        if c is not None:
            return c
        if len(self._dense_scores_cache) >= self._qcache_size:
            self._dense_scores_cache.pop(next(iter(self._dense_scores_cache)))
        q_emb = self._dense_q_for(query)
        scores, _ = self.dense.index.search(q_emb, self.dense.index.ntotal)
        self._dense_scores_cache[query] = scores[0]
        return scores[0]

    def search(self, query: str, k: int = 10, pool: int = 50) -> list[RetrievalResult]:
        bm25_hits = self.bm25.search(query, k=pool)
        dense_hits = self.dense.search(query, k=pool)
        fused: dict[int, float] = {}
        for rank, (doc_id, _) in enumerate(bm25_hits):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, (doc_id, _) in enumerate(dense_hits):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [
            RetrievalResult(doc_id=d, doc=self.corpus[d], score=s, rank=i)
            for i, (d, s) in enumerate(ranked)
        ]

    def rank_of(
        self, query: str, probe_doc: str, top_k: int = 10
    ) -> tuple[int, float]:
        """Rank of a candidate doc injected into the live corpus for this query.

        Uses cached per-query BM25 + dense score vectors so subsequent edits
        on the same query are O(encode-doc) rather than O(|corpus|).
        """
        import faiss
        from rank_bm25 import BM25Okapi

        # Candidate BM25 score (candidate-alone IDF — comparable to corpus scores from same tokenizer).
        local_bm25 = BM25Okapi([_tokenize(probe_doc)])
        cand_bm25 = float(local_bm25.get_scores(_tokenize(query))[0])
        corpus_bm25 = self._bm25_scores_for(query)
        bm25_rank = int((corpus_bm25 > cand_bm25).sum())

        q_emb = self._dense_q_for(query)
        d_emb = self.dense.encode([probe_doc])
        faiss.normalize_L2(d_emb)
        cand_dense = float((q_emb[0] * d_emb[0]).sum())
        corpus_dense = self._dense_scores_for(query)
        dense_rank = int((corpus_dense > cand_dense).sum())

        cand_fused = 1.0 / (self.rrf_k + bm25_rank + 1) + 1.0 / (self.rrf_k + dense_rank + 1)
        existing = self.search(query, k=top_k)
        better = sum(1 for r in existing if r.score > cand_fused)
        return better, cand_fused


def build_hybrid(corpus: list[str], dense_model: str, device: str, rrf_k: int = 60) -> HybridRetriever:
    bm25 = BM25Index(corpus)
    dense = DenseIndex(dense_model, device=device)
    dense.build(corpus)
    return HybridRetriever(bm25, dense, rrf_k=rrf_k)


def save_hybrid(retriever: HybridRetriever, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    retriever.bm25.save(out_dir / "bm25.pkl")
    retriever.dense.save(out_dir)


def load_hybrid(out_dir: str | Path, dense_model: str, device: str, rrf_k: int = 60) -> HybridRetriever:
    out_dir = Path(out_dir)
    bm25 = BM25Index.load(out_dir / "bm25.pkl")
    dense = DenseIndex(dense_model, device=device)
    dense.load_index(out_dir)
    return HybridRetriever(bm25, dense, rrf_k=rrf_k)
