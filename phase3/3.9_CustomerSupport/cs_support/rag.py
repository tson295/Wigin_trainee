"""RAG engine không phụ thuộc domain: ingest thư mục .md/.txt → Hybrid Search (BM25 + dense, RRF) → Rerank.

Front matter (tùy chọn) ở đầu file thành metadata để lọc, ví dụ tài liệu chính sách:

    ---
    doc_type: policy
    title: Chính sách đổi trả
    ---
    # Chính sách đổi trả
    ...

Chunk theo heading markdown, mỗi chunk mang đường dẫn heading (Title > Section) để
BM25/embedding có ngữ cảnh. BM25 chạy trên text bỏ dấu tiếng Việt nên khách gõ không dấu vẫn khớp.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import re
import unicodedata
from typing import Any, Literal

import numpy as np

from .config import CACHE_DIR

DEFAULT_EMBED_MODEL = 'intfloat/multilingual-e5-small'
DEFAULT_RERANK_MODEL = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'  # mMARCO đa ngữ, có tiếng Việt


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str            # text đưa vào embedding/rerank, đã gồm heading path
    heading: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    scores: dict[str, float] = field(default_factory=dict)  # bm25_rank, dense_rank, rrf, rerank

    def to_dict(self, max_chars: int | None = None) -> dict[str, Any]:
        text = self.chunk.text if max_chars is None else self.chunk.text[:max_chars]
        return {'chunk_id': self.chunk.chunk_id, 'doc_id': self.chunk.doc_id, 'heading': self.chunk.heading,
                'text': text, 'metadata': self.chunk.metadata, 'score': round(self.score, 4),
                'scores': {k: round(v, 4) for k, v in self.scores.items()}}


# ---------------------------------------------------------------- ingest + chunk

_FRONT = re.compile(r'\A---\s*\n(.*?)\n---\s*\n', re.S)
_HEADING = re.compile(r'^(#{1,6})\s+(.*)$', re.M)


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    match = _FRONT.match(raw)
    if not match:
        return {}, raw
    meta = {}
    for line in match.group(1).splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            meta[key.strip()] = value.strip()
    return meta, raw[match.end():]


def chunk_markdown(doc_id: str, text: str, metadata: dict[str, Any], max_chars: int = 1200) -> list[Chunk]:
    """Tách theo heading; section dài thì gom đoạn văn đến max_chars."""
    title = metadata.get('title') or doc_id
    sections: list[tuple[list[str], str]] = []
    path: list[str] = []
    last = 0
    for match in _HEADING.finditer(text):
        sections.append((list(path), text[last:match.start()]))
        level = len(match.group(1))
        path = path[:level - 1] + [match.group(2).strip()]
        last = match.end()
    sections.append((list(path), text[last:]))

    chunks: list[Chunk] = []
    for heads, body in sections:
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', body) if p.strip()]
        if not paragraphs:
            continue
        heading = ' > '.join([title] + [h for h in heads if h != title])
        buffer: list[str] = []
        for paragraph in paragraphs + [None]:
            if paragraph is not None and sum(map(len, buffer)) + len(paragraph) <= max_chars:
                buffer.append(paragraph)
                continue
            if buffer:
                chunks.append(Chunk(f'{doc_id}#{len(chunks)}', doc_id, heading + '\n' + '\n\n'.join(buffer),
                                    heading, dict(metadata)))
            buffer = [paragraph] if paragraph is not None else []
    return chunks


def load_corpus(directory: Path | str, max_chars: int = 1200) -> list[Chunk]:
    directory = Path(directory)
    chunks: list[Chunk] = []
    for path in sorted(directory.rglob('*')):
        if path.suffix.lower() not in ('.md', '.txt') or not path.is_file():
            continue
        meta, body = parse_front_matter(path.read_text(encoding='utf-8'))
        doc_id = meta.pop('doc_id', None) or path.relative_to(directory).with_suffix('').as_posix()
        meta.setdefault('source', path.relative_to(directory).as_posix())
        chunks.extend(chunk_markdown(doc_id, body, meta, max_chars))
    if not chunks:
        raise ValueError(f'Không có tài liệu .md/.txt trong {directory}')
    return chunks


# ---------------------------------------------------------------- BM25


def normalize(text: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt (đ → d)."""
    text = unicodedata.normalize('NFD', text.lower()).replace('đ', 'd')
    return ''.join(c for c in text if unicodedata.category(c) != 'Mn')


def tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', normalize(text))


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lengths = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg = float(self.lengths.mean()) if len(docs) else 0.0
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        terms = [t for t in tokenize(query) if t in self.idf]
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg or 1))
            out[i] = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if t in tf)
        return out


# ---------------------------------------------------------------- dense + rerank


class DenseIndex:
    """multilingual-e5: tiền tố 'query: ' / 'passage: ', vector chuẩn hóa → cosine = dot."""

    def __init__(self, texts: list[str], model_name: str = DEFAULT_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device='cpu')
        self.model_name = model_name
        self.matrix = self._cached_embed(texts)

    def _cached_embed(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha256((self.model_name + '\x00' + '\x00'.join(texts)).encode()).hexdigest()[:24]
        path = Path(os.getenv('CS_CACHE_DIR') or CACHE_DIR) / f'emb-{key}.npy'
        if path.exists():
            return np.load(path)
        matrix = self.model.encode([f'passage: {t}' for t in texts], normalize_embeddings=True,
                                   batch_size=32, convert_to_numpy=True).astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, matrix)
        return matrix

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([f'query: {query}'], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.matrix @ q


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device='cpu')

    def scores(self, query: str, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(query, t) for t in texts]), dtype=float)


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score = Σ 1/(k + rank), rank tính từ 1."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


Mode = Literal['hybrid', 'bm25', 'dense']


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], *, dense: bool = True, rerank: bool = True,
                 embed_model: str | None = None, rerank_model: str | None = None):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        self.dense = DenseIndex([c.text for c in chunks], embed_model or os.getenv('CS_EMBED_MODEL')
                                or DEFAULT_EMBED_MODEL) if dense else None
        self.reranker = Reranker(rerank_model or os.getenv('CS_RERANK_MODEL') or DEFAULT_RERANK_MODEL) \
            if rerank else None

    @classmethod
    def from_directory(cls, directory: Path | str, **kwargs) -> 'HybridRetriever':
        return cls(load_corpus(directory), **kwargs)

    def _allowed(self, filters: dict[str, Any] | None) -> np.ndarray:
        if not filters:
            return np.ones(len(self.chunks), dtype=bool)
        return np.array([all(str(c.metadata.get(k)) == str(v) for k, v in filters.items()) for c in self.chunks])

    def search(self, query: str, top_k: int = 5, *, filters: dict[str, Any] | None = None,
               mode: Mode = 'hybrid', candidates: int = 30, rerank: bool = True) -> list[Hit]:
        if not query.strip():
            raise ValueError('query rỗng')
        allowed = self._allowed(filters)
        if not allowed.any():
            return []
        stage: dict[int, dict[str, float]] = {}
        rankings: list[list[int]] = []

        def ranked(scores: np.ndarray, name: str, keep_zero: bool) -> list[int]:
            order = [int(i) for i in np.argsort(-scores) if allowed[i] and (keep_zero or scores[i] > 0)]
            order = order[:candidates]
            for rank, i in enumerate(order, 1):
                stage.setdefault(i, {})[f'{name}_rank'] = rank
            return order

        if mode in ('hybrid', 'bm25'):
            rankings.append(ranked(self.bm25.scores(query), 'bm25', keep_zero=False))
        if mode == 'dense' or (mode == 'hybrid' and self.dense is not None):
            if self.dense is None:
                raise ValueError('Retriever tạo với dense=False')
            rankings.append(ranked(self.dense.scores(query), 'dense', keep_zero=True))

        fused = rrf(rankings)
        pool = sorted(fused, key=fused.get, reverse=True)[:candidates]
        hits = [Hit(self.chunks[i], fused[i], {**stage[i], 'rrf': fused[i]}) for i in pool]
        if rerank and self.reranker and hits:
            scores = self.reranker.scores(query, [h.chunk.text for h in hits])
            for hit, score in zip(hits, scores):
                hit.score, hit.scores['rerank'] = float(score), float(score)
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
