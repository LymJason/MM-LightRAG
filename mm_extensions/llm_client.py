"""
Unified LLM & Lightweight Local Embedding Client for MM-LightRAG.
=================================================================
- When `use_mock_mode=False` and `OPENAI_API_KEY` is provided in `.env`, calls
  an OpenAI-compatible ChatCompletions / Embeddings endpoint.
- When `use_mock_mode=True` (default offline reproducible mode), runs a fast,
  deterministic hashed-n-gram + TF-weighted dense semantic embedder in pure
  NumPy and a structured synthesis mock LLM with accurate token accounting via
  `tiktoken` (falling back to regex tokenization if offline).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import MMLightRAGConfig

try:
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENCODING = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken if available, else word/CJK heuristic."""
    if not text:
        return 0
    if _ENCODING is not None:
        try:
            return len(_ENCODING.encode(text))
        except Exception:
            pass
    # Fallback: count ASCII words + CJK characters + punctuation
    tokens = re.findall(r"[A-Za-z0-9_.\-%]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]", text)
    return max(1, len(tokens))


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    used_api: bool


class LocalSemanticEmbedder:
    """
    Deterministic, zero-dependency dense semantic embedder using signed random
    projection over word unigrams, bigrams, and CJK character n-grams.
    Produces L2-normalized vectors suitable for cosine similarity & entropy pruning.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text_low = text.lower()
        words = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text_low)
        cjk = re.findall(r"[\u4e00-\u9fff]", text_low)
        features: List[str] = list(words) + list(cjk)
        # Word bigrams
        for i in range(len(words) - 1):
            features.append(f"{words[i]}_{words[i+1]}")
        # CJK bigrams
        for i in range(len(cjk) - 1):
            features.append(f"{cjk[i]}{cjk[i+1]}")
        # Character 3-grams for English abbreviations / fuzzy matching
        for w in words:
            if len(w) >= 3:
                for i in range(len(w) - 2):
                    features.append(f"#{w[i:i+3]}")
        return features or ["_empty_"]

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        feats = self._tokenize(text)
        for feat in feats:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "little") % self.dim
            sign = 1.0 if (digest[2] & 1) else -1.0
            # Upweight exact words and CJK bigrams over char 3-grams
            weight = 0.35 if feat.startswith("#") else 1.0
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-9:
            return 0.0
        return float(np.dot(a, b) / denom)


class MMLightRAGClient:
    """Hybrid API / Offline-Mock LLM & Embedding client."""

    def __init__(self, config: MMLightRAGConfig):
        self.config = config
        self.local_embedder = LocalSemanticEmbedder(dim=256)
        self._embed_cache: Dict[str, np.ndarray] = {}
        self._openai_client = None
        self.use_remote_embedding: bool = (
            os.getenv("MM_USE_REMOTE_EMBEDDING", "false").strip().lower() == "true"
        )
        self.api_calls_succeeded: int = 0
        self.api_calls_failed: int = 0
        self.last_api_error: str = ""
        if (
            not config.use_mock_mode
            and config.openai_api_key
            and OpenAI is not None
        ):
            self._openai_client = OpenAI(
                api_key=config.openai_api_key,
                base_url=config.openai_base_url,
            )

    def embed(self, text: str) -> np.ndarray:
        if text in self._embed_cache:
            return self._embed_cache[text]
        if self._openai_client is not None and self.use_remote_embedding:
            try:
                resp = self._openai_client.embeddings.create(
                    model=self.config.embedding_model,
                    input=text[:4000],
                )
                vec = np.asarray(resp.data[0].embedding, dtype=np.float32)
                self._embed_cache[text] = vec
                return vec
            except Exception:
                pass
        vec = self.local_embedder.embed(text)
        self._embed_cache[text] = vec
        return vec

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        return self.local_embedder.cosine(self.embed(text_a), self.embed(text_b))

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are MM-LightRAG, a precise multimodal fact-verification assistant.",
        structured_hint: Optional[str] = None,
    ) -> LLMResponse:
        """
        Invoke LLM Slow Path (real OpenAI-compatible API if enabled, otherwise
        deterministic local synthesis with realistic token & latency accounting).
        """
        t0 = time.perf_counter()
        prompt_tokens = count_tokens(system_prompt) + count_tokens(prompt)

        if self._openai_client is not None:
            try:
                kwargs = {
                    "model": self.config.llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 256,
                }
                # Disable slow chain-of-thought on DashScope Qwen3+ for fast RAG latency
                if "dashscope" in self.config.openai_base_url.lower() or "qwen" in self.config.llm_model.lower():
                    kwargs["extra_body"] = {"enable_thinking": False}
                resp = self._openai_client.chat.completions.create(**kwargs)
                answer = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                p_tok = usage.prompt_tokens if usage else prompt_tokens
                c_tok = usage.completion_tokens if usage else count_tokens(answer)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.api_calls_succeeded += 1
                return LLMResponse(
                    text=answer,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=p_tok + c_tok,
                    latency_ms=round(elapsed_ms, 2),
                    used_api=True,
                )
            except Exception as exc:
                self.api_calls_failed += 1
                self.last_api_error = str(exc)
                if self.api_calls_failed <= 3:
                    print(f"[MM-LightRAG API Warning] {self.config.llm_model} call failed: {exc}")

        # Offline / Mock deterministic synthesis
        answer = structured_hint if structured_hint else self._mock_synthesize(prompt)
        completion_tokens = count_tokens(answer)
        # Model realistic local/remote Slow-Path inference latency (proportional to tokens)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        simulated_llm_ms = 18.0 + 0.045 * prompt_tokens + 0.12 * completion_tokens
        return LLMResponse(
            text=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(compute_ms + simulated_llm_ms, 2),
            used_api=False,
        )

    @staticmethod
    def _mock_synthesize(prompt: str) -> str:
        """Deterministic extractive synthesis from retrieved context."""
        lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
        evidence = [ln for ln in lines if not ln.startswith("Question:")][-3:]
        if not evidence:
            return "Insufficient graph context to answer."
        return "Based on retrieved graph evidence: " + " | ".join(evidence)
