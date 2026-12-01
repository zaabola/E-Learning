"""BM25 sparse vectors with our own tokenizer (P1-T19, decision 009: not fastembed).

- Tokens: text folded (NFKD, lowercase, no accents: "CO₂" → "co2", "l’énergie" → "l", "energie"), split on anything
  that is not a letter or a digit ("ZEBRA-42" → "zebra", "42"; "z_t" → "z", "t"), French + English stop words removed,
  tokens shorter than `indexing.bm25_min_token_chars` dropped (numbers are always kept).
- Document vector: each token hashed (blake2b) to an index in [0, bm25_hash_space), value = BM25 term-frequency
  saturation tf·(k1+1) / (tf + k1·(1 − b + b·len/avg_len)). Qdrant multiplies by the IDF (Modifier.IDF).
- Query vector: 1.0 per distinct token.
Same function for French and English: cross-language matching is the job of the dense vectors.
"""

import hashlib
import re
import unicodedata
from collections import Counter

from assistant.core.config import get_settings
from assistant.core.indexing.stopwords import STOP_WORDS

_SPLIT = re.compile(r"[^0-9a-z]+")


def _cfg() -> dict:
    return get_settings().section("indexing")


def fold_for_bm25(text: str) -> str:
    """NFKD + combining marks removed + lowercase ("Thylakoïdes CO₂" → "thylakoides co2")."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def tokenize(text: str) -> list[str]:
    min_chars = int(_cfg()["bm25_min_token_chars"])
    out = []
    for tok in _SPLIT.split(fold_for_bm25(text)):
        if not tok or tok in STOP_WORDS:
            continue
        if len(tok) >= min_chars or tok.isdigit():
            out.append(tok)
    return out


def token_index(token: str) -> int:
    space = int(_cfg()["bm25_hash_space"])
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big") % space


def _merge(pairs: dict[int, float]) -> tuple[list[int], list[float]]:
    indices = sorted(pairs)
    return indices, [pairs[i] for i in indices]


def sparse_doc(text: str) -> tuple[list[int], list[float]]:
    """(indices, values) of a document (a chunk's embed_text)."""
    cfg = _cfg()
    k1, b, avg = float(cfg["bm25_k1"]), float(cfg["bm25_b"]), float(cfg["bm25_avg_len"])
    tokens = tokenize(text)
    norm = k1 * (1 - b + b * len(tokens) / avg)
    pairs: dict[int, float] = {}
    for tok, tf in Counter(tokens).items():
        i = token_index(tok)                      # two tokens on one index (hash collision): values add up
        pairs[i] = pairs.get(i, 0.0) + tf * (k1 + 1) / (tf + norm)
    return _merge(pairs)


def sparse_query(text: str) -> tuple[list[int], list[float]]:
    """(indices, values) of a question: 1.0 per distinct token."""
    return _merge({token_index(t): 1.0 for t in set(tokenize(text))})
