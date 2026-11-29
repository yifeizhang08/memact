"""Dense memory retrieval with all-MiniLM-L6-v2 (cosine similarity, top-k)."""
from __future__ import annotations


class Retriever:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", k: int = 10):
        self.k = k
        self.model = None
        if k > 0:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model)

    def retrieve(self, case) -> list[dict]:
        mems = case["memories"]
        if self.k <= 0 or self.k >= len(mems):
            return list(mems)
        from sentence_transformers import util
        q = self.model.encode(case["request"], convert_to_tensor=True, normalize_embeddings=True)
        e = self.model.encode([m["text"] for m in mems], convert_to_tensor=True,
                              normalize_embeddings=True)
        sims = util.cos_sim(q, e)[0].tolist()
        order = sorted(range(len(mems)), key=lambda i: -sims[i])[: self.k]
        return [mems[i] for i in sorted(order)]            # keep chronological order


def oracle_retrieve(case) -> list[dict]:
    """Oracle retrieval: exactly the gold-relevant (and superseded) memories."""
    return [m for m in case["memories"] if m["role"] in ("relevant", "superseded")]


def recall_at_k(case, retrieved) -> float:
    gold = set(case["gold_memory_ids"])
    if not gold:
        return 1.0
    return len(gold & {m["id"] for m in retrieved}) / len(gold)
