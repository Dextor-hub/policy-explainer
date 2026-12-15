"""Clause search inside one policy: BM25 + bge embeddings, then a reranker.

A policy is only ~100-150 clauses, so everything lives in memory and the
embeddings are cached to data/cache/<policy>.npz.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .parse import Clause, parse_policy

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an and are as at be by for from has have i in is it its my of on or the to was will with what does do is am can".split())


def tokenize(t: str) -> list[str]:
    return [w for w in TOKEN.findall(t.lower()) if w not in STOP]


@lru_cache(maxsize=1)
def models():
    from sentence_transformers import CrossEncoder, SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL), CrossEncoder(config.RERANK_MODEL)


@dataclass
class Scored:
    clause: Clause
    score: float
    snippet: str = ""  # the piece of the clause that matched best


# Exclusion lists put a dozen unrelated items in one clause ("war ... nuclear
# ... self-inflicted injury ... breach of law"). Scored as one block, the
# reranker sees mostly noise and the one matching item gets drowned out. So
# exclusions are cut at list markers and sentence ends, every piece is scored
# on its own, and the clause keeps its best piece's score. A policy has only
# 15-100 such pieces, so all of them are scored on every question, which also
# means an exclusion can't be missed because retrieval didn't surface it.
PIECE_SPLIT = re.compile(r"(?<=[.;:])\s+|\s+(?=(?:\(?[a-z]{1,3}\)|\(?[ivx]{1,4}\)|\d{1,2}\.)\s)|\s+(?=Excl\d)")


def pieces(text: str, max_words: int = 70) -> list[str]:
    out = []
    for p in PIECE_SPLIT.split(text):
        words = p.split()
        for i in range(0, len(words), max_words):
            chunk = " ".join(words[i:i + max_words])
            if len(chunk) > 15:
                out.append(chunk)
    return out[:40]


class PolicyIndex:
    def __init__(self, policy_id: str, pdf: Path):
        self.policy_id = policy_id
        self.clauses = [c for c in parse_policy(policy_id, pdf) if c.kind != "list" or "dental" in c.text.lower()
                        or "non payable" in c.text.lower()]
        # Items listed under a waiting-period heading ("Excl02: Specific
        # waiting period ... a. Cataract b. Hernia ...") get parsed as their own
        # numbered clauses; they inherit the heading's kind.
        last = None
        for c in self.clauses:
            if c.section == "Exclusions" and "Excl" in c.clause_id:
                last = c.kind
            elif c.section == "Exclusions" and c.kind == "exclusion" and last == "waiting_period":
                c.kind = "waiting_period"
        texts = [self._text(c) for c in self.clauses]
        docs = [_stems(t) for t in texts]
        df: dict[str, int] = {}
        for d in docs:
            for w in d:
                df[w] = df.get(w, 0) + 1
        n = len(docs)
        self.idf = {w: float(np.log((n + 1) / (k + 0.5))) for w, k in df.items()}
        self.idf["__max__"] = float(np.log((n + 1) / 0.5))
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        embedder, _ = models()
        digest = hashlib.sha1(pdf.read_bytes()).hexdigest()[:12]
        cache = config.CACHE / f"{policy_id}-{digest}.npz"
        if cache.exists():
            self.vecs = np.load(cache)["v"]
        else:
            self.vecs = embedder.encode(texts, normalize_embeddings=True, batch_size=32)
            config.CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, v=self.vecs)

    @staticmethod
    def _text(c: Clause) -> str:
        return f"[{c.section}] {c.title}: {c.text}"

    def search(self, q: str, k: int = 8) -> list[Scored]:
        embedder, reranker = models()
        bm = self.bm25.get_scores(tokenize(q))
        qv = embedder.encode("Represent this sentence for searching relevant passages: " + q,
                             normalize_embeddings=True)
        dense = self.vecs @ qv
        fused = {}
        for ranking in (np.argsort(-bm)[:30], np.argsort(-dense)[:30]):
            for r, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + r)
        cands = sorted(fused, key=fused.get, reverse=True)[:15]
        pairs, owner = [], []
        for i in cands:
            pairs.append((q, self._text(self.clauses[i])))
            owner.append((i, ""))
        # every exclusion and waiting-period item is scored, retrieved or not
        for i, c in enumerate(self.clauses):
            if c.kind in ("exclusion", "waiting_period"):
                for p in pieces(c.text):
                    pairs.append((q, f"{c.title}: {p}"))
                    owner.append((i, p))
        scores = reranker.predict(pairs, batch_size=64)
        best: dict[int, tuple[float, str]] = {}
        for (i, piece), sc in zip(owner, scores):
            if i not in best or sc > best[i][0]:
                best[i] = (float(sc), piece)
        ranked = sorted(best.items(), key=lambda x: -x[1][0])[:k]
        return [Scored(self.clauses[i], sc, piece) for i, (sc, piece) in ranked]


# Words that frame a coverage question rather than say what it's about.
FRAME = set("""is are am will would does do did can could the this that it its my me i we our you your policy plan
insurance insurer covered cover covers covering pay pays paid for if be get under any an a of to in on at by
what which when how much there claim claims reimburse reimbursed need needs after while got just know some dont don were was has have had
first year years day days one month months time now still""".split())


def topic_terms(q: str) -> list[str]:
    """'Are injuries caused by war covered?' -> ['injur', 'cause', 'war']"""
    return [w[:5] for w in TOKEN.findall(q.lower()) if w not in FRAME and len(w) > 2]


class LexicalHit:
    def __init__(self, clause: Clause, piece: str, overlap: float, matched: list[str]):
        self.clause, self.piece, self.overlap, self.matched = clause, piece, overlap, matched


def _stems(text: str) -> set[str]:
    return {w[:5] for w in TOKEN.findall(text.lower()) if len(w) > 2}


def lexical_hits(index: "PolicyIndex", q: str, kinds: tuple[str, ...], use_anchor: bool = False) -> list[LexicalHit]:
    """Pieces of clauses of the given kinds that share the question's topic words.

    The reranker is good at "which clause is about this?" and bad at telling a
    cover from an exclusion of the same thing. Plain word overlap is blunt but
    predictable: if the question says "war" and an exclusion item says "war",
    that item applies. Overlap is IDF-weighted so "war" counts for more than
    "damage". Words are cut to five letters as a cheap stemmer
    (injury/injuries/injured all become "injur").
    """
    terms = list(dict.fromkeys(topic_terms(q)))
    if not terms:
        return []
    idf = index.idf
    total = sum(idf.get(t, idf["__max__"]) for t in terms)
    # With use_anchor (exclusions only), the rarest topic word the policy uses
    # at all ("hernia", "war") is the anchor: an exclusion item that contains
    # it counts even if the other words miss. Not used for covers, where it
    # turned "school fees" into a yes because a definition mentions children.
    present = [t for t in terms if t in idf]
    anchor = max(present, key=lambda t: idf[t]) if present else None
    out = []
    for c in index.clauses:
        if c.kind not in kinds:
            continue
        for p in (pieces(c.text) or [c.text]):
            st = _stems(c.title + " " + p)
            hit = [t for t in terms if t in st]
            if hit:
                overlap = sum(idf[t] for t in hit) / total
                if use_anchor and anchor in hit and idf[anchor] >= 2.0:
                    overlap = max(overlap, 0.5)
                out.append(LexicalHit(c, p, overlap, hit))
    return sorted(out, key=lambda h: -h.overlap)


@lru_cache(maxsize=8)
def get_index(policy_id: str) -> PolicyIndex:
    return PolicyIndex(policy_id, config.POLICIES / f"{policy_id}.pdf")
