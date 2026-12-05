#!/usr/bin/env python3
"""T05: hybrid retriever. BM25 + one embedding model, fused by RRF, top 5.

Usage:
    python3 -I scripts/retriever.py build SECTIONS.jsonl INDEX_DIR
    python3 -I scripts/retriever.py eval  SECTIONS.jsonl INDEX_DIR QUESTIONS.jsonl
    python3 -I scripts/retriever.py query SECTIONS.jsonl INDEX_DIR "query text"

Documents: active sections with text and an addressable ID (the empty
"(Rule)" stubs are left out). BM25 runs on whole sections (heading + text).
The embedding model runs on chunks; a section scores by its best chunk.
QUESTIONS.jsonl lines: {"qid": ..., "question": ..., "gold": ["15 USC 1681i", ...]},
optionally "style" and "title" for the breakdown. eval prints per-question
ranks and recall@5 overall, by style, and by title.
Search results follow schemas/v0.1/results.json (search_result).
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

MODEL_ID = "BAAI/bge-base-en-v1.5"
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_CHARS = 1500     # chunk size for embeddings
SNIPPET_CHARS = 300    # provisional; frozen with D3/D4 after the T08 pilot
TOP_K = 5              # fixed (D4)
RRF_K = 60             # standard RRF constant
RRF_DEPTH = 100        # ranks from each list that enter the fusion
BM25_K1, BM25_B = 1.5, 0.75
TOKEN = re.compile(r"\d+[a-z]*(?:-\d+[a-z]*)*|[a-z]+")


def tokenize(text):
    """Lowercase words; section numbers like 1681c-1 stay whole."""
    return TOKEN.findall(text.lower().replace("–", "-"))


def load_docs(path):
    rows = (json.loads(line) for line in open(path, encoding="utf-8"))
    return [r for r in rows if r["status"] == "active" and r["text"] and r["section_id"]]


def split_long(line, size):
    """Split one long line at sentence ends, else at spaces, into parts <= size."""
    pieces = []
    for sent in re.split(r"(?<=[.;:])\s+", line):
        while len(sent) > size:
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            pieces.append(sent[:cut])
            sent = sent[cut:].strip()
        if sent:
            pieces.append(sent)
    parts, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > size:
            parts.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}" if cur else p
    if cur:
        parts.append(cur)
    return parts


def chunk_text(text, size=CHUNK_CHARS):
    """Pack lines into chunks of at most `size` chars, splitting at line ends."""
    chunks, cur = [], []
    for line in text.splitlines():
        for part in (split_long(line, size) if len(line) > size else [line]):
            if cur and sum(len(x) + 1 for x in cur) + len(part) > size:
                chunks.append("\n".join(cur))
                cur = []
            cur.append(part)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def make_chunks(docs):
    out = []
    for i, d in enumerate(docs):
        for j, body in enumerate(chunk_text(d["text"])):
            out.append({"doc": i, "section_id": d["section_id"], "chunk": j, "body": body,
                        "embed_text": f"{d['heading']}\n{body}"})
    return out


def load_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device="cpu")


def encode(encoder, texts, batch_size=32):
    v = encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=len(texts) > 1000, convert_to_numpy=True)
    return v.astype(np.float32)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(sections_path, index_dir, encoder=None):
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    docs = load_docs(sections_path)
    chunks = make_chunks(docs)
    encoder = encoder or load_encoder()
    emb = encode(encoder, [c["embed_text"] for c in chunks])
    np.save(index_dir / "emb.npy", emb)
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({k: c[k] for k in ("section_id", "chunk", "body")},
                               ensure_ascii=False) + "\n")
    manifest = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "query_prefix": QUERY_PREFIX,
        "chunk_chars": CHUNK_CHARS, "n_docs": len(docs), "n_chunks": len(chunks),
        "sections_sha256": sha256_file(sections_path),
        "emb_sha256": sha256_file(index_dir / "emb.npy"),
        "chunks_sha256": sha256_file(index_dir / "chunks.jsonl"),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def snippet(body, query, size=SNIPPET_CHARS):
    """Text from the chunk line sharing the most words with the query (first on ties)."""
    q = set(tokenize(query))
    lines = body.splitlines() or [body]
    best = max(range(len(lines)), key=lambda i: (len(q & set(tokenize(lines[i]))), -i))
    return "\n".join(lines[best:])[:size]


def rank_order(scores, ids):
    """Indices sorted by score (high first); ties broken by section ID."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))


def rrf(rankings, k=RRF_K, depth=RRF_DEPTH):
    """rankings: lists of doc indices, best first. Returns {doc: fused score}."""
    fused = {}
    for ranking in rankings:
        for r, d in enumerate(ranking[:depth], 1):
            fused[d] = fused.get(d, 0.0) + 1.0 / (k + r)
    return fused


class Retriever:
    def __init__(self, sections_path, index_dir, encoder=None):
        index_dir = Path(index_dir)
        manifest = json.loads((index_dir / "manifest.json").read_text())
        if manifest["sections_sha256"] != sha256_file(sections_path):
            raise SystemExit("section table changed since the index was built; rebuild it")
        self.docs = load_docs(sections_path)
        self.ids = [d["section_id"] for d in self.docs]
        self.doc_of = doc_of = {sid: i for i, sid in enumerate(self.ids)}
        chunks = [json.loads(line) for line in open(index_dir / "chunks.jsonl", encoding="utf-8")]
        self.chunk_doc = np.array([doc_of[c["section_id"]] for c in chunks])
        self.chunk_body = [c["body"] for c in chunks]
        self.emb = np.load(index_dir / "emb.npy")
        self.bm25 = BM25Okapi([tokenize(d["heading"] + "\n" + d["text"]) for d in self.docs],
                              k1=BM25_K1, b=BM25_B)
        self.encoder = encoder or load_encoder()
        self.allowed = None

    def restrict(self, section_ids):
        """Search only these sections (None: all). Training trajectories use train sections
        only, so no test or dev text reaches a training prompt (spec section 7, rule 3).
        Ranks are taken within the allowed set; BM25 word weights still come from the
        whole corpus (counts, not text)."""
        self.allowed = None if section_ids is None else {i for i, s in enumerate(self.ids) if s in set(section_ids)}

    def bm25_ranking(self, query):
        return rank_order(list(self.bm25.get_scores(tokenize(query))), self.ids)

    def dense_scores(self, query):
        """(best chunk score per doc, best chunk index per doc)."""
        q = encode(self.encoder, [QUERY_PREFIX + query])[0]
        sims = self.emb @ q
        best = np.full(len(self.docs), -np.inf, dtype=np.float32)
        best_chunk = np.zeros(len(self.docs), dtype=int)
        order = np.argsort(-sims, kind="stable")
        for c in order[::-1]:   # ascending, so the best chunk is written last
            best[self.chunk_doc[c]], best_chunk[self.chunk_doc[c]] = sims[c], c
        return best, best_chunk

    def rankings(self, query):
        best, best_chunk = self.dense_scores(query)
        bm = self.bm25_ranking(query)
        dense = rank_order(list(best), self.ids)
        if self.allowed is not None:
            bm = [d for d in bm if d in self.allowed]
            dense = [d for d in dense if d in self.allowed]
        fused = rrf([bm, dense])
        top = sorted(fused, key=lambda d: (-fused[d], self.ids[d]))
        return {"bm25": bm, "dense": dense, "fused": top}, best_chunk

    def search(self, query, mode="fused", first=()):
        """Search result in the results.json shape. first (ablation A3, gold evidence): these
        section IDs take the top ranks, in order, and the fused ranking fills the rest."""
        ranks, best_chunk = self.rankings(query)
        lead = [self.doc_of[s] for s in first if s in self.doc_of][:TOP_K]
        order = lead + [d for d in ranks[mode] if d not in lead]
        hits = []
        for r, d in enumerate(order[:TOP_K], 1):
            doc = self.docs[d]
            body = self.chunk_body[best_chunk[d]]
            hits.append({"rank": r, "section_id": doc["section_id"], "heading": doc["heading"],
                         "snippet": snippet(body, query)})
        return {"tool": "search", "query": query, "hits": hits}


MODES = ("bm25", "dense", "fused")


def question_results(ret, questions):
    """Per question: share of gold found in the top 5 and the best gold rank, per mode."""
    out = []
    for q in questions:
        ranks, _ = ret.rankings(q["question"])
        pos = {m: {ret.ids[d]: r for r, d in enumerate(ranks[m], 1)} for m in MODES}
        out.append({
            **{k: q.get(k) for k in ("qid", "style", "title")},
            "gold": q["gold"],
            "found": {m: sum(pos[m].get(g, 10**9) <= TOP_K for g in q["gold"]) / len(q["gold"])
                      for m in MODES},
            "rank": {m: min(pos[m].get(g, 10**9) for g in q["gold"]) for m in MODES},
            "top": [ret.ids[d] for d in ranks["fused"][:TOP_K]],
        })
    return out


def evaluate(ret, questions):
    """Recall@5 per mode: share of gold IDs found in the top 5, averaged over questions."""
    res = question_results(ret, questions)
    recall = {m: sum(r["found"][m] for r in res) / len(res) for m in MODES}
    misses = [(r["qid"], r["gold"], r["top"]) for r in res if r["found"]["fused"] < 1]
    return recall, misses


def report(res):
    """Lines: per-question ranks, then recall@5 overall, by style, and by title."""
    lines = ["qid  style | gold          | best gold rank bm25 / dense / fused"]
    for r in res:
        rk = r["rank"]
        miss = "" if r["found"]["fused"] == 1 else "  <-- fused miss"
        lines.append(f"{r['qid']} {str(r['style']):6}| {', '.join(r['gold']):13} | "
                     f"{rk['bm25']:>4} / {rk['dense']:>4} / {rk['fused']:>4}{miss}")
    groups = [("all", res)]
    for key in ("style", "title"):
        for v in sorted({r[key] for r in res if r[key] is not None}, key=str):
            groups.append((f"{key} {v}", [r for r in res if r[key] == v]))
    lines += ["", f"recall@{TOP_K}         n   bm25  dense  fused"]
    for name, rs in groups:
        vals = "  ".join(f"{sum(r['found'][m] for r in rs) / len(rs):.2f} " for m in MODES)
        lines.append(f"{name:13} {len(rs):3}   {vals}")
    return lines


def main(argv):
    if len(argv) < 4 or argv[1] not in ("build", "eval", "query"):
        print(__doc__)
        return 2
    cmd, sections, index_dir = argv[1:4]
    if cmd == "build":
        print(json.dumps(build(sections, index_dir), indent=2))
        return 0
    ret = Retriever(sections, index_dir)
    if cmd == "query":
        print(json.dumps(ret.search(argv[4]), indent=2, ensure_ascii=False))
        return 0
    questions = [json.loads(line) for line in open(argv[4], encoding="utf-8") if line.strip()]
    print("\n".join(report(question_results(ret, questions))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
