#!/usr/bin/env python3
"""
Pre-computation step — LLM-based semantic embeddings
Recommended Model: BAAI/bge-small-en-v1.5 (33M params, 133 MB)

WHY bge-small-en-v1.5?
  • Purpose-built for retrieval tasks (BEIR benchmark SOTA at its size)
  • 33M params — smallest effective retrieval model (~50,000× smaller than GPT-4)
  • Runs on CPU only, no GPU needed
  • ~800 sentences/sec on modern CPU → all 100K candidates in ~2 min
  • MIT license, free for commercial use

Alternative smaller options (in order of size):
  • BAAI/bge-micro-v2       (17M params,  67 MB) — fastest, slightly lower quality
  • all-MiniLM-L3-v2        (17M params,  61 MB) — general purpose, fast
  • BAAI/bge-small-en-v1.5  (33M params, 133 MB) ← RECOMMENDED (best quality/speed tradeoff)
  • all-MiniLM-L6-v2        (22M params,  80 MB) — general purpose, good quality
  • BAAI/bge-base-en-v1.5   (109M params,438 MB) — better quality but 3× slower

Install:
    pip install sentence-transformers torch

Run ONCE (pre-computation, can exceed the 5-min ranking limit):
    python precompute_embeddings.py --candidates ./candidates.jsonl

This saves:
    candidate_embeddings.npy    — 100K × 384 float32 matrix (~150 MB)
    jd_embedding.npy            — 384-dim JD query vector
    candidate_ids.txt           — ordered candidate IDs (matches embedding rows)

Then rank.py loads these for fast cosine similarity scoring.
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

# ─── JD Query (instruction-formatted for BGE models) ────────────────────────
# BGE bi-encoders use "Represent this sentence for searching relevant passages: "
# as a prefix for queries (NOT for documents — documents are plain text)

JD_QUERY_TEXT = (
    "Represent this sentence for searching relevant passages: "
    "Senior AI Machine Learning Engineer with production experience building "
    "embedding-based retrieval systems using vector databases FAISS Pinecone Qdrant "
    "Weaviate Milvus. Expert in hybrid search BM25 dense retrieval semantic search "
    "information retrieval. Designs ranking evaluation frameworks NDCG MRR MAP "
    "offline-to-online correlation A/B testing. Experienced with LLM fine-tuning "
    "LoRA QLoRA PEFT RAG retrieval-augmented generation. Learning-to-rank LTR "
    "reranking recommendation systems XGBoost LightGBM. Strong Python PyTorch "
    "NLP transformers BERT sentence-transformers. "
    "5 to 9 years experience at product companies not consulting firms. "
    "India based Pune Noida Hyderabad Bangalore Mumbai Delhi. "
    "Shipped production ML systems to real users. Product mindset, scrappy engineer."
)


def make_candidate_text(candidate: dict) -> str:
    """
    Create a rich text representation of a candidate for embedding.
    Weights: Career descriptions > Skills > Summary/Headline (desc order of info density).
    Keeps under ~400 words to stay within the 512-token BGE limit.
    """
    p = candidate["profile"]
    career = sorted(
        candidate.get("career_history", []),
        key=lambda r: r.get("start_date", "1970-01-01"),
        reverse=True,
    )
    skills = candidate.get("skills", [])

    parts = []

    # Title + company (most predictive of fit)
    parts.append(f"{p.get('current_title', '')} at {p.get('current_company', '')}")
    parts.append(f"{p.get('years_of_experience', 0):.0f} years experience")

    # Headline (concise self-description)
    if p.get("headline"):
        parts.append(p["headline"])

    # Top skills (name only, all of them)
    skill_names = [s["name"] for s in skills]
    if skill_names:
        parts.append("Skills: " + ", ".join(skill_names[:20]))

    # Summary (first 250 chars — captures stated expertise and goals)
    if p.get("summary"):
        parts.append(p["summary"][:250])

    # Career descriptions — most recent 3 roles, 200 chars each
    for role in career[:3]:
        role_text = (
            f"{role.get('title', '')} at {role.get('company', '')}: "
            f"{role.get('description', '')[:200]}"
        )
        parts.append(role_text)

    # Location
    parts.append(f"Location: {p.get('location', '')} {p.get('country', '')}")

    return " | ".join(filter(None, parts))


def embed_candidates(candidates_path: str, out_dir: str = "."):
    """Stream candidates, encode with BGE-small, save .npy artifacts."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "ERROR: sentence-transformers not installed.\n"
            "Run: pip install sentence-transformers\n"
            "Then re-run this script.",
            file=sys.stderr,
        )
        sys.exit(1)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading BAAI/bge-small-en-v1.5 (33M params) ...")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    print(f"  Model loaded. Embedding dim: {model.get_sentence_embedding_dimension()}")

    # Encode JD query
    print("\nEncoding JD query ...")
    jd_emb = model.encode(
        [JD_QUERY_TEXT], normalize_embeddings=True, show_progress_bar=False
    )[0]
    np.save(out / "jd_embedding.npy", jd_emb)
    print(f"  JD embedding saved ({jd_emb.shape[0]} dims)")

    # Stream candidates
    print(f"\nStreaming candidates from {candidates_path} ...")
    path = Path(candidates_path)
    opener = gzip.open if str(path).endswith(".gz") else open

    cand_ids = []
    texts = []
    t0 = time.time()
    with opener(str(path), "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            cand_ids.append(c["candidate_id"])
            texts.append(make_candidate_text(c))

    total = len(cand_ids)
    print(f"  Loaded {total:,} candidates in {time.time()-t0:.1f}s")

    # Batch encode
    print(f"\nEncoding {total:,} candidate profiles (batch_size=256) ...")
    print("  Expected time: ~2–4 min on CPU ...")
    t1 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    elapsed = time.time() - t1
    print(f"  Done in {elapsed:.1f}s — {total/elapsed:.0f} candidates/sec")

    # Save
    np.save(out / "candidate_embeddings.npy", embeddings.astype(np.float32))
    (out / "candidate_ids.txt").write_text("\n".join(cand_ids))
    mem_mb = embeddings.nbytes / 1e6
    print(f"\nSaved:")
    print(f"  candidate_embeddings.npy ({mem_mb:.1f} MB, shape {embeddings.shape})")
    print(f"  jd_embedding.npy")
    print(f"  candidate_ids.txt ({total:,} IDs)")
    print("\nNow run: python rank.py --use-embeddings")


def main():
    ap = argparse.ArgumentParser(description="Pre-compute BGE-small embeddings for all candidates.")
    ap.add_argument("--candidates", default="./candidates.jsonl")
    ap.add_argument("--out-dir", default=".", help="Directory for output .npy files")
    args = ap.parse_args()
    embed_candidates(args.candidates, args.out_dir)


if __name__ == "__main__":
    main()
