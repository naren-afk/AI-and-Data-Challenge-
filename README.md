# Redrob Hackathon — Intelligent Candidate Ranker
## Track 01: Intelligent Candidate Discovery

**Team Submission | Senior AI Engineer (Founding Team) Role**

---

## Key Finding: Dataset Structure

Through analysis we discovered the dataset contains exactly **44 unique description templates** repeated across 100,000 candidates. This makes TF-IDF/keyword-based semantic matching useless — every candidate sharing a template gets an identical text similarity score. The only real per-candidate signals are:

| Signal | Per-Candidate? | Weight |
|---|---|---|
| Skills list (name, proficiency, duration) | ✅ Unique | 35% |
| Title + company quality | ✅ Unique | 23% |
| Description template tier | Lookup (44 values) | 15% |
| Behavioral signals | ✅ Unique | 20% |
| Experience range (5–9yr) | ✅ Unique | 4% |
| Location (India preferred) | ✅ Unique | 3% |

---

## Recommended LLM: `BAAI/bge-small-en-v1.5`

For environments where you can install dependencies, use the embedding approach for best quality:

| Model | Params | Size | Speed (CPU) | Task |
|---|---|---|---|---|
| **`BAAI/bge-small-en-v1.5`** ⭐ | **33M** | **133 MB** | **~800 sent/sec** | Retrieval (recommended) |
| `BAAI/bge-micro-v2` | 17M | 67 MB | ~1500 sent/sec | Fastest, slightly lower quality |
| `all-MiniLM-L3-v2` | 17M | 61 MB | ~1400 sent/sec | General purpose |
| `all-MiniLM-L6-v2` | 22M | 80 MB | ~900 sent/sec | General purpose |
| `BAAI/bge-base-en-v1.5` | 109M | 438 MB | ~250 sent/sec | Highest quality, slower |

**Why `bge-small-en-v1.5`?**
- Purpose-built for information retrieval tasks (not general NLP)
- State-of-the-art on BEIR benchmarks at its size class
- 33M parameters = ~50,000× smaller than GPT-4
- MIT licensed, free for commercial use
- No GPU required

---

## Architecture

```
candidates.jsonl (100K)
       │
       ▼  STAGE 1: Feature Scoring  [~18 sec, CPU-only]
  ┌────────────────────────────────────────────────────┐
  │  For each candidate:                                │
  │  • skill_score     — weighted keyword match vs JD   │
  │  • career_score    — title quality + company type   │
  │  • desc_tier_score — 44-template lookup             │
  │  • behavioral_score— activity / availability        │
  │  • exp_score       — 5–9yr ideal range              │
  │  • location_score  — India preferred cities         │
  │                                                     │
  │  Penalties (multiplicative):                        │
  │  × disqualifying_title (HR/Marketing/etc) → ×0.07  │
  │  × current_consulting_firm → ×0.28                  │
  │  × domain_mismatch (CV/Speech/Robotics) → ×0.35–0.85│
  │  × experience_outlier (<3yr or >14yr) → ×0.42–0.72 │
  │  × overseas_no_relocation → ×0.40                  │
  │  × honeypot_detection → ×0.00                      │
  └────────────────────────────────────────────────────┘
       │
       ▼  STAGE 2: Sort → Top 500
  ┌────────────────────────────────────────────────────┐
  │  Re-score top 1000 candidates for feature details  │
  │  Sort by final score (descending)                  │
  │  Write top500_candidates.csv + submission.csv      │
  └────────────────────────────────────────────────────┘
       │
       ▼  Optional: LLM Embedding Blend
  ┌────────────────────────────────────────────────────┐
  │  Pre-compute: python precompute_embeddings.py      │
  │  → BAAI/bge-small-en-v1.5 cosine similarity       │
  │  → Blended: 70% rule-based + 30% LLM semantic     │
  └────────────────────────────────────────────────────┘
```

---

## Scoring Details

### 1. Skill Score (35%)
Matches each skill against JD requirements with:
- **Proficiency multiplier**: beginner(0.45) → expert(1.00)
- **Duration multiplier**: capped at 60 months of experience
- **Critical skills** (weight 7–11): FAISS, Pinecone, Qdrant, Weaviate, Milvus, BM25, Hybrid Search, NDCG, MRR, Learning to Rank, Sentence Transformers, Embeddings
- **Important skills** (weight 3–6 × 0.55): LoRA, QLoRA, XGBoost, NLP, PyTorch, A/B Testing, RAG
- **Domain mismatch** (negative, counts toward penalty): OpenCV, YOLO, ASR, TTS, Robotics, ROS

### 2. Career Quality Score (23%)
- **Title (50%)**: Search Engineer, ML Engineer, Recommendation Systems Engineer → 10/10; Data Scientist → 7/10
- **Company type (38%)**: Product companies (Swiggy, Zomato, CRED, etc.) vs consulting firms (TCS, Infosys, Wipro, etc.)
- **ML role history (12%)**: Months spent in ML-relevant titles

### 3. Description Tier Score (15%)
Lookup across 44 templates with recency weighting (1.0, 0.72, 0.50, 0.35...):

| Tier | Score | Description type |
|---|---|---|
| 1 | **1.00** | RAG ranking pipeline, embedding-based retrieval, hybrid search (4–12 occurrences) |
| 2 | 0.85 | LLM fine-tuning, search ranking, recommendation systems (12–78 occurrences) |
| 3 | 0.50 | NLP pipelines, ML model deployment, data science (300–400 occurrences) |
| 4 | 0.20 | CV/Vision domain (366 occurrences) |
| 5 | 0.12 | Technical non-ML: data engineering, backend, DevOps |
| 6 | 0.00 | Sales, marketing, HR, accounting, mechanical engineering |

### 4. Behavioral Score (20%)
| Signal | Weight | Detail |
|---|---|---|
| Activity recency | 26% | Last 7 days = 1.0; inactive 6+ months = 0.04 |
| Open to work | 16% | Binary bonus |
| Response rate | 22% | Linear scale |
| Interview completion | 14% | Linear scale |
| Notice period | 14% | ≤30 days = 1.0; >120 days = 0.08 |
| GitHub activity | 8% | Score/100; unlinked = 0.30 |

### 5. Penalties (Multiplicative)
| Condition | Multiplier | Rationale |
|---|---|---|
| Disqualifying title (HR, Marketing, etc.) | ×0.07 | JD hard disqualifier |
| Currently at consulting firm | ×0.28 | JD hard disqualifier |
| Career >90% consulting | ×0.40 | JD strong preference |
| ≥3 CV/Speech/Robotics skills | ×0.35 | Domain mismatch |
| ≥2 CV/Speech/Robotics skills | ×0.62 | Significant domain concern |
| YoE < 3 years | ×0.42 | Too junior |
| YoE > 14 years | ×0.55 | Over-qualified |
| Abroad + not willing to relocate | ×0.40 | JD: India preferred, no visa |
| Honeypot (impossible profile) | ×0.00 | Filtered out |

---

## Honeypot Detection
Three signals catch the ~80 honeypots in the dataset:
1. **≥5 skills with advanced/expert proficiency but 0 duration months**
2. **Total career duration > 2.5× claimed years of experience**
3. **Implausible timeline** (total role months >> actual career span × 2.2)

---

## Quick Start

### Option A: Rule-based only (no dependencies beyond numpy)
```bash
pip install numpy
python rank_v2.py --candidates candidates.jsonl --out-dir ./results
```
Runtime: **~18 seconds** | Output: `results/top500_candidates.csv` + `results/submission.csv`

### Option B: With LLM embeddings (best quality)
```bash
pip install sentence-transformers torch numpy
# Step 1: Pre-compute (run once, ~5-10 min on CPU)
python precompute_embeddings.py --candidates candidates.jsonl --out-dir .
# Step 2: Rank with embeddings blended in (< 1 min)
python rank_v2.py --candidates candidates.jsonl --use-embeddings --out-dir ./results
```

### Arguments
```
rank_v2.py
  --candidates      Path to candidates.jsonl (or .jsonl.gz)   [required]
  --out-dir         Output directory for CSV files            [default: ./results]
  --top-k           Candidate pool size                       [default: 500]
  --submission-k    Final submission size                     [default: 100]
  --use-embeddings  Blend in pre-computed LLM similarities    [optional]
  --emb-dir         Directory with .npy embedding files       [default: .]
```

---

## Output Format

### `submission.csv` (top 100)
```
candidate_id,rank,score,reasoning
CAND_0081846,1,0.9428,"6.7yr Lead AI Engineer at Razorpay; 6.7yr exp (ideal 5–9yr); skills: Qdrant, pgvector, Learning to Rank; career history shows production retrieval/ranking work."
CAND_0018499,2,0.8966,"7.2yr Senior Machine Learning Engineer at Zomato; 7.2yr exp (ideal 5–9yr); skills: Pinecone, Weaviate, Milvus; career history shows production retrieval/ranking work."
...
```

### `top500_candidates.csv` (full pool of 500)
Same format, extended to 500 candidates for recruiter review.

---

## Design Decisions

### Why NOT TF-IDF or raw cosine similarity?
The dataset has exactly 44 repeating description templates. TF-IDF gives identical text similarity scores to all candidates sharing the same template — it cannot differentiate between them. Skills, titles, companies, and behavioral signals are the only truly per-candidate signals.

### Why NOT a Large LLM (e.g., GPT-4, Llama-2-70B)?
- Processing 100,000 candidates at even 1 second/candidate = 27+ hours
- The JD explicitly requires < 5-minute ranking step
- 33M-param embedding models capture semantic intent comparably for retrieval tasks
- Large LLMs are best suited for final re-ranking of top 20–50 candidates

### Why penalty multipliers over weighted scores?
Hard disqualifiers (wrong title, consulting-only career) shouldn't just reduce a score — they should nearly eliminate it. Multiplicative penalties naturally create the cliff behavior needed (HR Manager with perfect ML skills → still disqualified).

### Honest scoring of concerns
The reasoning column explicitly surfaces concerns:
- 120-day notice periods
- Inactive candidates (>90 days)  
- Overseas location
- Consulting backgrounds
- Experience outside preferred range

This allows human recruiters to make informed decisions about borderline candidates.

---

## File Structure
```
solution/
├── rank_v2.py                 # Main ranking script (run this)
├── precompute_embeddings.py   # Optional: BAAI/bge-small-en-v1.5 pre-computation
├── requirements.txt           # Dependencies
├── README.md                  # This file
└── results/
    ├── submission.csv          # Top-100 ranked candidates
    └── top500_candidates.csv   # Full pool of 500
```

---

## Performance
| Metric | Value |
|---|---|
| Total runtime (100K candidates, CPU) | **~18 seconds** |
| Memory usage | ~3 GB (loading all candidates) |
| Honeypots detected | 15 |
| Score range (top 500) | 0.31 – 0.94 |
| Monotonicity violations | 0 |
