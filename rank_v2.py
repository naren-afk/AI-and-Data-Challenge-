#!/usr/bin/env python3
"""
Redrob Hackathon — Intelligent Candidate Ranker v2
Track 01: Intelligent Candidate Discovery

KEY FINDING: Dataset has exactly 44 repeating description templates.
TF-IDF is meaningless — all candidates sharing a template get identical
text scores.  Real differentiators are:
  1. Skills list        (per-candidate, unique)
  2. Title & company    (per-candidate, unique)
  3. Description tier   (which of 44 templates did each career role use?)
  4. Behavioral signals (per-candidate, unique)
  5. Experience + location (minor per-candidate signals)

Architecture:
═══════════════════════════════════════════════════════════════════
  Stage 1 │ FAST FEATURE SCORING — process all 100K in one pass
          │ • skill_score (35%)  — weighted keyword match vs JD
          │ • career_score (23%) — title quality + company type
          │ • desc_tier (15%)    — 44-template lookup, recency-weighted
          │ • behavioral (20%)   — activity / availability / notice period
          │ • experience (4%)    — 5–9yr ideal range
          │ • location (3%)      — India preferred cities
          ↓
  Stage 2 │ PENALTIES × disqualifier × domain_mismatch × honeypot
          ↓
  Stage 3 │ SORT & OUTPUT → top500.csv + submission.csv (top 100)
═══════════════════════════════════════════════════════════════════

Recommended LLM upgrade (optional, runs on CPU):
  python precompute_embeddings.py   → generates BAAI/bge-small-en-v1.5 embeddings
  python rank_v2.py --use-embeddings → replaces desc_tier with LLM similarity

Usage:
  python rank_v2.py --candidates candidates.jsonl --out-dir ./results
"""

import argparse
import csv
import gzip
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REFERENCE_DATE = datetime(2026, 5, 28)

# ═══════════════════════════════════════════════════════════════════════════════
# 44-TEMPLATE DESCRIPTION SCORING TABLE
# Each template scored 0.0 – 1.0 against the JD requirements.
# Key: first 55 characters (lowercase) of the description.
# ═══════════════════════════════════════════════════════════════════════════════

# Tier 1 (1.00): Core JD requirements — production retrieval / ranking / search
# These are the 9 rarest templates (2–12 occurrences each) — true signal
TIER1 = [
    "built a rag-based ranking pipeline serving 50m+ queries per month",
    "owned the end-to-end ranking pipeline at a recommendations-heavy co",
    "owned the design and rollout of a large-scale semantic search syste",
    "led the migration from keyword-based to embedding-based search acro",
    "owned the search and discovery experience end-to-end at a consumer",
    "designed the ranking layer for the company's flagship product: how",
    "built and shipped a production recommendation system at a marketpla",
    "led the engineering team building infrastructure to surface relevan",
    "built systems that understand what users are looking for and connec",
    "shipped the personalization infrastructure: the system that learns",
]

# Tier 2 (0.85): Strong ML — LLM fine-tuning, search ranking, recommendation
TIER2 = [
    "fine-tuned llama-2-7b and mistral-7b variants using lora and qlora",
    "owned the ranking layer for an e-commerce search product, evolving",
    "trained and shipped multiple ranking models for our product's disco",
    "developed a semantic search feature for an internal knowledge base",
    "implemented a rag-based customer support chatbot integrated with ou",
    "built a content recommendation system serving 10m+ users that combi",
    "built recommendation-style features at a mid-stage startup",
]

# Tier 3 (0.50): Adjacent ML — NLP, general ML, data science, MLOps
TIER3 = [
    "built nlp pipelines for sentiment analysis and document classificat",
    "worked on customer-facing predictive modeling for an e-commerce pla",
    "contributed to ml feature engineering and model deployment for a fr",
    "worked on time-series forecasting models for supply-chain demand pr",
    "built and operated production ml pipelines using mlflow for experim",
    "mixed data science and analytics-engineering role at a marketing-an",
]

# Tier 4 (0.20): CV / Speech — domain mismatch, explicitly disqualified by JD
TIER4_NEG = [
    "built computer vision models for our product's image moderation fea",
]

# Tier 5 (0.12): Technical non-ML — data engineering, backend, DevOps
TIER5 = [
    "designed and maintained the analytical data warehouse on snowflake",
    "built and maintained data pipelines on apache airflow processing",
    "backend + data hybrid role at a growth-stage startup. built the com",
    "implemented streaming data pipelines on kafka and spark streaming",
    "backend development with python (fastapi), postgresql, and redis",
    "cloud infrastructure and devops work at an enterprise saas company",
    "java backend development at a large enterprise — spring boot micros",
    "full-stack web application development at a saas company. built rea",
    "android mobile development using java and (more recently) kotlin",
    "frontend engineering at a media company. react, typescript, and the",
    "test automation and qa engineering for a fintech product. built and",
]

# Tier 6 (0.00): Non-technical — hard disqualifier roles
TIER6 = [
    "enterprise sales of cloud software solutions into the mid-market se",
    "customer support team lead at a saas product. managed a team of 8",
    "marketing leadership role at a b2b saas company. owned the demand-g",
    "business analyst at a consulting firm, working primarily with retai",
    "brand design and creative direction at a consumer-products company",
    "mechanical engineering design role at a hardware-product company. l",
    "senior accounting role at a mid-sized company — month-end close, fi",
    "content writing and seo strategy for a tech-focused publication. wr",
    "operations management role at a logistics company. owned daily fulf",
]

def _build_desc_lookup() -> dict:
    """Build fingerprint → score lookup once at module load."""
    tbl = {}
    for t in TIER1:     tbl[t[:55].lower()] = 1.00
    for t in TIER2:     tbl[t[:55].lower()] = 0.85
    for t in TIER3:     tbl[t[:55].lower()] = 0.50
    for t in TIER4_NEG: tbl[t[:55].lower()] = 0.20
    for t in TIER5:     tbl[t[:55].lower()] = 0.12
    for t in TIER6:     tbl[t[:55].lower()] = 0.00
    return tbl

DESC_LOOKUP = _build_desc_lookup()
DESC_LOOKUP_UNKNOWN = 0.35   # any template not in the table (treat as neutral-ish)


def desc_tier_score(career: list) -> float:
    """
    Compute recency-weighted average description tier score.
    Recent roles weighted 3× more than oldest roles.
    """
    RECENCY = [1.00, 0.72, 0.50, 0.35, 0.24, 0.17, 0.12]
    sorted_c = sorted(career,
                      key=lambda r: r.get("start_date", "1970-01-01"),
                      reverse=True)
    total_w = raw = 0.0
    for i, role in enumerate(sorted_c):
        desc = role.get("description", "").strip()
        if not desc:
            continue
        fp = desc[:55].lower()
        score = DESC_LOOKUP.get(fp, DESC_LOOKUP_UNKNOWN)
        w = RECENCY[min(i, len(RECENCY) - 1)]
        raw    += score * w
        total_w += w
    return raw / total_w if total_w > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# SKILL SCORING TAXONOMY
# ═══════════════════════════════════════════════════════════════════════════════

CRITICAL_SKILLS = [
    # Vector DBs / ANN indices (production retrieval infra)
    ("faiss",                  9.5), ("pinecone",               9.5),
    ("qdrant",                 9.5), ("weaviate",               9.5),
    ("milvus",                 9.5), ("chroma",                 6.5),
    ("opensearch",             7.0), ("elasticsearch",          5.5),
    ("pgvector",               6.5), ("vespa",                  6.5),
    # Embeddings / dense retrieval
    ("sentence-transformer",  10.0), ("sentence transformer",  10.0),
    ("bge",                    8.5), ("e5",                     6.5),
    ("text embedding",         8.5), ("embeddings",             7.5),
    ("embedding",              6.5), ("dense retrieval",        9.0),
    ("information retrieval",  8.5), ("retrieval",              5.5),
    ("vector search",          8.5), ("semantic search",        8.0),
    ("neural search",          8.0), ("hybrid search",         10.0),
    ("hybrid retrieval",      10.0), ("bm25",                  10.0),
    # Ranking evaluation metrics (JD top priority)
    ("ndcg",                  11.0), ("mrr",                   10.0),
    ("mean average precision", 9.5), ("mean reciprocal rank",  10.0),
    ("learning to rank",      11.0), ("learning-to-rank",      11.0),
    ("ltr",                    8.5), ("re-rank",                8.0),
    ("rerank",                 8.0), ("reranking",              8.0),
    # RAG / LLM pipelines
    ("rag",                    7.5), ("retrieval-augmented",    8.5),
    ("retrieval augmented",    8.5), ("llm",                    6.0),
]

IMPORTANT_SKILLS = [
    # Fine-tuning (nice-to-have per JD)
    ("lora",                   6.0), ("qlora",                  6.0),
    ("peft",                   6.0), ("fine-tun",               5.0),
    ("finetuning",             5.0), ("rlhf",                   5.0),
    # Recommendation / LTR models
    ("xgboost",                5.0), ("lightgbm",               5.0),
    ("recommendation system",  6.0), ("recommender",            5.0),
    ("collaborative filtering",5.0), ("ranking model",          6.0),
    # Core NLP / ML
    ("nlp",                    4.0), ("natural language",       4.0),
    ("transformer",            4.0), ("bert",                   4.0),
    ("roberta",                3.5), ("pytorch",                4.0),
    ("tensorflow",             3.0), ("python",                 3.5),
    # MLOps / eval infra
    ("mlflow",                 4.0), ("wandb",                  4.0),
    ("a/b test",               5.0), ("model serving",          4.0),
    ("triton",                 4.0), ("torchserve",             3.5),
    # LLM tooling
    ("langchain",              3.0), ("llamaindex",             4.0),
    ("llama-index",            4.0),
    # Cloud / infra (minor signal)
    ("aws",                    2.0), ("gcp",                    2.0),
    ("azure",                  2.0), ("docker",                 1.5),
    ("kubernetes",             1.5), ("fastapi",                2.5),
    ("flask",                  1.5), ("redis",                  1.0),
]

# DOMAIN-MISMATCH skills: count toward neg_count for domain_pen multiplier
# Only TRUE domain specialists (CV/Speech/Robotics) — not generic tools
DOMAIN_SKILLS = [
    # Computer Vision frameworks / tasks
    ("computer vision",    -4.5), ("image classification",  -3.5),
    ("object detection",   -3.5), ("object recognition",    -3.0),
    ("image segmentation", -3.0), ("opencv",                -3.0),
    ("resnet",             -2.5), ("efficientnet",          -2.5),
    ("yolo",               -3.5), ("detectron",             -3.0),
    ("mediapipe",          -2.5), ("image generation",      -1.5),
    ("stable diffusion",   -2.0), ("controlnet",            -2.0),
    # Speech / ASR / TTS
    ("speech recognition", -4.5), ("text-to-speech",        -4.0),
    ("automatic speech",   -4.5), ("asr",                   -3.5),
    ("tts",                -3.5), ("whisper",               -3.0),
    ("wav2vec",            -3.5), ("kaldi",                 -3.5),
    ("speech synthesis",   -4.0),
    # Robotics
    ("robotics",           -6.0), ("ros",                   -5.0),
    ("slam",               -4.0), ("motor control",         -4.0),
]

# TOOL-PENALTY skills: reduce skill_score but do NOT trigger domain_pen
TOOL_SKILLS = [
    ("photoshop",          -2.5), ("illustrator",           -2.0),
    ("figma",              -1.5), ("content writing",       -2.5),
    ("seo",                -2.5), ("marketing analytics",   -2.0),
    ("excel",              -1.5), ("powerpoint",            -1.5),
    ("accounting",         -3.5), ("tableau",               -1.0),
]

# Combined list for skill_score raw computation (negative raw score)
NEGATIVE_SKILLS = DOMAIN_SKILLS + TOOL_SKILLS

PROF_MULT = {"beginner": 0.45, "intermediate": 0.70, "advanced": 0.90, "expert": 1.00}
SKILL_NORM = 75.0


def skill_score(skills: list) -> tuple:
    """Returns (score 0-1, matched_names, neg_count)."""
    raw, neg_count, matched = 0.0, 0, []
    for sk in skills:
        n   = (sk.get("name") or "").lower()
        pf  = PROF_MULT.get(sk.get("proficiency", "beginner"), 0.45)
        dur = sk.get("duration_months", 0)
        dm  = max(0.25, min(1.0, dur / 60.0))

        matched_crit = False
        for pat, w in CRITICAL_SKILLS:
            if pat in n:
                raw += w * pf * dm
                matched.append(sk["name"])
                matched_crit = True
                break

        if not matched_crit:
            for pat, w in IMPORTANT_SKILLS:
                if pat in n:
                    raw += w * 0.55 * pf * dm
                    matched.append(sk["name"])
                    break
            else:
                # Domain mismatch (counts toward neg_count for domain_pen)
                for pat, w in DOMAIN_SKILLS:
                    if pat in n:
                        raw += w
                        neg_count += 1
                        break
                else:
                    # Generic tool penalty (raw only, no domain_pen hit)
                    for pat, w in TOOL_SKILLS:
                        if pat in n:
                            raw += w
                            break

    return max(0.0, min(1.0, raw / SKILL_NORM)), matched, neg_count


# ═══════════════════════════════════════════════════════════════════════════════
# CAREER QUALITY SCORE
# ═══════════════════════════════════════════════════════════════════════════════

CONSULTING = frozenset({
    "tcs", "tata consultancy",
    "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl",                     # matches HCL / HCL Technologies / HCL Tech
    "mphasis", "tech mahindra", "hexaware",
    "l&t infotech", "ltimindtree",
    "persistent systems", "persistent",
    "mastech", "niit technologies", "zensar", "cyient",
    "dxc technology", "dxc",
    "unisys", "mindtree", "sonata software", "ntt data",
    "birlasoft", "happiest minds",
    "kpit technologies", "kpit",
    "coforge", "sasken", "genpact", "infogain", "igate",
    "deloitte",                # matches Deloitte / Deloitte Consulting
    "kpmg",
    "ey consulting", "ernst & young",
    "ibm global services", "ibm consulting",
    "mckinsey", "bain & company", "boston consulting", "booz allen",
})

PRODUCT_COS = frozenset({
    "swiggy", "zomato", "flipkart", "meesho", "nykaa", "ola", "rapido",
    "blinkit", "paytm", "phonepe", "razorpay", "cred", "zerodha", "groww",
    "upstox", "slice", "jupiter", "niyo", "juspay", "cashfree", "khatabook",
    "freshworks", "zoho", "chargebee", "browserstack", "postman", "hasura",
    "sharechat", "moj", "dailyhunt", "koo", "josh", "roposo",
    "cars24", "spinny", "cardekho", "urban company", "urbanclap", "nobroker",
    "dehaat", "licious", "milkbasket", "dunzo", "bigbasket", "ninjacart",
    "byju", "unacademy", "physicswallah", "vedantu", "doubtnut", "eruditus",
    "healthkart", "1mg", "practo", "mfine", "curefit", "portea",
    "ola electric", "ather energy", "yulu",
    "udaan", "moglix", "industrybuying", "elasticrun", "blackbuck",
    "mad street den", "haptik", "observe.ai", "uniphore", "sarvam",
    "gnani", "kore.ai", "yellow.ai", "senseforth", "aindra", "locus",
    "delhivery", "ecom express", "shadowfax", "xpressbees",
    "purplle", "myglamm", "sugar cosmetics",
    "google", "amazon", "microsoft", "meta", "facebook", "apple",
    "netflix", "uber", "airbnb", "stripe", "shopify",
    "adobe", "nvidia", "intel", "qualcomm",
    "openai", "anthropic", "hugging face", "huggingface", "cohere",
    "deepmind", "stability ai", "mistral", "ai21 labs",
    "databricks", "snowflake", "mongodb", "elastic",
    "pinecone", "weaviate", "zilliz", "qdrant",
    "samsung research", "microsoft research", "google research",
    "walmart labs", "linkedin", "twitter", "bytedance", "tiktok",
    "atlassian", "github", "gitlab",
    "gojek", "grab", "sea group", "tokopedia",
    "locobuzz", "wysa", "aganitha", "wadhwani ai",
})

RELEVANT_TITLES = [
    ("recommendation systems engineer", 10.0), ("recommender systems engineer", 10.0),
    ("search engineer",                 10.0), ("ranking engineer",             10.0),
    ("retrieval engineer",              10.0), ("information retrieval",        10.0),
    ("search and ranking",              10.0),
    ("nlp engineer",                     9.5), ("ml engineer",                   9.5),
    ("machine learning engineer",        9.5), ("ai engineer",                   9.5),
    ("applied scientist",                9.0), ("applied ml",                    9.0),
    ("applied ai",                       9.0), ("research engineer",             8.0),
    ("senior ml",                        8.5), ("senior ai",                     8.5),
    ("principal ml",                     8.5), ("principal ai",                  8.5),
    ("staff ml",                         8.5), ("staff ai",                      8.5),
    ("lead ml",                          8.0), ("lead ai",                       8.0),
    ("senior data scientist",            8.0), ("data scientist",                7.0),
    ("research scientist",               6.5), ("ai specialist",                 7.0),
    ("senior data engineer",             5.5), ("senior backend",                5.0),
    ("backend engineer",                 4.5), ("senior software engineer",      4.5),
    ("software engineer",                3.5), ("data engineer",                 4.0),
    ("analytics engineer",               3.5), ("platform engineer",             3.5),
    ("senior engineer",                  4.0), ("full stack engineer",           2.5),
]

DISQUALIFYING_TITLES = frozenset({
    "hr manager", "hr executive", "human resources", "talent acquisition",
    "recruiter", "recruitment",
    "marketing manager", "digital marketing", "growth marketing",
    "content writer", "content creator", "copywriter",
    "accountant", "finance manager", "financial analyst",
    "project manager", "program manager", "scrum master",
    "graphic designer", "ui designer", "ux designer", "visual designer",
    "product designer",
    "sales executive", "sales manager", "business development",
    "civil engineer", "mechanical engineer", "electrical engineer",
    "manufacturing engineer", "production engineer",
    "operations manager", "operations executive", "supply chain",
    "customer support", "customer success", "customer service",
    "technical writer",
    "android developer", "ios developer",
    "qa engineer", "quality assurance", "test engineer",
})

ML_TITLE_TOKENS = frozenset({
    "ml ", " ml", "machine learning", " ai ", "ai engineer", "artificial intelligence",
    "nlp", "natural language", "search engineer", "ranking engineer",
    "recommendation", "recommender", "data scientist", "applied scientist",
    "research engineer", "applied ml", "retrieval engineer",
    "information retrieval", "ai specialist",
})


def career_quality_score(profile: dict, career: list) -> tuple:
    title_lc = (profile.get("current_title") or "").lower()
    co_lc    = (profile.get("current_company") or "").lower()

    # Title score
    tscore = 0.0
    for pat, w in RELEVANT_TITLES:
        if pat in title_lc:
            tscore = w / 10.0
            break
    is_disq = any(pat in title_lc for pat in DISQUALIFYING_TITLES)

    # Current company
    curr_is_consulting = any(f in co_lc for f in CONSULTING)
    curr_is_product    = any(p in co_lc for p in PRODUCT_COS)

    # Career company breakdown
    total_m  = max(1, sum(r.get("duration_months", 0) for r in career))
    cons_m = prod_m = ml_m = 0
    for r in career:
        c = (r.get("company") or "").lower()
        t = (r.get("title") or "").lower()
        d = r.get("duration_months", 0)
        if any(f in c for f in CONSULTING):    cons_m += d
        if any(p in c for p in PRODUCT_COS):   prod_m += d
        if any(tok in t for tok in ML_TITLE_TOKENS): ml_m += d

    cons_ratio  = cons_m / total_m
    prod_ratio  = prod_m / total_m
    ml_history  = min(1.0, ml_m / 60.0)

    # Tenure / job-hopping
    avg_tenure = total_m / max(1, len(career))
    hop_pen = 1.0 if avg_tenure >= 18 else (0.88 if avg_tenure >= 12 else 0.74)

    company_s = (1.0 - cons_ratio) * 0.60 + prod_ratio * 0.40

    score = (
        tscore       * 0.50
        + company_s  * 0.38
        + ml_history * 0.12
    ) * hop_pen

    meta = {
        "title_score": tscore, "disq_title": is_disq,
        "consulting_ratio": cons_ratio, "product_ratio": prod_ratio,
        "curr_consulting": curr_is_consulting, "curr_product": curr_is_product,
        "ml_role_months": ml_m, "avg_tenure": avg_tenure,
    }
    return max(0.0, min(1.0, score)), meta


# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIENCE & LOCATION SCORES
# ═══════════════════════════════════════════════════════════════════════════════

def experience_score(yoe: float) -> float:
    if   5.0 <= yoe <= 9.0: return 1.00
    elif 4.0 <= yoe <  5.0: return 0.78
    elif 9.0 < yoe  <= 11.0: return 0.85
    elif 3.0 <= yoe <  4.0: return 0.55
    elif 11.0 < yoe <= 13.0: return 0.65
    elif 13.0 < yoe <= 15.0: return 0.42
    elif yoe < 3.0:           return 0.20
    else:                     return 0.28   # >15yr very over-qualified

IDEAL_CITIES = frozenset({"pune","noida","gurgaon","gurugram","delhi",
                           "new delhi","greater noida","faridabad","ghaziabad"})
GOOD_CITIES  = frozenset({"hyderabad","bangalore","bengaluru","mumbai",
                           "navi mumbai","thane","kolkata","ahmedabad",
                           "chandigarh","trivandrum","kochi","cochin",
                           "jaipur","indore","bhopal","nagpur","surat",
                           "coimbatore","vadodara","bhubaneswar"})


def location_score(profile: dict, signals: dict) -> float:
    loc = (profile.get("location") or "").lower()
    cty = (profile.get("country") or "").lower()
    reloc = signals.get("willing_to_relocate", False)
    if any(c in loc for c in IDEAL_CITIES): return 1.00
    if any(c in loc for c in GOOD_CITIES):  return 0.85
    if "india" in cty:                      return 0.65
    if reloc:                               return 0.32
    return 0.10      # abroad + not willing — very low


# ═══════════════════════════════════════════════════════════════════════════════
# BEHAVIORAL SCORE
# ═══════════════════════════════════════════════════════════════════════════════

def behavioral_score(signals: dict) -> tuple:
    s, days = 0.0, 999
    last = signals.get("last_active_date", "")
    if last:
        try: days = (REFERENCE_DATE - datetime.strptime(last, "%Y-%m-%d")).days
        except: pass

    rec = (1.00 if days <= 7  else 0.93 if days <= 14 else 0.85 if days <= 30 else
           0.65 if days <= 60 else 0.44 if days <= 90 else 0.22 if days <= 180 else 0.04)
    s += rec * 0.26

    if signals.get("open_to_work_flag", False): s += 0.16

    rr = float(signals.get("recruiter_response_rate", 0.5))
    s += rr * 0.22

    icr = float(signals.get("interview_completion_rate", 0.7))
    s += icr * 0.14

    nd = int(signals.get("notice_period_days", 60))
    np_s = (1.00 if nd<=0 else 1.00 if nd<=30 else 0.85 if nd<=45 else
            0.70 if nd<=60 else 0.44 if nd<=90 else 0.24 if nd<=120 else 0.08)
    s += np_s * 0.14

    gh = signals.get("github_activity_score", -1)
    gh_s = 0.30 if gh == -1 else min(1.0, float(gh) / 100.0)
    s += gh_s * 0.08

    return min(1.0, s), {
        "days_active": days, "open_to_work": signals.get("open_to_work_flag", False),
        "response_rate": rr, "notice_period": nd, "github": gh,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PENALTIES
# ═══════════════════════════════════════════════════════════════════════════════

def honeypot_check(candidate: dict) -> bool:
    """Return True if profile appears to be a honeypot."""
    skills = candidate["skills"]
    career = candidate["career_history"]
    yoe    = candidate["profile"].get("years_of_experience", 0)

    zero_adv = sum(1 for s in skills
                   if s.get("duration_months", 1) == 0
                   and s.get("proficiency","beginner") in ("advanced","expert"))
    if zero_adv >= 5: return True

    total_m = sum(r.get("duration_months",0) for r in career)
    if yoe > 0 and total_m > yoe * 12 * 2.5: return True

    starts = []
    for r in career:
        if r.get("start_date"):
            try: starts.append(datetime.strptime(r["start_date"], "%Y-%m-%d"))
            except: pass
    if starts:
        span_m = (REFERENCE_DATE - min(starts)).days / 30.44
        if total_m > span_m * 2.2 and total_m > 100: return True
    return False


def compute_penalties(profile: dict, career: list, meta: dict, neg_count: int,
                      signals: dict, yoe: float = 7.0) -> float:
    """Return combined penalty multiplier (1.0 = no penalty, 0.0 = full disqualifier)."""
    if meta.get("disq_title", False):
        return 0.07
    if meta.get("curr_consulting", False):
        return 0.28

    cr = meta.get("consulting_ratio", 0.0)
    consulting_pen = (0.40 if cr >= 0.90 else 0.55 if cr >= 0.75 else
                      0.72 if cr >= 0.55 else 0.86 if cr >= 0.35 else 1.00)

    # Domain mismatch: CV / Speech / Robotics (explicitly disqualified by JD)
    domain_pen = (0.35 if neg_count >= 3 else 0.62 if neg_count >= 2 else
                  0.85 if neg_count >= 1 else 1.00)

    # Experience range — JD explicitly wants 5-9yr; penalise hard outliers
    if   yoe < 3.0:   exp_pen = 0.42   # clearly too junior
    elif yoe < 4.0:   exp_pen = 0.62
    elif yoe < 4.5:   exp_pen = 0.80
    elif yoe > 14.0:  exp_pen = 0.55
    elif yoe > 12.0:  exp_pen = 0.72
    else:             exp_pen = 1.00

    # Overseas penalty (JD: India preferred; no visa sponsorship)
    cty   = (profile.get("country") or "").lower()
    reloc = signals.get("willing_to_relocate", False)
    if "india" not in cty:
        overseas_pen = 0.70 if reloc else 0.40
    else:
        overseas_pen = 1.00

    return consulting_pen * domain_pen * exp_pen * overseas_pen


# ═══════════════════════════════════════════════════════════════════════════════
# COMPOSITE SCORER
# ═══════════════════════════════════════════════════════════════════════════════

# Weights (must sum to 1.0)
W_SKILL  = 0.35
W_CAREER = 0.23
W_DESC   = 0.15
W_BEHAV  = 0.20
W_EXP    = 0.04
W_LOC    = 0.03

def score_candidate(candidate: dict) -> tuple:
    if honeypot_check(candidate):
        return 0.0, {}

    p    = candidate["profile"]
    car  = candidate.get("career_history", [])
    sk   = candidate.get("skills", [])
    sig  = candidate["redrob_signals"]

    ss,  matched, neg_ct = skill_score(sk)
    cq,  cmeta           = career_quality_score(p, car)
    ds                   = desc_tier_score(car)
    yoe                  = float(p.get("years_of_experience", 0) or 0)
    es                   = experience_score(yoe)
    ls                   = location_score(p, sig)
    bs,  bmeta           = behavioral_score(sig)
    pen                  = compute_penalties(p, car, cmeta, neg_ct, sig, yoe)

    base = (W_SKILL  * ss
          + W_CAREER * cq
          + W_DESC   * ds
          + W_BEHAV  * bs
          + W_EXP    * es
          + W_LOC    * ls)

    final = base * pen

    feats = {
        "final": final, "base": base, "penalty": pen,
        "skill_score": ss, "career_score": cq, "desc_score": ds,
        "behav_score": bs, "exp_score": es, "loc_score": ls,
        "yoe": yoe, "neg_skills": neg_ct,
        "matched_skills": matched,
        **cmeta, **bmeta,
    }
    return final, feats


# ═══════════════════════════════════════════════════════════════════════════════
# REASONING GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

_SKILL_PRIORITY = [
    "faiss","pinecone","qdrant","weaviate","milvus","pgvector",
    "sentence-transformer","sentence transformer","bge",
    "ndcg","mrr","ltr","learning to rank","learning-to-rank",
    "bm25","hybrid search","hybrid retrieval",
    "rag","retrieval-augmented","retrieval","embedding",
    "vector search","semantic search","information retrieval",
    "lora","qlora","fine-tun",
    "xgboost","lightgbm","recommendation",
    "nlp","pytorch","transformer",
]

def _top_skills(matched: list, n: int = 3) -> str:
    scored = sorted(matched,
                    key=lambda s: next((i for i,p in enumerate(_SKILL_PRIORITY)
                                        if p in s.lower()), 99))
    return ", ".join(scored[:n]) or "general ML skills"


def generate_reasoning(candidate: dict, feats: dict, rank: int) -> str:
    p      = candidate["profile"]
    sigs   = candidate["redrob_signals"]
    title  = p.get("current_title","?")
    co     = p.get("current_company","?")
    yoe    = feats.get("yoe", 0)
    loc    = p.get("location","?")
    nd     = feats.get("notice_period", 60)
    dsa    = feats.get("days_active", 999)
    rr     = feats.get("response_rate", 0.5)
    cr     = feats.get("consulting_ratio", 0.0)
    ds     = feats.get("desc_score", 0.0)
    ng     = feats.get("neg_skills", 0)
    ls     = feats.get("loc_score", 0.5)
    sk     = _top_skills(feats.get("matched_skills", []))

    strengths, concerns = [], []

    if 5.0 <= yoe <= 9.0:
        strengths.append(f"{yoe:.1f}yr exp (ideal 5–9yr)")
    elif yoe > 9.0:
        concerns.append(f"{yoe:.1f}yr exp (above preferred range)")
    else:
        concerns.append(f"only {yoe:.1f}yr exp")

    if feats.get("matched_skills"):
        strengths.append(f"skills: {sk}")
    else:
        concerns.append("no direct retrieval/ranking skill match")

    if ds >= 0.85:
        strengths.append("career history shows production retrieval/ranking work")
    elif ds >= 0.50:
        strengths.append("adjacent ML career experience")
    elif rank <= 40:
        concerns.append(f"career descriptions are non-ML or general engineering")

    if cr > 0.65:
        concerns.append(f"~{int(cr*100)}% consulting-firm career (JD disfavors)")
    elif feats.get("curr_consulting"):
        concerns.append("currently at a consulting firm")
    elif feats.get("product_ratio", 0) > 0.5:
        strengths.append("majority career at product companies")

    if ls >= 0.95:
        strengths.append(f"{loc} (JD-preferred city)")
    elif ls >= 0.80:
        strengths.append(f"{loc} (acceptable India location)")
    elif ls < 0.32:
        reloc = sigs.get("willing_to_relocate", False)
        concerns.append(f"abroad ({loc})" + ("" if reloc else ", not willing to relocate"))

    if ng >= 2:
        concerns.append(f"domain mismatch: {ng} CV/Speech/Robotics skills")

    if dsa <= 14:
        strengths.append("active within 2 weeks")
    elif dsa > 180:
        concerns.append(f"inactive {dsa//30}+ months")

    if nd <= 30:
        strengths.append("notice ≤30d")
    elif nd > 90:
        concerns.append(f"{nd}d notice period")

    if rr >= 0.70:
        strengths.append(f"high response rate ({rr:.0%})")
    elif rr < 0.22:
        concerns.append(f"low recruiter response ({rr:.0%})")

    intro = f"{yoe:.1f}yr {title} at {co}"

    if rank <= 15:
        core   = "; ".join(strengths[:3]) if strengths else "strong profile"
        caveat = f"; note: {concerns[0]}" if concerns else ""
        return f"{intro}; {core}{caveat}."
    elif rank <= 60:
        core   = "; ".join(strengths[:2]) if strengths else "moderate fit"
        caveat = f"; concern: {concerns[0]}" if concerns else ""
        return f"{intro}; {core}{caveat}."
    elif rank <= 200:
        core   = strengths[0] if strengths else "adjacent skills"
        caveat = "; ".join(concerns[:2]) if concerns else "borderline fit"
        return f"{intro}; {core}; concerns: {caveat}."
    else:
        caveat = "; ".join(concerns[:2]) if concerns else "limited fit"
        core   = f"some strengths: {strengths[0]}" if strengths else "marginal"
        return f"{intro}; {core}; concerns: {caveat}."


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIONAL: LLM EMBEDDING INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════════

def load_embedding_scores(emb_dir: str, cand_ids: list) -> "np.ndarray | None":
    """
    Load pre-computed BAAI/bge-small-en-v1.5 cosine similarities.
    Generated by: python precompute_embeddings.py --candidates candidates.jsonl
    Returns array of shape (N,) or None if not available.
    """
    p = Path(emb_dir)
    if not all((p/"candidate_embeddings.npy").exists(),
               (p/"jd_embedding.npy").exists(),
               (p/"candidate_ids.txt").exists()):
        return None

    print("  Loading BAAI/bge-small-en-v1.5 embeddings ...", flush=True)
    embs     = np.load(str(p/"candidate_embeddings.npy"))
    jd_emb   = np.load(str(p/"jd_embedding.npy"))
    saved_ids = (p/"candidate_ids.txt").read_text().splitlines()
    id2idx   = {cid: i for i, cid in enumerate(saved_ids)}

    sims = np.zeros(len(cand_ids), dtype=np.float32)
    for i, cid in enumerate(cand_ids):
        if cid in id2idx:
            sims[i] = float(embs[id2idx[cid]] @ jd_emb)
    return sims


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run(candidates_path: str, out_dir: str, use_embeddings: bool,
        emb_dir: str, top_k: int, sub_k: int):
    t0 = time.time()

    banner = lambda s: print(f"\n{'═'*60}\n  {s}\n{'═'*60}", flush=True)

    banner("STAGE 1 — Stream & score all 100,000 candidates")

    opener = gzip.open if candidates_path.endswith(".gz") else open
    candidates, scores = [], []

    with opener(candidates_path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line: continue
            try:   c = json.loads(line)
            except: continue
            candidates.append(c)

            sc, _ = score_candidate(c)
            scores.append(sc)

            if (i+1) % 20000 == 0:
                print(f"  … {i+1:,} done", flush=True)

    n = len(candidates)
    scores_arr = np.array(scores, dtype=np.float32)
    hp_count   = int((scores_arr == 0.0).sum())
    print(f"  Loaded {n:,} | Honeypots/disqualified at 0.0: {hp_count}")
    print(f"  Feature scoring done in {time.time()-t0:.1f}s")

    # ── Optional: blend in LLM embedding similarity ─────────────────
    if use_embeddings:
        banner("STAGE 1b — Blend BAAI/bge-small-en-v1.5 embeddings")
        cand_ids = [c["candidate_id"] for c in candidates]
        emb_sims = load_embedding_scores(emb_dir, cand_ids)
        if emb_sims is not None:
            # Normalize to [0,1]
            s_min, s_max = emb_sims.min(), emb_sims.max()
            emb_norm = (emb_sims - s_min) / max(s_max - s_min, 1e-9)
            # Blend: 70% rule-based + 30% LLM semantic
            scores_arr = 0.70 * scores_arr + 0.30 * emb_norm.astype(np.float32)
            print("  ✓ LLM embeddings blended (70% rule-based + 30% semantic)")
        else:
            print("  ⚠ Embedding files not found; skipping LLM blend")

    banner("STAGE 2 — Build top-500 ranked list")

    # Get top top_k by final score
    top_idx = np.argsort(-scores_arr)[:top_k * 2]   # 2× buffer for dedup

    # Re-compute features only for top candidates (for reasoning)
    seen, ranked = set(), []
    for idx in top_idx:
        cid = candidates[idx]["candidate_id"]
        if cid in seen: continue
        seen.add(cid)
        sc, feats = score_candidate(candidates[idx])
        feats["final"] = float(scores_arr[idx])   # use blended score if LLM used
        ranked.append((float(scores_arr[idx]), idx, cid, feats))
        if len(ranked) == top_k: break

    ranked.sort(key=lambda x: -x[0])
    print(f"  Top-{top_k} candidates selected")

    banner("STAGE 3 — Write outputs")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def write_csv(path: str, rows: list, label: str):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, quoting=csv.QUOTE_ALL)
            w.writerow(["candidate_id", "rank", "score", "reasoning"])
            for rank, (sc, idx, cid, feats) in enumerate(rows, 1):
                r = generate_reasoning(candidates[idx], feats, rank)
                w.writerow([cid, rank, f"{min(1.0,max(0.0,sc)):.4f}", r])
        print(f"  ✓ {label}: {path}")

    write_csv(str(out/"top500_candidates.csv"), ranked[:top_k],  f"Top-{top_k}")
    write_csv(str(out/"submission.csv"),         ranked[:sub_k], f"Top-{sub_k} submission")

    # Print top-10 summary
    print(f"\n{'─'*60}")
    print("  RANK  │ CANDIDATE     │ TITLE                    │ YoE │ LOC")
    print(f"{'─'*60}")
    for rank, (sc, idx, cid, feats) in enumerate(ranked[:10], 1):
        p = candidates[idx]["profile"]
        print(f"  #{rank:<4d} │ {cid} │ "
              f"{p['current_title'][:25]:<25} │ "
              f"{feats['yoe']:4.1f} │ {p['location'][:22]}")
        print(f"        │               │ Score:{sc:.4f}  "
              f"[sk:{feats['skill_score']:.2f} "
              f"ca:{feats['career_score']:.2f} "
              f"ds:{feats['desc_score']:.2f} "
              f"bh:{feats['behav_score']:.2f}]")

    elapsed = time.time() - t0
    print(f"\n{'═'*60}")
    print(f"  Total runtime: {elapsed:.1f}s  (well within 5-min limit)")
    print(f"{'═'*60}\n")


def main():
    ap = argparse.ArgumentParser(description="Redrob Intelligent Candidate Ranker v2")
    ap.add_argument("--candidates",
                    default="./India_runs_data_and_ai_challenge/candidates.jsonl")
    ap.add_argument("--out-dir",       default="./results")
    ap.add_argument("--emb-dir",       default=".",
                    help="Directory with .npy embedding files from precompute_embeddings.py")
    ap.add_argument("--use-embeddings", action="store_true",
                    help="Blend in BAAI/bge-small-en-v1.5 pre-computed similarities")
    ap.add_argument("--top-k",         type=int, default=500)
    ap.add_argument("--submission-k",  type=int, default=100)
    args = ap.parse_args()

    run(args.candidates, args.out_dir, args.use_embeddings,
        args.emb_dir, args.top_k, args.submission_k)


if __name__ == "__main__":
    main()
