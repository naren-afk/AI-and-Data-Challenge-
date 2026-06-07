#!/usr/bin/env python3
"""
validate_submission.py — Checks submission.csv against the official spec.

Runs all checks from the submission_spec.docx:
  ✓ Exactly 100 rows
  ✓ Required columns: candidate_id, rank, score, reasoning
  ✓ Ranks 1–100 present, no duplicates, no gaps
  ✓ Scores in [0.0, 1.0], monotonically non-increasing
  ✓ candidate_id format: CAND_XXXXXXX
  ✓ Reasoning: non-empty string, reasonable length
  ✓ All candidate_ids exist in candidates.jsonl
  ✓ Quality audit: title/location/experience distribution

Usage:
    python validate_submission.py --submission submission.csv \
                                  --candidates candidates.jsonl
"""

import argparse
import collections
import csv
import gzip
import json
import re
import sys
from pathlib import Path


# ─── helpers ────────────────────────────────────────────────────────────────

def err(msg: str, fatal: bool = True):
    print(f"  ✗ {msg}")
    if fatal:
        sys.exit(1)

def ok(msg: str):
    print(f"  ✓ {msg}")

def warn(msg: str):
    print(f"  ⚠ {msg}")


# ─── main validation ─────────────────────────────────────────────────────────

def validate(submission_path: str, candidates_path: str | None):
    print("\n" + "═" * 60)
    print("  Submission Validator — Redrob Hackathon Track 01")
    print("═" * 60 + "\n")

    # ── Load submission ────────────────────────────────────────
    path = Path(submission_path)
    if not path.exists():
        err(f"File not found: {submission_path}")

    with open(submission_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("[ SECTION 1 ] Format Checks")
    print("─" * 40)

    # Required columns
    required_cols = {"candidate_id", "rank", "score", "reasoning"}
    actual_cols   = set(rows[0].keys()) if rows else set()
    missing       = required_cols - actual_cols
    extra         = actual_cols - required_cols
    if missing:
        err(f"Missing columns: {missing}")
    else:
        ok(f"All required columns present: {sorted(required_cols)}")
    if extra:
        warn(f"Extra columns (harmless): {extra}")

    # Row count
    n = len(rows)
    if n != 100:
        err(f"Expected exactly 100 rows, got {n}")
    else:
        ok(f"Row count = 100")

    # Rank integrity
    ranks = [int(r["rank"]) for r in rows]
    if sorted(ranks) != list(range(1, 101)):
        err(f"Ranks must be 1–100 with no gaps or duplicates. Got: {sorted(ranks)[:5]}…")
    else:
        ok("Ranks 1–100 complete, no duplicates, no gaps")

    # Score range
    scores = []
    bad_scores = []
    for r in rows:
        try:
            s = float(r["score"])
            scores.append(s)
            if not (0.0 <= s <= 1.0):
                bad_scores.append((r["rank"], s))
        except ValueError:
            bad_scores.append((r["rank"], r["score"]))
    if bad_scores:
        err(f"Scores outside [0,1]: {bad_scores[:5]}")
    else:
        ok(f"All scores in [0.0, 1.0]  (range: {min(scores):.4f}–{max(scores):.4f})")

    # Monotonic non-increasing
    violations = [(i+1, scores[i], scores[i+1])
                  for i in range(len(scores)-1)
                  if scores[i] < scores[i+1] - 1e-6]
    if violations:
        err(f"Score monotonicity violated at ranks: {[v[0] for v in violations[:5]]}")
    else:
        ok("Scores are monotonically non-increasing (rank 1 ≥ rank 2 ≥ … ≥ rank 100)")

    # candidate_id format
    id_re = re.compile(r"^CAND_\d{7}$")
    bad_ids = [r["candidate_id"] for r in rows if not id_re.match(r["candidate_id"])]
    if bad_ids:
        err(f"Malformed candidate_ids: {bad_ids[:5]}")
    else:
        ok("All candidate_ids match CAND_XXXXXXX format")

    # Duplicate IDs
    id_counts = collections.Counter(r["candidate_id"] for r in rows)
    dupes = {k: v for k, v in id_counts.items() if v > 1}
    if dupes:
        err(f"Duplicate candidate_ids: {dupes}")
    else:
        ok("No duplicate candidate_ids")

    # Reasoning quality
    empty_reasons   = [r["rank"] for r in rows if not r["reasoning"].strip()]
    short_reasons   = [r["rank"] for r in rows
                       if 0 < len(r["reasoning"].strip()) < 20]
    long_reasons    = [r["rank"] for r in rows if len(r["reasoning"]) > 600]
    if empty_reasons:
        err(f"Empty reasoning at ranks: {empty_reasons}")
    elif short_reasons:
        warn(f"Very short reasoning (<20 chars) at ranks: {short_reasons}")
    else:
        ok(f"All reasonings non-empty  "
           f"(avg {sum(len(r['reasoning']) for r in rows)//len(rows)} chars)")
    if long_reasons:
        warn(f"Very long reasoning (>600 chars) at ranks: {long_reasons[:5]}")

    # ── Validate IDs exist in candidates.jsonl ─────────────────
    if candidates_path and Path(candidates_path).exists():
        print("\n[ SECTION 2 ] Candidate ID Cross-Check")
        print("─" * 40)
        submitted_ids = {r["candidate_id"] for r in rows}
        found_ids     = set()
        opener = gzip.open if candidates_path.endswith(".gz") else open
        with opener(candidates_path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    cid = json.loads(line)["candidate_id"]
                    if cid in submitted_ids:
                        found_ids.add(cid)
                except Exception:
                    pass
        missing_ids = submitted_ids - found_ids
        if missing_ids:
            err(f"candidate_ids not found in candidates.jsonl: {missing_ids}")
        else:
            ok(f"All 100 candidate_ids verified in candidates.jsonl")

        # ── Quality audit ──────────────────────────────────────
        print("\n[ SECTION 3 ] Quality Audit")
        print("─" * 40)
        print("  (Informational — not part of official spec checks)\n")

        candidate_data = {}
        opener = gzip.open if candidates_path.endswith(".gz") else open
        with opener(candidates_path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    c = json.loads(line)
                    if c["candidate_id"] in submitted_ids:
                        candidate_data[c["candidate_id"]] = c
                except Exception:
                    pass

        yoe_list, countries, titles, companies = [], [], [], []
        consulting = {"tcs","infosys","wipro","accenture","cognizant","capgemini",
                      "hcl","mphasis","tech mahindra","hexaware","ltimindtree",
                      "persistent","zensar","dxc","mindtree"}
        irrelevant_titles = {"hr manager","marketing manager","accountant",
                             "graphic designer","civil engineer","mechanical engineer",
                             "operations manager","customer support","content writer",
                             "project manager","scrum master","sales executive"}
        disq_count = 0

        for r in rows:
            c = candidate_data.get(r["candidate_id"], {})
            if not c: continue
            p = c["profile"]
            yoe   = p.get("years_of_experience", 0)
            title = p.get("current_title", "").lower()
            co    = p.get("current_company", "").lower()
            cty   = p.get("country", "").lower()
            yoe_list.append(yoe)
            countries.append(cty)
            titles.append(p.get("current_title",""))
            companies.append(p.get("current_company",""))

            # Check for obviously wrong candidates
            if any(t in title for t in irrelevant_titles):
                warn(f"  Rank {r['rank']}: possible irrelevant title — {p['current_title']}")
                disq_count += 1
            if any(f in co for f in consulting):
                warn(f"  Rank {r['rank']}: current company is consulting — {p['current_company']}")
                disq_count += 1

        import statistics
        print(f"  Experience:")
        print(f"    Mean: {statistics.mean(yoe_list):.1f}yr  |  Median: {statistics.median(yoe_list):.1f}yr")
        print(f"    5–9yr (ideal):   {sum(1 for y in yoe_list if 5<=y<=9):3d}/100")
        print(f"    4–5yr:           {sum(1 for y in yoe_list if 4<=y<5):3d}/100")
        print(f"    <4yr (concern):  {sum(1 for y in yoe_list if y<4):3d}/100")
        print(f"    >9yr:            {sum(1 for y in yoe_list if y>9):3d}/100")

        india_count = sum(1 for c in countries if "india" in c)
        print(f"\n  Location:")
        print(f"    India-based:  {india_count:3d}/100")
        print(f"    Overseas:     {100-india_count:3d}/100")

        print(f"\n  Title distribution:")
        for title, cnt in collections.Counter(titles).most_common(8):
            print(f"    {cnt:3d}×  {title}")

        if disq_count == 0:
            ok(f"\n  No obviously disqualifying candidates found")
        else:
            warn(f"  {disq_count} potentially problematic candidates (see warnings above)")

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  VALIDATION COMPLETE — Submission is spec-compliant ✓")
    print("═" * 60 + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission",  default="./results/submission.csv")
    ap.add_argument("--candidates",  default=None,
                    help="Optional: path to candidates.jsonl for ID cross-check")
    args = ap.parse_args()
    validate(args.submission, args.candidates)


if __name__ == "__main__":
    main()
