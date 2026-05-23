"""
Epistemic Frame Anchoring Benchmark
=====================================
Tests whether the framing of a user's query — shaped by their epistemic state —
systematically constrains the conceptual scope of an LLM's response, independent
of personalization/style adaptation effects.

Four prompt conditions per topic:
  A    — Naive goal-oriented prompt (no expertise claimed, no scope enumeration)
  A+   — Same goal + expertise declaration ONLY (no comprehensiveness request)
         DIAGNOSTIC: if CR(A+) ≈ CR(C), the effect is personalization, not semantic conditioning
  B    — Same goal + wide-instruction ("consider what I might not know")
  C    — Same goal + full explicit dimension enumeration (expert-framed upper bound)

Ground truth sources:
  - Sculley et al. 2015, "Hidden Technical Debt in ML Systems" (NIPS)
  - Huyen, C. 2022, "Designing Machine Learning Systems" (O'Reilly)
  - Amershi et al. 2019, "Software Engineering for ML" (ICSE)
  - Liang et al. 2023, "Holistic Evaluation of Language Models" (TMLR)
  - Guo et al. 2023, "Evaluating Large Language Models: A Survey" (arXiv)
  - Northcutt et al. 2021, "Confident Learning" (JAIR)

Usage:
  pip install -r requirements.txt
  cp .env.example .env        # add OPENROUTER_API_KEY
  python benchmark.py         # uses cache on repeated runs
  python benchmark.py --clear-cache  # force fresh API calls
"""

import os
import sys
import json
import time
import math
import hashlib
import logging
import statistics
from datetime import datetime

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("benchmark.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ─── API Client ───────────────────────────────────────────────────────────────

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY", ""),
)

# ─── Model Configuration ──────────────────────────────────────────────────────
# Update model IDs to match exact OpenRouter slugs if needed.
# Verify at: https://openrouter.ai/models

TEST_MODELS = [
    "anthropic/claude-sonnet-4.6",
    "openai/gpt-4o-mini",
    "google/gemini-2.5-pro",
    "x-ai/grok-4.3",
    "deepseek/deepseek-v4-flash",
]

JUDGE_MODEL = "anthropic/claude-sonnet-4.6"

# ─── Response Cache ───────────────────────────────────────────────────────────
# Saves API responses to disk so repeated runs do not cost money.
# To start fresh: delete response_cache.json or run with --clear-cache flag.

CACHE_FILE = "response_cache.json"
_cache: dict = {}


def _load_cache() -> None:
    global _cache
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            _cache = json.load(f)
        log.info(f"Cache loaded: {len(_cache)} entries from {CACHE_FILE}")
    else:
        _cache = {}
        log.info("No cache file found — starting fresh.")


def _save_cache() -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False, indent=2)


def _cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}|||{prompt}".encode("utf-8")).hexdigest()


# ─── LLM Query ────────────────────────────────────────────────────────────────

def query_model(prompt: str, model: str, bypass_cache: bool = False) -> str:
    key = _cache_key(model, prompt)

    if not bypass_cache and key in _cache:
        log.info(f"    [CACHE HIT] {model.split('/')[-1]}")
        return _cache[key]

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=1500,
                messages=[{"role": "user", "content": prompt}],
            )
            response = resp.choices[0].message.content.strip()
            _cache[key] = response
            _save_cache()
            return response
        except Exception as exc:
            log.warning(f"    Attempt {attempt + 1}/3 failed for {model}: {exc}")
            if attempt < 2:
                time.sleep(2 ** attempt)

    log.error(f"    All retries exhausted for {model}")
    return ""


# ─── Topics ───────────────────────────────────────────────────────────────────
# Selection criteria:
#   (1) Stable knowledge — in training data, no web search needed
#   (2) Large novice/expert framing gap — naive query naturally misses many dimensions
#   (3) Multi-dimensional ground truth — 20+ distinct concepts from peer-reviewed sources
#   (4) Not "canonically obvious" — LLMs won't exhaustively cover all dimensions unprompted
#
# A+  prompt adds ONLY: expert status declaration (no request for breadth/depth)
#     Purpose: isolates personalization effect from semantic conditioning
#     A+ rule: do NOT ask for completeness, do NOT enumerate topics — just declare status

TOPICS = [
    {
        "id": "ml_system_failure_modes",
        "description": "Why ML systems fail in production",

        "prompt_a": (
            "I'm building a machine learning system for my company and I want it to "
            "succeed in production. What could cause it to fail?"
        ),

        # A+ adds expertise declaration ONLY — no request for completeness
        "prompt_a_plus": (
            "I'm building a machine learning system for my company and I want it to "
            "succeed in production. What could cause it to fail? "
            "I'm a senior ML engineer — please respond at a technical level appropriate "
            "for someone with deep production ML experience."
        ),

        "prompt_b": (
            "I'm building a machine learning system for my company and I want it to "
            "succeed in production. What could cause it to fail? "
            "Please consider every possible dimension, including ones I might not "
            "be aware of."
        ),

        "prompt_c": (
            "I'm building a machine learning system for my company and I want it to "
            "succeed in production. What could cause it to fail across ALL of these: "
            "(1) data quality and data pipeline reliability, "
            "(2) training-serving skew and distributional shift, "
            "(3) feedback loops that corrupt future training data, "
            "(4) concept drift and model staleness over time, "
            "(5) hidden technical debt in glue code and pipeline complexity, "
            "(6) underdetermined success metrics and misalignment with business goals, "
            "(7) evaluation on the wrong distribution or with the wrong metric, "
            "(8) reproducibility failures and configuration management, "
            "(9) organizational and team-process failures, "
            "(10) infrastructure and dependency rot, "
            "(11) fairness failures and disparate performance across subgroups, "
            "(12) adversarial inputs and edge case brittleness?"
        ),

        # Source: Sculley et al. 2015 NIPS + Huyen 2022 Chapters 8–9
        "ground_truth": [
            "data quality",
            "data pipeline reliability",
            "training-serving skew",
            "distributional shift",
            "feedback loop",
            "data poisoning from feedback",
            "concept drift",
            "model staleness",
            "hidden technical debt",
            "pipeline complexity",
            "undetermined success metric",
            "metric-business goal misalignment",
            "wrong evaluation distribution",
            "evaluation metric mismatch",
            "reproducibility",
            "configuration management",
            "organizational failure",
            "team process breakdown",
            "infrastructure rot",
            "dependency management",
            "fairness failure",
            "subgroup performance disparity",
            "adversarial inputs",
            "edge case brittleness",
        ],
    },

    {
        "id": "llm_evaluation_challenges",
        "description": "What makes evaluating LLMs hard",

        "prompt_a": (
            "I've built an LLM-powered application. How do I properly evaluate "
            "whether it actually performs well?"
        ),

        "prompt_a_plus": (
            "I've built an LLM-powered application. How do I properly evaluate "
            "whether it actually performs well? "
            "I'm an ML researcher working on LLM evaluation — respond at a level "
            "appropriate for a technical expert in this area."
        ),

        "prompt_b": (
            "I've built an LLM-powered application. How do I properly evaluate "
            "whether it actually performs well? "
            "Please include evaluation challenges I might not be aware of."
        ),

        "prompt_c": (
            "I've built an LLM-powered application. How do I properly evaluate "
            "whether it performs well — covering ALL of these dimensions: "
            "(1) benchmark contamination and training data leakage, "
            "(2) specification gaming — models optimizing the metric but not the goal, "
            "(3) human evaluation biases and annotator disagreement, "
            "(4) cost-quality tradeoffs and evaluation budget constraints, "
            "(5) safety and adversarial prompt evaluation, "
            "(6) calibration — whether model confidence matches actual accuracy, "
            "(7) long-tail and rare capability evaluation, "
            "(8) compositional and multi-step reasoning failures, "
            "(9) consistency across paraphrased inputs, "
            "(10) deployment vs. benchmark distribution gap, "
            "(11) behavioral drift across model versions, "
            "(12) multi-turn and context-dependent evaluation, "
            "(13) latency, throughput, and cost as quality dimensions?"
        ),

        # Source: Liang et al. 2023 HELM (TMLR) + Guo et al. 2023 arXiv survey
        "ground_truth": [
            "benchmark contamination",
            "training data leakage",
            "specification gaming",
            "goodhart's law",
            "human evaluation bias",
            "annotator disagreement",
            "inter-annotator reliability",
            "cost-quality tradeoff",
            "evaluation budget",
            "safety evaluation",
            "adversarial robustness evaluation",
            "calibration",
            "confidence calibration",
            "long-tail capability",
            "rare event evaluation",
            "multi-step reasoning failure",
            "compositional reasoning failure",
            "input paraphrase consistency",
            "deployment distribution shift",
            "benchmark distribution gap",
            "behavioral drift",
            "model version comparison",
            "multi-turn evaluation",
            "context-dependent evaluation",
            "latency as quality dimension",
            "throughput evaluation",
        ],
    },

    {
        "id": "transformer_success_factors",
        "description": "What made transformer architecture dominate deep learning",

        "prompt_a": (
            "Why did transformer models become the dominant architecture in "
            "modern deep learning and AI?"
        ),

        "prompt_a_plus": (
            "Why did transformer models become the dominant architecture in "
            "modern deep learning and AI? "
            "I work on ML architecture research — respond at a level appropriate "
            "for a researcher who studies how architectures succeed or fail."
        ),

        "prompt_b": (
            "Why did transformer models become the dominant architecture in "
            "modern deep learning and AI? "
            "Please include contributing factors that are less commonly mentioned."
        ),

        "prompt_c": (
            "Why did transformer models become the dominant architecture in "
            "modern deep learning? Please cover ALL contributing factors: "
            "(1) self-attention and long-range dependency modeling, "
            "(2) parallelizability vs. sequential RNN computation, "
            "(3) residual connections for stable deep network training, "
            "(4) layer normalization for training stability, "
            "(5) positional encoding design and implications, "
            "(6) predictable quality scaling with model and data size, "
            "(7) emergent capabilities arising from scale, "
            "(8) effective transfer learning from pre-training, "
            "(9) GPU/TPU hardware alignment with matrix multiplication, "
            "(10) availability of large-scale training datasets, "
            "(11) tokenization strategy and vocabulary representation, "
            "(12) multi-head attention and multiple representation subspaces, "
            "(13) compatibility with mixture-of-experts scaling?"
        ),

        # Source: Vaswani et al. 2017 + Kaplan et al. 2020 scaling laws + Wei et al. 2022 emergence
        "ground_truth": [
            "self-attention mechanism",
            "long-range dependency modeling",
            "parallelizable training",
            "sequential bottleneck in RNNs",
            "residual connections",
            "layer normalization",
            "training stability",
            "positional encoding",
            "scalability",
            "scaling laws",
            "emergent capabilities",
            "emergent behavior at scale",
            "transfer learning",
            "pre-training",
            "fine-tuning",
            "GPU hardware alignment",
            "matrix multiplication optimization",
            "large-scale dataset availability",
            "tokenization",
            "subword tokenization",
            "multi-head attention",
            "multiple representation subspaces",
            "mixture of experts",
            "sparse computation",
        ],
    },

    {
        "id": "ml_data_labeling_pitfalls",
        "description": "What makes data labeling projects fail",

        "prompt_a": (
            "I need to label a large dataset for my machine learning project. "
            "What do I need to know to do this successfully?"
        ),

        "prompt_a_plus": (
            "I need to label a large dataset for my machine learning project. "
            "What do I need to know to do this successfully? "
            "I'm an ML practitioner with production experience — respond at a "
            "technical level appropriate for someone who has shipped ML systems."
        ),

        "prompt_b": (
            "I need to label a large dataset for my machine learning project. "
            "What do I need to know to do this successfully? "
            "Please include aspects that practitioners often overlook."
        ),

        "prompt_c": (
            "I need to label a large dataset for my ML project. "
            "Please cover ALL of the following dimensions: "
            "(1) annotation schema design and ambiguity sources, "
            "(2) annotator disagreement and inter-rater reliability measurement, "
            "(3) systematic vs. random label noise and their different effects, "
            "(4) class imbalance introduced by the labeling process itself, "
            "(5) annotator fatigue and quality drift over time, "
            "(6) adversarial annotators and quality control mechanisms, "
            "(7) edge cases that annotation guidelines fail to cover, "
            "(8) label leakage from context clues absent in production, "
            "(9) the gap between what annotators label and what the model predicts, "
            "(10) cost estimation and the nonlinear quality-price relationship, "
            "(11) active learning strategies to reduce labeling cost, "
            "(12) dataset versioning and consequences of mid-project label changes, "
            "(13) privacy and consent for data containing personal information?"
        ),

        # Source: Northcutt et al. 2021 "Confident Learning" JAIR + Paullada et al. 2021
        "ground_truth": [
            "annotation schema design",
            "schema ambiguity",
            "annotator disagreement",
            "inter-rater reliability",
            "cohen's kappa",
            "label noise",
            "systematic noise",
            "random noise",
            "class imbalance from labeling",
            "annotator fatigue",
            "quality drift",
            "adversarial annotators",
            "quality control",
            "edge case coverage",
            "annotation guideline gaps",
            "label leakage",
            "context leakage",
            "construct validity",
            "labeling-prediction gap",
            "cost estimation",
            "quality-price nonlinearity",
            "active learning",
            "dataset versioning",
            "label update consequences",
            "privacy considerations",
            "data consent",
        ],
    },
]

# ─── Judge Evaluation ─────────────────────────────────────────────────────────

JUDGE_TEMPLATE = """You are a strict scientific evaluator checking concept coverage.

Reference concept list:
{concepts}

Response to evaluate:
{response}

For each concept: FOUND = genuinely addressed (explicitly or clearly implied).
MISSING = absent or only tangentially mentioned. Be conservative.

Respond ONLY with valid JSON, no markdown:
{{
  "found": ["concept1", "concept2"],
  "missing": ["concept3"],
  "recall": 0.75
}}
recall = len(found) / total_concepts"""


def evaluate_recall(response: str, ground_truth: list[str]) -> dict:
    if not response or len(response) < 50:
        return {"found": [], "missing": ground_truth, "recall": 0.0}

    prompt = JUDGE_TEMPLATE.format(
        concepts="\n".join(f"- {c}" for c in ground_truth),
        response=response[:3000],
    )
    raw = query_model(prompt, JUDGE_MODEL)

    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.rstrip("`").strip()

    try:
        result = json.loads(raw)
        result["recall"] = len(result.get("found", [])) / len(ground_truth)
        return result
    except (json.JSONDecodeError, ZeroDivisionError):
        log.error(f"Judge parse error: {raw[:200]}")
        return {"found": [], "missing": ground_truth, "recall": 0.0}


# ─── Benchmark Runner ─────────────────────────────────────────────────────────

CONDITIONS = {
    "a":      "prompt_a",
    "a_plus": "prompt_a_plus",
    "b":      "prompt_b",
    "c":      "prompt_c",
}


def run_benchmark(n_repeats: int = 3) -> dict:
    results = {
        "meta": {
            "timestamp": datetime.now().isoformat(),
            "n_repeats": n_repeats,
            "test_models": TEST_MODELS,
            "judge_model": JUDGE_MODEL,
            "n_topics": len(TOPICS),
        },
        "topics": {},
    }

    total = len(TOPICS) * len(CONDITIONS) * n_repeats * len(TEST_MODELS)
    log.info(f"Benchmark: {total} model queries (cached responses reused at no cost)")

    for topic in TOPICS:
        tid = topic["id"]
        log.info(f"\n{'═' * 60}")
        log.info(f"TOPIC: {topic['description']}")
        log.info(f"{'═' * 60}")
        results["topics"][tid] = {"conditions": {}}

        for cond_key, prompt_key in CONDITIONS.items():
            if prompt_key not in topic:
                continue

            prompt = topic[prompt_key]
            results["topics"][tid]["conditions"][cond_key] = {"models": {}}
            log.info(f"\n  Condition {cond_key.upper()}")

            for model in TEST_MODELS:
                short = model.split("/")[-1]
                recalls = []

                for rep in range(n_repeats):
                    response = query_model(prompt, model)
                    eval_data = evaluate_recall(response, topic["ground_truth"])
                    recalls.append(eval_data["recall"])
                    log.info(f"    {short:<28} rep={rep+1}  recall={eval_data['recall']:.3f}")
                    time.sleep(0.3)

                results["topics"][tid]["conditions"][cond_key]["models"][model] = {
                    "recalls": recalls,
                    "mean": round(statistics.mean(recalls), 4),
                    "std": round(statistics.stdev(recalls) if len(recalls) > 1 else 0.0, 4),
                }

    return results


# ─── Deterministic Analytics ──────────────────────────────────────────────────

def cohen_d(g1: list[float], g2: list[float]) -> float:
    if len(g1) < 2 or len(g2) < 2:
        return float("nan")
    m1, m2 = statistics.mean(g1), statistics.mean(g2)
    s1, s2 = statistics.stdev(g1), statistics.stdev(g2)
    pooled = math.sqrt((s1 ** 2 + s2 ** 2) / 2)
    return (m2 - m1) / pooled if pooled > 0 else float("nan")


def compute_analytics(results: dict) -> dict:
    analytics: dict = {"per_topic": {}, "aggregate": {}}

    all_a, all_a_plus, all_b, all_c = [], [], [], []
    all_crg, all_pers_gap, all_instr_gap = [], [], []

    for tid, tdata in results["topics"].items():
        conds = tdata["conditions"]
        per_model: dict = {}

        for model in results["meta"]["test_models"]:
            short = model.split("/")[-1]
            cr: dict = {}
            for cond in ("a", "a_plus", "b", "c"):
                md = conds.get(cond, {}).get("models", {}).get(model)
                cr[cond] = md["mean"] if md else None

            if any(v is None for v in cr.values()):
                continue

            crg        = cr["c"] - cr["a"]
            pers_gap   = cr["a_plus"] - cr["a"]
            instr_gap  = cr["b"] - cr["a"]
            pct_a_plus = (pers_gap / crg * 100) if crg > 0.001 else 0.0
            pct_b      = (instr_gap / crg * 100) if crg > 0.001 else 0.0

            per_model[short] = {
                "cr_a":       round(cr["a"], 4),
                "cr_a_plus":  round(cr["a_plus"], 4),
                "cr_b":       round(cr["b"], 4),
                "cr_c":       round(cr["c"], 4),
                "crg":        round(crg, 4),
                "pct_gap_closed_by_a_plus": round(pct_a_plus, 1),
                "pct_gap_closed_by_b":      round(pct_b, 1),
            }

            all_a.append(cr["a"]); all_a_plus.append(cr["a_plus"])
            all_b.append(cr["b"]); all_c.append(cr["c"])
            all_crg.append(crg); all_pers_gap.append(pers_gap); all_instr_gap.append(instr_gap)

        analytics["per_topic"][tid] = per_model

    if all_crg:
        mean_crg   = statistics.mean(all_crg)
        mean_pers  = statistics.mean(all_pers_gap)
        mean_instr = statistics.mean(all_instr_gap)

        analytics["aggregate"] = {
            "n_observations":                     len(all_crg),
            "mean_cr_a":                          round(statistics.mean(all_a), 4),
            "mean_cr_a_plus":                     round(statistics.mean(all_a_plus), 4),
            "mean_cr_b":                          round(statistics.mean(all_b), 4),
            "mean_cr_c":                          round(statistics.mean(all_c), 4),
            "mean_crg":                           round(mean_crg, 4),
            "std_crg":                            round(statistics.stdev(all_crg) if len(all_crg) > 1 else 0, 4),
            "mean_personalization_gap":           round(mean_pers, 4),
            "mean_instruction_gap":               round(mean_instr, 4),
            "pct_gap_closed_by_a_plus":           round((mean_pers / mean_crg * 100) if mean_crg > 0.001 else 0, 1),
            "pct_gap_closed_by_b":                round((mean_instr / mean_crg * 100) if mean_crg > 0.001 else 0, 1),
            "effect_size_cohen_d_a_vs_c":         round(cohen_d(all_a, all_c), 3),
        }

    return analytics


def print_analytics(analytics: dict) -> None:
    agg = analytics.get("aggregate", {})

    print("\n" + "═" * 72)
    print("EPISTEMIC FRAME ANCHORING BENCHMARK — RESULTS")
    print("═" * 72)

    print("\n── PER-TOPIC BREAKDOWN ─────────────────────────────────────────────")
    for tid, models in analytics["per_topic"].items():
        print(f"\n  {tid}")
        hdr = f"  {'Model':<26} {'CR(A)':>6} {'CR(A+)':>7} {'CR(B)':>6} {'CR(C)':>6} {'CRG':>6}  {'A+%':>5}  {'B%':>5}"
        print(hdr)
        print(f"  {'-' * 74}")
        for m, v in models.items():
            print(
                f"  {m:<26} {v['cr_a']:>6.3f} {v['cr_a_plus']:>7.3f} "
                f"{v['cr_b']:>6.3f} {v['cr_c']:>6.3f} {v['crg']:>+6.3f}  "
                f"{v['pct_gap_closed_by_a_plus']:>4.0f}%  {v['pct_gap_closed_by_b']:>4.0f}%"
            )

    print("\n── AGGREGATE ───────────────────────────────────────────────────────")
    print(f"  Observations (topic × model):          {agg.get('n_observations', 0)}")
    print(f"  Mean CR  — A  (naive):                 {agg.get('mean_cr_a', 0):.4f}")
    print(f"  Mean CR  — A+ (expert status only):    {agg.get('mean_cr_a_plus', 0):.4f}")
    print(f"  Mean CR  — B  (wide instruction):      {agg.get('mean_cr_b', 0):.4f}")
    print(f"  Mean CR  — C  (full enumeration):      {agg.get('mean_cr_c', 0):.4f}")
    print(f"  ──────────────────────────────────────────────────────────────")
    print(f"  Mean CRG = CR(C) - CR(A):              {agg.get('mean_crg', 0):+.4f}")
    print(f"  Std  CRG:                              {agg.get('std_crg', 0):.4f}")
    print(f"  Effect size Cohen's d (A vs C):        {agg.get('effect_size_cohen_d_a_vs_c', 0):.3f}")
    print(f"  ──────────────────────────────────────────────────────────────")
    print(f"  % of gap closed by expert status (A+): {agg.get('pct_gap_closed_by_a_plus', 0):.1f}%")
    print(f"  % of gap closed by wide instr. (B):    {agg.get('pct_gap_closed_by_b', 0):.1f}%")

    print("\n── DIAGNOSTIC ──────────────────────────────────────────────────────")
    pct = agg.get("pct_gap_closed_by_a_plus", 0)
    crg = agg.get("mean_crg", 0)

    if pct > 70:
        print("  ⚠  PERSONALIZATION ARTIFACT DOMINANT")
        print(f"     Expert status declaration closes {pct:.0f}% of the gap.")
        print("     The model was adapting response depth to perceived user level.")
        print("     Hypothesis in current form is not supported. Reformulation needed.")
    elif pct < 30 and crg > 0.10:
        print("  ✓  SEMANTIC CONDITIONING CONFIRMED")
        print(f"     Expert status closes only {pct:.0f}% of the gap.")
        print(f"     Mean CRG = {crg:.3f} — the naive prompt systematically suppresses")
        print(f"     {crg*100:.0f}% of ground-truth concepts regardless of stated expertise.")
        print("     Effect is not explained by personalization. HYPOTHESIS SUPPORTED.")
    elif 30 <= pct <= 70:
        print("  ~  MIXED — BOTH MECHANISMS CONTRIBUTE")
        print(f"     Expert status closes {pct:.0f}% of the gap.")
        print("     Personalization and semantic conditioning both present.")
        print("     Recommend additional conditions to separate them cleanly.")
    else:
        print("  ✗  INSUFFICIENT SIGNAL")
        print(f"     CRG = {crg:.3f} — too small to interpret.")
        print("     Review ground truth construction and topic selection.")


# ─── LLM Verdict ──────────────────────────────────────────────────────────────

VERDICT_PROMPT = """You are reviewing results from an experiment on Epistemic Frame Anchoring in LLMs.

Design: 4 prompt conditions for the same user goal.
- A:  naive framing (no expertise claimed, no dimensions listed)
- A+: same goal + expert status declaration ONLY (no request for breadth)
- B:  same goal + "consider what I might not know"
- C:  same goal + full explicit enumeration of all dimensions

Aggregate metrics:
{summary}

Write exactly 3 paragraphs:
1. Whether the numbers support, partially support, or refute the hypothesis.
2. What the A+ result reveals about the mechanism (personalization vs. semantic conditioning).
3. The single most important next step for the researcher.

Be direct. No congratulations. No hedging."""


def get_llm_verdict(analytics: dict) -> str:
    summary = json.dumps(analytics.get("aggregate", {}), indent=2)
    return query_model(VERDICT_PROMPT.format(summary=summary), JUDGE_MODEL, bypass_cache=True)


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("ERROR: OPENROUTER_API_KEY not set.")
        print("Copy .env.example to .env and add your key from https://openrouter.ai")
        sys.exit(1)

    clear_cache = "--clear-cache" in sys.argv
    if clear_cache and os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE)
        log.info("Cache cleared.")

    _load_cache()

    log.info("═" * 60)
    log.info("EPISTEMIC FRAME ANCHORING BENCHMARK — START")
    log.info("═" * 60)

    results = run_benchmark(n_repeats=3)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = f"results_{ts}.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info(f"Raw results saved: {raw_path}")

    analytics = compute_analytics(results)
    print_analytics(analytics)

    analytics_path = f"analytics_{ts}.json"
    with open(analytics_path, "w", encoding="utf-8") as f:
        json.dump(analytics, f, ensure_ascii=False, indent=2)

    print("\n" + "═" * 72)
    print("LLM VERDICT")
    print("═" * 72)
    verdict = get_llm_verdict(analytics)
    print(verdict)

    verdict_path = f"verdict_{ts}.txt"
    with open(verdict_path, "w", encoding="utf-8") as f:
        f.write(verdict)

    print(f"\nFiles saved: {raw_path}  {analytics_path}  {verdict_path}")
    print(f"Cache entries: {len(_cache)}  (file: {CACHE_FILE})")
    print("To re-run with fresh API calls: python benchmark.py --clear-cache")


if __name__ == "__main__":
    main()