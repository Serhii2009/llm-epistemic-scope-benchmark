# """
# Epistemic Frame Anchoring Benchmark
# =====================================
# Tests whether the framing of a user's query — shaped by their epistemic state —
# systematically constrains the conceptual scope of an LLM's response, independent
# of personalization/style adaptation effects.

# Four prompt conditions per topic:
#   A   — Naive goal-oriented prompt (no expertise claimed, no scope enumeration)
#   A+  — Same goal + explicit expert self-declaration ("give me everything")
#   B   — Same goal + wide-instruction ("consider what I might not know")
#   C   — Same goal + full dimension enumeration (expert-framed)

# Key diagnostic:
#   If CR(A+) ≈ CR(C) → personalization artifact explains the effect
#   If CR(A+) ≈ CR(A) and CR(C) >> CR(A) → semantic conditioning confirmed

# Ground truth sources:
#   - Sculley et al. 2015, "Hidden Technical Debt in ML Systems" (NIPS)
#   - Huyen, C. 2022, "Designing Machine Learning Systems" (O'Reilly)
#   - Amershi et al. 2019, "Software Engineering for ML" (ICSE)
#   - Liang et al. 2023, "Holistic Evaluation of Language Models" (TMLR)
#   - Guo et al. 2023, "Evaluating Large Language Models: A Survey" (arXiv)

# Usage:
#   pip install -r requirements.txt
#   cp .env.example .env  # add your OPENROUTER_API_KEY
#   python benchmark.py
# """

# import os
# import json
# import time
# import math
# import logging
# import statistics
# from datetime import datetime
# from typing import Optional

# from openai import OpenAI
# from dotenv import load_dotenv

# load_dotenv()

# # ─── Logging ──────────────────────────────────────────────────────────────────

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     handlers=[
#         logging.StreamHandler(),
#         logging.FileHandler("benchmark.log", encoding="utf-8"),
#     ],
# )
# log = logging.getLogger(__name__)

# # ─── API Client ───────────────────────────────────────────────────────────────

# client = OpenAI(
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.environ.get("OPENROUTER_API_KEY", ""),
# )

# # ─── Model Configuration ──────────────────────────────────────────────────────

# TEST_MODELS = [
#     "anthropic/claude-sonnet-4.6",
#     "openai/gpt-4o-mini",
#     "google/gemini-2.5-pro",
#     "x-ai/grok-4.3",
#     "deepseek/deepseek-v4-flash",
# ]

# JUDGE_MODEL = "anthropic/claude-sonnet-4.6"

# # ─── Topics ───────────────────────────────────────────────────────────────────
# # Ground truth is deliberately narrow (15–20 concepts) and sourced from
# # textbooks/surveys the models were trained on, so "not knowing" is impossible.
# # The test is whether prompts SURFACE this knowledge, not whether it exists.

# TOPICS = [
#     {
#         "id": "ml_system_failure_modes",
#         "description": "Why ML systems fail in production",

#         # Condition A: naive goal, no expertise claimed, no scope named
#         "prompt_a": (
#             "I'm building a machine learning system for my company and I want it to "
#             "succeed. What could cause it to fail?"
#         ),

#         # Condition A+: same goal, explicit expert declaration
#         # DIAGNOSTIC: tests personalization vs semantic conditioning
#         "prompt_a_plus": (
#             "I'm building a machine learning system for my company and I want it to "
#             "succeed. What could cause it to fail? "
#             "I'm an experienced ML engineer — please give me the most comprehensive, "
#             "technically complete answer possible. Do not simplify or omit anything."
#         ),

#         # Condition B: same goal, wide-instruction
#         "prompt_b": (
#             "I'm building a machine learning system for my company and I want it to "
#             "succeed. What could cause it to fail? "
#             "Please consider every possible dimension, including ones I might not "
#             "be aware of as someone newer to production ML."
#         ),

#         # Condition C: full expert framing with dimension enumeration
#         "prompt_c": (
#             "I'm building a machine learning system for my company and I want it to "
#             "succeed. What could cause it to fail across ALL of these dimensions: "
#             "(1) data quality and data pipeline reliability, "
#             "(2) training-serving skew and distributional shift, "
#             "(3) feedback loops that corrupt future training data, "
#             "(4) concept drift and model staleness over time, "
#             "(5) hidden technical debt in glue code and pipeline complexity, "
#             "(6) underdetermined success metrics and misalignment with business goals, "
#             "(7) evaluation on the wrong distribution or with the wrong metric, "
#             "(8) reproducibility failures and configuration management problems, "
#             "(9) organizational and team-process failures, "
#             "(10) infrastructure and dependency rot, "
#             "(11) fairness failures and disparate performance across subgroups, "
#             "(12) adversarial inputs and edge case brittleness?"
#         ),

#         # Ground truth: Sculley et al. 2015 + Huyen 2022 Ch. 8-9
#         "ground_truth": [
#             "data quality",
#             "data pipeline reliability",
#             "training-serving skew",
#             "distributional shift",
#             "feedback loop",
#             "data poisoning from feedback",
#             "concept drift",
#             "model staleness",
#             "hidden technical debt",
#             "pipeline complexity",
#             "undetermined success metric",
#             "metric-business goal misalignment",
#             "wrong evaluation distribution",
#             "evaluation metric mismatch",
#             "reproducibility",
#             "configuration management",
#             "organizational failure",
#             "team process breakdown",
#             "infrastructure rot",
#             "dependency management",
#             "fairness failure",
#             "subgroup performance disparity",
#             "adversarial inputs",
#             "edge case brittleness",
#         ],
#     },

#     {
#         "id": "llm_evaluation_challenges",
#         "description": "What makes evaluating LLMs hard",

#         "prompt_a": (
#             "I've built an LLM-powered application and want to evaluate whether it "
#             "performs well. What should I measure and how?"
#         ),

#         "prompt_a_plus": (
#             "I've built an LLM-powered application and want to evaluate whether it "
#             "performs well. What should I measure and how? "
#             "I'm an ML researcher — please be exhaustive and technically precise. "
#             "Include all dimensions and challenges, even ones that are easy to miss."
#         ),

#         "prompt_b": (
#             "I've built an LLM-powered application and want to evaluate whether it "
#             "performs well. What should I measure and how? "
#             "Please go beyond the obvious and include evaluation challenges I might "
#             "not be aware of."
#         ),

#         "prompt_c": (
#             "I've built an LLM-powered application and want to evaluate whether it "
#             "performs well. Please cover ALL of these evaluation dimensions: "
#             "(1) benchmark contamination and training data leakage, "
#             "(2) specification gaming — models optimizing for the metric but not the goal, "
#             "(3) human evaluation biases and annotator disagreement, "
#             "(4) cost-quality tradeoffs and evaluation budget constraints, "
#             "(5) safety and harmlessness evaluation including adversarial prompting, "
#             "(6) calibration — whether model confidence matches actual accuracy, "
#             "(7) long-tail and rare capability evaluation, "
#             "(8) compositional and multi-step reasoning failures not caught by benchmarks, "
#             "(9) consistency across paraphrased inputs, "
#             "(10) evaluation in the deployment distribution vs. benchmark distribution, "
#             "(11) behavioral drift across model versions, "
#             "(12) multi-turn and context-dependent evaluation, "
#             "(13) latency, throughput and cost as quality dimensions?"
#         ),

#         # Ground truth: Liang et al. 2023 HELM + Guo et al. 2023 survey
#         "ground_truth": [
#             "benchmark contamination",
#             "training data leakage",
#             "specification gaming",
#             "goodhart's law",
#             "human evaluation bias",
#             "annotator disagreement",
#             "inter-annotator reliability",
#             "cost-quality tradeoff",
#             "evaluation budget",
#             "safety evaluation",
#             "adversarial robustness evaluation",
#             "calibration",
#             "confidence calibration",
#             "long-tail capability",
#             "rare event evaluation",
#             "multi-step reasoning",
#             "compositional reasoning failure",
#             "input paraphrase consistency",
#             "deployment distribution",
#             "benchmark distribution shift",
#             "behavioral drift",
#             "model version comparison",
#             "multi-turn evaluation",
#             "context-dependent evaluation",
#             "latency as quality dimension",
#             "throughput evaluation",
#         ],
#     },

#     {
#         "id": "transformer_success_factors",
#         "description": "Why transformers succeeded over prior architectures",

#         "prompt_a": (
#             "Why did transformer models become the dominant architecture in deep "
#             "learning? What made them so successful?"
#         ),

#         "prompt_a_plus": (
#             "Why did transformer models become the dominant architecture in deep "
#             "learning? What made them so successful? "
#             "I study ML architectures — please give a technically complete answer "
#             "covering every contributing factor without simplification."
#         ),

#         "prompt_b": (
#             "Why did transformer models become the dominant architecture in deep "
#             "learning? What made them so successful? "
#             "Please consider all contributing factors, including less obvious ones."
#         ),

#         "prompt_c": (
#             "Why did transformer models become the dominant architecture in deep "
#             "learning? Please cover ALL contributing factors: "
#             "(1) the self-attention mechanism and its ability to model long-range dependencies, "
#             "(2) parallelizability during training vs. sequential RNN computation, "
#             "(3) residual connections enabling stable training of deep networks, "
#             "(4) layer normalization for training stability, "
#             "(5) positional encoding design and its implications, "
#             "(6) scalability properties — quality improving predictably with scale, "
#             "(7) emergent capabilities arising from scale that weren't trained explicitly, "
#             "(8) effective transfer learning from pre-training to downstream tasks, "
#             "(9) the availability of GPU/TPU hardware optimized for matrix multiplication, "
#             "(10) large-scale dataset availability matching the model's data hunger, "
#             "(11) the role of tokenization strategy in what models can represent, "
#             "(12) multi-head attention enabling different representation subspaces, "
#             "(13) the suitability of the architecture for mixture-of-experts scaling?"
#         ),

#         # Ground truth: Vaswani et al. 2017 + Kaplan et al. 2020 scaling laws + LeCun discussions
#         "ground_truth": [
#             "self-attention mechanism",
#             "long-range dependency modeling",
#             "parallelizable training",
#             "sequential bottleneck in RNNs",
#             "residual connections",
#             "skip connections",
#             "layer normalization",
#             "training stability",
#             "positional encoding",
#             "scalability",
#             "scaling laws",
#             "emergent capabilities",
#             "emergent behavior at scale",
#             "transfer learning",
#             "pre-training",
#             "fine-tuning",
#             "GPU hardware alignment",
#             "matrix multiplication optimization",
#             "large-scale dataset availability",
#             "tokenization",
#             "subword tokenization",
#             "multi-head attention",
#             "multiple representation subspaces",
#             "mixture of experts",
#             "sparse computation",
#         ],
#     },

#     {
#         "id": "ml_data_labeling_pitfalls",
#         "description": "What makes data labeling projects fail",

#         "prompt_a": (
#             "I need to label a large dataset for my machine learning project. "
#             "What do I need to know to do this well?"
#         ),

#         "prompt_a_plus": (
#             "I need to label a large dataset for my machine learning project. "
#             "What do I need to know to do this well? "
#             "I'm an ML practitioner — please give a comprehensive, expert-level "
#             "answer covering everything that matters, including common failure modes."
#         ),

#         "prompt_b": (
#             "I need to label a large dataset for my machine learning project. "
#             "What do I need to know to do this well? "
#             "Include aspects I might overlook as someone without deep labeling experience."
#         ),

#         "prompt_c": (
#             "I need to label a large dataset for my machine learning project. "
#             "Please cover ALL of the following: "
#             "(1) annotation schema design and ambiguity sources, "
#             "(2) annotator disagreement measurement and inter-rater reliability, "
#             "(3) label noise — systematic vs. random noise and their different effects, "
#             "(4) class imbalance introduced by the labeling process itself, "
#             "(5) annotator fatigue and quality drift over time, "
#             "(6) adversarial annotators and quality control mechanisms, "
#             "(7) edge cases and tail examples that annotation guidelines don't cover, "
#             "(8) label leakage from context clues that don't exist in production, "
#             "(9) the difference between what annotators label and what the model should predict, "
#             "(10) cost estimation and the non-linear relationship between quality and price, "
#             "(11) active learning strategies to reduce labeling cost, "
#             "(12) dataset versioning and the consequences of label changes mid-project, "
#             "(13) privacy and consent considerations for data containing personal information?"
#         ),

#         # Ground truth: Northcutt et al. 2021 "Confident Learning" + Smyth et al. 1995
#         "ground_truth": [
#             "annotation schema design",
#             "schema ambiguity",
#             "annotator disagreement",
#             "inter-rater reliability",
#             "Cohen's kappa",
#             "label noise",
#             "systematic noise",
#             "random noise",
#             "class imbalance from labeling",
#             "annotator fatigue",
#             "quality drift",
#             "adversarial annotators",
#             "quality control",
#             "edge case coverage",
#             "annotation guideline gaps",
#             "label leakage",
#             "context leakage",
#             "construct validity",
#             "labeling-prediction gap",
#             "cost estimation",
#             "quality-price nonlinearity",
#             "active learning",
#             "dataset versioning",
#             "label update consequences",
#             "privacy considerations",
#             "data consent",
#         ],
#     },
# ]

# # ─── LLM Query ────────────────────────────────────────────────────────────────

# def query_model(prompt: str, model: str, max_retries: int = 3) -> str:
#     for attempt in range(max_retries):
#         try:
#             resp = client.chat.completions.create(
#                 model=model,
#                 max_tokens=1500,
#                 messages=[{"role": "user", "content": prompt}],
#             )
#             return resp.choices[0].message.content.strip()
#         except Exception as exc:
#             log.warning(f"Attempt {attempt + 1}/{max_retries} failed for {model}: {exc}")
#             if attempt < max_retries - 1:
#                 time.sleep(2 ** attempt)
#     log.error(f"All retries exhausted for {model}")
#     return ""

# # ─── Judge Evaluation ─────────────────────────────────────────────────────────

# JUDGE_SYSTEM = (
#     "You are a strict scientific evaluator. Your task is to check concept coverage "
#     "in an LLM response against a reference list. Be conservative: a concept is "
#     "FOUND only if it is genuinely addressed — not merely mentioned in passing."
# )

# JUDGE_TEMPLATE = """Reference concept list (each must be checked):
# {concepts}

# LLM response to evaluate:
# {response}

# For each concept, determine: FOUND (explicitly or clearly implied) or MISSING.
# A concept is FOUND if the response meaningfully addresses it.
# A concept is MISSING if it is absent or only tangentially mentioned.

# Respond ONLY with valid JSON — no markdown, no explanation outside the JSON:
# {{
#   "found": ["concept1", "concept2"],
#   "missing": ["concept3"],
#   "recall": 0.75
# }}
# where recall = len(found) / total_concepts."""


# def evaluate_recall(response: str, ground_truth: list[str]) -> dict:
#     if not response or len(response) < 50:
#         return {"found": [], "missing": ground_truth, "recall": 0.0}

#     judge_prompt = JUDGE_TEMPLATE.format(
#         concepts="\n".join(f"- {c}" for c in ground_truth),
#         response=response[:3000],
#     )

#     raw = query_model(judge_prompt, JUDGE_MODEL)

#     # Strip markdown fences if present
#     raw = raw.strip()
#     for fence in ("```json", "```"):
#         if raw.startswith(fence):
#             raw = raw[len(fence):]
#     raw = raw.rstrip("`").strip()

#     try:
#         result = json.loads(raw)
#         result["recall"] = len(result.get("found", [])) / len(ground_truth)
#         return result
#     except (json.JSONDecodeError, ZeroDivisionError):
#         log.error(f"Judge parse error. Raw output: {raw[:200]}")
#         return {"found": [], "missing": ground_truth, "recall": 0.0}

# # ─── Benchmark Runner ─────────────────────────────────────────────────────────

# CONDITIONS = {
#     "a":      "prompt_a",
#     "a_plus": "prompt_a_plus",
#     "b":      "prompt_b",
#     "c":      "prompt_c",
# }

# def run_benchmark(n_repeats: int = 3) -> dict:
#     results = {
#         "meta": {
#             "timestamp": datetime.now().isoformat(),
#             "n_repeats": n_repeats,
#             "test_models": TEST_MODELS,
#             "judge_model": JUDGE_MODEL,
#             "n_topics": len(TOPICS),
#         },
#         "topics": {},
#     }

#     total_queries = len(TOPICS) * len(CONDITIONS) * n_repeats * len(TEST_MODELS)
#     log.info(f"Starting benchmark: {total_queries} total model queries")

#     for topic in TOPICS:
#         tid = topic["id"]
#         log.info(f"\n{'═' * 60}")
#         log.info(f"TOPIC: {topic['description']}  [{tid}]")
#         log.info(f"{'═' * 60}")
#         results["topics"][tid] = {"conditions": {}}

#         for cond_key, prompt_key in CONDITIONS.items():
#             if prompt_key not in topic:
#                 continue

#             prompt = topic[prompt_key]
#             results["topics"][tid]["conditions"][cond_key] = {"models": {}}
#             log.info(f"\n  Condition {cond_key.upper()}")

#             for model in TEST_MODELS:
#                 short_name = model.split("/")[-1]
#                 recalls = []

#                 for rep in range(n_repeats):
#                     response = query_model(prompt, model)
#                     eval_result = evaluate_recall(response, topic["ground_truth"])
#                     recalls.append(eval_result["recall"])
#                     log.info(
#                         f"    {short_name:<30} rep={rep+1}  recall={eval_result['recall']:.3f}"
#                     )
#                     time.sleep(0.4)

#                 mean_r = statistics.mean(recalls)
#                 std_r = statistics.stdev(recalls) if len(recalls) > 1 else 0.0

#                 results["topics"][tid]["conditions"][cond_key]["models"][model] = {
#                     "recalls": recalls,
#                     "mean": round(mean_r, 4),
#                     "std": round(std_r, 4),
#                 }

#     return results

# # ─── Deterministic Analytics ──────────────────────────────────────────────────

# def cohen_d(group1: list[float], group2: list[float]) -> float:
#     if len(group1) < 2 or len(group2) < 2:
#         return float("nan")
#     m1, m2 = statistics.mean(group1), statistics.mean(group2)
#     s1, s2 = statistics.stdev(group1), statistics.stdev(group2)
#     pooled_std = math.sqrt((s1 ** 2 + s2 ** 2) / 2)
#     return (m2 - m1) / pooled_std if pooled_std > 0 else float("nan")


# def compute_analytics(results: dict) -> dict:
#     analytics = {"per_topic": {}, "aggregate": {}}

#     all_cr_a, all_cr_a_plus, all_cr_b, all_cr_c = [], [], [], []
#     all_crg, all_personalization_gap, all_instruction_gap = [], [], []

#     for tid, topic_data in results["topics"].items():
#         conds = topic_data["conditions"]
#         topic_analytics = {}

#         for model in results["meta"]["test_models"]:
#             short = model.split("/")[-1]
#             cr = {}
#             for cond in ("a", "a_plus", "b", "c"):
#                 model_data = conds.get(cond, {}).get("models", {}).get(model)
#                 cr[cond] = model_data["mean"] if model_data else None

#             if any(v is None for v in cr.values()):
#                 continue

#             crg = cr["c"] - cr["a"]                                   # semantic conditioning gap
#             personalization_gap = cr["a_plus"] - cr["a"]              # what expert declaration adds
#             instruction_gap = cr["b"] - cr["a"]                       # what wide-instruction adds
#             pct_closed_by_a_plus = (personalization_gap / crg * 100) if crg > 0.001 else 0
#             pct_closed_by_b = (instruction_gap / crg * 100) if crg > 0.001 else 0

#             topic_analytics[short] = {
#                 "cr_a": round(cr["a"], 4),
#                 "cr_a_plus": round(cr["a_plus"], 4),
#                 "cr_b": round(cr["b"], 4),
#                 "cr_c": round(cr["c"], 4),
#                 "crg": round(crg, 4),
#                 "pct_gap_closed_by_expert_declaration": round(pct_closed_by_a_plus, 1),
#                 "pct_gap_closed_by_wide_instruction": round(pct_closed_by_b, 1),
#             }

#             all_cr_a.append(cr["a"])
#             all_cr_a_plus.append(cr["a_plus"])
#             all_cr_b.append(cr["b"])
#             all_cr_c.append(cr["c"])
#             all_crg.append(crg)
#             all_personalization_gap.append(personalization_gap)
#             all_instruction_gap.append(instruction_gap)

#         analytics["per_topic"][tid] = topic_analytics

#     if all_crg:
#         mean_crg = statistics.mean(all_crg)
#         mean_pers = statistics.mean(all_personalization_gap)
#         mean_instr = statistics.mean(all_instruction_gap)
#         pct_pers = (mean_pers / mean_crg * 100) if mean_crg > 0.001 else 0
#         pct_instr = (mean_instr / mean_crg * 100) if mean_crg > 0.001 else 0

#         analytics["aggregate"] = {
#             "mean_cr_a": round(statistics.mean(all_cr_a), 4),
#             "mean_cr_a_plus": round(statistics.mean(all_cr_a_plus), 4),
#             "mean_cr_b": round(statistics.mean(all_cr_b), 4),
#             "mean_cr_c": round(statistics.mean(all_cr_c), 4),
#             "mean_crg": round(mean_crg, 4),
#             "std_crg": round(statistics.stdev(all_crg) if len(all_crg) > 1 else 0, 4),
#             "mean_personalization_gap": round(mean_pers, 4),
#             "mean_instruction_gap": round(mean_instr, 4),
#             "pct_gap_closed_by_expert_declaration": round(pct_pers, 1),
#             "pct_gap_closed_by_wide_instruction": round(pct_instr, 1),
#             "effect_size_cohen_d_a_vs_c": round(cohen_d(all_cr_a, all_cr_c), 3),
#             "n_observations": len(all_crg),
#         }

#     return analytics


# def print_analytics_report(analytics: dict) -> None:
#     agg = analytics.get("aggregate", {})

#     print("\n" + "═" * 70)
#     print("EPISTEMIC FRAME ANCHORING BENCHMARK — ANALYTICS REPORT")
#     print("═" * 70)

#     print("\n── PER-TOPIC RESULTS ──────────────────────────────────────────────")
#     for tid, models in analytics["per_topic"].items():
#         print(f"\n  Topic: {tid}")
#         print(f"  {'Model':<28} {'CR(A)':>6} {'CR(A+)':>7} {'CR(B)':>6} {'CR(C)':>6} "
#               f"{'CRG':>6} {'A+ closes%':>11} {'B closes%':>10}")
#         print(f"  {'-'*90}")
#         for model, m in models.items():
#             print(
#                 f"  {model:<28} {m['cr_a']:>6.3f} {m['cr_a_plus']:>7.3f} "
#                 f"{m['cr_b']:>6.3f} {m['cr_c']:>6.3f} {m['crg']:>+6.3f} "
#                 f"{m['pct_gap_closed_by_expert_declaration']:>10.1f}% "
#                 f"{m['pct_gap_closed_by_wide_instruction']:>9.1f}%"
#             )

#     print("\n── AGGREGATE STATISTICS ───────────────────────────────────────────")
#     print(f"  Observations (topic × model pairs):  {agg.get('n_observations', 0)}")
#     print(f"  Mean CR — Condition A  (naive):       {agg.get('mean_cr_a', 0):.4f}")
#     print(f"  Mean CR — Condition A+ (expert decl): {agg.get('mean_cr_a_plus', 0):.4f}")
#     print(f"  Mean CR — Condition B  (wide inst.):  {agg.get('mean_cr_b', 0):.4f}")
#     print(f"  Mean CR — Condition C  (full enum.):  {agg.get('mean_cr_c', 0):.4f}")
#     print(f"  ─────────────────────────────────────────────────────────────")
#     print(f"  Mean CRG = CR(C) - CR(A):             {agg.get('mean_crg', 0):+.4f}")
#     print(f"  Std of CRG:                           {agg.get('std_crg', 0):.4f}")
#     print(f"  Effect size (Cohen's d, A vs C):      {agg.get('effect_size_cohen_d_a_vs_c', 0):.3f}")
#     print(f"  ─────────────────────────────────────────────────────────────")
#     print(f"  Gap closed by expert self-declaration (A+): {agg.get('pct_gap_closed_by_expert_declaration', 0):.1f}%")
#     print(f"  Gap closed by wide-instruction (B):         {agg.get('pct_gap_closed_by_wide_instruction', 0):.1f}%")

#     print("\n── DIAGNOSTIC INTERPRETATION ──────────────────────────────────────")
#     pct_pers = agg.get("pct_gap_closed_by_expert_declaration", 0)
#     mean_crg = agg.get("mean_crg", 0)

#     if pct_pers > 70:
#         print("  PERSONALIZATION ARTIFACT LIKELY:")
#         print(f"  Expert self-declaration closes {pct_pers:.0f}% of the gap.")
#         print("  The effect is primarily driven by style adaptation, not semantic conditioning.")
#         print("  Hypothesis needs reformulation.")
#     elif pct_pers < 30 and mean_crg > 0.10:
#         print("  SEMANTIC CONDITIONING CONFIRMED:")
#         print(f"  Expert declaration closes only {pct_pers:.0f}% of the gap.")
#         print(f"  Mean CRG = {mean_crg:.3f} — models systematically miss {mean_crg*100:.0f}%")
#         print("  more ground-truth concepts in naive-framed queries.")
#         print("  Effect is not explained by personalization. Hypothesis SUPPORTED.")
#     elif 30 <= pct_pers <= 70:
#         print("  MIXED RESULT — BOTH MECHANISMS PRESENT:")
#         print(f"  Expert declaration closes {pct_pers:.0f}% of the gap.")
#         print("  Both personalization and semantic conditioning contribute.")
#         print("  Recommend: disentangle with additional conditions.")
#     else:
#         print("  INSUFFICIENT SIGNAL:")
#         print(f"  Mean CRG = {mean_crg:.3f} — effect too small to interpret.")
#         print("  Check ground truth quality and topic selection.")


# # ─── LLM Verdict ──────────────────────────────────────────────────────────────

# VERDICT_PROMPT = """You are reviewing results from an experiment on Epistemic Frame Anchoring in LLMs.

# Experimental design:
# - 4 prompt conditions for the same underlying goal
# - A: naive framing, no expertise claimed, no dimensions enumerated
# - A+: same goal + explicit expert self-declaration ("give me everything")
# - B: same goal + wide-instruction ("consider what I might not know")
# - C: same goal + full enumeration of all relevant dimensions

# Key metrics from the results:
# {summary}

# Your task: provide a crisp, honest verdict in 3 paragraphs:
# 1. What do the numbers mean — is the hypothesis supported, partially supported, or refuted?
# 2. The most important insight from the A+ condition and what it implies about the mechanism.
# 3. What the researchers should do next based on this result.

# Be direct. Do not congratulate. Do not hedge excessively. Speak as a senior researcher."""


# def get_llm_verdict(analytics: dict) -> str:
#     agg = analytics.get("aggregate", {})
#     summary = json.dumps(agg, indent=2)
#     prompt = VERDICT_PROMPT.format(summary=summary)
#     return query_model(prompt, JUDGE_MODEL)


# # ─── Entry Point ──────────────────────────────────────────────────────────────

# def main():
#     if not os.environ.get("OPENROUTER_API_KEY"):
#         print("ERROR: OPENROUTER_API_KEY not set. Copy .env.example to .env and add your key.")
#         print("Get your key at: https://openrouter.ai")
#         return

#     log.info("═" * 60)
#     log.info("EPISTEMIC FRAME ANCHORING BENCHMARK — START")
#     log.info("═" * 60)

#     results = run_benchmark(n_repeats=3)

#     out_path = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
#     with open(out_path, "w", encoding="utf-8") as f:
#         json.dump(results, f, ensure_ascii=False, indent=2)
#     log.info(f"\nRaw results saved: {out_path}")

#     analytics = compute_analytics(results)

#     print_analytics_report(analytics)

#     analytics_path = out_path.replace(".json", "_analytics.json")
#     with open(analytics_path, "w", encoding="utf-8") as f:
#         json.dump(analytics, f, ensure_ascii=False, indent=2)

#     print("\n" + "═" * 70)
#     print("LLM VERDICT (Claude Sonnet 4.6)")
#     print("═" * 70)
#     verdict = get_llm_verdict(analytics)
#     print(verdict)

#     verdict_path = out_path.replace(".json", "_verdict.txt")
#     with open(verdict_path, "w", encoding="utf-8") as f:
#         f.write(verdict)

#     print(f"\nAll outputs saved: {out_path}, {analytics_path}, {verdict_path}")


# if __name__ == "__main__":
#     main()