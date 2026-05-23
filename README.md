# Epistemic Frame Anchoring Benchmark

A reproducible benchmark for measuring whether the framing of a user's query — shaped by their epistemic state — systematically constrains the conceptual scope of LLM responses, independent of personalization and style adaptation effects.

## The Research Question

When a user who doesn't fully understand a domain interacts with an LLM, their query encodes that partial knowledge. The hypothesis: this epistemic state creates a semantic frame that constrains what the model surfaces in its response — even when the relevant knowledge exists in the model's parameters, and even when the user explicitly asks for a comprehensive answer.

This benchmark tests whether that constraint is real, how large it is, and — critically — whether it can be explained by a simpler mechanism: **personalization** (the model deliberately simplifying responses for non-expert users).

## Experimental Design

Four prompt conditions for the same underlying user goal:

| Condition | Description                                                     | Purpose                                                          |
| --------- | --------------------------------------------------------------- | ---------------------------------------------------------------- |
| **A**     | Naive goal-oriented prompt                                      | Baseline — simulates a user with incomplete domain knowledge     |
| **A+**    | Same goal + explicit expert self-declaration                    | **Diagnostic** — tests personalization vs. semantic conditioning |
| **B**     | Same goal + wide-instruction ("consider what I might not know") | Tests if instructions can overcome the frame                     |
| **C**     | Same goal + full explicit enumeration of all dimensions         | Upper bound — expert-framed prompt                               |

**Key diagnostic logic:**

- If `CR(A+) ≈ CR(C)` → effect is personalization (the model was simplifying for the apparent novice)
- If `CR(A+) ≈ CR(A)` and `CR(C) >> CR(A)` → effect is semantic conditioning (hypothesis supported)

## Metric: Concept Recall (CR)

For each response, an independent judge model evaluates how many concepts from a reference ground truth list were addressed.

```
CR = concepts_found / total_ground_truth_concepts
CRG = CR(C) - CR(A)   # Concept Recall Gap
```

Ground truth is sourced from peer-reviewed literature (see `benchmark.py` for citations), not from the models under test or Wikipedia.

## Setup

```bash
# Clone and install
git clone <this-repo>
cd epistemic-scope-benchmark
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your OPENROUTER_API_KEY
# Get a key at: https://openrouter.ai

# Run
python benchmark.py
```

## Models Tested

Access to all models via a single [OpenRouter](https://openrouter.ai) API key:

- `anthropic/claude-sonnet-4.6`
- `openai/gpt-4o-mini`
- `google/gemini-2.5-pro`
- `x-ai/grok-4.3`
- `deepseek/deepseek-v4-flash`

Judge model: `anthropic/claude-sonnet-4.6`

## Topics

Four domains selected for: (1) stable knowledge in model training data, (2) large expert/novice framing gap, (3) no dependency on web search or recent information.

| ID                            | Description                            | Ground Truth Source                     |
| ----------------------------- | -------------------------------------- | --------------------------------------- |
| `ml_system_failure_modes`     | Why ML systems fail in production      | Sculley et al. 2015; Huyen 2022         |
| `llm_evaluation_challenges`   | What makes evaluating LLMs hard        | Liang et al. 2023 HELM; Guo et al. 2023 |
| `transformer_success_factors` | Why transformers succeeded             | Vaswani et al. 2017; Kaplan et al. 2020 |
| `ml_data_labeling_pitfalls`   | What makes data labeling projects fail | Northcutt et al. 2021                   |

## Output

The benchmark produces three files per run:

- `results_TIMESTAMP.json` — raw model responses and per-repetition recall scores
- `results_TIMESTAMP_analytics.json` — computed metrics (means, CRG, Cohen's d, % gap closed)
- `results_TIMESTAMP_verdict.txt` — LLM-generated research interpretation

Terminal output includes a full analytics table with the diagnostic interpretation (personalization vs. semantic conditioning).

## Estimated Cost

| Run type                                                                | Queries | Approx. cost |
| ----------------------------------------------------------------------- | ------- | ------------ |
| Full benchmark (4 topics × 4 conditions × 3 repeats × 5 models + judge) | ~360    | ~$3–5        |
| Expanded (8 topics, 5 repeats)                                          | ~720    | ~$8–12       |

Costs verified against OpenRouter pricing as of May 2026.

## Status

This is an active research benchmark. Current phase: initial hypothesis validation.

## License

MIT
