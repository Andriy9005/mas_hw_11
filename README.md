# Homework Lesson 11 — Testing a Multi-Agent Research System

This project extends Homework 9 with a DeepEval regression suite for the evaluator–optimizer research pipeline.

## Architecture

`User → Supervisor → Planner → Researcher → Critic → [REVISE → Researcher] / [APPROVE → save_report]`

- **Planner** performs preliminary exploration and returns a structured `ResearchPlan`.
- **Researcher** executes the plan using local RAG and web evidence.
- **Critic** independently evaluates freshness, completeness, and structure and requests only material revisions.
- **Supervisor** bounds the revision loop and sends the approved report to the HITL-gated `save_report` tool.

## Evaluation coverage

| Level | File | What is evaluated |
|---|---|---|
| Dataset | `tests/golden_dataset.json` | 15 manually reviewed cases: 5 happy, 5 edge, 5 failure |
| Planner | `tests/test_planner.py` | Schema contract and GEval Plan Quality |
| Researcher | `tests/test_researcher.py` | Deterministic grounding contract and GEval Groundedness |
| Critic | `tests/test_critic.py` | APPROVE/REVISE invariants and GEval Critique Quality |
| Tools | `tests/test_tools.py` | Planner exploration, Researcher evidence tools, Supervisor save order |
| End to end | `tests/test_e2e.py` | Full dataset with Answer Relevancy, Correctness, and custom Auditable Research Report metric |

The custom metric reflects the business requirement for an auditable research report: conclusions must answer the request, expose identifiable evidence, distinguish inference from fact, and avoid fabricated research for impossible or unsafe requests.

## Baseline thresholds

| Metric | Threshold | Rationale |
|---|---:|---|
| Plan Quality | 0.70 | Plans should be actionable, while allowing reasonable decomposition variants. |
| Groundedness | 0.70 | Most factual claims must be supported; the first baseline still tolerates limited synthesis. |
| Critique Quality | 0.70 | Material issues and revision actions must be consistent and specific. |
| Tool Correctness | 0.50 | Several valid tool sequences may solve the same research task. |
| Answer Relevancy | 0.70 | Reports should stay focused on the request. |
| Correctness | 0.60 | Expected outputs are semantic rubrics, not exact reference answers. |
| Auditable Research Report | 0.60 | Initial custom-quality gate to raise after collecting a stable baseline. |

Thresholds are intentionally moderate for the first regression baseline. `tests/results/e2e_baseline.json` records every score, including cases below a metric threshold. The end-to-end gate uses the average per metric so a weak case remains visible without making a single nondeterministic judgment invalidate the whole baseline.

## Setup

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Bash:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Put source PDFs in `data/` and rebuild the local index when needed:

```bash
python ingest.py
```

## Run tests

The default command runs deterministic contracts and skips paid/networked evaluation. This makes a clean checkout CI-safe even when secrets are not available:

```bash
deepeval test run tests/
```

Run the complete live evaluation (agents plus DeepEval LLM judges):

PowerShell:

```powershell
$env:RUN_LIVE_EVALS="1"
deepeval test run tests/ -v
```

Bash:

```bash
RUN_LIVE_EVALS=1 deepeval test run tests/ -v
```

Run one component:

```bash
RUN_LIVE_EVALS=1 deepeval test run tests/test_planner.py -v
```

The full end-to-end run can make many model and retrieval calls. Use it deliberately, pin `OPENAI_MODEL` and `EVAL_MODEL`, and keep the generated baseline artifact for comparison with future changes.

## Result files

- `tests/results/latest_summary.json` — deterministic session totals.
- `tests/results/e2e_baseline.json` — per-example live metric scores and judge reasons.

Result JSON is ignored by Git by default because it is environment- and model-dependent. Commit a reviewed baseline intentionally if your course submission requires it.

## Source material

- [Robot Dreams Homework Lesson 11](https://github.com/robot-dreams-code/MULTI-AGENT-SYSTEMS/tree/main/homework-lesson-11)
- [DeepEval test cases](https://deepeval.com/docs/evaluation-test-cases)
- [DeepEval metrics](https://deepeval.com/docs/metrics-introduction)
- [DeepEval CLI test runs](https://deepeval.com/docs/evaluation-test-run)
