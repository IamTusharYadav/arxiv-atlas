# ADR 0006: LangGraph comparison, measured

Date: 2026-08-04
Status: accepted

## Context

ADR 0002 built the agent loop by hand and left an opening:

> A LangGraph comparison module may be added later as a documented experiment, which is a
> stronger signal than defaulting to it.

That argument was never checked against a run. This ADR closes it: the ask loop reimplemented as a
`StateGraph` and scored against the shipped harness on the full golden set.

For the comparison to mean anything, orchestration has to be the only thing that changes, so the
LangGraph arm imports the shipped step functions (`plan_query`, `retrieve`, `rerank`, `extract`,
`check_evidence`, `synthesize`) as they are and reuses the same prompt cards, models, corpus and
judge. A unit test compares the `system` and `messages` bytes both arms send to Bedrock on a
scripted run; without it the numbers would be measuring prompt scaffolding.

## Decision

Keep the hand-written harness in the core path. Keep the LangGraph arm under
`src/atlas_agents/experimental/`, behind the `experiment` extra, outside the `api` extra and out of
the Lambda image.

Full 30-query golden set, judge `--samples 3`, 2026-08-04:

| | relevance | faithfulness | citations | median cost | p95 cost | median latency | p95 latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| harness (shipped) | 4.700 | 5.000 | 5.000 | $0.0328 | $0.0590 | 31.1s | 49.8s |
| langgraph | 4.900 | 5.000 | 5.000 | $0.0329 | $0.0594 | 32.0s | 51.6s |

Cost and latency land on top of each other: $0.0001 apart on the median, $0.0004 at p95, $0.95
against $0.99 for a full run. Faithfulness and citation correctness are at ceiling on both.

The 0.2 on relevance is not treated as a result. Four queries scored differently and all four went
LangGraph's way (`empty-corpus-region` 2 to 5; `comparison-rag-vs-long-context`,
`low-bit-quantization` and `out-of-scope-pre-window` each 4 to 5), which is a sign test at p = 0.125
two-sided. `empty-corpus-region` carries half the gap by itself: the harness run stopped after one
round ($0.0238, 25.8s) where the LangGraph run looped ($0.0813, 46.6s). Since the parity test fixes
the prompts and neither arm pins `temperature` on the agent steps, iteration counts move between
identical runs on both. Settling 0.2 needs `temperature=0` and several rounds per arm, so the
finding stops at: orchestration was not shown to change answer quality.

What does separate them:

1. **The budget cap sits awkwardly in graph state.** `RunContext.record()` raises `BudgetExceeded`
   from inside a step, and the partial-answer path needs the evidence already paid for. LangGraph
   applies a node's updates only after it returns, so a raising node discards what it gathered. A
   checkpointer recovers state up to the last completed node but not work done inside the node
   that raised, and `rerank_and_extract` makes two model calls, so the accumulator is held by
   reference outside graph state to match the shipped loop. Enforcing the cap on a conditional
   edge instead is strictly worse: edges fire between nodes, so overshoot would be bounded by a
   whole node instead of one model call. ADR 0002's first argument holds up.
2. **17 transitive packages** (langchain-core, langsmith, orjson, ormsgpack, zstandard, websockets
   and others) to orchestrate six steps.
3. **Line counts settle nothing.** 253 hand-written (`harness.py` 110, `ask.py` 143) against 175
   for the graph arm, which imports the step functions and the partial-answer path rather than
   owning them.

Checkpointing, human-in-the-loop interrupts and time-travel replay went unused, since turning them
on would change the system under test. They also do not fit the workload: runs take about 30
seconds, are anonymous, and resume nothing.

## Consequences

ADR 0002 stands, now with numbers behind it.

The experimental arm is maintained code. `check_evidence`, `partial_answer` and `LoopState` were
promoted out of private scope in `ask.py` so both arms share one definition, and a control-flow
change to the shipped loop that is not mirrored in the graph arm will break the parity test. That
is the price of keeping the comparison meaningful. If it starts costing more than it is worth,
delete the arm rather than let it drift, because a stale comparison is worse than none.

The eval runner grew `--orchestrator`. Comparison arms never write `evals/baseline.json` or
`evals/history.json`, so the committed trend tracks the shipped system only.

One run per arm, on a loop that is not temperature-pinned, bounds how far these numbers travel. The
noise band comes from repeat runs: the same unchanged harness scored relevance 4.600, then 4.667,
then 4.700 across three rounds, and the earlier 15-query subset put both arms at exactly
4.667/5.000/5.000. The cost and latency gaps are an order of magnitude below that band. The
relevance gap is inside it.
