# LangGraph, measured against the hand-written harness

ADR 0002 argued for hand-writing the agent loop instead of building it on LangGraph, and then left
it at the argument for a month. This is the measurement: the same loop reimplemented as a
`StateGraph`, scored against the shipped one on the full 30-query golden set.

Cost and latency came out identical. The thing worth knowing turned up while writing the code.

## Keeping orchestration the only variable

Two agent loops sending different prompts cannot be compared, so the LangGraph arm
([`langgraph_ask.py`](../src/atlas_agents/experimental/langgraph_ask.py)) imports the shipped step
functions as they are: `plan_query`, `retrieve`, `rerank`, `extract`, `check_evidence`,
`synthesize`. Same prompt cards, same Haiku/Sonnet tiering, same corpus, same judge. What differs
is six nodes and three conditional edges in place of `run_loop` calling a closure.

`test_parity_with_the_shipped_loop` holds that in place. It drives both arms from one scripted list
of Bedrock responses and compares the bytes:

```python
assert [c["system"] for c in graph_fake.calls] == [c["system"] for c in harness_fake.calls]
assert [c["messages"] for c in graph_fake.calls] == [c["messages"] for c in harness_fake.calls]
```

`check_evidence`, `partial_answer` and `LoopState` were promoted out of private scope in `ask.py` so
both arms use one definition. Copies would have drifted and the test would have started measuring
the drift.

## The numbers

Full 30-query golden set, judge at `--samples 3`, 2026-08-04.

| | relevance | faithfulness | citations | median cost | p95 cost | median latency | p95 latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| harness (shipped) | 4.700 | 5.000 | 5.000 | $0.0328 | $0.0590 | 31.1s | 49.8s |
| langgraph | 4.900 | 5.000 | 5.000 | $0.0329 | $0.0594 | 32.0s | 51.6s |

The median query differs by $0.0001 and p95 by $0.0004. A full 30-query run costs $0.95 against
$0.99. Median latency differs by 0.9s on a loop that spends nearly all of its time waiting on
Bedrock. Faithfulness and citation correctness sit at ceiling on both.

So with the prompts and steps fixed, the orchestrator does not change what a run costs or how long
it takes. Cost and speed are not reasons to pick one.

## Why the 0.2 on relevance is not a result

Four queries of the thirty scored differently, and all four went LangGraph's way:
`empty-corpus-region` 2 to 5, and `comparison-rag-vs-long-context`, `low-bit-quantization` and
`out-of-scope-pre-window` each 4 to 5. Four discordant pairs in one direction is a sign test at
p = 0.125 two-sided.

`empty-corpus-region` alone moves the aggregate by 0.1. The harness run there stopped after a single
round ($0.0238, 25.8s) while the LangGraph run looped ($0.0813, 46.6s) and scored better for it.
That is iteration count, and iteration count is not fixed: the agent steps never pass `temperature`
(only the judge does, at 0.0), so the number of refinement rounds moves between identical runs on
both arms.

The noise band is already known from repeat runs of the unchanged harness: relevance 4.600, then
4.667, then 4.700 across three rounds, and faithfulness 4.800 then 5.000. On the earlier 15-query
subset both arms landed on exactly 4.667/5.000/5.000. A 0.2 delta sits inside that.

Settling it would take `temperature=0` on the agent steps and several rounds per arm. That has not
been run, so the finding stops at: orchestration was not shown to change answer quality.

## The budget cap does not fit the graph model

`RunContext.record()` raises `BudgetExceeded` the moment accumulated spend crosses the cap, which
bounds overshoot to one model call. When it fires, `ask` catches it and returns the evidence already
paid for as a partial answer.

Both halves collide with how LangGraph executes. A node's returned updates apply only after the node
returns, so a node that raises throws away everything it gathered. Put the accumulated papers and
claims in graph state and a budget abort mid-node loses them.

A checkpointer is the framework's answer to that, and it is a partial one. It persists state after
each completed node, so `graph.get_state()` after an abort recovers everything up to the last node
that finished. What it cannot recover is work done inside the node that raised. `rerank_and_extract`
makes two model calls, and the cap can fire on the second one after the first has already added
papers. The shipped loop keeps those, because it accumulates into a closure. Matching that meant
keeping the accumulator outside graph state:

```python
class _GraphState(TypedDict):
    work: LoopState      # mutable, held by reference: survives a node raising
    ctx: RunContext
    ...
```

The alternative was a conditional edge checking spend between nodes. Edges only fire between nodes,
so overshoot would be bounded by a whole node instead of one call, and `rerank_and_extract` makes
two model calls. A framework can route on a budget. It cannot enforce one at the granularity this
cap needs.

The consequence is that the LangGraph arm carries the hand-written `RunContext` inside its state
anyway, because every step charges through it, leaving the framework doing edge routing and nothing
else. ADR 0002's first argument, visibility of every token and enforcement before each call, turns
out to be a structural constraint.

One run showed the whole path working: on the 15-query subset, `empty-corpus-region` on the
LangGraph arm spent $0.1268 against the $0.12 cap, tripped `BudgetExceeded`, and returned a partial
the judge still scored 5 on faithfulness and citations. The overshoot is one call's worth, the
documented bound, inherited because the arm reuses `RunContext`. As a conditional edge the abort
would have landed a node later and the partial would have been empty.

## What it costs to install

The `experiment` extra pulls 17 transitive packages to orchestrate six steps: langchain-core,
langgraph-checkpoint, langgraph-prebuilt, langgraph-sdk, langsmith, orjson, ormsgpack, zstandard,
websockets, xxhash, tenacity, uuid-utils, jsonpatch, jsonpointer, requests-toolbelt,
langchain-protocol, and langgraph. None of it reaches production: the extra sits outside `api`, and
`pip install ".[api]"` resolves without it, so the Lambda image is unchanged.

Line counts are close enough to settle nothing. 253 hand-written (`harness.py` 110, `ask.py` 143)
against 175 for the graph arm, which gets the step functions and the partial-answer path by
importing them.

Checkpointing, human-in-the-loop interrupts, time-travel replay and streaming hooks went unused,
because switching them on would change the system under test. They also do not fit this workload:
runs take about 30 seconds, are anonymous, resume nothing, and already stream per-step progress to
the frontend through the job model. A week-long run that pauses for human approval would weigh all
of this differently.

## What these numbers are, and are not

- **One run per arm, thirty queries.** Enough to show cost and latency do not move. Not enough for
  the 0.2 on relevance.
- **Worst cases are variance.** Both arms' tails come from the same loop-heavy queries. On the
  subset the harness was faster on `ambiguous-make-it-faster` (46.9s against 70.7s); on the full set
  it was slower on `comparison-lora-full-finetune` (75.6s against 52.0s).
- **Comparison arms never touch the committed trend.** `--orchestrator langgraph` writes neither
  `evals/baseline.json` nor `evals/history.json`, so the public status page stays a record of the
  deployed system.
