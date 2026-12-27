"""Usage:
uv run python -m evals.run_evals --subset 15      # PR smoke gate
uv run python -m evals.run_evals --full           # weekly scheduled run
uv run python -m evals.run_evals --full --update-baseline   # re-baseline after review
"""

import argparse
import logging
import sys
import time
from collections.abc import Callable

from atlas_agents.ask import Answer, ask
from atlas_agents.bedrock import BedrockClient
from atlas_core.config import Settings, setup_logging
from atlas_core.embedding import Embedder, SentenceTransformerEmbedder
from atlas_core.vectorstore import QdrantStore, VectorStore
from evals.baseline import (
    aggregate,
    append_history,
    compare,
    load_baseline,
    save_baseline,
)
from evals.golden_set import load_golden, subset
from evals.judge import Judgement, judge

log = logging.getLogger("evals.run")

# Both arms take the same arguments and return the same Answer; see ADR 0006. Two functions
# behind one name is not worth a registry.
Orchestrator = Callable[..., Answer]


def _orchestrator(name: str) -> Orchestrator:
    if name == "harness":
        return ask
    # Imported lazily: the default path must not need the `experiment` extra installed.
    from atlas_agents.experimental.langgraph_ask import langgraph_ask

    return langgraph_ask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the golden-set evaluation.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--subset", type=int, metavar="N", help="score N queries, balanced across categories"
    )
    group.add_argument("--full", action="store_true", help="score the whole golden set")
    group.add_argument("--id", action="append", metavar="ID", help="score only these query ids")
    parser.add_argument("--samples", type=int, default=1, help="judge samples per answer (median)")
    parser.add_argument(
        "--update-baseline", action="store_true", help="overwrite the baseline with this run"
    )
    parser.add_argument(
        "--orchestrator",
        choices=["harness", "langgraph"],
        default="harness",
        help="which agent loop to score (ADR 0006 comparison); needs the `experiment` extra",
    )
    args = parser.parse_args(argv)
    shipped = args.orchestrator == "harness"

    setup_logging()
    settings = Settings.from_env()
    store = QdrantStore.from_settings(settings)
    embedder = SentenceTransformerEmbedder()
    client = BedrockClient()

    queries = load_golden()
    if args.subset:
        queries = subset(queries, args.subset)
    elif args.id:
        queries = [q for q in queries if q.id in set(args.id)]
        if not queries:
            parser.error(f"no golden query matches {args.id}")

    run = _orchestrator(args.orchestrator)
    log.info("orchestrator: %s", args.orchestrator)

    judgements: list[Judgement] = []
    for query in queries:
        answer, elapsed_s = _timed(run, query.question, client, store, embedder)
        result = judge(client, query, answer, samples=args.samples)
        judgements.append(result)
        # Agent spend and judge spend are separate lines on purpose: the agent number is what
        # the per-query cap governs and what an orchestrator comparison moves, and reporting
        # only the judge's cost once made a comparison round useless.
        log.info(
            "%s: rel=%d faith=%d cite=%d (agent $%.4f, judge $%.4f, %.1fs)",
            query.id,
            result.scores.relevance,
            result.scores.faithfulness,
            result.scores.citation_correctness,
            answer.cost_usd,
            result.cost_usd,
            elapsed_s,
        )
        # A red gate that does not say why costs a whole rerun to diagnose.
        if min(result.scores.relevance, result.scores.faithfulness) <= 3:
            log.warning("%s judge rationale: %s", query.id, result.scores.rationale)

    current = aggregate(judgements)
    comparison = compare(current, load_baseline())
    # A one-query debug run is not a data point in the trend, and neither is a comparison arm:
    # the committed baseline and history track the shipped system only.
    if not args.id and shipped:
        append_history(current)

    log.info("aggregate over %d queries: %s", current.n, current)
    if comparison.baseline is not None:
        log.info("baseline: %s", comparison.baseline)
    if not comparison.passed:
        log.error("regressions on gated dimensions: %s", ", ".join(comparison.regressions))

    if args.update_baseline:
        if not shipped:
            parser.error("--update-baseline is only valid for the shipped harness")
        save_baseline(current)
        log.info("baseline updated")

    return 0 if comparison.passed else 1


def _timed(
    run: Orchestrator,
    question: str,
    client: BedrockClient,
    store: VectorStore,
    embedder: Embedder,
) -> tuple[Answer, float]:
    start = time.perf_counter()
    answer = run(question, client=client, store=store, embedder=embedder)
    return answer, time.perf_counter() - start


if __name__ == "__main__":
    sys.exit(main())
