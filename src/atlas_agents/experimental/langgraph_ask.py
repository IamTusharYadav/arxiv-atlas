from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from atlas_agents.ask import (
    SCOPE_PREFIX,
    Answer,
    LoopState,
    _FanOutSink,
    check_evidence,
    partial_answer,
)
from atlas_agents.bedrock import BedrockClient
from atlas_agents.harness import (
    BUDGET_USD,
    MAX_ITERS,
    BudgetExceeded,
    IterationsExhausted,
    RunContext,
    StepSink,
)
from atlas_agents.steps.extractor import extract
from atlas_agents.steps.planner import plan_query
from atlas_agents.steps.reranker import rerank
from atlas_agents.steps.retriever import PER_QUERY, retrieve
from atlas_agents.steps.synthesizer import synthesize
from atlas_agents.tracing import query_trace
from atlas_core.embedding import Embedder
from atlas_core.vectorstore import ScoredPaper, VectorStore

# ponytail: `pass_index` enforces the real iteration cap. This is only a backstop against a
# routing bug looping forever; ~4 transitions per pass, so it only has to clear 4 * MAX_ITERS.
RECURSION_LIMIT = 100


class _GraphState(TypedDict):
    # `work` and `ctx` are mutable objects held by reference, not values merged into graph state.
    # LangGraph applies a node's updates only after it returns, so a node that raises drops
    # everything it gathered, and the budget cap raises from inside a step. A checkpointer would
    # recover state as of the last completed node, which is not the same thing: the shipped loop
    # keeps the papers a half-finished node already gathered, and parity means keeping them too.
    work: LoopState
    ctx: RunContext
    # Loop passes started. Routing reads it so the conditional edges stay pure functions of state.
    pass_index: int
    brief: str | None
    candidates: list[ScoredPaper]
    sufficient: bool


def _compile(
    question: str,
    client: BedrockClient,
    store: VectorStore,
    embedder: Embedder,
    max_iters: int,
) -> CompiledStateGraph[_GraphState, None, _GraphState, _GraphState]:
    # Compiled per call so the nodes can close over the run's dependencies, the way `ask` does.
    # The alternative is passing them through `config["configurable"]`, which is how LangGraph
    # would rather do it but costs the typing on every node signature.

    def plan(state: _GraphState) -> dict[str, object]:
        work, ctx = state["work"], state["ctx"]
        work.plan = plan_query(client, ctx, question)
        if not work.plan.in_scope:
            return {"brief": f"{SCOPE_PREFIX} {work.plan.scope_note}".strip()}
        work.subqueries = work.plan.subqueries
        return {}

    def retrieve_node(state: _GraphState) -> dict[str, object]:
        ctx = state["ctx"]
        ctx.iteration = state["pass_index"]
        # Widen the net a little each round so empty rounds are not identical retries.
        candidates = retrieve(
            store,
            embedder,
            ctx,
            state["work"].subqueries,
            per_query=PER_QUERY * (ctx.iteration + 1),
        )
        return {"candidates": candidates, "pass_index": state["pass_index"] + 1}

    def rerank_and_extract(state: _GraphState) -> dict[str, object]:
        work, ctx = state["work"], state["ctx"]
        kept = rerank(client, ctx, question, state["candidates"])
        for scored in kept:
            work.papers.setdefault(scored.paper.arxiv_id, scored)
        for claims in extract(client, ctx, question, kept):
            work.claims.setdefault(claims.arxiv_id, claims)
        return {}

    def check(state: _GraphState) -> dict[str, object]:
        work, ctx = state["work"], state["ctx"]
        assert work.plan is not None  # only reachable past the in-scope gate
        result = check_evidence(client, ctx, work.plan.stop_criterion, list(work.claims.values()))
        if not result.sufficient:
            work.subqueries = result.refined_subqueries or work.plan.subqueries
        return {"sufficient": result.sufficient}

    def synthesize_node(state: _GraphState) -> dict[str, object]:
        work, ctx = state["work"], state["ctx"]
        brief = synthesize(
            client, ctx, question, list(work.papers.values()), list(work.claims.values())
        )
        return {"brief": brief}

    def decline(state: _GraphState) -> dict[str, object]:
        searched = ", ".join(state["work"].subqueries)
        return {
            "brief": (
                f"{SCOPE_PREFIX} No papers in it substantively address this "
                f"question (searched: {searched})."
            )
        }

    def route_after_plan(state: _GraphState) -> Literal["retrieve", "__end__"]:
        # END is `"__end__"`, but typed as str upstream, so name it here to keep this strict.
        return "retrieve" if state["brief"] is None else "__end__"

    def route_after_extract(
        state: _GraphState,
    ) -> Literal["check", "synthesize", "retrieve", "decline"]:
        last_round = state["pass_index"] >= max_iters
        if not state["work"].claims:
            return "decline" if last_round else "retrieve"
        return "synthesize" if last_round else "check"

    def route_after_check(state: _GraphState) -> Literal["synthesize", "retrieve"]:
        return "synthesize" if state["sufficient"] else "retrieve"

    graph = StateGraph(_GraphState)
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank_and_extract", rerank_and_extract)
    graph.add_node("check", check)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("decline", decline)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan)
    graph.add_edge("retrieve", "rerank_and_extract")
    graph.add_conditional_edges("rerank_and_extract", route_after_extract)
    graph.add_conditional_edges("check", route_after_check)
    graph.add_edge("synthesize", END)
    graph.add_edge("decline", END)
    return graph.compile()


def langgraph_ask(
    question: str,
    *,
    client: BedrockClient,
    store: VectorStore,
    embedder: Embedder,
    max_iters: int = MAX_ITERS,
    budget_usd: float = BUDGET_USD,
    sink: StepSink | None = None,
) -> Answer:
    work = LoopState()
    compiled = _compile(question, client, store, embedder, max_iters)

    with query_trace(question) as trace_sink:
        loop_sink: StepSink = trace_sink if sink is None else _FanOutSink([trace_sink, sink])
        ctx = RunContext(budget_usd=budget_usd, sink=loop_sink)
        initial: _GraphState = {
            "work": work,
            "ctx": ctx,
            "pass_index": 0,
            "brief": None,
            "candidates": [],
            "sufficient": False,
        }
        try:
            final = compiled.invoke(initial, {"recursion_limit": RECURSION_LIMIT})
        except (BudgetExceeded, IterationsExhausted) as exc:
            # Same degradation as the shipped loop: a cap stopped the run, but the evidence it
            # already paid for is still good.
            partial = partial_answer(exc, work)
            if partial is None:
                raise
            trace_sink.set_output(partial.brief)
            return partial
        brief: str = final["brief"]
        trace_sink.set_output(brief)

    cited = [work.papers[c.arxiv_id] for c in work.claims.values()]
    return Answer(brief=brief, papers=cited, trace=ctx.trace, cost_usd=ctx.spent_usd)
