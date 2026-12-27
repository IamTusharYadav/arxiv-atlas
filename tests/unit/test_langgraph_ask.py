import pytest
from anthropic.types import Message

from atlas_agents.ask import ask
from atlas_agents.bedrock import SONNET
from atlas_agents.harness import BudgetExceeded
from atlas_core.vectorstore import QdrantStore
from tests.conftest import FakeEmbedder, make_bedrock_client, make_message, make_paper
from tests.unit.test_ask import IDS, check_json, extract_json, plan_json, rerank_json

pytest.importorskip("langgraph", reason="needs the `experiment` extra")

from atlas_agents.experimental.langgraph_ask import langgraph_ask


def seed(store: QdrantStore, embedder: FakeEmbedder) -> None:
    papers = [make_paper(arxiv_id=i) for i in IDS]
    vectors = embedder.embed([p.arxiv_id for p in papers])
    store.upsert([(p, v.tolist()) for p, v in zip(papers, vectors, strict=True)])


def happy_path_outcomes(brief_md: str) -> list[Message | Exception]:
    return [
        make_message(plan_json()),
        make_message(rerank_json({IDS[0]: 9, IDS[1]: 7, IDS[2]: 2})),
        make_message(extract_json([IDS[0], IDS[1]])),
        make_message(check_json(sufficient=True)),
        make_message(brief_md, model=SONNET),
    ]


def test_parity_with_the_shipped_loop(
    memory_store: QdrantStore, fake_embedder: FakeEmbedder
) -> None:
    # Same scripted outcomes in, same brief, trace and spend out. If this diverges the two arms
    # are doing different work and the benchmark between them measures nothing.
    seed(memory_store, fake_embedder)
    brief_md = f"Quantization leads [{IDS[0]}]."

    harness_client, harness_fake = make_bedrock_client(happy_path_outcomes(brief_md))
    graph_client, graph_fake = make_bedrock_client(happy_path_outcomes(brief_md))

    expected = ask("kv cache?", client=harness_client, store=memory_store, embedder=fake_embedder)
    actual = langgraph_ask(
        "kv cache?", client=graph_client, store=memory_store, embedder=fake_embedder
    )

    assert actual.brief == expected.brief
    assert actual.cost_usd == expected.cost_usd
    assert actual.partial == expected.partial
    assert [s.paper.arxiv_id for s in actual.papers] == [s.paper.arxiv_id for s in expected.papers]
    assert [r.step for r in actual.trace] == [r.step for r in expected.trace]
    # Prompt parity is the load-bearing part: identical bytes to the model, or the cost
    # comparison is measuring prompt scaffolding rather than orchestration.
    assert [c["system"] for c in graph_fake.calls] == [c["system"] for c in harness_fake.calls]
    assert [c["messages"] for c in graph_fake.calls] == [c["messages"] for c in harness_fake.calls]


def test_single_round_happy_path(memory_store: QdrantStore, fake_embedder: FakeEmbedder) -> None:
    seed(memory_store, fake_embedder)
    brief_md = f"Quantization leads [{IDS[0]}]."
    client, fake = make_bedrock_client(happy_path_outcomes(brief_md))

    answer = langgraph_ask("kv cache?", client=client, store=memory_store, embedder=fake_embedder)

    assert answer.brief == brief_md
    assert answer.partial is False
    assert {s.paper.arxiv_id for s in answer.papers} == {IDS[0], IDS[1]}
    assert [r.step for r in answer.trace] == [
        "planner",
        "retriever",
        "reranker",
        "extractor",
        "check",
        "synthesizer",
    ]
    assert fake.calls[-1]["model"] == SONNET


def test_out_of_scope_declines_without_search(
    memory_store: QdrantStore, fake_embedder: FakeEmbedder
) -> None:
    plan = (
        plan_json()
        .replace('"in_scope": true', '"in_scope": false')
        .replace('["kv cache quantization"]', "[]")
    )
    client, fake = make_bedrock_client([make_message(plan)])

    answer = langgraph_ask(
        "CRISPR advances?", client=client, store=memory_store, embedder=fake_embedder
    )

    assert "cs.AI, cs.LG and cs.CL only" in answer.brief
    assert answer.papers == []
    assert len(fake.calls) == 1  # planner only; the graph short-circuits to END


def test_insufficient_evidence_runs_second_round(
    memory_store: QdrantStore, fake_embedder: FakeEmbedder
) -> None:
    seed(memory_store, fake_embedder)
    brief_md = f"Both families covered [{IDS[0]}] [{IDS[2]}]."
    client, _ = make_bedrock_client(
        [
            make_message(plan_json()),
            make_message(rerank_json({IDS[0]: 9})),
            make_message(extract_json([IDS[0]])),
            make_message(check_json(sufficient=False, refined=["token eviction"])),
            make_message(rerank_json({IDS[2]: 8})),
            make_message(extract_json([IDS[2]])),
            make_message(check_json(sufficient=True)),
            make_message(brief_md, model=SONNET),
        ]
    )

    answer = langgraph_ask("kv cache?", client=client, store=memory_store, embedder=fake_embedder)

    assert answer.brief == brief_md
    assert {s.paper.arxiv_id for s in answer.papers} == {IDS[0], IDS[2]}
    assert [r.step for r in answer.trace].count("retriever") == 2


def test_returns_gathered_evidence_when_the_cap_fires(
    memory_store: QdrantStore, fake_embedder: FakeEmbedder
) -> None:
    # This is why `work` is a mutable reference and not graph state: LangGraph drops a raising
    # node's updates, so otherwise the partial comes back empty as a bare BudgetExceeded.
    seed(memory_store, fake_embedder)
    client, fake = make_bedrock_client(
        [
            make_message(plan_json()),
            make_message(rerank_json({IDS[0]: 9, IDS[1]: 7})),
            make_message(extract_json([IDS[0], IDS[1]])),
            make_message(check_json(sufficient=False), output_tokens=5_000_000),
        ]
    )

    answer = langgraph_ask("kv cache?", client=client, store=memory_store, embedder=fake_embedder)

    assert answer.partial is True
    assert "stopped early" in answer.brief
    assert f"claim from {IDS[0]}" in answer.brief
    assert {s.paper.arxiv_id for s in answer.papers} == {IDS[0], IDS[1]}
    assert len(fake.calls) == 4  # no extra model call to assemble the partial


def test_cap_with_no_evidence_still_raises(
    memory_store: QdrantStore, fake_embedder: FakeEmbedder
) -> None:
    seed(memory_store, fake_embedder)
    client, _ = make_bedrock_client([make_message(plan_json(), output_tokens=5_000_000)])
    with pytest.raises(BudgetExceeded):
        langgraph_ask("kv cache?", client=client, store=memory_store, embedder=fake_embedder)


def test_no_relevant_papers_declines_gracefully(
    memory_store: QdrantStore, fake_embedder: FakeEmbedder
) -> None:
    seed(memory_store, fake_embedder)
    client, fake = make_bedrock_client(
        [
            make_message(plan_json()),
            make_message(rerank_json({})),  # round 1: nothing survives
            make_message(rerank_json({})),  # round 2 (last): still nothing
        ]
    )

    answer = langgraph_ask(
        "kv cache?", client=client, store=memory_store, embedder=fake_embedder, max_iters=2
    )

    assert "No papers" in answer.brief
    assert answer.papers == []
    assert all("haiku" in str(c["model"]) for c in fake.calls)
