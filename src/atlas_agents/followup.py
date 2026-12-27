import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel

from atlas_agents.ask import _FanOutSink
from atlas_agents.bedrock import BedrockClient
from atlas_agents.harness import AgentError, RunContext, StepRecord, StepSink, run_loop
from atlas_agents.prompts import FOLLOWUP
from atlas_agents.steps.evidence import neutralize, paper_block
from atlas_agents.steps.synthesizer import UngroundedCitations, cited_ids, invented_citations
from atlas_agents.tracing import query_trace
from atlas_core.embedding import QUERY_PREFIX, Embedder
from atlas_core.models import Paper
from atlas_core.vectorstore import VectorStore

# Questions about papers the reader already has on screen (ADR 0007). There is no search: the
# abstracts closest to the question are read by id and answered in one Sonnet call. The cap has
# room for that answer and one citation repair at full length.
FOLLOWUP_BUDGET_USD = 0.08
MAX_PAPERS = 12
# Papers the conversation already cited stay in view, so "the second one" still means something,
# but they may not crowd out what the new question is about.
MAX_PINNED = 8
_ABSTRACT_CHARS = 1500
_BRACKET = re.compile(r"\[[^\]]{1,200}\]")


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


class FollowUpDraft(BaseModel):
    answer: str
    covered: bool
    standalone_question: str


@dataclass(frozen=True)
class FollowUp:
    answer: str
    # False when the papers on screen were not enough; the client then offers a full search.
    covered: bool
    standalone_question: str
    papers: list[Paper]  # the ones the answer cites
    trace: list[StepRecord]
    cost_usd: float


def follow_up(
    question: str,
    *,
    paper_ids: Sequence[str],
    client: BedrockClient,
    store: VectorStore,
    embedder: Embedder,
    selected: str | None = None,
    screen: str = "",
    history: Sequence[Turn] = (),
    sink: StepSink | None = None,
) -> FollowUp:
    def task(ctx: RunContext) -> tuple[FollowUpDraft, list[Paper]]:
        papers = _choose(question, paper_ids, selected, history, store=store, embedder=embedder)
        if not papers:
            raise AgentError("none of the papers on screen are in the collection any more")
        # Papers cited earlier can come from another screen, so the total is of both.
        total = len({*paper_ids, *(p.arxiv_id for p in papers)})
        ctx.record("select", f"{len(papers)} of {total} papers on screen")
        prompt = _prompt(question, papers, total, selected, screen, history)
        return _write(client, ctx, prompt, {p.arxiv_id for p in papers}), papers

    with query_trace(question) as trace_sink:
        loop_sink: StepSink = trace_sink if sink is None else _FanOutSink([trace_sink, sink])
        (draft, papers), ctx = run_loop(
            task, max_iters=1, budget_usd=FOLLOWUP_BUDGET_USD, sink=loop_sink
        )
        trace_sink.set_output(draft.answer)
    cited = cited_ids(draft.answer)
    return FollowUp(
        answer=draft.answer,
        covered=draft.covered,
        standalone_question=draft.standalone_question.strip()[:500] or question,
        papers=[p for p in papers if p.arxiv_id in cited],
        trace=ctx.trace,
        cost_usd=ctx.spent_usd,
    )


def _choose(
    question: str,
    paper_ids: Sequence[str],
    selected: str | None,
    history: Sequence[Turn],
    *,
    store: VectorStore,
    embedder: Embedder,
) -> list[Paper]:
    pinned = [selected] if selected else []
    for turn in reversed(history):
        pinned += sorted(cited_ids(turn.answer))
    pinned = list(dict.fromkeys(pinned))[:MAX_PINNED]

    ranked = list(dict.fromkeys(paper_ids))
    if len(set(pinned) | set(ranked)) > MAX_PAPERS:
        # A question like "why is that?" embeds to nothing useful alone, so the one before it
        # goes along.
        asked = " ".join([*(t.question for t in history[-1:]), question])
        query = embedder.embed([QUERY_PREFIX + asked])[0]
        vectors = store.get_vectors(ranked)
        ranked = sorted(vectors, key=lambda i: float(np.dot(query, vectors[i])), reverse=True)
    order = list(dict.fromkeys([*pinned, *ranked]))[:MAX_PAPERS]
    found = {s.paper.arxiv_id: s.paper for s in store.get(order)}
    return [found[i] for i in order if i in found]


def _prompt(
    question: str,
    papers: list[Paper],
    total: int,
    selected: str | None,
    screen: str,
    history: Sequence[Turn],
) -> str:
    known = {p.arxiv_id for p in papers}

    def quoted(text: str) -> str:
        # The screen and earlier answers come back from the client, so they are as untrusted as
        # an abstract. Citations to papers not included here would only invite invented ones.
        kept = _BRACKET.sub(lambda m: m[0] if cited_ids(m[0]) <= known else "", text)
        return neutralize(kept)

    parts = []
    if screen:
        parts.append(f"<screen>\n{quoted(screen)}\n</screen>")
    if selected in known:
        parts.append(f"The reader has paper {selected} open.")
    if history:
        turns = "\n".join(
            f"<asked>{neutralize(t.question)}</asked>\n<answered>{quoted(t.answer)}</answered>"
            for t in history
        )
        parts.append(f"<conversation>\n{turns}\n</conversation>")
    if len(papers) < total:
        parts.append(
            f"The {len(papers)} papers below are the closest to the question out of {total} on "
            "screen. The others were not read, so do not speak for them."
        )
    parts += [paper_block(p.arxiv_id, p.title, p.abstract, _ABSTRACT_CHARS) for p in papers]
    parts.append(f"<question>{neutralize(question)}</question>")
    return "\n\n".join(parts)


def _write(client: BedrockClient, ctx: RunContext, prompt: str, known: set[str]) -> FollowUpDraft:
    invented: set[str] = set()
    for _ in range(2):
        retry = (
            f"\n\nYour previous answer cited ids that are not in the papers: {sorted(invented)}. "
            "Answer again citing only provided ids."
            if invented
            else ""
        )
        draft, completion = client.complete_structured(
            model=FOLLOWUP.model,
            system=FOLLOWUP.system,
            prompt=prompt + retry,
            output_type=FollowUpDraft,
            max_tokens=1000,
        )
        invented = invented_citations(draft.answer, known)
        ctx.record(
            "followup",
            f"ungrounded citations: {sorted(invented)}"
            if invented
            else f"answer citing {len(cited_ids(draft.answer))} papers",
            completion,
            model=FOLLOWUP.model,
            version=FOLLOWUP.version,
        )
        if not invented:
            return draft
    raise UngroundedCitations(
        f"follow-up cites unknown ids after repair: {sorted(invented)}",
        spent_usd=ctx.spent_usd,
        trace=list(ctx.trace),
    )
