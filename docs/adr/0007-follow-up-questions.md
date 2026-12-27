# ADR 0007: Follow-up questions about what is on screen

Date: 2026-12-27
Status: accepted

## Context

A finished map or answer raises the next question: which of these needs no retraining, how does
the second one differ. Until now the only way to ask was a new full question, which plans, searches
and reads from scratch, costs $0.03 to $0.07, and forgets what the reader was looking at.

The research-copilot plan had listed chat over a map as a non-goal. The reason was state: saved
conversations need accounts and storage, which ADR 0001 keeps out. Neither is needed if nothing is
saved.

## Decision

Add `POST /api/followup`. It answers from the papers on the reader's screen and from nothing else.

- **No search and no loop.** The browser sends paper ids. The server reads those abstracts from the
  vector store, keeps the 12 closest to the question, and makes one Sonnet call. The open paper and
  papers cited earlier in the conversation keep their place, so "the second one" still means
  something. When some papers were left unread, both the model and the reader are told.
- **The server keeps no conversation.** The browser holds it and sends the last three turns with
  each question. A refresh forgets it. The job row that carries a question to the worker expires
  after a day, like every other job.
- **The browser is not trusted.** Abstracts are read by id, never accepted as text. The screen text
  and earlier answers do come from the browser, so they are length-capped, escaped like an abstract,
  and stripped of citations to papers that are not in the evidence. The answer passes the same
  invented-citation check as a brief: one repair, then failure.
- **It says when the papers fall short.** The model returns `covered` and a version of the question
  that stands on its own. The interface offers to run that through the full question pipeline, and
  what it finds joins the map. That second run is always the reader's choice, because it is the
  expensive one.
- **Same guards.** It counts toward the daily budget and the rate limit, with its own cap per
  question. It is never cached: the same words mean something else on another screen.

## Consequences

The first three live follow-ups cost $0.017 to $0.019 each and took 3 to 10 seconds, against $0.03
to $0.07 and about 30 seconds for a full question. Three questions are a smoke test, not a benchmark.

Quality is not measured. The golden set covers full questions only, so the citation check
guards against invented sources but not against a weak answer. Follow-up cases belong in the golden
set before this prompt is tuned.

Answers are as shallow as abstracts are, and the prompt tells the model to say so when a question
needs the full paper.

The API has to be deployed before the frontend, or the question box has nothing to call.
