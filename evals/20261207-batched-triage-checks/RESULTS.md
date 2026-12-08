# Batched triage and comment checks, per-thread docs route, 2026-12-07

Batch file only, one pass, config `4e7ae83d2286`, no reruns, nothing tuned afterwards.
Dev was not run. Commands and source hashes are in `MANIFEST.json`; `src-as-run/` is
the code that produced this run.

## What ran

| Step | Calls |
|---|---|
| Triage | 15 threads per fast call |
| Comment checks | up to 10 threads per fast call, by check type |
| Docs draft | 1 fast call per thread |
| Docs audit | 1 fast call per thread |

Triage and check prompts are those of `evals/20261207-batched`. The docs route is the
pre-batching code: `src/answer.py` is byte-identical to it. No smart-tier calls.

## Result against the unbatched run

The unbatched run of the same rules is `logs/run-20261207T222149.jsonl`
(config `cb223a3f8658`).

| | Unbatched | This run |
|---|---|---|
| Calls | 117 fast | 68 fast |
| Spend | $0.117 | $0.068 |
| Triage calls | 45 | 3 |
| Comment-check calls | 10 | 3 |
| Draft calls | 35 | 35 |
| Audit calls | 27 | 27 |
| answer / abstain / other | 22 / 13 / 10 | 22 / 13 / 10 |
| Wall clock | not recorded | 91 s |

- Every one of the 45 actions is the same, and every abstention has the same reason code.
- All 22 answers are the same text, character for character.
- One triage label differs (t56: `technical_help` to `bug_investigation`, still `open`).
  It does not change the route.
- No call failed, no reply was unreadable, no thread was left out or asked again alone.

## What did change: the four engineer summaries

The `escalate_contested` summaries come from the batched escalation check, and all four
differ from the unbatched run's. Each lists one observation fewer (5, 5, 5, 6 unbatched;
4, 4, 4, 5 here). They are the same text as in `evals/20261207-batched`.

| Thread | Observation no longer listed | Still conveyed elsewhere in the summary? |
|---|---|---|
| t27 | brid_ka's suggestion that wrapper node vs direct add explains the difference | Yes: both setups are listed and named in "Still open" |
| t30 | lars_nb's note that nobody has posted a minimal reproduction | Yes: in "Still open" |
| t48 | elke_vr's clarification that the charge comes before the interrupt | Yes: in the reported behaviour |
| t51 | amaia_ds's first suggestion of proxy buffering | Partly: the ingress-buffering test and its result are listed |

One statement is not in its thread: t30's "Still open" says "Python versions differ
between reporters". Only one person gives a version; he asks the others for theirs.
The unbatched summary hedged this ("may relate to Python version").

## Content review

This is separate from action agreement. I read all 22 answers claim by claim against
their logged quotes and the question, and the four summaries against their threads.
I did not have the held-out fact lists, and I did not reread the full passages around
each quote. Because the answers are identical to the unbatched run's, this review
covers that run's answers too.

- 20 of 22 answers: every claim is carried by its quotes and the reply addresses the question.
- **t33 is at risk.** The user asks about retrying a node. The reply attaches
  `RetryPolicy` to a `@task` and never says how to attach it to a node. It says the
  default policy "would cover cases like the 503 errors", where the quote says only
  "specific network errors", and it mentions `.result()`, which no quote shows.
- **t46 has a dangling line.** One paragraph reads "Here is the correct way to define
  your `State`:" and no code follows, because the code is only in the quote. The
  paragraphs around it still name the fix (`add_messages` from `langgraph.graph.message`).
- The four summaries are accurate about who reported what, apart from the t30 statement above.

## Reading

- Batching triage and the comment checks removed 49 of 117 calls and changed no action
  and no answer on this file.
- The one visible effect is thinner engineer summaries. That lane is scored on content,
  and the escalation check accounts for only 3 of the 49 calls saved.
- This is one run of 45 threads. Dev was not run on this configuration, so there is no
  gold comparison for it.
