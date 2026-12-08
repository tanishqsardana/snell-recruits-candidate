# Batched run, 2026-12-07

One pass per file, config `f336f60e7da8`, no reruns, nothing tuned afterwards.
Commands and source hashes are in `MANIFEST.json`.

## What changed

Every model step shares calls between threads (`src/batch.py`):

| Step | Before | Now |
|---|---|---|
| Triage | 1 fast call per thread | 15 threads per fast call |
| Comment checks | 1 fast call per thread | up to 10 threads per fast call, by check type |
| Docs draft | 1 fast call per thread | 5 threads per **smart** call |
| Docs audit | 1 fast call per thread | 6 threads per fast call |

The stage-four rules (quote check, named-term check, audit verdicts) are unchanged.
The system prompts gained the batch rules and "the result for a thread is" wording.

## What to compare it with

Not `evals/20261207-tightened`. The working tree this change started from was the
pre-tightening stage four: that eval's abstain codes (`term_not_in_cited_passage`)
are not in the tree. The like-for-like unbatched runs are:

- batch: `logs/run-20261207T222149.jsonl`, config `cb223a3f8658`. It matches
  `evals/baseline-pre-tightening/batch_log.jsonl` answer for answer (45 of 45).
- dev: `evals/baseline-pre-tightening/dev_log.jsonl`. It logs no config id; I am
  assuming it is the same code because its batch file matches.

`src-before-batching/` is that code, rebuilt from this session. Its config id
computes to `cb223a3f8658` and its four changed files have the original line counts.

## Calls and cost

| | Unbatched | Batched |
|---|---|---|
| batch file: calls | 117 fast | 11 fast + 7 smart = 18 |
| batch file: spend | $0.117 | $0.081 |
| dev file: calls | 38 fast | 5 fast + 3 smart = 8 |
| dev file: spend | $0.038 | $0.035 |
| batch file: wall clock | not recorded | 225 s (limit 600 s) |

No call failed, no reply was unreadable, no thread was left out of a reply, and no
thread had to be asked again alone. No result was structurally invalid.

## Actions

| | answer | abstain | other three actions |
|---|---|---|---|
| dev, unbatched | 7 | 4 | 4 |
| dev, batched | 4 | 7 | 4 |
| dev, tightened (different rules) | 1 | 10 | 4 |
| batch, unbatched | 22 | 13 | 10 |
| batch, batched | 21 | 14 | 10 |
| batch, tightened (different rules) | 9 | 26 | 10 |

Dev action agreement with gold: **12/15 unbatched, 9/15 batched**. Neither run took an
action that disagrees with gold; every miss is an abstention where gold says `answer`.

- Dev, lost: t08, t10 (audit), t11, t14 (quote check). Gained: t06.
- Batch, lost: t17, t25, t28 (audit), t37 (quote check). Gained: t16, t24, t39.
- Triage: one label changed in each file (t02, t56: `technical_help` to
  `bug_investigation`, both still `open`). No thread changed route.
- All ten threads on the comment routes kept their action, in both files.

## Why the eight threads were lost

- **t37**: quoted a sentence from t38's passages, which were in the same call. This is
  one thread's material leaking into another. The per-thread quote check caught it.
- **t11**: the quote is real but cited as passage 2; it is in passage 1.
- **t14**: quoted a line of code that is nowhere in the snapshot.
- **t25, t28**: the claim announced a code example and did not contain one.
- **t08**: the auditor objected that the example used the docs' field name, not the user's.
- **t10, t17**: the auditor found the passages did not show what the claim described.

## Content review

This is separate from action agreement. I read all 25 answers (4 dev, 21 batch) claim
by claim against the quotes logged as their evidence, and against the question asked.
I did not have the held-out fact lists, and I did not reread the full passages around
each quote.

- 24 of 25: every claim is carried by its quotes and the reply addresses the question.
- **t33 (batch) is at risk.** The user asks about retrying a node. The reply shows
  `RetryPolicy` attached to a `@task` and never says how to attach it to a node. It also
  says the default policy covers "the 503s you're seeing"; the quote says only
  "specific network errors".
- Some replies state what the quotes imply rather than say: t24 ("does not create its
  tables automatically"), t16 ("before compiling"), t06 (the resume config carries the
  same `thread_id`). I believe these are correct. They are the kind of inference the
  tightened audit rejected.
- t60's second paragraph reads badly: code fragments strung into one sentence.

The unbatched run's answers were not reviewed, so this is not a content comparison
between the two runs.

Added after the next run: this review did not cover the four `escalate_contested`
summaries, which are also scored on content. They are the same text as in
`evals/20261207-batched-triage-checks`; its `RESULTS.md` reviews them, and also
reviews the unbatched answers.

## Reading

- Calls fell from 117 to 18 and spend from $0.117 to $0.081. Both runs are under the
  $0.15 budget, so the saving does not change the score by itself.
- Smart-tier drafts did not produce more answers than fast-tier drafts under the same
  rules: 3 fewer on dev, 1 fewer on batch.
- This is one run per file, the smart tier does not run at temperature 0, and dev is 15
  threads. One fewer on batch is within noise. Three fewer on dev is the number to take
  seriously.
- Batching and the tier change are confounded. Three of the eight losses are quote-check
  failures of a kind sharing a call could cause, and t37 certainly was.
- Triage and the comment checks behaved the same batched as unbatched on these 60 threads.
