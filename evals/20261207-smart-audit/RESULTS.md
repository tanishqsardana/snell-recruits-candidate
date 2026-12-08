# Smart-tier audit, 2026-12-07

Batch file only, one pass, config `a8167ade98f6`, no reruns, nothing tuned afterwards.
Dev was not run. Commands and source hashes are in `MANIFEST.json`; `src-as-run/` is
the code that produced this run.

## What ran

| Step | Calls |
|---|---|
| Triage | 15 threads per fast call |
| Comment checks | up to 10 threads per fast call, by check type |
| Docs draft | 1 fast call per thread |
| Docs audit | 6 threads per **smart** call |

The only difference from `evals/20261207-batched-triage-checks` is the audit: smart tier
instead of fast, and shared between six threads instead of one call each. One smart
audit per thread would cost 27 x $0.01 = $0.27, which is over the $0.15 budget.

## Result against the fast-audit run

| | Fast audit, per thread | Smart audit, 6 per call |
|---|---|---|
| Calls | 68 fast | 41 fast + 5 smart = 46 |
| Spend | $0.068 | $0.091 |
| answer / abstain / other | 22 / 13 / 10 | 20 / 15 / 10 |
| Wall clock | 91 s | 181 s |

- All 35 drafts are identical to the fast-audit run's, and so are triage, routes and all
  ten comment-route outcomes including the four summaries. Every difference below is
  the auditor's.
- 27 drafts reached the audit in both runs. The two auditors disagreed on 6.
- No call failed, no reply was unreadable, no thread was left out or asked again alone.

## The six disagreements

| Thread | Fast audit | Smart audit | What the smart auditor said | My reading |
|---|---|---|---|---|
| t33 | pass | reject | The passages do not say the default retry policy covers 503s | Right. This is the claim flagged as at risk in the last review |
| t35 | reject | pass | | Right. The passage says `messages` is "LLM tokens + metadata"; the fast auditor quoted that line and still called the claim unsupported |
| t39 | reject | pass | | Right. The draft names dynamic `interrupt` and `Command(resume=...)`, each with a quote that says so |
| t28 | pass | reject | The passages do not say `.with_config()` sets the limit "once for all invocations" | Strict. The detail is not stated; the answer looked sound to me |
| t34 | pass | reject | The passages do not say the Functional API gives "resume-after-crash" | Strict. The quote behind that claim does not say it; the answer looked sound to me |
| t56 | pass | reject | The passages say nothing about compile time | Too strict, in my view. "Can be set at runtime" does answer "do I have to set it at compile time" |

All six smart verdicts follow the audit prompt as written ("if one detail is missing,
the claim is unsupported"). The fast auditor made three errors against that rule:
it passed t33's unsupported claim and rejected t35 and t39.

## Content review

This is separate from action agreement. I did not have the held-out fact lists.

- 18 of the 20 answers are the same text as in the fast-audit run and were reviewed
  there: 17 clean, and t46 with a dangling "Here is the correct way to define your
  `State`:" line that no code follows. The smart audit did not flag t46; it is a
  wording problem, not an unsupported claim.
- The two new answers, read claim by claim against their quotes and the question:
  t35 and t39 are both carried by their quotes and on target. t35 names the mode but
  gives no code.
- No answer in this run is one I would flag as at risk. t33 now abstains.

## Reading

- Answers went from 22 to 20: four removed, two added.
- By my reading, one of the four removed was a real problem (t33) and three were
  probably correct answers lost to strictness (t28, t34, t56). Both added look correct.
- Scored at +1 / 0 / -3: the three lost cost 3, the two gained add 2, and t33 is worth
  +3 if it would have been marked wrong and -1 if it would have been marked right.
  So between -2 and +2 on this file, by my estimate. There is no gold for the batch
  file, so this is not a measured score.
- The auditor's verdicts are judgement, and in a shared call it can see other threads'
  passages. The six disagreements all give reasons that fit the thread's own passages,
  but a wrong "supported" based on a neighbour's passage would not show in the log.
- One run, and the smart tier does not run at temperature 0, so its verdicts may vary
  between runs.
