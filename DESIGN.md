# Design

Since the idea is to run this unsupervised, I look back upon how, if someone has to go over a bunch of these outputs, what evidence could someone trust without rechecking? 

Therein lay, for me, the line between what goes through an LLM and what goes through a policy check. Cheap early inputs, like the triage process, lie with an LLM but get checked multiple times by evidence sourcing and policy gates.

A critical final audit/check by the smart model is responsible for turning an answer into an abstention. Everything that could be checked mechanically has been done, but what's left is whether a passage actually states a claim and has the solution for it. In the worst-case scenario, it's a lost +1 rather than a -3.

## Intent taxonomy and action mapping

Each thread gets two labels:

- **Intent:** `how-to`, `bug`, `needs a person`, `unclear`
- **Status:** `open`, `resolved`, `unresolved`, `disputed`, `unclear`

Both are necessary because the same bug report requires different handling before and after a fix is confirmed.

The labels do not determine the outcome. They only select which question to ask next, using the original thread as the source of truth.

- **Resolved:** Did the fix work, and has nobody reopened the issue?
- **Needs a person:** Is the request still outstanding?
- **Live bug:** Is there a concrete problem with actionable observations an engineer can use?
- **Everything else:** Refer to the documentation.

The labels are intentionally coarse but offer a clear path to resolution. Topic modeling of the talks was considered but eventually let go, based on data size. I think correlation between the thread and some particular topics could have led to some interesting actions.

## Calibration and abstention

Abstain is the default. Nothing chooses it. A thread gets an action only if every check on the way passes, and the first one that fails writes down why.

At +1/−3, acting only pays if I'm right more than 75% of the time, 4p-3=0. The best method would have been to put a score somewhere based on a couple of factors, but instead of that, the intent behind the math came through for me in trying to make it much more robust. That's why gates exist across the pipeline.

We answer only when we can show where every sentence came from and a second reader agrees. So we stay quiet in four cases: the docs we found don't cover it(t18, t22, t32, t40, t45, t49), the reply says more than the docs do(t16, t24, t28, t33, t34, t52, t56), the user names something the docs never mention(t47), or we can't point to the exact words(t38).


## Batch strategy and cost

Calls are priced flat, so I packed the cheap, low-risk work: 15 threads per triage call, up to 10 per comment check. Actions and answers didn't change, though engineer summaries got slightly thinner. Had started with 117 checks all through fast model initally. Ended with 47((3+3+35)+(6))

I did not keep drafts packed. One draft quoted a passage belonging to the thread next to it. The quote check caught it, but I'd rather it couldn't happen. So each draft gets its own cheap call, and the expensive model audits six at a time, where a second opinion protects against the −3.

The batch costs $0.091 of $0.15 and takes three minutes. Didn't cluster or cache. Choice between how to batch in calls was.

## Observability

| Field | Question it answers |
| --- | --- |
| `thread_id`, `ts` | Which thread, and when was it written? |
| `config_id` | Did two nights use the same prompts, models, batch sizes, and budget? If not, don't compare them. |
| `action`, `answer`, `summary` | What did we do, and what exact text went out? |
| `comment_count`, `data_issues` | Was the input a lone post or a conversation, and was any of it broken? |
| `intent`, `status` | What did triage think the thread was? |
| `triage_failure` | Did triage's reply fail validation, and what did it say? |
| `route`, `route_reason` | Which check ran, and which rule sent the thread there? |
| `supporting_comments`, `conflicting_claims` | Which comments did triage point to before anything was verified? |
| `check_passed`, `abstain_code` | Did it act? If not, which single gate stopped it? This is the field I count. |
| `check_reason` | The same outcome, expressed in a human-readable sentence. |
| `evidence` | Which exact words justified the action, and who wrote them or which document contains them? Only quotes that passed the string check. |
| `findings` | What did each model produce: the retrieved passages and their scores, the draft's claims, and the auditor's verdict on each claim? |
| `check_failure` | Did a model return an unusable reply, and what was it? |
| `calls`, `batches` | Which calls included this thread, on which tier, and which other threads shared them? |

## Improvement loop

I read what the last run got wrong, make one general change, run once on frozen settings, and read what changed. The audit took three tries.

One answer bothered me (t33). A user asked how to retry a flaky node, and the reply said the default retry policy covers their 503s. The docs only say "specific network errors", and the cheap auditor passed it.

First I tightened the audit so every detail had to be stated outright in the cited passage. Answers fell from 22 to 9, and on dev it removed all seven answers it had been giving, each one a thread gold says to answer. I undid it. Then I gave the expensive model the drafting, which produced no more answers. So I changed only the judge: same audit prompt, expensive model, six threads to a call.

On the same 27 drafts the two auditors disagreed on six. The expensive one rejected t33 and cleared two the cheap one had wrongly thrown out, but also rejected three I think were fine. I can't say it raised the score. It put the stronger model at the gate where a mistake costs 3.

## Predicted held-out score

About 10 on the 45. One thing that gives me a bit of uncertainty is that there's no temperature for the smarter model, and that can affect what abstains versus what is considered as answers. I believe that the other escalation paths that I have, except for Answer, should be right, and then I'm leaning towards more than 60% on the ones that answer. 

## Assumptions

Gaming the system for the score rather than actual business outcomes.

Temperature is deprecated for Sonnet 5, so a little variation in terms of outputs.