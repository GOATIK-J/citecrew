# Design notes (for explaining and defending the project)

**Why multiple agents?** Planner, researcher and writer have different jobs and different failure modes. Splitting them lets researchers run in parallel threads and lets each role get its own token cap (`per_role` in `Budget`).

**Why is verification in code and not another LLM?** An LLM judge can be fooled by the same fluent text it is grading. `check_report` is cheap, deterministic and testable, and it fails loudly on the cases it can see: no citation, a made-up source id, or a sentence that shares almost no words with its quote. It cannot judge truth. The README says so.

**Why enforce "verbatim quote" in `researcher.py` and not only in the prompt?** Prompts are requests; code is a guarantee. A quote that is not on any page the worker fetched is dropped, so the evidence in `Memory` is always real page text.

**Why does `handoff` never raise?** One failed researcher must not kill the run. Every outcome is a status (`done`, `partial`, `invalid`, `failed`) the orchestrator can count and report.

**Why is the cache shared between agents?** Two researchers asking for the same page should pay for it once; the sample run shows one cache hit.

**What happens when money runs out?** `BudgetExceeded` is raised by `check` before a call. The worker returns it as a failed task; the orchestrator keeps the notes it has, writes from them (or builds a plain bullet report if the writer itself is out of budget), and marks the run `partial`.

## Questions to be ready for

- What does `support: 0.31` mean, and why is 0.3 the threshold? (Share of the sentence's content words found in the cited quotes. 0.3 is a tunable default, not a proven optimum.)
- Give a sentence that passes `check_report` but is wrong. (Reverse the meaning with the same words: "Retrieval does not reduce hallucinations. [S1]" passes on overlap.)
- How would you make it better? (Entailment model or LLM judge as a second check, source quality scoring, per-claim quote highlighting, evaluation set with known answers.)
- How do you stop the public demo from draining your account? (In-app caps plus a hard spend limit at the provider.)
