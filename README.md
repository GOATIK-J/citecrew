# 🔎 CiteCrew

**A multi-agent research team that writes cited briefs and checks every sentence of its own work.**
A planner splits your question into sub-questions, parallel researcher agents search the web and save *verbatim* quotes, a writer drafts a brief that cites `[S#]` after every sentence, and a verifier checks each sentence against the saved quotes. Sentences that fail go back to the writer (max 2 rounds) and are dropped if they still fail. Every LLM call goes through one shared token and call budget.

Built for the capstone of *Multi-agent systems: build an AI research team* (Homingo Learn). Python 3.11+, provider-agnostic LLM client, Streamlit UI.

**Live demo:** <PASTE YOUR STREAMLIT URL HERE>  ·  **Offline example:** click *Load example run* (free, no API key)

![Report view](docs/screenshot_report.png)
![Verification table](docs/screenshot_verification.png)

## Architecture

```mermaid
flowchart TD
    Q[User question] --> P[Planner - LLM]
    P -->|raw JSON| PP["parse_plan()<br/>(PlanError: one retry with the error as feedback)"]
    PP -->|"tasks T1..Tn"| H
    subgraph H["For each task, in parallel threads"]
        E["envelope {task_id, question, why, feedback?}"] --> HO["handoff()<br/>validate_result + retry policy"]
        HO --> R["researcher worker<br/>LLM tool loop"]
        R <--> TB["ToolBox: web_search, fetch_page<br/>validation, cache, per-agent cap"]
    end
    H -->|"valid notes"| M["Memory.add()<br/>canonical URLs, S-ids, dedupe"]
    M --> W["Writer - LLM<br/>notes only, [S#] after every sentence"]
    W --> V["check_report()<br/>ok / uncited / unknown_id / unsupported"]
    V -->|"not ok, max 2 rounds"| W
    V -->|"still not ok"| D["drop failing sentences<br/>run marked degraded"]
    V -->|ok| O
    D --> O["Output: report + sources +<br/>verification table + budget + trace"]
    B(["TeamLLM + Budget<br/>check, call, charge"]) -.-> P
    B -.-> R
    B -.-> W
```

### Data flow

1. **Plan.** `TeamLLM.ask("planner", …)` returns raw text; `parse_plan` extracts JSON, drops duplicate questions, renumbers `T1..Tn`. A `PlanError` triggers one retry that shows the model its own mistake.
2. **Research.** Each task becomes an *envelope* and runs through `handoff()` in a `ThreadPoolExecutor`. The worker (`researcher.py`) loops over tool calls (max 6 turns). **A note survives only if its quote appears word for word on a page that worker actually fetched** (checked in code, not trusted to the model).
3. **Memory.** Valid notes go into `Memory`: URLs are canonicalised, sources get ids `S1, S2…`, duplicate quotes are dropped.
4. **Write and verify.** The writer sees only the notes. `check_report` grades every sentence; failures are sent back with their statuses (max 2 rounds), then dropped.
5. **Budget.** `TeamLLM` does `budget.check(agent)`, the call, then `budget.charge(agent, tokens)`, with the budget guarded by a lock. `BudgetExceeded` is caught by the orchestrator, which finishes with whatever notes exist and marks the run **partial**.

## Course modules → code → guarantee

| Module | File | Guarantee it enforces |
|---|---|---|
| 0 Plan | `src/team/plan.py` | Planner output becomes a clean, de-duplicated, gap-free `T1..Tn` list (capped at `max_tasks`) or raises **only** `PlanError`. |
| 1 Handoff | `src/team/handoff.py` | A worker result is validated against a contract; `handoff()` **never raises**: transient errors retry unchanged, invalid results retry with feedback, bugs fail at once, the caller's envelope is never mutated. |
| 2 Toolbox | `src/team/toolbox.py` | Tool calls are checked in a fixed order (unknown tool → arguments → cache → per-agent cap → call). Cache hits are free, failures count against the cap but are never cached, a bool is not an int. |
| 3 Memory | `src/team/memory.py` | One id per canonical source; the same quote from the same source is stored once; dropped notes consume no id. |
| 4 Verify | `src/team/verify.py` | Every sentence gets exactly one status (uncited → unknown_id → unsupported → ok); an empty report is never "ok". |
| 5 Budget | `src/team/budget.py` | Spend is bounded per run, per call count and per role; `check` raises in the order total → calls → agent; `remaining` never goes below 0. |

New components: `llm.py` (Anthropic and OpenAI-compatible adapters, `FakeLLM`), `team_llm.py`, `tools.py` (web search and SSRF-guarded fetch), `prompts.py`, `researcher.py`, `orchestrator.py`, `app.py`, `cli.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                 # all tests run offline
```

**Offline, free (scripted model + canned pages):**
```bash
python -m team --fake --flawed --out report.md        # needs: pip install -e .   (or: PYTHONPATH=src python -m team ...)
python cli.py --fake --flawed --out report.md         # works without installing
```
`--flawed` makes the first draft contain two bad sentences so you can watch the repair loop fix them.

**Live (real model + real web):** copy `.env.example` to `.env`, set `LLM_PROVIDER`, `LLM_MODEL` and the matching key (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`), optionally `TAVILY_API_KEY` (otherwise the free `ddgs` library is used), then:
```bash
python cli.py "Why do transformers use positional encodings?" --out report.md --budget 60000 --max-tasks 3
streamlit run app.py
```
Gemini and other OpenAI-compatible APIs work via `LLM_PROVIDER=openai` plus `LLM_BASE_URL`.

## Sample question and output

> **Question:** How does retrieval-augmented generation reduce hallucinations, and where does it still fail?

> ⚠️ This sample is **offline demo data**: it was produced by the scripted FakeLLM and canned example.org pages through the real orchestrator, verifier and budget. See `examples/sample_report.md` and `examples/sample_run.json`. Regenerate it from a live run with `python cli.py --save examples/sample_run.json --out examples/sample_report.md` (no `--fake`).

The first draft contained one uncited and one unsupported sentence; the repair round removed them (`repair rounds: 1`). Final verification table:

| status | support | cites | sentence |
|---|---|---|---|
| ok | 1.00 | S1 | Retrieval-augmented generation (RAG) combines a language model with a retriever that fetches re... |
| ok | 1.00 | S1 | The retrieved passages are placed in the prompt so the model can ground its answer in external ... |
| ok | 1.00 | S1 | Grounding answers in retrieved passages reduces hallucinations because the model can copy facts... |
| ok | 1.00 | S2 | Retrieval quality limits answer quality: if the retriever returns irrelevant passages, the mode... |
| ok | 1.00 | S2 | Models can ignore correct evidence and prefer their own memorised beliefs, a failure known as c... |
| ok | 1.00 | S3 | Documents are split into chunks before indexing, and chunk size affects retrieval quality. [S3] |
| ok | 1.00 | S3 | Hybrid retrieval combines keyword search with embedding similarity to catch both exact terms an... |
| ok | 1.00 | S4 | Grounded generation is evaluated by checking whether each claim in an answer is supported by th... |
| ok | 1.00 | S4 | Faithfulness metrics compare answer sentences with source passages, while retrieval metrics suc... |

Budget: 11,268 tokens used, 15 LLM calls, 8 real tool calls and 1 cache hit (researchers T1 and T2 read the same page).

## Limits and honesty notes

- **`check_report` measures word overlap, not truth.** An `ok` sentence shares at least 30% of its content words with the quotes it cites. It cannot detect a paraphrase that reverses the meaning, a quote that is itself wrong, or a sentence that cites the right source for the wrong reason. Human review is still needed.
- **The quote rule is also mechanical:** a note is kept only if its quote is on a page the researcher fetched. That stops invented quotes, but a source can still be low quality or the quote taken out of context.
- **Sentence splitting is simple** (it splits at ., ! or ? followed by a space), so abbreviations like "e.g." can create extra short sentences.
- **SSRF guard:** `fetch_page` allows only http(s) on ports 80/443, rejects embedded credentials, resolves the host and refuses non-public addresses, and re-checks every redirect hop. It resolves DNS before connecting, so a hostile DNS server that changes its answer between the check and the connection (DNS rebinding) is a residual risk.
- **Budget is checked before each call and charged after it**, so parallel agents can overshoot the total by roughly one call each. The caps bound spend; they are not exact to the token.
- The public demo can spend real money, so it is capped (see Deployment).

## Deployment (Streamlit Community Cloud)

1. Push this repo to a **public** GitHub repository.
2. On <https://share.streamlit.io> choose *Create app*, pick the repo, branch `main`, main file `app.py`.
3. In *Advanced settings → Secrets* paste (never commit these):
   ```toml
   LLM_PROVIDER = "anthropic"
   LLM_MODEL = "claude-haiku-5-5"
   ANTHROPIC_API_KEY = "sk-ant-..."
   TAVILY_API_KEY = "tvly-..."          # optional
   DEMO_TOTAL_TOKENS = "60000"
   ```
   Also set a **monthly spend limit** in your provider's console. That is the hard stop; the in-app limits are the soft one.
4. **Demo safeguards in `app.py`:** per-run budget (`DEMO_TOTAL_TOKENS`, `DEMO_MAX_CALLS`), `max_tasks=3`, question length cap (300 chars), per-session cooldown and run limit, a process-wide daily run limit, and the free example fallback if a live run fails.
5. **Smoke test:** open the deployed URL in a private window, click *Load example run*, then run one live question.

## Repo layout

```
src/team/   plan handoff toolbox memory verify budget   (six course modules)
            llm team_llm tools prompts researcher orchestrator   (new components)
            demo factory render progress cli             (offline demo data, wiring, output)
app.py  cli.py  tests/  examples/  docs/
```

## License

MIT
