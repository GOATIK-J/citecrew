<div align="center">

# 🔎 CiteCrew

**A team of AI agents that researches a question, writes a cited brief, and then fact-checks its own sentences.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-188%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

[**Live demo →**](https://citecrew-xpggqf4wfe6txtymyd3d6c.streamlit.app/)

![CiteCrew report view](docs/screenshot_report.png)

</div>

## What it does

Ask a research question. CiteCrew splits it into sub-questions, sends parallel researcher agents to search the web and read pages, and has a writer draft a short brief that cites a source after **every** sentence. A verifier then checks each sentence against the quotes the researchers saved. Sentences that fail go back to the writer for repair, and any that still fail are dropped.

You get four things back: the **report**, a **source list**, a **per-sentence verification table**, and a **budget summary** showing what the run cost.

![Verification table](docs/screenshot_verification.png)

## Why it's built this way

- **Evidence is real page text.** A researcher's note is kept only if its quote appears word for word on a page that agent actually fetched. This is enforced in code, not left to the prompt, so invented quotes never reach the writer.
- **Verification is deterministic.** Every sentence gets exactly one status (`ok`, `uncited`, `unknown_id` or `unsupported`) from a cheap, testable check, not another model's opinion.
- **One failure doesn't sink the run.** Each research task runs behind a handoff layer with validation and a retry policy. A failed worker becomes a status, not a crash.
- **Spending is capped.** Every LLM call passes through one shared budget (total tokens, call count, per-role caps). When it runs out, the run finishes with the notes it has and is marked *partial*.
- **Provider-agnostic.** Anthropic and any OpenAI-compatible API (OpenAI, Gemini, Groq, OpenRouter…) work through one small client interface. An offline `FakeLLM` runs the whole pipeline for free.

## Architecture

```mermaid
flowchart TD
    Q[User question] --> P[Planner - LLM]
    P -->|raw JSON| PP["parse_plan()<br/>one retry on PlanError"]
    PP -->|"tasks T1..Tn"| H
    subgraph H["Each task, in parallel threads"]
        E["envelope {task_id, question, why, feedback?}"] --> HO["handoff()<br/>validate + retry policy"]
        HO --> R["researcher worker<br/>LLM tool loop"]
        R <--> TB["ToolBox: web_search, fetch_page<br/>validation, cache, per-agent cap"]
    end
    H -->|"valid notes"| M["Memory<br/>canonical URLs, S-ids, dedupe"]
    M --> W["Writer - LLM<br/>notes only, [S#] after every sentence"]
    W --> V["check_report()<br/>ok / uncited / unknown_id / unsupported"]
    V -->|"not ok, max 2 rounds"| W
    V -->|"still not ok"| D["drop failing sentences<br/>run marked degraded"]
    V -->|ok| O
    D --> O["report + sources +<br/>verification table + budget + trace"]
    B(["TeamLLM + Budget<br/>check, call, charge"]) -.-> P
    B -.-> R
    B -.-> W
```

### Components and the guarantees they enforce

| Component | File | Guarantee |
|---|---|---|
| Plan parser | `src/team/plan.py` | Planner output becomes a clean, de-duplicated, gap-free `T1..Tn` list (capped at `max_tasks`), or raises **only** `PlanError`. |
| Handoff | `src/team/handoff.py` | Worker results are validated against a contract. `handoff()` **never raises**: transient errors retry unchanged, invalid results retry with feedback, bugs fail at once, and the caller's envelope is never mutated. |
| Toolbox | `src/team/toolbox.py` | Calls are checked in a fixed order (unknown tool → arguments → cache → per-agent cap → call). Cache hits are free; failures count against the cap but are never cached. |
| Memory | `src/team/memory.py` | One id per canonical source; the same quote from the same source is stored once; dropped notes consume no id. |
| Verifier | `src/team/verify.py` | Every sentence gets exactly one status; an empty report is never "ok". |
| Budget | `src/team/budget.py` | Spend is bounded in total, by call count and by role; `remaining` never goes below zero. |
| Tools | `src/team/tools.py` | `fetch_page` blocks private and local addresses (SSRF guard), re-checks every redirect, and enforces timeout and size limits. |
| Researcher | `src/team/researcher.py` | Tool-use loop that drops any note whose quote is not on a fetched page. |
| Orchestrator | `src/team/orchestrator.py` | Plan → parallel research → write → verify → repair → degrade, with partial results on budget exhaustion. |

## Quick start

```bash
git clone https://github.com/GOATIK-J/citecrew.git
cd citecrew
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Try it offline (free, no API key):**

```bash
python cli.py --fake --flawed --out report.md
```

This runs the real orchestrator, verifier and budget with a scripted model and canned pages. `--flawed` makes the first draft contain two bad sentences so you can watch the repair loop fix them.

**Run it live:** copy `.env.example` to `.env`, set a provider and key, then:

```bash
python cli.py "Why do transformers use positional encodings?" --out report.md --max-tasks 3
streamlit run app.py
```

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `anthropic` or `openai` (the latter also covers any OpenAI-compatible API via `LLM_BASE_URL`) |
| `LLM_MODEL` | Model name for that provider |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Key for the chosen provider |
| `TAVILY_API_KEY` | Optional. Without it, search falls back to the free `ddgs` library |
| `DEMO_*` | Optional limits for the Streamlit app: tokens, calls, tasks, question length, runs per session |

## Example

> **Question:** How does retrieval-augmented generation reduce hallucinations, and where does it still fail?

The sample below comes from the offline demo mode (scripted model, canned pages), so the sources are placeholders. The first draft contained one uncited and one unsupported sentence; one repair round removed them.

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

**Budget:** 11,268 tokens, 15 LLM calls, 8 tool calls (1 cache hit).
Full output: [`examples/sample_report.md`](examples/sample_report.md) · raw data: [`examples/sample_run.json`](examples/sample_run.json)

## Testing

```bash
pytest
```

188 tests run fully offline. They cover every rule of the core modules, the orchestrator (happy path, planner retry, a failing researcher, budget exhaustion, repair and degraded runs), the SSRF guard and the LLM adapters against mocked HTTP.

## Project structure

```
src/team/
  plan.py  handoff.py  toolbox.py  memory.py  verify.py  budget.py   core modules
  llm.py  team_llm.py  tools.py  prompts.py  researcher.py  orchestrator.py
  demo.py  factory.py  render.py  progress.py  cli.py
app.py        Streamlit UI
cli.py        command-line entry point
tests/        offline test suite
examples/     saved sample run and report
docs/         screenshots and design notes
```

## Limitations

- **The verifier measures word overlap, not truth.** An `ok` sentence shares at least 30% of its content words with the quotes it cites. It cannot catch a paraphrase that reverses the meaning, a source that is itself wrong, or a quote taken out of context. Treat it as a first filter, not a substitute for reading the sources.
- **Sentence splitting is simple.** It splits at `.`, `!` or `?` followed by a space, so abbreviations such as "e.g." can produce extra short sentences.
- **DNS rebinding.** The SSRF guard resolves a host before connecting, so a hostile DNS server that changes its answer in between is a residual risk.
- **Budgets bound spending but are not exact.** Limits are checked before each call and charged after, so parallel agents can overshoot by about one call each.

## License

MIT © Gatik Johar
