"""Offline demo data: canned web pages and a role-aware scripted "LLM".

Used by `--fake` and by tests. It exercises the REAL orchestrator, handoff,
toolbox, memory, verifier and budget. Only the model and the web are replaced.
The pages live on example.org on purpose: nothing here is a real citation.
"""
import json
import re

from .llm import FakeLLM
from .tools import build_toolbox
from .verify import content_words

EXAMPLE_QUESTION = "How does retrieval-augmented generation reduce hallucinations, and where does it still fail?"

PAGES = {
    "https://docs.example.org/rag/overview": {
        "tags": "what works how reduce hallucination mechanism",
        "title": "Retrieval-augmented generation: overview",
        "text": (
            "Retrieval-augmented generation (RAG) combines a language model with a retriever that fetches "
            "relevant documents at query time. The retrieved passages are placed in the prompt so the model "
            "can ground its answer in external text instead of relying only on what it memorised during training. "
            "Grounding answers in retrieved passages reduces hallucinations because the model can copy facts "
            "from the evidence rather than guess them. RAG also lets a system use fresh or private documents "
            "without retraining the model."
        ),
    },
    "https://docs.example.org/rag/failure-modes": {
        "tags": "fail failure wrong limit problem",
        "title": "Where RAG still fails",
        "text": (
            "Retrieval quality limits answer quality: if the retriever returns irrelevant passages, the model "
            "may still produce a confident but wrong answer. Models can ignore correct evidence and prefer their "
            "own memorised beliefs, a failure known as context neglect. Long prompts filled with many passages "
            "can bury the relevant fact, so answers degrade when too much context is retrieved. Citations in a "
            "generated answer can be misleading, because a model may attach a source to a claim the source does "
            "not actually support."
        ),
    },
    "https://docs.example.org/rag/evaluation": {
        "tags": "evaluated evaluation metric judge",
        "title": "Evaluating grounded answers",
        "text": (
            "Grounded generation is evaluated by checking whether each claim in an answer is supported by the "
            "retrieved evidence. Faithfulness metrics compare answer sentences with source passages, while "
            "retrieval metrics such as recall at k measure whether the right passage was found. Human review "
            "remains the most reliable way to judge whether a citation truly supports a claim. Automatic checks "
            "based on word overlap are cheap but cannot detect paraphrased contradictions."
        ),
    },
    "https://docs.example.org/rag/chunking": {
        "tags": "design chunk quality affect",
        "title": "Chunking and retrieval design",
        "text": (
            "Documents are split into chunks before indexing, and chunk size affects retrieval quality. Small "
            "chunks give precise matches but can lose surrounding context, while large chunks keep context but "
            "dilute the match. Hybrid retrieval combines keyword search with embedding similarity to catch both "
            "exact terms and related meaning. Reranking models reorder the retrieved passages so the most "
            "relevant evidence appears first in the prompt."
        ),
    },
}

PLAN = [
    ("What is retrieval-augmented generation and how does it work?", "Defines the mechanism the brief explains."),
    ("How does retrieval reduce hallucinations in language models?", "Answers the first half of the question."),
    ("Where does retrieval-augmented generation still fail?", "Answers the second half of the question."),
    ("How are grounded answers evaluated and how does retrieval design affect quality?", "Explains how to judge and improve results."),
]


# ------------------------------------------------------------------ fake tools
def fake_search(query, limit=5):
    qwords = content_words(query)
    scored = sorted(
        PAGES.items(),
        key=lambda kv: -(3 * len(qwords & content_words(kv[1]["tags"])) + len(qwords & content_words(kv[1]["text"]))),
    )
    return [{"title": p["title"], "url": u, "snippet": p["text"][:120]} for u, p in scored[:limit]]


def fake_fetch(url):
    if url not in PAGES:
        raise ValueError(f"page not found: {url}")
    p = PAGES[url]
    return {"url": url, "title": p["title"], "text": p["text"], "truncated": False}


def demo_toolbox(max_calls_per_agent=8):
    return build_toolbox(max_calls_per_agent, search=fake_search, fetch=fake_fetch)


# ------------------------------------------------------------------ fake LLM
def _sentences(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


def _planner_reply():
    return json.dumps({"tasks": [{"question": q, "why": w} for q, w in PLAN]})


def _researcher_reply(messages):
    first = messages[0]["content"]
    task_id = re.search(r"task_id: (\S+)", first).group(1)
    question = re.search(r"question: (.*)", first).group(1)
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    searches = [m for m in tool_msgs if m["name"] == "web_search"]
    fetches = [m for m in tool_msgs if m["name"] == "fetch_page"]

    if not searches:
        return {"text": "", "tool_calls": [{"id": f"{task_id}-s", "name": "web_search", "args": {"query": question}}]}
    if not fetches:
        hits = json.loads(searches[0]["content"])
        n = 2 if task_id == "T4" else 1
        return {
            "text": "",
            "tool_calls": [
                {"id": f"{task_id}-f{i}", "name": "fetch_page", "args": {"url": h["url"]}}
                for i, h in enumerate(hits[:n])
            ],
        }
    qwords = content_words(question)
    notes = []
    for m in fetches:
        page = json.loads(m["content"])
        ranked = sorted(_sentences(page["text"]), key=lambda s: -len(qwords & content_words(s)))
        for sentence in ranked[:2]:
            notes.append({"claim": sentence, "quote": sentence, "url": page["url"], "title": page["title"]})
    return json.dumps({"task_id": task_id, "status": "done", "notes": notes})


def _tidy(draft):
    """Remove empty bullets and headings with no body, keep blank lines between sections."""
    lines = [ln for ln in draft.splitlines() if ln.strip() != "-"]
    out = []
    for i, ln in enumerate(lines):
        if ln.startswith("## "):
            nxt = next((x for x in lines[i + 1 :] if x.strip()), "#")
            if nxt.startswith("#"):
                continue
        out.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _writer_reply(messages, flawed):
    last = messages[-1]["content"]
    if "The verifier rejected" in last:  # revision: drop the rejected sentences from the previous draft
        draft = messages[-2]["content"]
        for line in re.findall(r"^- \[\w+\] (.*?)   \(", last, flags=re.M):
            draft = draft.replace(line, "")
        return _tidy(draft)
    first = messages[0]["content"]
    question = re.search(r"Question: (.*)", first).group(1)
    blocks = re.split(r"^\[(S\d+)\] ", first, flags=re.M)[1:]
    lines = [f"# Brief: {question}", ""]
    for sid, body in zip(blocks[0::2], blocks[1::2]):
        title = body.splitlines()[0].rsplit(" (", 1)[0]
        lines.append(f"## {title}")
        for claim in re.findall(r"^  - claim: (.*?) \|\| quote:", body, flags=re.M):
            lines.append(f"- {claim.rstrip()} [{sid}]")
        lines.append("")
    if flawed:  # a deliberately bad first draft so the repair loop has something to repair
        lines += [
            "## Summary",
            "- In short, retrieval makes language models reliable.",
            "- Quantum databases will replace every search engine by next year. [S1]",
        ]
    return "\n".join(lines)


def demo_responder(flawed=False):
    state = {"writer_calls": 0}

    def respond(system, messages, tools):
        role = system.split("\n", 1)[0].replace("ROLE:", "").strip()
        if role == "planner":
            return _planner_reply()
        if role == "researcher":
            return _researcher_reply(messages)
        state["writer_calls"] += 1
        return _writer_reply(messages, flawed and state["writer_calls"] == 1)

    return respond


def demo_client(flawed=False):
    return FakeLLM(demo_responder(flawed))
