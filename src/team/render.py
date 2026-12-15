"""Turn a Result into the markdown deliverable: report, sources, verification table, budget."""


def _cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def to_markdown(result):
    r = result if isinstance(result, dict) else result.to_dict()
    out = []
    if r["mode"] == "fake":
        out += ["> **Offline demo data.** Produced with the scripted FakeLLM and canned pages (example.org), not by a live model or the real web.", ""]
    if r["status"] != "complete" or r["degraded"]:
        flags = [f for f, on in (("PARTIAL", r["partial"]), ("DEGRADED", r["degraded"])) if on] or [r["status"].upper()]
        out += [f"> **{' + '.join(flags)} run.** {r.get('reason') or 'Failing sentences were dropped.'}", ""]
    out += [r["report"] or "_No report could be produced._", "", "## Sources", ""]
    if r["sources"]:
        out += ["| id | title | url |", "|---|---|---|"]
        out += [f"| {s['id']} | {_cell(s['title'] or '-')} | {s['url']} |" for s in r["sources"]]
    else:
        out.append("_No sources._")
    v = r["verification"]
    out += ["", "## Verification (per sentence)", ""]
    if v["sentences"]:
        out += ["| status | support | cites | sentence |", "|---|---|---|---|"]
        out += [
            f"| {s['status']} | {s['support']:.2f} | {' '.join(s['ids']) or '-'} | {_cell(s['text'])} |"
            for s in v["sentences"]
        ]
    else:
        out.append("_Nothing to verify._")
    out += ["", f"Counts: {v['counts']}  -  repair rounds: {r['revisions']}", ""]
    b = r["budget"]
    out += [
        "## Budget",
        "",
        f"- tokens used: {b['used']} of {b['total_tokens']} (remaining {b['remaining']})",
        f"- LLM calls: {b['calls']}" + (f" of {b['max_calls']}" if b.get("max_calls") else ""),
        f"- by agent: {b['by_agent']}",
        f"- tool calls: {r['tool_stats'].get('calls', 0)} real, {r['tool_stats'].get('cache_hits', 0)} cache hits",
        "",
    ]
    return "\n".join(out)
