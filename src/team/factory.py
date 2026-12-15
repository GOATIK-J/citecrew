"""Build a ready-to-run Config for the CLI and the Streamlit app."""
import os

from .budget import Budget
from .demo import demo_client, demo_toolbox
from .llm import make_client
from .orchestrator import Config
from .team_llm import TeamLLM
from .tools import build_toolbox


def load_env_file(path=".env"):
    """Tiny .env reader (KEY=VALUE lines). Real environment variables win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key.strip(), value)


def build_config(
    mode="live",
    flawed=False,
    total_tokens=120_000,
    max_calls=60,
    max_tasks=5,
    per_role=None,
    env=None,
    on_event=None,
    max_calls_per_agent=8,
):
    """mode "fake" = scripted LLM + canned pages (offline); "live" = real provider + real web."""
    if per_role is None:
        per_role = {
            "planner": int(total_tokens * 0.08),
            "researcher": int(total_tokens * 0.65),
            "writer": int(total_tokens * 0.27),
        }
    budget = Budget(total_tokens, per_role=per_role, max_calls=max_calls)
    if mode == "fake":
        client, toolbox = demo_client(flawed), demo_toolbox(max_calls_per_agent)
    else:
        client, toolbox = make_client(env), build_toolbox(max_calls_per_agent)
    return Config(
        team_llm=TeamLLM(client, budget),
        toolbox=toolbox,
        max_tasks=max_tasks,
        on_event=on_event,
        mode=mode,
        retry_sleep=0.0 if mode == "fake" else 1.0,
    )
