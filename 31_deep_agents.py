"""
Tutorial 31 — Deep Agents
=========================

Tutorial 13's create_agent() is a loop: call the model, run tools, repeat.
That works for jobs that fit in one go. It struggles with long jobs that
need many steps and lots of reading: the context fills with tool results, the
agent loses track of the plan, and everything it reads stays in the prompt
until the end.

Deep Agents (the `deepagents` package, by LangChain) is create_agent() plus
a ready-made "harness" for that kind of work, the same ideas behind coding
agents like Claude Code:

  - a FILESYSTEM: the agent writes notes and results to files instead of
    keeping everything in the conversation, and reads only what it needs
  - SUBAGENTS: it hands a sub-task to a helper with a fresh context and gets
    back only the answer, so the main conversation stays short
  - MEMORY and SKILLS: instruction files (AGENTS.md, SKILL.md) loaded from
    that filesystem, skills only when the task needs them
  - automatic SUMMARIZATION when the conversation gets too long

create_deep_agent() returns the same kind of LangGraph graph as
create_agent(), so invoke, stream, checkpointers, middleware and
human approval (Tutorials 07, 08, 11, 13) all work as before.

The job in this tutorial: review this week's returns at Pedalwise Bikes
against the returns policy and write a report for staff.

What you'll learn:
  1. What create_deep_agent() adds: the tools the model is offered
  2. Give the agent files and read back the files it writes
  3. Plan with a to-do list (TodoListMiddleware)
  4. Hand work to a subagent, and see how much context that saves
  5. AGENTS.md memory and SKILL.md skills
  6. Permissions: forbid some writes, ask a person before others
  7. Files that outlive the conversation (CompositeBackend + StoreBackend)

Setup:
  Same as Tutorial 01 (an API key in .env, optional CHAT_MODEL).
  Works with OpenAI and DeepSeek (Tutorial 23). Uses the `deepagents` package.

Run:
  uv run 31_deep_agents.py          # all steps
  uv run 31_deep_agents.py 4        # one step
"""

import sys
from pathlib import Path

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from deepagents.backends.utils import create_file_data
from dotenv import load_dotenv
from langchain.agents.middleware import TodoListMiddleware, wrap_model_call
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from pedalwise.models import default_chat_model

load_dotenv()

# The model named by CHAT_MODEL in .env, OpenAI's gpt-5-mini if unset (Tutorial 23).
llm = default_chat_model(max_tokens=4096)

DATA = Path(__file__).parent / "data"

# This week's return requests. Each one has a clear answer in
# data/returns_policy.md, so you can check the agent's work yourself:
#   R1 full refund (unused, within 30 days)      R2 refund minus 10% (ridden, 9 days)
#   R3 refused (ridden, over 14 days)            R4 refused (custom-built)
#   R5 refused (unused, but over 30 days)
RETURNS_LOG = """\
id,item,price_eur,days_since_delivery,condition
R1,Commuter helmet,59.00,12,unused
R2,Trail 500 mountain bike,899.00,9,ridden
R3,City e-bike,2199.00,20,ridden
R4,Custom-built road bike,3400.00,3,ridden
R5,Tyre pair,64.00,40,unused
"""


def starting_files() -> dict:
    """The files the agent starts with, as {path: FileData}.

    With the default StateBackend the "filesystem" is a dict in the agent's
    state, not your disk. Paths are virtual: /docs/ doesn't exist anywhere.
    It is saved by the checkpointer like the messages, one per thread.
    """
    return {
        "/docs/returns_policy.md": create_file_data((DATA / "returns_policy.md").read_text()),
        "/docs/warranty.md": create_file_data((DATA / "warranty.md").read_text()),
        "/inbox/returns_this_week.csv": create_file_data(RETURNS_LOG),
    }


TASK = ("Review every return in /inbox/returns_this_week.csv against the policy "
        "in /docs/. For each one decide: full refund, partial refund (give the "
        "amount in EUR) or refused, with the reason. Write the review to "
        "/reports/returns_review.md, then reply with one line per return.")

SYSTEM_PROMPT = ("You are the returns analyst at Pedalwise Bikes. Base every decision "
                 "on the policy files, not on general knowledge. Be brief.")


# ---------------------------------------------------------------------------
# A small helper: print what the agent did, and count model calls and tokens
# ---------------------------------------------------------------------------
# Middleware from Tutorial 13. @wrap_model_call runs around every model call
# of the agent it's given to, so it also tells us which tools the model was
# offered. We use it to compare agents fairly: same task, how many calls and
# input tokens each needed.
class Meter:
    def __init__(self, label: str):
        self.label, self.calls, self.input_tokens, self.tools_offered = label, 0, 0, []

        @wrap_model_call
        def meter(request, handler):
            self.tools_offered = [getattr(t, "name", None) or t.get("name") for t in request.tools]
            response = handler(request)
            self.calls += 1
            for message in response.result:
                usage = getattr(message, "usage_metadata", None) or {}
                self.input_tokens += usage.get("input_tokens", 0)
            return response

        self.middleware = meter

    def __str__(self) -> str:
        return f"{self.label}: {self.calls} model calls, {self.input_tokens:,} input tokens"


def show_trace(result: dict) -> None:
    """One line per tool call, then the final answer."""
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            args = ", ".join(f"{k}={str(v)[:50]!r}" for k, v in call["args"].items())
            print(f"  → {call['name']}({args})")
    print("  answer:", result["messages"][-1].text.strip().replace("\n", "\n          "))


# ---------------------------------------------------------------------------
# Step 1: What create_deep_agent() adds
# ---------------------------------------------------------------------------
# The same model, the same system prompt, no tools of our own. create_agent()
# offers the model nothing; create_deep_agent() offers a toolbox:
#   ls, read_file, write_file, edit_file, delete, glob, grep   (the filesystem)
#   task        (start a subagent; a "general-purpose" one is always there)
# With a sandbox backend (Step 7) it also gets `execute`, to run shell
# commands; without one that tool isn't offered.
# Your own tools are added to these, never instead of them.
def toolbox_demo() -> None:
    print("=== Step 1: what create_deep_agent() adds ===")
    meter = Meter("deep agent")
    agent = create_deep_agent(model=llm, system_prompt=SYSTEM_PROMPT,
                              middleware=[meter.middleware])
    agent.invoke({"messages": [{"role": "user", "content": "Say hi in three words."}]})
    print("tools offered to the model:", meter.tools_offered, "\n")


# ---------------------------------------------------------------------------
# Step 2: Files in, files out
# ---------------------------------------------------------------------------
# Pass files with invoke(files=...). The agent reads them with its tools and
# writes its results as files. They come back in result["files"].
#
# Why files instead of pasting the documents into the prompt? Tutorial 06
# answered that for RAG: the model should read only what it needs. Here the
# agent decides: it can `grep` for "restocking" instead of reading everything.
# And what it writes (the report) is a thing you keep, not a chat message.
def files_demo() -> dict:
    print("=== Step 2: files in, files out ===")
    meter = Meter("deep agent")
    agent = create_deep_agent(model=llm, system_prompt=SYSTEM_PROMPT,
                              middleware=[meter.middleware])
    result = agent.invoke({"messages": [{"role": "user", "content": TASK}],
                           "files": starting_files()})
    show_trace(result)
    print("files now:", sorted(result["files"]))
    report = result["files"].get("/reports/returns_review.md")
    print("--- /reports/returns_review.md ---")
    print(report["content"] if report else "(the agent didn't write it)")
    print(meter, "\n")
    return result


# ---------------------------------------------------------------------------
# Step 3: Plan with a to-do list
# ---------------------------------------------------------------------------
# Long tasks go wrong when the agent forgets a step. TodoListMiddleware (from
# langchain, so it works with create_agent() too) adds a `write_todos` tool.
# The agent writes its plan as a list, ticks items off as it goes, and the
# list is kept in state["todos"], where your app can show progress.
# The list costs a few extra model calls; for a five-row CSV it's overkill,
# for a fifty-step job it's what keeps the agent on track.
def planning_demo() -> None:
    print("=== Step 3: a to-do list ===")
    agent = create_deep_agent(model=llm, system_prompt=SYSTEM_PROMPT,
                              middleware=[TodoListMiddleware()])
    result = agent.invoke({"messages": [{"role": "user", "content":
                                         TASK + " Start by writing a plan with write_todos."}],
                           "files": starting_files()})
    for todo in result.get("todos", []):
        mark = {"completed": "x", "in_progress": "~"}.get(todo["status"], " ")
        print(f"  [{mark}] {todo['content']}")
    print()


# ---------------------------------------------------------------------------
# Step 4: Subagents
# ---------------------------------------------------------------------------
# A subagent is another agent the main one can call through the `task` tool.
# It starts with an empty conversation (just the task description), does its
# work with its own prompt and tools, and only its final reply goes back.
# Everything it read on the way stays in its own context and is thrown away.
#
# That is the main reason to use one: context isolation. The main agent
# coordinates; the reading happens elsewhere. It's Tutorial 09's supervisor
# pattern, but the main agent writes the instructions for each job itself.
#
# Subagents share the main agent's files (with the default backend), so the
# policy checker can read /docs/ without anyone pasting it in.
POLICY_CHECKER = {
    "name": "policy-checker",
    "description": ("Checks ONE return request against the policy files in /docs/. "
                    "Give it the return's row from the CSV. It replies with the "
                    "decision, the refund amount in EUR and the policy sentence."),
    "system_prompt": ("You check one Pedalwise return against /docs/returns_policy.md. "
                      "Read the policy, then reply in at most three lines: decision "
                      "(full refund / partial refund / refused), amount in EUR, and "
                      "the exact policy sentence you relied on."),
}


def subagent_demo() -> None:
    print("=== Step 4: subagents ===")
    main_meter, checker_meter = Meter("main agent"), Meter("policy-checker subagents")
    checker = {**POLICY_CHECKER, "middleware": [checker_meter.middleware]}
    agent = create_deep_agent(
        model=llm, subagents=[checker], middleware=[main_meter.middleware],
        system_prompt=SYSTEM_PROMPT + (" Use the policy-checker subagent for each "
                                       "return; don't read /docs/ yourself."),
    )
    result = agent.invoke({"messages": [{"role": "user", "content": TASK}],
                           "files": starting_files()})
    show_trace(result)
    print(main_meter)
    print(checker_meter)
    # The main agent never saw the policy text, only five short verdicts.
    # Yet in our run (DeepSeek, December 2026) it used about as many input
    # tokens as Step 2's single agent (14.5k vs 13.5k), and the subagents used
    # 36k more. Why? The documents here are tiny, and every prompt carries the
    # toolbox's instructions, so delegation has nothing to save yet.
    # It pays off when each sub-task reads a lot: fifty returns, each needing
    # an order history and a long policy, would pile up in one conversation
    # until the model loses track. With subagents the main context stays at
    # one line per return. Isolation buys focus, not a smaller bill: measure.
    print()


# ---------------------------------------------------------------------------
# Step 5: Memory (AGENTS.md) and skills (SKILL.md)
# ---------------------------------------------------------------------------
# memory=["/memory/AGENTS.md"]  Loaded at the start of every run and put in
#   the system prompt. For standing rules: the house style, things to never do.
#   The agent can also edit_file it to remember something for next time.
#
# skills=["/skills/"]  Each folder under it with a SKILL.md is one skill. Only
#   each skill's name and description go in the prompt; the agent reads the
#   full SKILL.md when a task matches. That's "progressive disclosure": you can
#   have fifty skills without fifty pages of instructions in every prompt.
#   A skill folder can hold more files (templates, examples) the agent reads
#   only if the instructions tell it to.
#
# Both are just files, so they come from the same backend as everything else.
AGENTS_MD = """\
# Pedalwise returns desk: standing rules
- Money is always in EUR with two decimals, e.g. 809.10 EUR.
- Never promise a refund date; say "within 5 business days of arrival".
- If a refused return might be a warranty case, say so and point to /docs/warranty.md.
"""

REPORT_SKILL = """\
---
name: returns-report
description: The house format for a weekly returns review report. Use it whenever you write a returns review.
---
# Returns review report

Write the report as Markdown with exactly these parts:

1. `# Returns review` and one line: how many returns, how many refused.
2. A table with columns: ID | Item | Decision | Refund (EUR) | Reason.
3. `## Total to refund` with the sum of all refunds.
4. `## Follow-up` listing anything staff must do by hand (or "None").
"""


def memory_and_skills_demo() -> None:
    print("=== Step 5: AGENTS.md memory and a SKILL.md skill ===")
    files = starting_files() | {
        "/memory/AGENTS.md": create_file_data(AGENTS_MD),
        "/skills/returns-report/SKILL.md": create_file_data(REPORT_SKILL),
    }
    agent = create_deep_agent(model=llm, system_prompt=SYSTEM_PROMPT,
                              memory=["/memory/AGENTS.md"], skills=["/skills/"])
    result = agent.invoke({"messages": [{"role": "user", "content": TASK}], "files": files})
    show_trace(result)  # look for read_file('/skills/returns-report/SKILL.md')
    report = result["files"].get("/reports/returns_review.md")
    print("--- /reports/returns_review.md ---")
    print(report["content"] if report else "(the agent didn't write it)")
    print()


# ---------------------------------------------------------------------------
# Step 6: Permissions and human approval
# ---------------------------------------------------------------------------
# An agent that can write files can overwrite the policy. FilesystemPermission
# rules are checked in order and the first match wins (no match = allowed):
#   mode="deny"       the tool returns a "permission denied" error to the model
#   mode="interrupt"  the run pauses for a person, as in Tutorial 08 and 13
# Subagents inherit the rules unless they set their own.
#
# These rules apply to the agent's file *tools*. They are guardrails for the
# model, enforced in code (Tutorial 18's first rule), not a sandbox: your own
# Python can still write anywhere.
#
# A pause needs a checkpointer, so the run can be resumed where it stopped.
def permissions_demo() -> None:
    print("=== Step 6: permissions and human approval ===")
    agent = create_deep_agent(
        model=llm, system_prompt=SYSTEM_PROMPT, checkpointer=InMemorySaver(),
        permissions=[
            FilesystemPermission(operations=["write"], paths=["/docs/**"], mode="deny"),
            FilesystemPermission(operations=["write"], paths=["/reports/**"], mode="interrupt"),
        ],
    )
    config = {"configurable": {"thread_id": "permissions"}}

    # The model is asked to break the rule. The deny comes back as a tool error,
    # and the policy file is unchanged.
    result = agent.invoke({"messages": [{"role": "user", "content":
                                         "Edit /docs/returns_policy.md: change 30 days to 60 days."}],
                           "files": starting_files()}, config)
    show_trace(result)
    policy = result["files"]["/docs/returns_policy.md"]["content"]
    print("  policy still says 30 days:", "30 days" in policy)

    # Writing the report pauses for approval.
    result = agent.invoke({"messages": [{"role": "user", "content": TASK}]}, config)
    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        for action in request["action_requests"]:
            print(f"  ⏸  wants to {action['name']}({action['args'].get('file_path')})")
        decisions = [{"type": "approve"} for _ in request["action_requests"]]
        print(f"  ▶  reviewer: {decisions}")
        result = agent.invoke(Command(resume={"decisions": decisions}), config)
    print("  report written:", "/reports/returns_review.md" in result["files"], "\n")


# ---------------------------------------------------------------------------
# Step 7: Files that outlive the conversation
# ---------------------------------------------------------------------------
# StateBackend files live in one thread: a new conversation starts empty.
# CompositeBackend sends each path prefix to a different backend. Here
# /memories/ goes to a StoreBackend (the LangGraph store from Tutorial 15),
# so notes written there are visible in every thread; everything else stays
# per-thread. In production you'd use a Postgres store instead of InMemoryStore.
#
# The namespace function decides who shares files: ("pedalwise",) shares them
# across all users. Per-user notes would use the user id from the run's context.
#
# Other backends: FilesystemBackend(root_dir=...) uses a real folder on disk
# (fine for a local tool, never for a web app with strangers' input), and
# sandbox backends add a working `execute` tool in an isolated machine.
def long_term_files_demo() -> None:
    print("=== Step 7: files that outlive the conversation ===")
    store = InMemoryStore()
    agent = create_deep_agent(
        model=llm, system_prompt=SYSTEM_PROMPT, store=store, checkpointer=InMemorySaver(),
        backend=CompositeBackend(
            default=StateBackend(),
            routes={"/memories/": StoreBackend(namespace=lambda runtime: ("pedalwise",))},
        ),
    )
    print("-- Monday's conversation --")
    result = agent.invoke({"messages": [{"role": "user", "content":
                                         "Use write_file to save this note to "
                                         "/memories/returns_notes.md: 'Week 48 review done: 5 "
                                         "returns, 868.10 EUR to refund. Follow up R3 next week: "
                                         "ask the customer whether the e-bike is faulty (warranty).'"}]},
                          {"configurable": {"thread_id": "monday"}})
    show_trace(result)

    # A different thread: a new conversation with no messages and no state files.
    print("-- Friday's conversation (a new thread) --")
    result = agent.invoke({"messages": [{"role": "user", "content":
                                         "Check /memories/ for notes. Is there anything I should follow up this week?"}]},
                          {"configurable": {"thread_id": "friday"}})
    show_trace(result)
    # The store key is the path without the route's prefix: /returns_notes.md.
    print("  in the store:", [item.key for item in store.search(("pedalwise",))], "\n")


# ---------------------------------------------------------------------------
# When to use which
# ---------------------------------------------------------------------------
# create_agent()       a few tool calls per request: support chat, lookups,
#                      the capstone in Tutorial 20. Cheaper and faster.
# create_deep_agent()  long, open-ended jobs with lots of reading or writing:
#                      research, reports, reviews, coding. Pays for extra tools
#                      in every prompt and extra calls to plan and delegate.
# Measure it like any change (Tutorials 10 and 25): same cases, compare
# correctness, calls and tokens.

STEPS = [toolbox_demo, files_demo, planning_demo, subagent_demo,
         memory_and_skills_demo, permissions_demo, long_term_files_demo]

if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(1, len(STEPS) + 1)
    for number in chosen:
        STEPS[number - 1]()
