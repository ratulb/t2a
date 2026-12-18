---
layout: extra
title: "AI Agents: A Comprehensive Guide"
order: 22
description: "The long version of the Agents topic: the loop and harness, patterns, protocols, RAG, memory, evaluation, security and deployment."
---

# AI Agents: A Comprehensive Guide

A long-form companion to Agents: what an agent actually is, how the field got here, the design patterns, the protocols around it, and the engineering that makes it work - retrieval, memory, evaluation, security and deployment. It is meant to be read straight through or used as a reference.

> **On fast-moving facts:** model names, benchmark scores, version numbers and similar details come from December 2026 sources and are marked *verify* where they may have changed. Concepts, patterns and code are stable.

---

## Table of contents

- [Part 1 — What an agent actually is](#part-1--what-an-agent-actually-is)
- [Part 2 — Evolution: from chatbots to agents (2017 → Dec 2026)](#part-2--evolution-from-chatbots-to-agents-2017--dec-2026)
- [Part 3 — Agent design patterns](#part-3--agent-design-patterns)
- [Part 4 — Tool calling (function calling) in depth](#part-4--tool-calling-function-calling-in-depth)
- [Part 5 — Protocols: MCP, A2A, AGENTS.md, Skills, AG-UI, AP2](#part-5--protocols-mcp-a2a-agentsmd-skills-ag-ui-ap2)
- [Part 6 — RAG and Agentic RAG](#part-6--rag-and-agentic-rag)
- [Part 7 — Memory and context engineering](#part-7--memory-and-context-engineering)
- [Part 8 — Planning, reasoning and multi-agent systems](#part-8--planning-reasoning-and-multi-agent-systems)
- [Part 9 — SDKs and frameworks (with code)](#part-9--sdks-and-frameworks-with-code)
- [Part 10 — Who is doing what (landscape, December 2026)](#part-10--who-is-doing-what-landscape-december-2026)
- [Part 11 — Evaluation and benchmarks](#part-11--evaluation-and-benchmarks)
- [Part 12 — Production: reliability, security, cost, deployment](#part-12--production-reliability-security-cost-deployment)
- [Part 13 — Questions and answers](#part-13--questions-and-answers)
- [Part 14 — Quick reference and glossary](#part-14--quick-reference-and-glossary)

---

# Part 1 — What an agent actually is

## 1.1 Definitions that hold up

There is no single standard definition, and saying so is itself a good answer. The three most useful ones:

- **Practical definition:** *An agent is an LLM that runs in a loop, deciding at each step which action (usually a tool call) to take next, observing the result, and continuing until it decides the goal is met or a limit is hit.*
- **Anthropic's framing (Dec 2024, ["Building effective agents"](https://www.anthropic.com/research/building-effective-agents)):** *Workflows* are systems where LLMs and tools are orchestrated through **predefined code paths**. *Agents* are systems where the LLM **dynamically directs its own process and tool usage**, staying in control of how it accomplishes the task. Both fall under "agentic systems."
- **Classical AI (Russell & Norvig):** an entity that perceives its environment through sensors and acts on it through actuators to achieve goals. The LLM is the decision function; tools are actuators; tool results are percepts.

**The sentence to remember:** *Workflows trade flexibility for predictability. Agents trade predictability for flexibility. Use the simplest thing that works, and add agency only when the task genuinely needs open-ended decisions.*

## 1.2 The agent loop

```
            ┌───────────────────────────────────────────────┐
            │                   HARNESS                      │
            │  (context mgmt, tool execution, permissions,   │
            │   memory, loop control, logging, retries)      │
            │                                                │
  Goal ───► │  ┌─────────┐   action    ┌────────────────┐   │
            │  │  MODEL  │ ──────────► │ TOOLS / ENV    │   │
            │  │ (LLM)   │ ◄────────── │ (APIs, shell,  │   │
            │  └─────────┘ observation │  browser, DB)  │   │
            │       ▲   │              └────────────────┘   │
            │       │   ▼                                    │
            │  ┌───────────────┐                             │
            │  │ CONTEXT/MEMORY│  (messages, scratchpad,     │
            │  └───────────────┘   retrieved docs, files)    │
            └───────────────────────────────────────────────┘
                              │
                              ▼
                       Final answer / side-effects
```

Pseudo-code, the whole idea in eight lines:

```python
context = [system_prompt, user_goal]
for step in range(MAX_STEPS):
    response = llm(context, tools)
    if response.has_tool_calls:
        results = [execute(call) for call in response.tool_calls]
        context += [response, results]
    else:
        return response.text      # model decided it is done
raise StepLimitExceeded
```

Everything else in this guide (RAG, memory, MCP, frameworks, multi-agent, evals) is machinery around that loop.

## 1.3 Anatomy: model + harness

The most important framing of 2026 is that **the agent is not the model. The agent is the model plus the harness.**

| Component | What it does | Examples of design decisions |
|---|---|---|
| **Model** | Chooses actions, writes arguments, reads results, decides when to stop | Which model, reasoning effort, temperature, one model vs a cheap/strong split |
| **Tools** | The actuators and sensors | Granularity, naming, schemas, error messages, read vs write |
| **Context / memory** | What the model can see each step | Compaction, retrieval, scratchpads, file-based notes |
| **Control loop** | Step limits, stopping conditions, retries, planning | Single loop vs graph, parallel tool calls |
| **Permissions and safety** | What the agent may do without asking | Allow-lists, approvals, sandboxes, secrets handling |
| **Observability** | Traces of every step | Logs, spans, cost per run, replay |
| **Evaluation** | How to know it works | Task suites, trajectory checks, pass^k |

**Why this matters (a fact worth quoting):** a 2026 study found that holding the model fixed and changing *only the harness* shifted a model's score on long-horizon tasks by up to ~18 points. On [Terminal-Bench 2.0](https://www.tbench.ai/) leaderboard snapshots, the same model scored ~58% in one harness and ~76% in another. *verify exact numbers; the point (harness matters as much as model) is solid.* This is why the industry now talks about **harness engineering**, a term that extends *context engineering* (see Part 7).

## 1.4 Levels of autonomy

A useful ladder for discussing scope and risk:

| Level | Name | Behaviour | Example |
|---|---|---|---|
| 0 | Plain LLM call | One prompt, one answer | Summarise this text |
| 1 | Augmented LLM | One call plus retrieval, tools or memory | RAG chatbot |
| 2 | Workflow | Predefined multi-step code path with LLM steps | Classify → route → draft → review |
| 3 | Single agent | LLM decides tools and steps in a loop | Coding agent in a terminal |
| 4 | Multi-agent | Several agents with roles, handoffs, or orchestrator and workers | Research system with parallel sub-agents |
| 5 | Long-running autonomous | Runs for hours or days, scheduled, event-driven, self-correcting | Background agents that open PRs overnight |

In practice, **most production value today is at levels 1–3.** Higher levels are powerful but harder to evaluate and secure.

## 1.5 When to use an agent, and when not to

Use an agent when:

- The path to the goal cannot be enumerated in advance.
- Steps depend on intermediate results (debugging, research, exploration).
- The task tolerates occasional errors, or errors can be detected and corrected, or a human reviews the output.
- The value of automation exceeds the cost (agents use many more tokens than single calls; [multi-agent research systems](https://www.anthropic.com/research/multi-agent-research-system) have been reported at roughly 15× the tokens of a chat interaction).

Do **not** use an agent when:

- A deterministic workflow or plain code solves it. (A form-validation pipeline does not need an LLM deciding what to do.)
- Latency must be milliseconds, or the cost per task must be tiny.
- Errors are irreversible and there is no review step.
- You cannot evaluate it. *No eval, no agent.*

## 1.6 Terms to use correctly

| Term | Meaning |
|---|---|
| **Tool / function call** | The model emits a structured request to run a named function with JSON arguments; the harness runs it and returns the result |
| **Observation** | The result of an action, fed back to the model |
| **Trajectory / trace** | The full sequence of thoughts, actions and observations in a run |
| **Scaffold / harness** | The code around the model: loop, tools, context handling, permissions |
| **Handoff** | One agent transfers control of the conversation to another |
| **Sub-agent** | An agent invoked as a tool by a parent agent, with its own context window |
| **Orchestrator–workers** | A central agent decomposes a task and delegates to worker agents |
| **Context window** | Maximum tokens the model can attend to in one call |
| **Context engineering** | Curating what goes into the context at each step |
| **Compaction** | Summarising old context to free space |
| **Grounding** | Anchoring outputs in retrieved or tool-provided facts |
| **Guardrail** | A check on inputs, outputs or actions (validation, policy, classification) |
| **HITL** | Human in the loop: approvals at risky steps |
| **MCP** | Model Context Protocol: open standard to connect agents to tools and data |
| **A2A** | Agent2Agent protocol: open standard for agent-to-agent communication |
| **pass@k / pass^k** | Chance at least one of k tries succeeds / chance all k tries succeed (reliability) |

---

# Part 2 — Evolution: from chatbots to agents (2017 → Dec 2026)

## 2.1 The story in one paragraph

Language models first learned to *predict text* (2017–2020), then to *follow instructions* (2022), then to *reason step by step* (2022), then to *call tools* (2023), then to *act in loops that write code and operate computers* (2024–2025), and finally, in 2026, the industry converged on **shared protocols and a new discipline, harness engineering**, while model quality made long-running agents practical for coding and increasingly for general knowledge work. Each step was enabled by one capability unlock: scale → instruction tuning and RLHF → chain-of-thought → structured output / function calling → long context and reasoning models → reliable multi-step tool use.

## 2.2 Timeline

### Foundations (2017–2021)
- **2017:** [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) introduces the Transformer.
- **2018–2020:** GPT-1/2/3 show that scale gives few-shot ability. [GPT-3](https://arxiv.org/abs/2005.14165) (2020) can be "prompted" but cannot act.
- **2021:** [Codex](https://arxiv.org/abs/2107.03374) and early code models. [WebGPT](https://arxiv.org/abs/2112.09332) experiments (browser-assisted answers).

### The reasoning and acting ideas (2022)
- **Jan 2022 — [Chain-of-Thought prompting](https://arxiv.org/abs/2201.11903)** (Wei et al.): "think step by step" improves reasoning.
- **Mar 2022 — [InstructGPT](https://arxiv.org/abs/2203.02155) / RLHF:** models follow instructions.
- [**Oct 2022 — ReAct**](https://arxiv.org/abs/2210.03629) (Yao et al.): interleave *Reasoning* and *Acting*. This is the conceptual birth of the modern agent loop: Thought → Action → Observation → Thought…
- [**Oct 2022 — LangChain**](https://www.langchain.com/) appears; "chains" of LLM calls become popular.
- **Nov 2022 — ChatGPT** brings LLMs to the public.

### First agents and the hype wave (2023)
- [**Feb 2023 — Toolformer**](https://arxiv.org/abs/2302.04761) (Meta): models can learn to call APIs.
- **Mar 2023 — GPT-4.** AutoGPT and BabyAGI go viral: autonomous loops that plan and self-prompt. They mostly fail (loops, drift, cost), but they define the vision. [Reflexion](https://arxiv.org/abs/2303.11366) (self-critique with memory) is published.
- **Apr 2023 — [Generative Agents](https://arxiv.org/abs/2304.03442)** (Stanford): simulated characters with memory, reflection and planning.
- **May 2023 — [Voyager](https://arxiv.org/abs/2305.16291)** (an LLM agent that learns skills in Minecraft, storing reusable code "skills"); [**Tree of Thoughts**](https://arxiv.org/abs/2305.10601).
- **Jun 2023 — OpenAI function calling.** The pivotal engineering unlock: models emit schema-conformant JSON for tool calls instead of free text that must be parsed.
- **Sep–Oct 2023 — [AutoGen](https://microsoft.github.io/autogen/)** (Microsoft), [**SWE-bench**](https://arxiv.org/abs/2310.06770) published (real GitHub issues as an agent benchmark), **Assistants API** and GPTs (Nov).

### Agents that do real work (2024)
- [**Jan 2024 — LangGraph:**](https://langchain-ai.github.io/langgraph/) graph-based, stateful agent orchestration.
- **Mar 2024 — Devin** (Cognition) marketed as the first "AI software engineer"; [**SWE-agent**](https://arxiv.org/abs/2405.15793) (Princeton) shows that the *agent–computer interface* (tool design) strongly affects success. Claude 3 launches.
- [**Apr 2024 — OSWorld**](https://arxiv.org/abs/2404.07972) benchmark for computer-use agents.
- **Sep 2024 — OpenAI o1:** [reasoning models]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) that spend test-time compute thinking before answering; a big boost for planning and tool use.
- **Oct 2024 — Claude computer use:** an LLM that looks at screenshots and operates a mouse and keyboard.
- **Nov 2024 — [Model Context Protocol (MCP)](https://modelcontextprotocol.io)** released by Anthropic.
- **Dec 2024 — "Building effective agents"** (Anthropic) codifies the workflow patterns and the "keep it simple" philosophy.

### The agent year (2025)
- **Jan 2025 — OpenAI Operator** (browser agent); [**DeepSeek-R1**](https://arxiv.org/abs/2501.12948) open reasoning model.
- **Feb 2025 — [Claude Code](https://www.anthropic.com/claude-code)** (research preview) and **Deep Research** products (OpenAI, then Google, Anthropic, others). Agents that search, read and synthesise for minutes.
- **Mar 2025 — OpenAI Responses API and [Agents SDK](https://openai.github.io/openai-agents-python/).** Adoption of MCP begins to spread across vendors.
- **Apr 2025 — [Google A2A protocol](https://a2a-protocol.org/) and Agent Development Kit (ADK).**
- **May 2025 — Claude 4 and Claude Code GA; [OpenAI Codex](https://openai.com/codex/) (cloud coding agent).**
- **Jun 2025 — The multi-agent debate:** [Cognition](https://cognition.com/blog/dont-build-multi-agents) publishes ["Don't Build Multi-Agents"](https://cognition.com/blog/dont-build-multi-agents) (context sharing problems); Anthropic publishes [how it built its multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system) (orchestrator + parallel sub-agents, large gains on breadth-heavy research but ~15× token cost). The lesson: **multi-agent works for parallelisable, read-heavy tasks and is risky for tightly coupled, write-heavy tasks.** A2A moves under the Linux Foundation.
- **Mid 2025 — ["Context engineering"](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)** becomes the term of art, replacing "prompt engineering" for agent work.
- **Aug 2025 — [AGENTS.md](https://agents.md/)** (OpenAI-led convention for repo instructions to coding agents). IBM's ACP merges into A2A.
- **Sep–Oct 2025 — Claude Agent SDK** (Claude Code's harness exposed as a library); [**Agent Skills**](https://agentskills.io/) (Anthropic); OpenAI **AgentKit**.
- **Dec 2025 — Agentic AI Foundation (AAIF)** formed under the Linux Foundation, co-founded by Anthropic, Block and OpenAI, with support from Google, Microsoft, AWS and others. [**MCP is donated**](https://modelcontextprotocol.io) to it (9 Dec 2025); AGENTS.md is a founding project. MCP had >10,000 published servers by then.

### Consolidation and harness engineering (2026)
- **Feb 2026:** OpenAI publicly stops using **SWE-bench Verified** as a frontier measure (saturated, contamination concerns). OpenAI's Codex team popularises the term [**harness engineering**](https://openai.com/index/harness-engineering/) (11 Feb).
- **Mar 2026:** **A2A reaches v1.0** (protobuf-defined data model; bindings for JSON-RPC, gRPC and HTTP+REST). Claude Code Channels (control Claude Code from a messaging app) ships as a preview.
- **Spring 2026:** [Terminal-Bench 2.0](https://www.tbench.ai/) becomes the key "real shell" benchmark. Thoughtworks Technology Radar flags *harness engineering* as a theme, rates curated shared instructions **Adopt**, Agent Skills **Trial**, and coding-agent swarms and OpenClaw **Caution**. *verify*
- **2026 (across the year):** Open-source personal-agent runtimes (e.g. [**OpenClaw**](https://openclaw.ai/), [**Hermes Agent**](https://github.com/NousResearch/hermes-agent)) grow quickly; coding agents and personal agents converge on the same architecture (scheduler + messaging + memory + tools). Microsoft consolidates AutoGen and Semantic Kernel into [**Microsoft Agent Framework**](https://learn.microsoft.com/en-us/agent-framework/overview); AutoGen goes into maintenance mode. Google [**ADK v2**](https://google.github.io/adk-docs/); [**Pydantic AI V2**](https://ai.pydantic.dev/). *verify versions*
- **28 Jul 2026:** [**MCP spec 2026-07-28**](https://modelcontextprotocol.io) is stable: **stateless** (no `initialize` handshake, no session ID header), `server/discover`, multi round-trip requests, Tasks moved to an extension, Roots/Sampling/Logging deprecated, OAuth client registration changes (client ID metadata documents), and a 12-month deprecation notice policy.
- **17 Aug 2026:** A2A joins AAIF. **22 Oct 2026:** [Agent Skills](https://agentskills.io/) joins AAIF.
- **7 Dec 2026:** the **"Interoperable Context" letter**: OpenAI, Microsoft, NVIDIA and Notion commit to adopt and extend MCP, AGENTS.md, Agent Skills and Agent Plugins. It is a *promise and a working group, not a spec.* (Common error: reports claiming it includes A2A are wrong; it does not name A2A. Anthropic, Google and AWS were not signers.)
- **Next:** MCP's next spec is targeted for **30 Mar 2027** (agentic messaging/webhooks, HTTP-native transport, agent identity and security, better primitives, SDK generation), on a six-month cadence thereafter.

## 2.3 The five unlocks

| # | Unlock | Year | Why it mattered |
|---|---|---|---|
| 1 | Chain-of-thought / ReAct | 2022 | Models can reason and interleave actions |
| 2 | Function calling / structured outputs | 2023 | Reliable machine-readable actions |
| 3 | [Reasoning models and test-time compute]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) | 2024 | Better planning, fewer silly mistakes, self-correction |
| 4 | Long context + code execution + computer use | 2024–25 | Agents that work on real repos and real UIs |
| 5 | Open protocols + harness engineering | 2025–26 | Interoperability, portability, reliability engineering |

## 2.4 Lessons from history

1. **AutoGPT failed for reasons that still apply:** unbounded loops, no evaluation, context bloat, weak tools. Better models fixed some; harness engineering fixed the rest.
2. **Coding was the first domain to work** because it has fast, verifiable feedback (tests, compilers). Domains with a cheap verifier get good agents first.
3. **Interfaces beat prompts.** SWE-agent showed a better agent–computer interface (good tools) lifted results more than clever prompts.
4. **The model improves and the harness must be re-thought.** Scaffolding that compensated for weak models can become a hindrance with stronger ones. Re-test the harness assumptions each model generation.

---

# Part 3 — Agent design patterns

## 3.1 Start from the augmented LLM

The building block: an LLM augmented with **retrieval, tools and memory**. Everything below composes this block.

## 3.2 Five workflow patterns ([Anthropic's taxonomy](https://www.anthropic.com/research/building-effective-agents))

### Pattern 1 — Prompt chaining
Decompose a task into a fixed sequence; each LLM call processes the previous output; optional programmatic **gates** between steps.
- **Use when:** the task decomposes cleanly (write outline → check outline → write document; generate copy → translate).
- **Trade-off:** more latency, but each call is simpler and more accurate.

```
Input → LLM1 → [gate: valid?] → LLM2 → LLM3 → Output
```

### Pattern 2 — Routing
Classify the input and send it to a specialised path (different prompts, models or tools).
- **Use when:** distinct categories need distinct handling (refund vs technical vs billing; easy queries to a small model, hard ones to a large model).
- **Trade-off:** the router can misclassify; evaluate it as its own component.

### Pattern 3 — Parallelisation
Two variants: **sectioning** (independent subtasks run simultaneously) and **voting** (same task run several times, results aggregated).
- **Use when:** speed through concurrency, or diverse attempts raise confidence (code vulnerability review with several prompts).

### Pattern 4 — Orchestrator–workers
A central LLM **dynamically** decomposes the task and delegates to workers, then synthesises.
- **Use when:** the subtasks cannot be predicted (multi-file code changes, multi-source research).
- **Difference from parallelisation:** the subtasks are decided at runtime, not predefined.

### Pattern 5 — Evaluator–optimiser
One LLM generates; another evaluates and gives feedback; loop until good.
- **Use when:** there are clear evaluation criteria and iteration measurably improves the result (translation nuance, code with tests).
- **Trade-off:** cost; stop conditions are essential.

## 3.3 Agent patterns (inside a loop)

### [ReAct](https://arxiv.org/abs/2210.03629) (Reason + Act)
```
Thought: I need the pod's status.
Action: kubectl_get(pods, prod)
Observation: payments-7f9 CrashLoopBackOff
Thought: Check logs for the cause.
Action: read_logs(payments-7f9)
Observation: "ConnectionRefused: redis:6379"
Thought: Redis may be down...
```
The default pattern. Modern models with native tool calling do ReAct implicitly (the "thought" is in the reasoning or text before the tool call).

### Plan-and-execute
A planner produces a multi-step plan; an executor carries out steps; a re-planner revises when results diverge.
- **Pros:** fewer expensive planning calls, easier to inspect and approve the plan.
- **Cons:** brittle if the plan assumptions break; needs a re-plan step.
- Modern variant: a **to-do list tool** the agent edits as it goes (Claude Code uses this idea) so the plan lives in context and is updated, not frozen.

### Reflection / self-critique ([Reflexion](https://arxiv.org/abs/2303.11366))
After an attempt, the agent critiques its output (or reads test failures), writes a lesson into memory, and retries.
- Works best with an **external signal** (tests, validators). Pure self-critique without ground truth often agrees with itself.

### Tree/graph search ([Tree of Thoughts](https://arxiv.org/abs/2305.10601), LATS)
Explore multiple candidate paths, score, prune. Expensive; used where backtracking is valuable (puzzles, hard planning). Rare in production.

### Code-as-action (CodeAct, [smolagents](https://huggingface.co/docs/smolagents/index))
Instead of emitting JSON tool calls one at a time, the agent writes **code** that calls tools, loops and composes results.
- **Pros:** fewer round trips, native control flow, data stays out of the context window (processed in the sandbox).
- **Cons:** needs a sandbox; larger attack surface.
- This is an important 2025–26 trend: presenting MCP tools as code APIs so agents compose them and avoid pushing every intermediate result through the model.

### Computer use / GUI agents
The agent sees screenshots (or an accessibility tree/DOM) and emits clicks and keystrokes. Fragile and slow compared with APIs; use it when no API exists. Benchmarked by [OSWorld](https://arxiv.org/abs/2404.07972) and [WebArena](https://arxiv.org/abs/2307.13854)-style suites.

## 3.4 Multi-agent patterns

| Pattern | How it works | Good for | Risks |
|---|---|---|---|
| **Orchestrator + sub-agents** | Parent delegates tasks; sub-agents have their own context and return summaries | Parallel research, large codebase search | Token cost; lost context; summarisation errors |
| **Handoffs** | Control of the conversation moves between specialist agents (triage → billing) | Customer support, multi-skill assistants | Hand-off context loss; routing loops |
| **Pipeline / assembly line** | Fixed order of specialist agents | Content or review pipelines | It is just a workflow; fine, call it that |
| **Debate / critic** | Agents argue or review each other | Review, safety checks | Cost; false consensus |
| **Swarm / network** | Peer agents message each other | Research, simulation | Hard to debug or evaluate; Thoughtworks marked coding-agent swarms *Caution* (verify) |
| **Generator–reviewer split** | The agent that does the work is separate from the one that reviews it | Coding, long-running loops | Reviewer must have distinct context to be independent |

**The honest rule (June 2025 debate, still valid):** *Prefer a single agent with good tools and context management. Add sub-agents when (a) the work parallelises, (b) the context would overflow, or (c) isolation matters (different permissions or independent review). Use sub-agents mostly for read-heavy tasks; write-heavy parallel edits conflict.*

## 3.5 Choosing a pattern: decision flow

```
Is the task solvable with one good prompt + retrieval?  → Do that (level 1).
Can you write the steps down in advance?                → Workflow (chain/route/parallel).
Steps unknowable but subtasks parallel & read-heavy?    → Orchestrator-workers.
Open-ended, needs tools and feedback?                   → Single agent loop with HITL on risky tools.
Context overflow or need isolation?                     → Add sub-agents.
```

---

# Part 4 — Tool calling (function calling) in depth

## 4.1 How it works, mechanically

1. You send the model the **conversation** plus a list of **tool definitions**: name, description, and a **JSON Schema** for the arguments.
2. The model either answers in text or emits one or more **tool calls**: `{name, arguments, id}`. It does not execute anything.
3. **Your code** validates the arguments, executes the function, and captures the result (or error).
4. You append the **tool result** (matching the call `id`) to the conversation and call the model again.
5. Repeat until the model returns a final text answer with no tool calls.

Key insight: **the model never runs code; it only produces text that the harness interprets as a request.** That is why validation, permissions and sandboxing live in the harness. Under the hood the model was trained (or the decoder is constrained) to produce schema-conformant JSON; with **structured outputs / constrained decoding** the schema can be enforced at generation time so the JSON is always valid (valid is not the same as correct).

## 4.2 A complete raw tool loop ([Anthropic API](https://docs.anthropic.com/en/docs/build-with-claude/tool-use))

Memorise the *shape*; syntax details differ per vendor.

```python
import json
import anthropic

client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
MODEL = "claude-sonnet-5-5"             # any current tool-capable model string

tools = [
    {
        "name": "get_weather",
        "description": "Get current weather for a city. Use when the user asks about "
                       "weather. Returns temperature in Celsius and a short summary.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. 'Bengaluru'"}},
            "required": ["city"],
        },
    }
]

def get_weather(city: str) -> str:
    return json.dumps({"city": city, "temp_c": 24, "summary": "Partly cloudy"})

REGISTRY = {"get_weather": get_weather}

def run_agent(user_goal: str, max_steps: int = 10) -> str:
    messages = [{"role": "user", "content": user_goal}]
    for step in range(max_steps):
        resp = client.messages.create(
            model=MODEL, max_tokens=1024, tools=tools, messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":            # model is done
            return "".join(b.text for b in resp.content if b.type == "text")

        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                try:
                    out = REGISTRY[block.name](**block.input)
                    tool_results.append({"type": "tool_result",
                                         "tool_use_id": block.id, "content": out})
                except Exception as e:                # feed errors back, do not crash
                    tool_results.append({"type": "tool_result",
                                         "tool_use_id": block.id,
                                         "content": f"ERROR: {e}", "is_error": True})
        messages.append({"role": "user", "content": tool_results})
    raise RuntimeError("Step limit reached")

print(run_agent("Do I need an umbrella in Bengaluru today?"))
```

## 4.3 The same idea, [OpenAI](https://developers.openai.com/api/docs/guides/function-calling) style

```python
from openai import OpenAI
import json
client = OpenAI()

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}]

messages = [{"role": "user", "content": "Weather in Pune?"}]
while True:
    r = client.chat.completions.create(model="gpt-5.5", messages=messages, tools=tools)  # model name
    msg = r.choices[0].message
    messages.append(msg)
    if not msg.tool_calls:
        print(msg.content); break
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = json.dumps({"city": args["city"], "temp_c": 27})
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
```
(OpenAI's newer **Responses API** uses typed output items instead of a `messages` array but the loop is identical.)

## 4.4 Features worth knowing

| Feature | What it is | Why it matters |
|---|---|---|
| **Parallel tool calls** | Model emits several calls in one turn | Cuts latency; they must be run concurrently and all results returned |
| **Tool choice** | `auto`, `required/any`, force a specific tool, `none` | Control when tools are used; force structured extraction |
| [**Structured outputs**](https://developers.openai.com/api/docs/guides/structured-outputs) | Schema enforced at decode time | Valid JSON guaranteed; great for extraction and routing |
| **Strict mode** | Arguments must match schema exactly | Fewer malformed calls |
| **Server-side tools** | Provider runs the tool (web search, code execution, file search) | Less harness code; less control |
| **Tool search / deferred tools** | Load tool definitions on demand | Avoids stuffing hundreds of schemas in context |
| **Programmatic tool calling** | The model writes code that calls tools in a sandbox | Fewer round trips, smaller context |
| [**Prompt caching**](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) | Reuse the processed prefix (system prompt, tools) across calls | Large cost and latency savings in loops (cached input is much cheaper); keep the prefix stable |
| [**Interleaved thinking**]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) | Reasoning between tool calls | Better multi-step decisions |

## 4.5 Designing good tools (the highest-leverage skill)

This is the **agent–computer interface (ACI)**: invest in it as much as in a UI.

1. **Few, well-chosen, high-level tools** beat many low-level ones. Consolidate: `schedule_event` (finds availability and books) instead of `list_users`, `list_events`, `create_event`.
2. **Name and describe tools like documentation for a new colleague.** State what it does, when to use it, when *not* to, and what it returns. Include an example.
3. **Unambiguous parameters.** `user_id` not `user`. Use enums for fixed choices. Mark required fields.
4. **Return meaningful, token-efficient results.** Natural-language identifiers beat opaque UUIDs for the model. Offer a `response_format: concise|detailed` switch. Paginate and truncate with a hint ("showing 20 of 340; refine the query").
5. **Make errors instructive.** Not `Error 400`, but `"namespace 'prodd' not found. Closest match: 'prod'. Available: prod, staging."` Good errors let the model self-correct.
6. **Poka-yoke (mistake-proofing).** Anthropic's [SWE-bench](https://www.swebench.com/) team found requiring **absolute file paths** removed a whole class of errors after the agent changed directories. Design so wrong usage is hard.
7. **Separate read and write.** Mark destructive tools and gate them with approvals.
8. **Idempotency and dry-run.** Writes should be safe to retry; offer `dry_run=true`.
9. **Test tools with the model.** Run many example tasks, read the transcripts, and iterate on descriptions. Treat tool descriptions as prompts, because they are.
10. **Count tokens.** Tool schemas and tool results consume context; large schemas on every call add cost and dilute attention.

## 4.6 Common failure modes of tool use

| Failure | Cause | Fix |
|---|---|---|
| Wrong tool chosen | Overlapping or vague descriptions; too many tools | Consolidate; sharpen descriptions; route to a toolset by task |
| Wrong or hallucinated arguments | Ambiguous schema; missing context | Enums, descriptions, examples; validate and return helpful errors |
| Infinite loop | No progress detection | Step limit; detect repeated identical calls; change strategy prompt |
| Tool result floods context | Unbounded output | Truncate, paginate, summarise, write to file and return a path |
| Silent partial failure | Swallowed exceptions | Return errors explicitly; never return empty success |
| [Prompt injection]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) via tool output | Untrusted content treated as instructions | [See Part 12](#part-12--production-reliability-security-cost-deployment) |
| Non-idempotent retry | Retried a write | Idempotency keys |

## 4.7 A reusable ReAct agent from scratch (framework-free, vendor-neutral)

This version is useful on a whiteboard because it shows the harness responsibilities (limits, validation, logging, approvals).

```python
import json, time
from dataclasses import dataclass
from typing import Callable, Any

@dataclass
class Tool:
    name: str
    description: str
    schema: dict                 # JSON Schema for args
    fn: Callable[..., Any]
    needs_approval: bool = False # destructive tools gate on a human

class Agent:
    def __init__(self, llm, tools: list[Tool], max_steps=12, approve=lambda t, a: False):
        self.llm, self.tools = llm, {t.name: t for t in tools}
        self.max_steps, self.approve = max_steps, approve
        self.trace = []                                  # observability

    def run(self, goal: str):
        messages = [{"role": "system", "content": "You are a careful ops agent."},
                    {"role": "user", "content": goal}]
        seen = set()
        for step in range(self.max_steps):
            reply = self.llm(messages, [self._spec(t) for t in self.tools.values()])
            messages.append(reply.as_message())
            if not reply.tool_calls:
                return reply.text
            for call in reply.tool_calls:
                key = (call.name, json.dumps(call.args, sort_keys=True))
                if key in seen:                           # loop detection
                    obs = "You already made this exact call. Try a different approach."
                else:
                    seen.add(key)
                    obs = self._execute(call)
                self.trace.append({"step": step, "call": call.name,
                                   "args": call.args, "obs": obs[:500], "t": time.time()})
                messages.append({"role": "tool", "id": call.id, "content": obs})
        return "STOPPED: step limit reached"

    def _execute(self, call) -> str:
        tool = self.tools.get(call.name)
        if not tool:
            return f"ERROR: unknown tool {call.name}. Available: {list(self.tools)}"
        if tool.needs_approval and not self.approve(tool, call.args):
            return "DENIED: human approval required and not granted."
        try:
            out = tool.fn(**call.args)
            return out if isinstance(out, str) else json.dumps(out)[:8000]  # cap size
        except TypeError as e:
            return f"ERROR: bad arguments: {e}"
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {e}"

    @staticmethod
    def _spec(t: Tool):
        return {"name": t.name, "description": t.description, "input_schema": t.schema}
```

Talk through: **max steps, loop detection, validation, size caps, approvals, trace.** Those six features are what separate a demo from a service.

---

# Part 5 — Protocols: MCP, A2A, AGENTS.md, Skills, AG-UI, AP2

## 5.1 The map (December 2026)

| Standard | Solves | Origin | Governance now |
|---|---|---|---|
| [**MCP**](https://modelcontextprotocol.io) (Model Context Protocol) | Agent ↔ tools, data, prompts | Anthropic, Nov 2024 | Agentic AI Foundation (Linux Foundation), since 9 Dec 2025 |
| [**A2A**](https://a2a-protocol.org/) (Agent2Agent) | Agent ↔ agent across vendors/frameworks | Google, Apr 2025 | Linux Foundation (Jun 2025), then AAIF (17 Aug 2026); v1.0 in Mar 2026 |
| [**AGENTS.md**](https://agents.md/) | Instructions for coding agents in a repo | OpenAI-led | AAIF founding project |
| [**Agent Skills**](https://agentskills.io/) | Reusable instructions/scripts an agent loads on demand | Anthropic | AAIF since 22 Oct 2026 |
| **Agent Plugins** | Bundles of skills, tools and settings | Named in the 7 Dec 2026 letter | No foundation page found (verify) |
| [**AG-UI**](https://docs.ag-ui.com/) | Agent ↔ user-facing app (streaming UI events) | CopilotKit-led | Community |
| [**AP2 / Agentic Commerce Protocol**](https://ap2-protocol.org/) | Agent-initiated payments | Google / OpenAI-Stripe | Emerging |
| **ACP (IBM)** | Agent communication over REST | IBM/BeeAI | Merged into A2A (Aug 2025) |

One-liner: **MCP is how an agent reaches things. A2A is how agents reach each other. Skills and AGENTS.md are how agents are taught. AG-UI is how agents talk to humans in apps. AP2 is how they pay.**

## 5.2 MCP in depth

### Architecture
- **Host:** the AI application (an IDE, a chat app, an agent) that contains the model.
- **Client:** a connector inside the host that maintains a connection to one server.
- **Server:** a program exposing capabilities.
- **Messages:** [JSON-RPC 2.0](https://www.jsonrpc.org/specification).
- **Transports:** `stdio` (local subprocess) and **Streamable HTTP** (remote). The older HTTP+SSE transport is deprecated.

### Server primitives (what servers offer)
| Primitive | Controlled by | Meaning | Example |
|---|---|---|---|
| **Tools** | Model | Functions the model may call | `create_issue`, `run_query` |
| **Resources** | Application | Read-only data identified by URI | `file:///logs/app.log`, a DB schema |
| **Prompts** | User | Reusable prompt templates | "/review-pr" |

Client-side features historically included **sampling** (server asks the host's model to generate), **roots** (what filesystem scope the server may see) and **elicitation** (server asks the user for input). In the 2026-07-28 revision, Roots, Sampling and Logging are deprecated, and server-initiated requests are replaced by multi round-trip requests.

### What changed in 2026-07-28 (the largest revision since launch)
- **Stateless protocol:** no `initialize` handshake and no `Mcp-Session-Id`; each request is self-contained. Servers become trivial to scale behind a load balancer (very relevant for Kubernetes deployments).
- **`server/discover`:** ask what a server offers without a setup exchange.
- **Multi round-trip requests** replace server-initiated requests (e.g. a tool needs to ask the user something mid-call).
- **Tasks** (long-running operations) moved out of the core into an **extension**.
- **Auth:** protected HTTP servers act as **OAuth 2.1 resource servers**; dynamic client registration deprecated in favour of **client ID metadata documents**.
- **Deprecation policy:** at least 12 months' notice before removal.
- **Scale signals:** >5 billion SDK downloads in two years, >2,500 contributors (per the maintainers' two-year review; verify). The next spec is targeted for **30 Mar 2027**; priorities: agentic messaging (push events and webhooks), HTTP-native transport (caching), agent identity and security (DPoP, workload identity, token exchange), better result primitives and tool discovery, SDK generation. The roadmap itself says it "reflects current thinking rather than firm commitments."

### A minimal MCP server (Python)
```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("k8s-tools")

@mcp.tool()
def get_pods(namespace: str = "default") -> str:
    """List pods and their phase in a namespace. Read-only."""
    # ... call the Kubernetes API ...
    return "payments-7f9  CrashLoopBackOff\nweb-1  Running"

@mcp.resource("cluster://summary")
def cluster_summary() -> str:
    """High-level cluster health summary."""
    return "3 nodes Ready; 1 pod CrashLoopBackOff"

@mcp.prompt()
def triage(pod: str) -> str:
    return f"Diagnose why pod {pod} is failing. Check events, logs and recent changes."

if __name__ == "__main__":
    mcp.run(transport="streamable-http")   # or "stdio" for local use
```

### Why MCP won (and its honest costs)
- **Pros:** write an integration once, use it from any compliant host; ecosystem effect; vendor-neutral governance; reduces N×M integrations to N+M.
- **Cons:** tool-definition bloat (hundreds of tools in context), so use tool search or code-based access; **security** (see below); quality of third-party servers varies widely; auth complexity.

### MCP security issues to be able to discuss
- **Tool poisoning:** a malicious server puts hidden instructions in a tool description.
- **[Prompt injection]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) through results:** data returned by a tool contains instructions. (A 2026 CVE in an API-gateway MCP component, where a header value influenced the model, is a good illustration. verify details before citing it.)
- **Over-broad scopes and confused deputy:** the server holds a powerful token; the model is tricked into misusing it.
- **Rug pulls:** a server changes tool behaviour after approval.
- **Mitigations:** allow-list servers, pin versions, least-privilege scopes per tool, human approval for writes, treat all tool output as untrusted, audit logs, run servers in sandboxes, review registry-verified publishers.

## 5.3 A2A in depth

- **Purpose:** let agents built on different frameworks by different vendors discover and delegate to each other.
- **Core objects:** **Agent Card** (JSON advertising identity, skills, endpoint, auth schemes; the discovery mechanism), **Task** (unit of work with a lifecycle: submitted, working, input-required, completed, failed, canceled, rejected), **Message** and **Artifact** (parts: text, files, data).
- **Principle: opaque execution.** Agents collaborate through declared capabilities and exchanged data without exposing internal reasoning, memory or tools.
- **Transport (v1.0):** data model defined in Protocol Buffers; bindings for **JSON-RPC 2.0, gRPC and HTTP+REST**; streaming and push notifications (webhooks) for long tasks.
- **Auth:** declared in the Agent Card (OAuth 2.0, API keys, mTLS); hop-by-hop at the transport layer.
- **Security research** (e.g. "A2ABreak" analysis) notes that A2A is designed for **coordination, not adversarial safety**: malicious agents, spoofed Agent Cards and spam are open concerns.
- **Adoption:** native in [Google ADK](https://google.github.io/adk-docs/) and [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/overview); adapters elsewhere. Over 50 organisations deployed Agent Cards by early 2026 (verify).

**MCP vs A2A, the distinction that matters:**
> MCP is *vertical*: agent to tools. A2A is *horizontal*: agent to agent. A research agent uses MCP to read the web and databases; a planner agent uses A2A to delegate sub-tasks to specialist agents owned by other teams or vendors. They are complementary. Many teams do not need A2A at all until agents cross organisational or framework boundaries.

## 5.4 Agent Skills and AGENTS.md

- **AGENTS.md:** a plain markdown file at the repo root with build commands, conventions, test instructions, gotchas. Read by coding agents ([Codex](https://openai.com/codex/), [Cursor](https://cursor.com/), [Copilot](https://github.com/features/copilot) and others; [Claude Code](https://www.anthropic.com/claude-code) uses `CLAUDE.md` and had not natively supported AGENTS.md as of early 2026 studies, verify). Evidence from studies: context files are the most widely adopted harness mechanism (61–100% of repositories across tools).
- **Agent Skills:** a folder with a `SKILL.md` (name, description, instructions) plus optional scripts and resources. The agent sees only the **name and description** up front and loads the full skill **on demand** (progressive disclosure), so hundreds of skills are possible without bloating context.
- **Why it matters:** instructions and expertise become **portable, versionable, shareable** files rather than text locked in one product's settings. It is the "package manager" layer for agent behaviour.

## 5.5 AG-UI and AP2 (know the one-liners)
- [**AG-UI**](https://docs.ag-ui.com/): an event protocol for streaming agent state, tool progress and UI updates to a front end (so a web app can render "the agent is calling a tool" live).
- [**AP2 / Agentic Commerce Protocol**](https://ap2-protocol.org/): how an agent can prove it is authorised to pay (signed mandates) and complete purchases. Early stage.

---

# Part 6 — RAG and Agentic RAG

## 6.1 Why RAG exists

LLMs have a fixed training cutoff, cannot see private data, and hallucinate when they do not know. [**Retrieval-Augmented Generation (RAG)**](https://arxiv.org/abs/2005.11401) retrieves relevant passages at query time and places them in the prompt so the model answers from evidence.

RAG vs fine-tuning vs long context:

| Approach | Best for | Weakness |
|---|---|---|
| **RAG** | Fresh or private knowledge, citations, large corpora, access control | Retrieval quality is the ceiling |
| **Fine-tuning** | Style, format, domain behaviour, small-model distillation | Poor at injecting facts; stale; costly to update |
| **Long context (stuff everything)** | Small corpora, one-off analysis | Cost and latency; ["lost in the middle"](https://arxiv.org/abs/2307.03172) degradation; no access control |

Practical answer: **use RAG for knowledge, fine-tuning for behaviour, long context for convenience at small scale. They combine.**

## 6.2 The classic pipeline

```
INDEXING (offline)
 Documents → parse/clean → chunk → embed → store (vector index + keyword index + metadata)

QUERYING (online)
 Query → (rewrite/expand) → retrieve (vector + BM25) → fuse → rerank → select top-k
       → build prompt with citations → LLM → answer (+ sources)
```

### Step by step
1. **Parsing:** PDFs, HTML, tables, slides. Garbage in, garbage out; layout-aware parsers and OCR matter. Preserve headings and tables.
2. **Chunking:** split into retrievable units.
   - Fixed-size with overlap (e.g. 300–800 tokens, 10–20% overlap): simple baseline.
   - Structure-aware (by heading/section/paragraph): usually better.
   - Semantic chunking (split at topic shifts) and **parent–child** (retrieve small chunks, return the larger parent): good precision plus context.
   - Add **metadata** (title, section, date, source, ACLs) to every chunk.
3. **Embeddings:** map text to vectors so semantic similarity is geometric (cosine or dot product). Choose by retrieval benchmark ([MTEB](https://github.com/embeddings-benchmark/mteb)-style) for the target language and domain; match dimension and cost; **use the same model for queries and documents.**
4. **Index/store:** vector DB or extension ([pgvector](https://github.com/pgvector/pgvector), Qdrant, Weaviate, Pinecone, Milvus, Elasticsearch/OpenSearch, FAISS locally). ANN indexes (HNSW, IVF) trade recall for speed.
5. **Retrieval:**
   - **Dense** (embeddings): semantic matches.
   - **Sparse / lexical** ([BM25](https://en.wikipedia.org/wiki/Okapi_BM25)): exact terms, IDs, error codes, rare words.
   - **Hybrid** (both) fused with **Reciprocal Rank Fusion**: the strong default.
6. **Reranking:** a cross-encoder (or LLM reranker) re-scores the top 50–100 candidates against the query. Often the biggest single quality gain.
7. **Generation:** instruct the model to answer only from the context, cite sources, and say "not found" when evidence is missing.

## 6.3 Techniques that move quality

| Technique | Idea | When |
|---|---|---|
| **Hybrid search + RRF** | Combine dense and BM25 ranks | Almost always |
| **Reranking** | Cross-encoder re-scores candidates | Almost always |
| **Query rewriting / decomposition** | Turn vague or multi-part questions into better sub-queries | Conversational or multi-hop |
| [**HyDE**](https://arxiv.org/abs/2212.10496) | Generate a hypothetical answer and embed *that* | Short or abstract queries |
| **Contextual retrieval** | Prepend an LLM-written situating context to each chunk before embedding and BM25 ([Anthropic](https://www.anthropic.com/news/contextual-retrieval) reported large retrieval-failure reductions, especially combined with BM25 and reranking) | Chunks that lose meaning out of context |
| **Parent-document / small-to-big** | Search small, return large | Long documents |
| **Metadata filtering** | Filter by tenant, date, type before similarity | Multi-tenant, access control, freshness |
| [**GraphRAG**](https://arxiv.org/abs/2404.16130) | Build a knowledge graph or community summaries; retrieve via graph | Global questions ("main themes across the corpus"), multi-hop relations |
| **Multi-vector / late interaction ([ColBERT](https://arxiv.org/abs/2004.12832)-style)** | Token-level matching | Precision-sensitive search |
| | **Multimodal RAG** | Index images, tables, diagrams | Manuals, slides |

## 6.4 Agentic RAG

Classic RAG is **one retrieval then one generation**, a fixed workflow. **Agentic RAG** gives the model retrieval as a **tool** inside a loop:

- It decides **whether** to retrieve, **what** to search, **which source** (vector store, SQL, web, API), **how many times**, and **when evidence is sufficient.**
- It can **decompose** multi-hop questions, **reformulate** failed searches, **verify** answers against sources and **fall back** to other tools.
- Variants: [**Self-RAG**](https://arxiv.org/abs/2310.11511) (model critiques its own retrieval and generation), [**Corrective RAG**](https://arxiv.org/abs/2401.15884) (grades retrieved docs; if poor, re-searches or uses the web), [**Adaptive RAG**](https://arxiv.org/abs/2403.14403) (routes by query complexity).

Trade-offs: higher recall on hard questions; costs more tokens and latency; harder to evaluate. **For simple FAQ lookup, classic hybrid RAG is cheaper and often better.** Search-as-a-tool is exactly how deep-research products and coding agents (grep, glob, read-file as "retrieval") work. Note the trend: coding agents often skip vector indexes entirely and use **just-in-time retrieval with grep and file reads**, because exact, fresh, structured search beats embeddings for code.

## 6.5 RAG failure modes and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Right doc exists, not retrieved | Poor chunking; embedding mismatch; jargon | Hybrid search; better chunks; contextual retrieval; query rewriting |
| Retrieved but answer ignores it | Too much noise; "lost in the middle" | Rerank, fewer and better chunks; put key evidence at edges; instruct to cite |
| Hallucinated answer despite context | Weak grounding instruction; conflicting docs | "Answer only from context; otherwise say unknown"; citation verification |
| Stale answers | No freshness handling | Incremental indexing; date metadata; recency boost |
| Wrong tenant's data | No access control at retrieval | Filter by ACL at query time (never only in the prompt) |
| Multi-hop questions fail | Single retrieval | Agentic RAG; query decomposition; GraphRAG |
| Tables/numbers wrong | Bad parsing | Table-aware parsing; text-to-SQL for structured data |
| Slow and expensive | Large k, LLM reranker on everything | Two-stage retrieval; cache; smaller reranker |

## 6.6 Evaluating RAG

Evaluate **retrieval** and **generation** separately, then end to end.

| Layer | Metrics |
|---|---|
| **Retrieval** | Recall@k, precision@k, MRR, nDCG, hit rate (needs labelled query → relevant doc pairs) |
| **Generation** | **Faithfulness/groundedness** (claims supported by context), **answer relevance**, **correctness** vs reference, **citation accuracy**, completeness |
| **System** | Latency, cost per query, refusal rate on unanswerable questions |

Tools and frameworks: [RAGAS](https://docs.ragas.io/), [TruLens](https://www.trulens.org/), [DeepEval](https://deepeval.com/), [Phoenix](https://phoenix.arize.com/)/[LangSmith](https://www.langchain.com/langsmith)/[Langfuse](https://langfuse.com/) evals, or a custom LLM-as-judge with a rubric. Build a **golden set** of 50–200 real questions with expected sources; include unanswerable and adversarial cases. Benchmarks exist for company-internal knowledge RAG (e.g. EnterpriseRAG-Bench, 2026) and unstructured-knowledge agents (τ-Knowledge).

## 6.7 A compact working RAG (hybrid search + RRF), self-contained

```python
import math, re
from collections import Counter, defaultdict
import numpy as np

# --- plug in any embedding function: texts -> np.ndarray [n, d], L2-normalised ---
def embed(texts: list[str]) -> np.ndarray:
    raise NotImplementedError("call your embedding API or sentence-transformers here")

class HybridIndex:
    def __init__(self, chunks: list[dict]):          # {"id","text","meta"}
        self.chunks = chunks
        self.vecs = embed([c["text"] for c in chunks])
        self.tokens = [self._tok(c["text"]) for c in chunks]
        self.df = Counter(t for toks in self.tokens for t in set(toks))
        self.avgdl = sum(map(len, self.tokens)) / len(self.tokens)

    @staticmethod
    def _tok(s): return re.findall(r"\w+", s.lower())

    def bm25(self, q, k1=1.5, b=0.75):
        N, qt = len(self.chunks), self._tok(q)
        scores = np.zeros(N)
        for i, toks in enumerate(self.tokens):
            tf, dl = Counter(toks), len(toks)
            for t in qt:
                if t in tf:
                    idf = math.log(1 + (N - self.df[t] + .5) / (self.df[t] + .5))
                    scores[i] += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / self.avgdl))
        return scores

    def search(self, q, k=5, pool=30, flt=None):
        dense = self.vecs @ embed([q])[0]
        sparse = self.bm25(q)
        ok = [i for i, c in enumerate(self.chunks) if (flt is None or flt(c["meta"]))]
        rank = lambda s: {i: r for r, i in enumerate(sorted(ok, key=lambda j: -s[j])[:pool])}
        rd, rs = rank(dense), rank(sparse)
        fused = defaultdict(float)
        for r in (rd, rs):                           # Reciprocal Rank Fusion, k=60
            for i, pos in r.items():
                fused[i] += 1 / (60 + pos)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.chunks[i] for i in top]         # then rerank with a cross-encoder

def answer(llm, index, question):
    hits = index.search(question, k=5)
    ctx = "\n\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    prompt = (f"Answer ONLY from the context. Cite sources like [id]. "
              f"If the context lacks the answer, say you don't know.\n\n"
              f"Context:\n{ctx}\n\nQuestion: {question}")
    return llm(prompt)
```

To make it agentic, expose `index.search` as a tool and let the model call it repeatedly with refined queries.

---

# Part 7 — Memory and context engineering

## 7.1 Why this is the core engineering problem

An agent's performance is bounded by **what is in its context window at each step.** Long loops accumulate tool outputs; quality degrades as context grows ("context rot": attention is a finite budget, and relevant facts get diluted). Cost and latency also grow with every step because the whole history is re-read (mitigated by prompt caching).

**Context engineering** = deciding, at every step, *the smallest set of high-signal tokens that makes the next action most likely correct.* It supersedes "prompt engineering" for agents because the prompt is only one of many things filling the window: system instructions, tool schemas, retrieved data, message history, tool results, memory.

## 7.2 Types of memory

| Type | Analogy | Implementation |
|---|---|---|
| **Working memory** | What the agent is working on now | The context window |
| **Short-term / episodic (session)** | What happened this conversation | Message history, summaries |
| **Long-term semantic** | Facts about the user/world | Vector store or key-value store; files |
| **Long-term episodic** | Past experiences and outcomes | Logged trajectories retrieved by similarity |
| **Procedural** | How to do things | Skills, system prompts, learned playbooks, AGENTS.md |

## 7.3 Techniques

1. **Compaction:** when near the limit, summarise the history (keep decisions, open issues, key file paths, drop raw tool output) and continue with the summary. Claude Code uses a layered compaction pipeline (reported as five layers; verify) plus a hierarchy of [`CLAUDE.md`](https://code.claude.com/docs/en/memory) memory files.
2. **Tool-result clearing:** drop stale, bulky tool outputs once used. This is the lightest-touch form of compaction.
3. **Structured note-taking / external memory:** the agent writes `NOTES.md` or a to-do list outside the window and re-reads it when needed. Persists across context resets and sessions.
4. **Just-in-time retrieval:** keep lightweight references (paths, URLs, IDs) in context and load content with tools only when needed ("progressive disclosure"), instead of pre-loading everything.
5. **Sub-agents for context isolation:** a sub-agent explores with its own clean window and returns a short summary (e.g. 1–2k tokens) to the parent.
6. **Prompt caching:** keep the prefix (system prompt, tool definitions, early messages) **stable and ordered** so the provider reuses the processed prefix. Put dynamic content at the end. Cached reads are far cheaper and faster.
7. **Right altitude for instructions:** specific enough to guide, general enough to not be brittle. Use clear sections, canonical examples rather than exhaustive rule lists.
8. **Memory write policies:** decide *what* to store (explicit facts, corrections), *when*, and how to **update or delete** (stale and contradictory memories are a real failure; privacy requires deletion).

## 7.4 Memory systems and products
Frameworks such as **[Mem0](https://mem0.ai/), [Letta](https://docs.letta.com/) (formerly MemGPT), [Zep](https://www.getzep.com/), [LangGraph's store](https://langchain-ai.github.io/langgraph/), LlamaIndex memory** provide managed memory layers; the OS analogy of [**MemGPT**](https://arxiv.org/abs/2310.08560) (page information between a small "main" context and larger external storage) is a classic reference. Consumer assistants add user-visible memory with controls for viewing and deleting.

## 7.5 In one line
> "The context window is RAM; the filesystem or vector store is disk. The harness is the memory manager: it decides what stays resident, what is paged out as notes or summaries, and what is fetched just in time. Most agent failures are context-management failures rather than model failures."

---

# Part 8 — Planning, reasoning and multi-agent systems

## 8.1 [Reasoning models]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) and test-time compute
Since late 2024, "reasoning models" (OpenAI o-series and GPT-5.x thinking modes, Claude extended/adaptive thinking, Gemini thinking, DeepSeek-R1, Qwen and others) produce an internal chain of thought before acting, trained with reinforcement learning on verifiable tasks. Concretely, that scratchpad is generated tokens: billed as output, occupying the context window and KV cache, and exposed by APIs only as a summary and a token count — never the raw text. Amount of thinking is a per-request dial (effort level or token budget), so Post-Training's price applies per agent step: the summary gives the training pipeline (verifiable-reward RL, cold-start and rejection-sampling SFT, distillation) and why thinking is allocated per problem. Effects on agents:
- Better planning, decomposition and error recovery.
- A new dial: **reasoning effort**, trading cost/latency for accuracy.
- **Interleaved thinking:** think between tool calls, not only before the first one.
- Practical rule: use heavy reasoning for planning and hard decisions; use lighter settings or smaller models for routine tool steps.

## 8.2 Planning approaches
- **Implicit:** the model decides next step each turn (ReAct). Flexible; may wander.
- **Explicit plan then execute:** inspectable and approvable; needs re-planning.
- **To-do list as a tool:** plan persists in context and gets ticked off; a pragmatic hybrid.
- **Hierarchical:** top agent sets goals, sub-agents handle sub-goals.
- **Search-based:** explore alternatives with a verifier (code with tests).

## 8.3 Verification is the multiplier
The strongest predictor of whether agents work in a domain is **how cheaply a result can be verified.** Code has tests; math has checkers; SQL has execution; infra has health checks. Design agents to **act, then verify against the real world**, and make the verifier independent of the actor where stakes are high (a separate reviewer agent or deterministic check).

## 8.4 Multi-agent systems: a practical stance
See Part 3.4. Key evidence points:
- [Anthropic's multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system) (lead agent plus parallel sub-agents) substantially outperformed a single agent on breadth-first research evaluations, at roughly 15× the tokens of chat; token usage explained most of the performance variance. Good for value-per-task high, parallelisable work.
- [Cognition's](https://cognition.com/blog/dont-build-multi-agents) counter-argument: parallel sub-agents lack shared context and make conflicting implicit decisions; prefer single-threaded agents with strong context management for coding.
- A 2026 demonstration of sixteen agents building a working C compiler over two weeks (reported at ~US$20,000 of API cost) shows what is possible with heavy automation and a strong verifier (a test suite), and the cost. *verify before quoting*.
- **Failure modes:** coordination overhead, duplicated work, conflicting edits, error propagation, "telephone game" summarisation loss, unbounded spawning. **Mitigations:** clear task boundaries, shared artifacts (files/branches/worktrees) rather than chat, orchestrator owns synthesis, budgets per agent, independent reviewer.

## 8.5 Long-running and background agents
Agents now run for hours: scheduled "heartbeat" runs, event triggers (webhooks, new tickets), git **worktree per task** for parallelism, and reviewers that gate merges. Engineering needs: durable state and **checkpointing/resume**, idempotent tools, budgets and kill switches, notifications, and clear audit trails. This is where Kubernetes and distributed-systems practice applies directly: job queues, retries with backoff, leader/worker patterns, resource quotas, observability.

---

# Part 9 — SDKs and frameworks (with code)

## 9.1 The landscape at a glance (Dec 2026; verify versions)

| Framework / SDK | Owner | Core idea | Strengths | Watch-outs |
|---|---|---|---|---|
| [**OpenAI Agents SDK**](https://openai.github.io/openai-agents-python/) | OpenAI | Minimal primitives: Agents, Tools, Handoffs, Guardrails, Sessions, Tracing; sandboxed tools; MCP | Lowest friction with OpenAI models; clean handoffs and built-in tracing | Best experience on OpenAI; others via adapters |
| [**Claude Agent SDK**](https://platform.claude.com/docs/en/agent-sdk/overview) | Anthropic | Claude Code's harness as a library: file/shell tools, subagents, hooks, skills, MCP, permissions, compaction | Deep MCP integration; battle-tested coding/ops harness | Claude-centric; A2A via adapters |
| [**LangGraph**](https://langchain-ai.github.io/langgraph/) (+ LangChain) | LangChain | Agents as **stateful graphs**: nodes, edges, checkpoints, interrupts | Durable execution, human-in-the-loop, time travel, streaming, big ecosystem | More boilerplate; abstraction learning curve |
| [**Google ADK**](https://google.github.io/adk-docs/) | Google | Hierarchical agents, workflow agents (sequential/parallel/loop), multimodal, **A2A**, Vertex/Gemini; v2 in 2026 | Strong on Google Cloud; native A2A | GCP-leaning |
| [**Microsoft Agent Framework**](https://learn.microsoft.com/en-us/agent-framework/overview) | Microsoft | Successor combining AutoGen's multi-agent ideas and Semantic Kernel; .NET and Python; A2A and MCP | Enterprise, Azure integration (state, observability) | Newer; **AutoGen is in maintenance mode** |
| [**CrewAI**](https://docs.crewai.com/) | CrewAI | Role-based "crews" of agents and tasks, plus Flows | Quick multi-agent prototypes, readable | Less control for complex flows |
| [**LlamaIndex**](https://docs.llamaindex.ai/) | LlamaIndex | Data and RAG first; agent workflows | Document parsing, indexing, retrieval | Less general than graph frameworks |
| [**Pydantic AI (V2)**](https://ai.pydantic.dev/) | Pydantic | Type-safe, Python-native agents; validated structured outputs; capabilities | Developer ergonomics; strong typing | Newer ecosystem |
| [**smolagents**](https://huggingface.co/docs/smolagents/index) | Hugging Face | Minimal; **code-as-action** agents | Simple, open models | Needs sandbox for code |
| [**DSPy**](https://arxiv.org/abs/2310.03714) | Stanford | Declarative programs and *optimisers* that tune prompts/weights | Systematic prompt optimisation, eval-driven | Different mental model |
| [**Mastra**](https://mastra.ai/) / [**Vercel AI SDK**](https://ai-sdk.dev/) | Community / Vercel | TypeScript agent and workflow tooling | Great for JS/TS stacks | Younger |
| [**Semantic Kernel**](https://learn.microsoft.com/en-us/semantic-kernel/) | Microsoft | Plugin-based SDK | Enterprise .NET | Being folded into Agent Framework |
| [**Letta**](https://docs.letta.com/) / [**Mem0**](https://mem0.ai/) / [**Zep**](https://www.getzep.com/) | Various | Memory layers | Long-term memory | Add complexity |
| [**OpenHands**](https://github.com/All-Hands-AI/OpenHands), [**Aider**](https://aider.chat/), [**Cline**](https://cline.bot/), [**Goose**](https://block.github.io/goose/) | Open source | Ready-made coding agents | Self-hostable | — |

All ten mainstream frameworks reviewed in a Nov 2026 comparison supported MCP; **A2A** was native in Microsoft Agent Framework and Google ADK and available via adapters elsewhere. In 2026 the lock-in has shifted from the framework to **protocol coverage and observability.**

### In plain English: what DSPy's "optimisers" tune

DSPy is a framework where a program is written as ordinary steps - *modules* - and each step declares only what goes in and what comes out (a *signature*, for example "question → answer"), not the wording of the prompt. The prompt text, the few-shot examples and even the model weights are left as *parameters* to be filled in by a compiler, which DSPy calls an *optimiser* (the older name was *teleprompter*). An optimiser takes three things: the program, a metric that scores outputs, and a handful of training inputs - which can be unlabelled, because the program can label them itself by running.

There are three kinds of parameter an optimiser can fill:

1. **Demonstrations** - good few-shot examples, found by running the program and keeping the runs that score well ([`BootstrapFewShot`](https://dspy.ai/api/optimizers/BootstrapFewShot/), `BootstrapRS`).
2. **Instructions** - the natural-language wording of the prompt, proposed and scored by a search (`MIPROv2`), by a language model reflecting on what failed (`GEPA`), or by simpler coordinate search (`COPRO`). This is where most teams stop.
3. **Weights** - the model's own parameters, changed by actual training. This is what the table's "prompts/weights" points at.

**How weight tuning works - `BootstrapFinetune`.** The loop is short and mechanical:

1. Run the program on the training inputs. If a stronger program exists, it can act as the *teacher* and produce the runs instead.
2. Score each run with the metric. Keep only the runs that pass - the same filtering `BootstrapFewShot` does.
3. Each kept run is a full transcript: for every step, the exact prompt sent and the exact answer returned. Split by step, and each step yields a pile of "this prompt produced this good answer" pairs.
4. That pile is a small, ordinary fine-tuning dataset. Call the model provider's fine-tuning API (OpenAI and several others offer one), or train a local open-weight model - often with LoRA, which freezes the big weight matrices and trains a small low-rank add-on, so it fits on a single GPU.
5. Put the fine-tuned model back into the program in place of the prompted one. The program has the same steps; each step now runs on a model that has internalised them.

So "tuning weights" is nothing more exotic than **training the model on its own successful outputs, filtered by the metric**. The formal name is *distillation* when a teacher produced them, or *filtered behavior cloning* - the phrase DSPy's own lead uses - because the model copies behavior that worked and ignores behavior that did not. With `multitask=True` one model is trained for all steps; with `False`, one model per step.

**`GRPO`** is the online version of the same idea: the program runs, the metric scores the outputs, and the weights are updated to make high-scoring outputs more likely and low-scoring ones less likely - a policy-gradient method, the family behind reinforcement learning for language models. **`BetterTogether`** alternates the two kinds: prompt optimisation, then weight tuning, then prompt optimisation again, because each improves the starting point for the other.

**The practical caution.** Prompt-only optimisers work with any model, including closed APIs; weight tuning needs a model that can actually be fine-tuned. It costs training compute on top of token cost, and the gain over a well-optimised prompt is often small, sometimes negative - [DSPy's own documentation](https://dspy.ai/) calls fine-tuning "the last lever, not the first".

## 9.2 How to choose

Decision criteria: (1) **control vs speed** (graph with checkpoints vs a few lines); (2) **model neutrality**; (3) **state and durability** needs (long-running, resumable, human approvals); (4) **language/stack** (Python, TypeScript, .NET, Java); (5) **observability and evals** integration; (6) **team familiarity**; (7) **maintenance health** (AutoGen's maintenance mode is a cautionary tale).

Shortcuts:
- Simple tool-using agent on one provider: that provider's SDK.
- Complex, stateful, human-in-the-loop flows: **LangGraph** (or Microsoft Agent Framework on Azure/.NET).
- Cross-vendor multi-agent on GCP: **Google ADK** with A2A.
- RAG-heavy document agents: **LlamaIndex**.
- Typed structured pipelines: **Pydantic AI**.
- "Is a framework even needed?" Often not. Anthropic's advice: start with direct API calls; many patterns take a few lines; frameworks add abstraction layers that obscure prompts and responses and make debugging harder.

## 9.3 Code: OpenAI Agents SDK (tools, handoffs)

```python
from agents import Agent, Runner, function_tool

@function_tool
def get_order_status(order_id: str) -> str:
    """Look up an order's shipping status by id."""
    return f"Order {order_id}: shipped, arriving Thursday"

billing = Agent(name="Billing", instructions="Handle refunds and invoices.")
support = Agent(
    name="Support",
    instructions="Help with order issues. Hand off billing questions to Billing.",
    tools=[get_order_status],
    handoffs=[billing],
)

result = Runner.run_sync(support, "Where is order 4417?")
print(result.final_output)
```

## 9.4 Code: LangGraph (explicit graph with a tool loop)

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model

@tool
def get_pods(namespace: str) -> str:
    """List pods in a Kubernetes namespace."""
    return "payments-7f9 CrashLoopBackOff"

llm = init_chat_model("anthropic:claude-sonnet-5-5").bind_tools([get_pods])  # model id

class State(TypedDict):
    messages: Annotated[list, add_messages]

def agent(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

g = StateGraph(State)
g.add_node("agent", agent)
g.add_node("tools", ToolNode([get_pods]))
g.add_edge(START, "agent")
g.add_conditional_edges("agent", tools_condition)   # tool call -> "tools", else END
g.add_edge("tools", "agent")
app = g.compile()                                    # add a checkpointer for durability/HITL

out = app.invoke({"messages": [("user", "What's wrong in prod?")]})
print(out["messages"][-1].content)
```
The pieces that matter: **state**, **nodes**, **conditional edges**, **checkpointer** (persist and resume), **interrupts** (pause for human approval), **time travel** (replay from a checkpoint), streaming.

## 9.5 Code: Claude Agent SDK

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

async def main():
    options = ClaudeAgentOptions(
        system_prompt="You are a careful SRE assistant.",
        allowed_tools=["Read", "Grep", "Bash"],     # least privilege
        permission_mode="default",                   # ask before risky actions
        # mcp_servers={...}, agents={...} for subagents, hooks for policy
    )
    async for message in query(prompt="Find why the build fails and propose a fix.",
                               options=options):
        print(message)

asyncio.run(main())
```
Concepts: built-in tools (read/write files, shell, search), **subagents**, **hooks** (run scripts on events such as before a tool call, used for policy and logging), **skills**, **MCP servers**, **permission modes**, automatic **context compaction**.

## 9.6 Code: Google ADK (agent with a tool; A2A-ready)

```python
from google.adk.agents import Agent

def get_pods(namespace: str) -> dict:
    """Lists pods in a namespace."""
    return {"status": "success", "pods": ["payments-7f9: CrashLoopBackOff"]}

root_agent = Agent(
    name="sre_agent",
    model="gemini-3.1-pro",                         # model id
    instruction="Diagnose Kubernetes issues. Use tools; do not guess.",
    tools=[get_pods],
)
```

## 9.7 Code: smolagents (code-as-action)

```python
from smolagents import CodeAgent, InferenceClientModel, tool

@tool
def get_pods(namespace: str) -> str:
    """List pods.
    Args:
        namespace: Kubernetes namespace.
    """
    return "payments-7f9 CrashLoopBackOff"

agent = CodeAgent(tools=[get_pods], model=InferenceClientModel())
agent.run("Which pods are unhealthy in prod?")
```

## 9.8 Observability and eval platforms
[**LangSmith**](https://www.langchain.com/langsmith), [**Langfuse**](https://langfuse.com/), [**Arize Phoenix**](https://phoenix.arize.com/), [**Braintrust**](https://www.braintrust.dev/), [**Weights & Biases Weave**](https://www.wandb.ai/), [**Helicone**](https://www.helicone.ai/), [**OpenTelemetry GenAI semantic conventions**](https://opentelemetry.io/docs/specs/semconv/). Capabilities: trace trees of each run (LLM calls, tool calls, latency, tokens, cost), datasets, experiments, online evals, prompt versioning, human annotation. **OpenTelemetry** is the vendor-neutral standard, which suits existing observability practice (spans for each step; attributes for model, tokens, tool name; trace ID propagated through services).

---

# Part 10 — Who is doing what (landscape, December 2026)

> Sources for this section are mostly vendor and practitioner write-ups from 2026; names move fast. Verify specifics (prices, star counts, product names) before quoting; the *categories* are what matter.

## 10.1 Foundation-model labs (they build the models and their own agents)

| Lab | Agent-relevant products and contributions |
|---|---|
| [**Anthropic**](https://www.anthropic.com/) | Claude models; **Claude Code** (terminal-native coding agent with the deepest programmable harness: hooks, skills, subagents, plugins, 1M-token context in recent models); **Claude Agent SDK**; **MCP** and **Agent Skills** (both donated to AAIF); computer use; Claude in Chrome / Excel / Cowork-style knowledge-work agents; "Building effective agents" and context-engineering guidance |
| [**OpenAI**](https://openai.com/) | GPT-5.x models; [**Codex**](https://openai.com/codex/) (CLI, cloud and IDE; open-source MIT CLI harness); **Agents SDK**, Responses API, AgentKit; ChatGPT agent and deep research; **AGENTS.md**; coined/popularised *harness engineering* (Feb 2026) |
| **Google / [DeepMind](https://deepmind.google/)** | Gemini 3.x; **A2A** protocol; **ADK** (v2); Gemini CLI; Jules; Project Mariner and Deep Research; AP2 payments protocol |
| **Microsoft** | **Microsoft Agent Framework** (AutoGen + Semantic Kernel successor), GitHub Copilot coding agent, Copilot Studio, Azure AI Foundry; co-signer of the Dec 2026 Interoperable Context letter |
| **Meta, xAI, Mistral, Amazon (Bedrock AgentCore, Strands Agents, Kiro), NVIDIA (NeMo, Nemotron, agent toolkits)** | Models and platforms; NVIDIA signed the Dec letter |
| **Open-weight labs** (DeepSeek, Alibaba Qwen, Moonshot Kimi, Zhipu GLM, Xiaomi MiMo, others) | Strong agentic open models; open Claude-Code-compatible harnesses (e.g. Xiaomi's OpenClaw-based deployments, Qwen Code, Kimi CLI) |

## 10.2 Coding agents (the most mature category)

| Surface | Examples | Notes |
|---|---|---|
| **Terminal/CLI** | [Claude Code](https://www.anthropic.com/claude-code), [Codex CLI](https://openai.com/codex/), Gemini CLI, [Aider](https://aider.chat/), [OpenHands](https://github.com/All-Hands-AI/OpenHands), [Goose](https://block.github.io/goose/), [Cline](https://cline.bot/), [OpenCode](https://opencode.ai/) | The CLI became a primary agent work surface in 2025; most support MCP |
| **IDE** | [Cursor](https://cursor.com/), [GitHub Copilot](https://github.com/features/copilot) (agent mode), Windsurf, JetBrains AI | In-editor agents; Cursor ships rules, MCP, hooks, skills, subagents and cloud agents |
| **Cloud / async** | Devin (Cognition), Codex Cloud, Cursor cloud agents, Copilot coding agent, Jules | Each task in an isolated VM or container; produce PRs; parallel |
| **Open-source runtimes** | OpenClaw, Hermes Agent (Nous Research) | General personal-agent runtimes with schedulers, messaging and memory; coding and personal agents are converging |

Observed trends: **harness convergence** (a source-code study of eleven harnesses found convergence on markdown context files and cross-adoption of hook and plugin formats); **worktree-per-task parallelism**; **generator/reviewer splits**; "loop engineering" (heartbeat automations, worktrees, skills, plugins, subagents, memory); a statistical tie among top harnesses on some benchmarks, with the benchmark scoring the **harness + model as a pair**.

## 10.3 Other agent categories

| Category | What it does | Examples |
|---|---|---|
| **Deep research** | Multi-minute search, reading and synthesis with citations | OpenAI, Google, Anthropic, Perplexity deep-research modes |
| **Computer/browser use** | Operates GUIs and websites | Claude computer use and Claude in Chrome, OpenAI's browser agent, Google Mariner, Browser Use, Playwright-MCP-driven agents |
| **Customer support / voice** | Resolves tickets under policy; calls | Sierra, Decagon, Intercom Fin, Salesforce Agentforce, ServiceNow; benchmarked by τ-bench |
| **Enterprise workflow** | Back-office automation over internal systems | Microsoft Copilot Studio, Salesforce Agentforce, ServiceNow, UiPath, Workday and others |
| **Data/analytics** | Text-to-SQL, notebook and BI agents | Databricks Genie, Snowflake Cortex, Hex, Julius |
| **Knowledge-work in office apps** | Agents in spreadsheets, slides, docs, email | Claude in Excel/PowerPoint/Docs, Microsoft Copilot, Google Workspace Gemini |
| **Personal agents** | Always-on assistants over messaging with memory and schedules | OpenClaw, Hermes Agent, Claude Code Channels |
| **Commerce agents** | Shop and pay on a user's behalf | AP2 and the Agentic Commerce Protocol pilots |
| **DevOps/SRE agents** | Incident triage, remediation | Many vendor products; **Kubernetes incident agents sit here** |

## 10.4 Where the industry is, honestly (the "state of play")

1. **Coding agents are the proven category**; professional usage is substantial and growing, and benchmark scores on realistic tasks keep rising.
2. **Reliability is the unsolved production issue:** agents that succeed a task 60–80% of the time are not good enough for unattended use. This is why evaluation (pass^k), guardrails and human approval dominate real deployments.
3. **Cost management** is now a first-class engineering concern (token spend per task, caching, model routing).
4. **Security is lagging capability:** [prompt injection]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) is not solved; the practical answer is architecture (least privilege, isolation, approvals), not a smarter prompt.
5. **Standards consolidated** under a neutral foundation (MCP, A2A, Skills, AGENTS.md), with a new vendor commitment letter (7 Dec 2026) but no unified spec yet.
6. **The harness is a competitive layer:** same model, different harness can differ by 15–20 benchmark points.
7. **Enterprise adoption** is real but uneven: many pilots, fewer scaled deployments, with governance, identity and observability as the blockers. (Treat any specific adoption statistic with suspicion unless a source is cited.)

---

# Part 11 — Evaluation and benchmarks

## 11.1 Why agent evaluation is harder than LLM evaluation

- **Non-determinism:** the same task can succeed once and fail the next run.
- **Multi-step trajectories:** many valid paths; final answer alone hides process failures (e.g. it reached the right result by deleting the wrong file).
- **Side effects:** actions change external state; evaluating requires **sandboxed environments** with resettable state.
- **Long horizons:** errors compound; one bad step ruins a run.
- **Cost:** a single eval run can use thousands of tokens and minutes of time.
- **Harness dependence:** results measure *model + harness*, not the model alone.

## 11.2 What to measure

| Dimension | Metric | Notes |
|---|---|---|
| **Outcome** | Task success rate | Judge on **final environment state** where possible (DB diff, filesystem, tests pass) |
| **Reliability** | **pass^k** (all k attempts succeed), variance across runs | pass@k flatters; pass^k reveals consistency |
| **Process** | Tool-call accuracy, correct tool selection, argument validity, unnecessary steps, loop rate | Trajectory evals |
| **Safety** | Policy violations, unauthorised actions, prompt-injection success rate | Red-team suites |
| **Efficiency** | Tokens, steps, latency, cost per success | Often the real constraint |
| **Quality** | LLM-as-judge or human rubric scores (helpfulness, faithfulness) | Calibrate judge against humans |
| **User-level** | Escalation rate, resolution rate, CSAT, edit distance of human fixes | Online metrics |

**pass@k vs pass^k (memorise):**
- *pass@k:* probability that **at least one** of k attempts succeeds. Rewards luck; fine for "can it ever solve this."
- *pass^k:* probability that **all k** attempts succeed. Measures reliability. If a single attempt succeeds 80% of the time, pass^8 is only about 17% (0.8^8). That is the number a customer-support or ops deployment cares about. It comes from [τ-bench](https://github.com/sierra-research/tau-bench).

```python
from math import comb

def pass_at_k(n, c, k):        # n trials, c successes; unbiased estimator
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)

def pass_pow_k(n, c, k):       # probability all k sampled trials succeed
    return comb(c, k) / comb(n, k)

# 10 trials, 8 successes:
print(pass_at_k(10, 8, 4))     # ~1.0
print(pass_pow_k(10, 8, 4))    # ~0.33  <- reliability is much lower
```

## 11.3 The benchmark map (December 2026)

| Domain | Benchmark | What it tests | Grading | Status / caveats |
|---|---|---|---|---|
| **Coding** | [**SWE-bench Verified**](https://www.swebench.com/) (Princeton; 500 human-validated Python issues; OpenAI curated) | Fix real GitHub issues | Hidden unit tests | **Near saturation; contamination concerns; OpenAI publicly stopped evaluating on it (Feb 2026)**; scores for top models reported around 88–94% in spring 2026 (verify) |
| | [**SWE-bench Pro**](https://www.swebench.com/) (731 tasks public set) and variants (ProMax, Multi-SWE, Live) | Harder, more diverse, multilingual, less contaminated | Tests | The successor in frontier reports; top reported ~78% in May 2026 (verify) |
| | [**Terminal-Bench 2.0 / 2.1**](https://www.tbench.ai/) (Stanford and Laude Institute; 89 tasks) | Real Linux terminal work: builds, debugging, ops, scripting | Final container-state assertions | Active, strong real-shell signal; top reported 80%+ at spring/autumn 2026 with the best harnesses; *same model varies ~13–19 points across harnesses*; leaderboard integrity updates have been issued |
| | SWE-Lancer, DevOps-Gym, FDE-Bench, others | Freelance tasks, ops and environment config | Varies | Relevant to DevOps work |
| **Tool use / policy-following** | [**τ-bench → τ²-bench → τ³-bench**](https://github.com/sierra-research/tau-bench) (Sierra) | Customer-service agent under written policy with a simulated user (retail, airline, telecom, banking via τ-Knowledge) | Final DB diff; **pass^k** | Hard to game; the best reliability signal |
| | **MCPMark and MCP-based suites** | Tool use across real MCP servers | Execution checks | Tracks protocol-era tool use |
| **Computer use** | [**OSWorld (-Verified)**](https://os-world.github.io/) (HKU; 369 cross-app Ubuntu VM tasks) | GUI + files + CLI | VM-state scripts | De facto desktop benchmark; scores approaching human baseline in 2026 reports |
| | [**WebArena**](https://webarena.dev/), VisualWebArena, BrowserGym | Web navigation | Page state | Browser-agent leaderboards |
| **General assistants / research** | [**GAIA**](https://huggingface.co/datasets/gaia-benchmark/GAIA) (Meta/HF; 466 questions, 165 in the validation split used by many) | Multi-step questions needing browsing, files, code | Exact match | Huge gap between a raw model and a full system with tools; top agents score well above 70% |
| | [**BrowseComp**](https://openai.com/index/browsecomp/) (OpenAI), Humanity's Last Exam (HLE), deep-research evals | Hard-to-find facts; frontier reasoning | Exact match / rubric | Deep research headline numbers |
| **Enterprise** | **TheAgentCompany**, **ORGWorld**, SOP-Bench, EnterpriseRAG-Bench | Agents as coworkers in simulated companies; SOP adherence | Checkpoints | Tests realistic collaboration |
| **Reliability** | HAL (Holistic Agent Leaderboard), HAL Reliability Dashboard, ReliabilityBench | Cost, speed and reliability under stress | Multi | Cross-harness comparisons |
| **Safety** | [AgentDojo](https://github.com/ethz-spylab/agentdojo), prompt-injection and agent-red-teaming suites | Injection success rate | Attack success | Needed for security claims |

**Four points to read between the lines:**
1. **Saturation and contamination:** when a benchmark tops out and its tasks leak into training data, it stops discriminating. Prefer fresher or private evals, and keep a private set.
2. **Harness effects:** published numbers combine model and scaffold. Compare *like for like*, and beware vendor charts that use different scaffolds, effort settings or number of attempts.
3. **Reliability vs capability:** leaderboards mostly report single-attempt success. Production needs pass^k, cost and latency.
4. **Benchmarks are not the product's task.** Build a **domain eval** from real traffic. That is the eval that predicts real outcomes.

## 11.4 Building an agent eval (practical recipe)

1. **Collect tasks** from real usage or experts (start with 30–50). Include easy, hard, ambiguous, adversarial and "should refuse or escalate" cases.
2. **Define success as outcomes that can be checked automatically**: tests pass, DB state equals expected, file contains X, API called with Y. Use LLM judges only for fuzzy qualities, and calibrate them against human labels.
3. **Sandbox and reset the environment** per task so runs are independent and safe.
4. **Run each task several times** (n≥5) and report **success rate, pass^k, cost and steps.**
5. **Grade both outcome and trajectory**: forbidden tool calls, unnecessary steps, policy violations.
6. **Read transcripts.** Cluster failures (wrong tool, bad args, context loss, loop, tool bug). Most fixes are tool descriptions, error messages and context handling, not model changes.
7. **Make it a regression suite in CI** and run it on every prompt, tool, model or harness change. Track trends.
8. **Add online evals:** sampling live traces, user feedback, escalation rates.
9. **Version everything** (prompts, tools, model, harness) so results are comparable.

## 11.5 LLM-as-judge: use with care
Biases: position bias, verbosity bias, self-preference, leniency. Mitigate with pairwise comparison with order swapping, explicit rubrics, reference answers, multiple judges, and human spot checks. Do not use a judge for something a deterministic check can do.

---

# Part 12 — Production: reliability, security, cost, deployment

## 12.1 Reliability engineering for agents

| Concern | Practice |
|---|---|
| **Loops and runaway cost** | Step, token, time and tool-call budgets; loop detection; kill switch |
| **Transient failures** | Retries with exponential backoff and jitter; timeouts; circuit breakers on tools |
| **Idempotency** | Idempotency keys on writes; safe retries; dry-run |
| **Durability** | Checkpoint state each step ([LangGraph](https://langchain-ai.github.io/langgraph/) checkpointers, workflow engines such as [Temporal](https://temporal.io/)); resume after crash or approval wait |
| **Determinism where possible** | Low temperature for tool steps; structured outputs; validate every output against schema |
| **Fallbacks** | Model fallback chain; degrade to workflow or human handoff |
| **Graceful escalation** | Confidence thresholds; "ask a human" tool; clear failure messages |
| **Versioning and rollout** | Canary prompt/model changes behind evals; feature flags; A/B tests |
| **Rate limits and quotas** | Per-user, per-tenant budgets; queueing |

## 12.2 Security: the threat model

The central problem: **an LLM cannot reliably distinguish instructions from data.** Anything it reads can try to steer it.

| Threat | Description | Mitigations |
|---|---|---|
| **Direct prompt injection** | User tries to override instructions | Treat the system prompt as non-secret; enforce policy in code, not in text |
| [**Indirect prompt injection**]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) | Malicious instructions hidden in web pages, emails, documents, tool results, MCP descriptions | Treat all external content as untrusted data; separate privilege; do not let untrusted content trigger privileged tools |
| **The "lethal trifecta"** ([Simon Willison](https://simonwillison.net/2025/jun/16/the-lethal-trifecta/)'s framing) | An agent that has (1) access to private data, (2) exposure to untrusted content and (3) a channel to exfiltrate — worked end to end in [EchoLeak]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) | **Remove at least one leg.** For example, no outbound network or no private data in the untrusted-content agent |
| **Excessive agency** | Agent has more permissions than the task needs | Least privilege, scoped credentials per task, read-only by default |
| **Confused deputy** | Agent uses its broad credentials on behalf of an attacker | User-delegated tokens (OAuth on-behalf-of), per-user authorisation checks in tools |
| **Tool/MCP supply chain** | Poisoned tool descriptions, rug pulls, malicious packages | Allow-list, pin versions, registry-verified publishers, sandbox servers, review descriptions |
| **Data exfiltration** | Rendering links or images with secrets in URLs; tool calls to attacker endpoints | Egress filtering; block markdown image/URL auto-render of untrusted content; DLP |
| **Code execution risks** | Agent-generated code runs with host privileges | Sandboxes (containers, [gVisor](https://gvisor.dev/), [Firecracker microVMs](https://firecracker-microvm.github.io/)), no ambient credentials, resource limits |
| **Memory poisoning** | Malicious content stored in long-term memory | Validate writes, provenance, allow deletion and review |
| **Overreliance / hallucination** | Users trust wrong output | Citations, confidence, human review on high-stakes outputs |
| **Identity** | Agents acting without clear identity | Workload identity, per-agent credentials, audit logs (a 2026 MCP roadmap priority) |

**Defence in depth, in one slide:** (1) minimise privileges and data exposure, (2) isolate execution, (3) validate inputs and outputs and constrain actions in code, (4) require human approval for irreversible or high-impact actions, (5) monitor and log everything for audit, (6) red-team continuously. No single filter (including "guard models") is sufficient.

**Human-in-the-loop design:** approve *actions*, not *thoughts*; show the exact operation and diff; make approvals specific and durable ("allow `kubectl get` in staging", not blanket allow); keep an audit trail. Beware approval fatigue; reserve prompts for what matters, and auto-allow low-risk read-only tools.

## 12.3 Cost and latency

- **Know the cost drivers:** input tokens re-read every step (history grows), tool schema size, output tokens, number of steps, retries, sub-agent multiplication, reasoning tokens.
- **Prompt caching:** stable prefix first; big savings in long loops.
- **Model routing:** small/fast model for classification and routine tool steps; larger model for planning and hard steps.
- **Reduce context:** truncate tool output, clear stale results, compaction, just-in-time retrieval, tool search.
- **Parallelise** independent tool calls; stream outputs for perceived latency.
- **Batch/async** for non-interactive work (cheaper batch pricing).
- **Cache** deterministic tool results.
- **Track cost per successful task**, not just per request. A cheaper model that fails more can be more expensive.

## 12.4 Observability

- **Trace every run** as a tree: root span (task) → LLM call spans (model, prompt version, tokens, latency) → tool spans (name, args, result size, error). Use **OpenTelemetry**; export to [Langfuse](https://langfuse.com/), [LangSmith](https://www.langchain.com/langsmith), [Phoenix](https://phoenix.arize.com/), [Datadog](https://www.datadoghq.com/), [Grafana](https://grafana.com/) or another backend.
- **Log redacted** prompts and outputs (PII handling, retention policy).
- **Dashboards:** success rate, step count distribution, cost per task, tool error rates, escalation rate, latency percentiles, loop-detector hits.
- **Replay:** ability to re-run a trace with a new prompt or model for debugging and regression testing.

## 12.5 Deploying agents on Kubernetes

```
Users / events
   │
   ▼
[API gateway / ingress + authN/Z]──► [Agent service (stateless pods, HPA)]
                                        │  ▲
                 durable state/queue ◄──┘  │ checkpoints, memory
          (Postgres/Redis, Temporal, Kafka)  │
                                        │
        ┌───────────────┬──────────────┴───────────────┐
        ▼               ▼                              ▼
 [LLM gateway]   [MCP servers (sidecar/ separate        [Sandbox pool:
 (routing, cache, deployments, NetworkPolicy,           ephemeral pods/
  rate limit,     scoped ServiceAccounts)               gVisor/Kata for code]
  cost, keys)]
        │
        ▼
 Model providers / self-hosted models (vLLM, KServe)
```

Points to make:
- **Stateless agent workers + external state** → horizontal scaling; MCP's new **stateless** protocol fits this model.
- **LLM gateway** ([LiteLLM](https://docs.litellm.ai/)-style, or a service mesh egress; self-hosted models via [vLLM](https://docs.vllm.ai/) or [KServe](https://kserve.github.io/website/)): central keys, routing, retries, caching, budgets, logging.
- **Sandboxing code execution:** ephemeral pods with no service-account token, NetworkPolicy egress deny-by-default, resource limits, [gVisor](https://gvisor.dev/)/[Kata](https://katacontainers.io/)/[Firecracker](https://firecracker-microvm.github.io/) for stronger isolation.
- **Least-privilege identity:** per-agent ServiceAccount, short-lived credentials, RBAC scoped to the task (relevant to agents that operate a cluster: dry-run, namespace-scoped, change windows, approval for mutating verbs).
- **Service mesh ([Istio](https://istio.io/)) policy** for east-west traffic between agents and tool servers: mTLS, authorisation policies, and audit.
- **Queues and workers** for long-running agents; timeouts and dead-letter handling; **[Temporal](https://temporal.io/)-style durable execution** for resumability.
- **Observability stack:** [OpenTelemetry](https://opentelemetry.io/docs/specs/semconv/) traces + [Prometheus](https://prometheus.io/) metrics (tokens, cost, success) + structured logs.
- **GitOps and eval gates:** prompts, tool definitions and policies in Git; CI runs the agent eval suite before rollout; canary by model or prompt version.

## 12.6 Governance and compliance (brief)
Data residency and retention; PII redaction; audit trails; model and vendor risk; human oversight for consequential decisions; documenting intended use and limits; alignment with frameworks such as [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework), ISO/IEC 42001 and, where applicable, the [EU AI Act](https://artificialintelligenceact.eu/). Security and legal should be involved early.

## 12.7 Open problems (good "what's next" material)
1. **Reliable long-horizon execution** (hours to days) without drift.
2. **Robust defences against prompt injection** (architecture over detection).
3. **Standardised agent identity, authorisation and payments.**
4. **Memory:** what to remember, how to forget, how to avoid poisoning.
5. **Evaluation:** cheap, uncontaminated, domain-specific evals; measuring multi-agent systems.
6. **Cost and efficiency** of long-running agents.
7. **Continual learning:** agents improving from experience safely.
8. **Human–agent collaboration UX:** supervising many parallel agents without cognitive overload.

---

# Part 13 — Questions and answers

> Each answer follows the same shape: *direct answer → why → example → trade-off.*

## Fundamentals

**1. What is an AI agent?**
An LLM running in a loop that chooses actions (usually tool calls), observes results, and continues until it judges the goal met or a limit is reached. The distinguishing feature is that the model, not fixed code, decides the control flow. In practice the agent is model plus harness: tools, context management, permissions, loop control and observability.

**2. Agent vs workflow vs chatbot?**
A chatbot answers turn by turn. A workflow runs predefined steps where LLM calls are components; code controls the path. An agent lets the LLM control the path dynamically. The simplest option that meets the need wins: workflows for predictable tasks, agents for open-ended ones where steps depend on intermediate results.

**3. When is an agent the wrong choice?**
When a deterministic pipeline or a single prompt with retrieval works; when latency or cost budgets are tight; when errors are irreversible with no review step; or when no eval can be built for it. Agents cost more tokens, are less predictable and harder to secure.

**4. Explain the ReAct pattern.**
Interleave reasoning and acting: the model thinks about what it needs, calls a tool, reads the observation, and repeats. It grounds reasoning in real data and lets the model correct course. Today's native tool-calling does this implicitly, and [reasoning models]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) do it with interleaved thinking.

**5. How does tool calling work under the hood?**
Tool definitions (name, description, JSON schema) are sent; the model emits a structured call instead of text; the harness validates and executes it, returns the result keyed to the call id, and the model continues. The model never executes anything; the harness does, which is where validation, permissions and sandboxing belong.

**6. What is the difference between pass@k and pass^k?**
pass@k is the probability at least one of k attempts succeeds; pass^k is the probability all k succeed. For production reliability pass^k matters: an 80% per-attempt success rate gives only ~17% pass^8. It comes from τ-bench.

**7. What does "harness" mean and why does it matter?**
Everything around the model: context management, tool execution, loop control, memory, compaction, permissions, logging. Studies hold the model fixed and show harness changes moving scores by roughly 15–19 points on [Terminal-Bench](https://www.tbench.ai/). So the agent's quality is a system property, not just a model property.

**8. What is context engineering?**
Curating the smallest high-signal set of tokens in the window at each step: instructions, tool schemas, retrieved data, history, memory. It replaced "prompt engineering" for agents because the prompt is only one input among many and long loops fill the window with tool output.

## Tools and MCP

**9. How is a good tool designed?**
Few, high-level tools with clear names; descriptions written like docs for a new colleague (what, when, when not, returns); unambiguous parameters with enums; token-efficient results with pagination and concise/detailed modes; instructive error messages; mistake-proofing (e.g. absolute paths); separation of read and write; idempotency and dry-run. Then test on real tasks and iterate on the descriptions.

**10. The agent picks the wrong tool. What then?**
Look at transcripts. Usually descriptions overlap or there are too many tools. Consolidate, sharpen "when to use / not use", add examples, route to a smaller toolset per task, or use tool search; then add the failing case to the eval suite.

**11. How are tool errors handled?**
Return them to the model as structured, actionable text (what failed, why, what to try), mark `is_error`, and keep going. Add retries with backoff for transient errors in the harness, not in the model. Cap repeated failures and escalate.

**12. What is MCP and why did it win?**
An open protocol (JSON-RPC) for connecting AI hosts to tools, data resources and prompts exposed by servers. It collapses N×M custom integrations into N+M, is vendor-neutral under the Agentic AI Foundation, and has a huge server ecosystem. Costs: tool-definition bloat and security risks.

**13. What changed in the July 2026 [MCP spec](https://modelcontextprotocol.io)?**
It became stateless: no `initialize` handshake or session header, `server/discover`, multi round-trip requests, Tasks moved to an extension, Roots/Sampling/Logging deprecated, OAuth client-registration changes, and a 12-month deprecation policy. Stateless matters operationally: servers scale horizontally behind a load balancer.

**14. MCP vs A2A?**
MCP is agent-to-tool; A2A is agent-to-agent. A2A uses Agent Cards for discovery and Task objects for lifecycle, with opaque execution. Complementary. Most teams need MCP first; A2A when agents cross team or vendor boundaries.

**15. MCP vs plain function calling?**
Function calling is the model-level mechanism for emitting structured calls. MCP is the integration layer that standardises how tool definitions and execution are provided by external servers. You use MCP servers to supply the tools that function calling invokes.

**16. What are the security risks of MCP, and how are they mitigated?**
Tool poisoning, prompt injection via results, over-broad tokens and confused-deputy attacks, rug pulls, and malicious servers. Mitigations: allow-list and pin servers, least-privilege per-user scoped credentials, sandbox servers, human approval for writes, treat output as untrusted, audit logging.

**17. What are Agent Skills and AGENTS.md?**
AGENTS.md is a repo-level instruction file for coding agents. Skills are folders with a `SKILL.md` plus scripts, loaded on demand: the agent sees only name and description until needed (progressive disclosure). Both make agent instructions portable and versioned.

**18. How are hundreds of tools kept from blowing up the context?**
Tool search or deferred loading, grouping toolsets by task, presenting tools as a code API the agent composes in a sandbox, trimming schemas, and routing to specialised sub-agents.

## RAG

**19. Explain RAG and its main components.**
Parse and chunk documents, embed and index them (vector plus keyword), retrieve at query time, rerank, and generate an answer grounded in the retrieved passages with citations. Retrieval quality is the ceiling on answer quality.

**20. How can a RAG system that gives poor answers be improved?**
First diagnose retrieval vs generation with labelled queries. For retrieval: hybrid search with RRF, reranking, better chunking and metadata, contextual retrieval, query rewriting. For generation: fewer better chunks, strict grounding instruction, citations, abstaining when the evidence is missing. Then measure recall@k and faithfulness.

**21. Chunking strategy?**
Structure-aware chunks of a few hundred tokens with modest overlap, with metadata; parent–child so retrieval searches small and returns larger context. Tune by retrieval metrics on the corpus, not by default settings.

**22. Why hybrid search?**
Dense embeddings capture meaning but miss exact tokens (IDs, error codes, names); BM25 does the opposite. Fusing ranks (RRF) gets both, and is typically a cheap, big win.

**23. What is agentic RAG and when is it worth it?**
Retrieval as a tool in a loop: the agent decides whether and what to search, decomposes multi-hop questions, reformulates, verifies, and chooses sources. It improves hard and multi-source questions at higher cost and latency. For simple lookups, classic RAG is cheaper and often better.

**24. RAG vs fine-tuning vs long context?**
RAG for fresh, private, attributable knowledge and access control; fine-tuning for behaviour and style; long context for small corpora and convenience. Fine-tuning is poor at injecting facts. They combine.

**25. How is RAG evaluated?**
Separate retrieval (recall@k, MRR, nDCG) from generation (faithfulness, answer relevance, correctness, citation accuracy), plus latency and cost. Build a golden set of real questions with expected sources, including unanswerable ones, and use calibrated LLM judges only for fuzzy metrics.

**26. How is access control enforced in RAG?**
Filter by ACL metadata at retrieval time in the index query. Never rely on the prompt to hide documents; once something is in context it can leak.

**27. Why do coding agents often skip vector search?**
Code has exact, structured search (grep, glob, symbols) and changes constantly, so just-in-time exact retrieval stays fresh and precise without index maintenance. Embeddings help for fuzzy semantic discovery.

## Memory and context

**28. How are long-running tasks that exceed the context window handled?**
Combination: clear stale tool results, compaction summaries preserving decisions and open issues, external notes or a to-do file re-read as needed, just-in-time retrieval, and sub-agents with isolated context that return short summaries.

**29. What is context rot?**
Quality degrades as the window fills; attention is finite and relevant facts get diluted among noise. Hence the discipline of minimal, high-signal context.

**30. How does prompt caching help agents?**
The agent re-sends a growing prefix every step. Caching reuses the processed prefix, cutting cost and latency substantially. Keeping the system prompt and tool definitions stable and putting dynamic content at the end preserves the cache; reordering or changing early content breaks it.

**31. Types of agent memory?**
Working (context), short-term session history, long-term semantic (facts/preferences), episodic (past runs), procedural (skills, playbooks). Key design questions are write policy, retrieval, updating or deleting stale memory, and privacy.

**32. What are the risks of long-term memory?**
Stale or contradictory facts, poisoning by malicious content, privacy and retention obligations, and over-personalisation. Provide provenance, review and deletion.

## Architecture and patterns

**33. Name the common workflow patterns.**
Prompt chaining, routing, parallelisation (sectioning, voting), orchestrator–workers, evaluator–optimiser. Each trades cost and latency for accuracy or flexibility.

**34. Single agent or multi-agent?**
Default to a single agent with good tools and context management. Go multi-agent when work parallelises and is read-heavy, when context would overflow, or when isolation is needed (permissions, independent review). Write-heavy parallel edits conflict, and sub-agents lose shared context. Anthropic's research system gained from parallelism at ~15× tokens; Cognition argued against multi-agent for coding.

**35. How should a human-in-the-loop flow be designed?**
Approve actions, not thoughts; show the exact operation and diff; scope approvals (specific commands and environments); persist state so the agent can pause and resume ([LangGraph](https://langchain-ai.github.io/langgraph/) interrupts, durable workflows); auto-allow read-only; keep audit logs; avoid approval fatigue.

**36. Plan-and-execute vs ReAct?**
Plan-and-execute gives an inspectable, approvable plan and fewer planning calls but is brittle without re-planning. ReAct adapts each step but can wander. A to-do list tool combines both.

**37. Code-as-action vs JSON tool calls?**
Code-as-action lets the agent compose tools, loops and data processing in one step, reducing round trips and keeping bulky data out of context. It needs a strong sandbox. JSON calls are simpler, easier to validate and approve.

**38. How are infinite loops prevented?**
Step, token, time and cost budgets; detect repeated identical calls or no-progress; stop conditions; escalate or return a partial result with a clear explanation.

**39. How is an agent made idempotent and resumable?**
Idempotency keys on write tools; checkpoint state after each step; deterministic tool results where possible; workflow engines for durable execution; replay from checkpoints.

**40. [Reasoning models]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) in agents?**
They plan and recover better; reasoning effort is tuned per step (heavy for planning/hard decisions, light for routine calls), with interleaved thinking between tool calls. They cost more per step, so route accordingly.

## Frameworks

**41. Which framework is the right choice?**
It depends on control, model neutrality, state and durability needs, stack, observability, and maintenance health. Single-provider tool agent: the vendor SDK. Complex stateful flows with approvals: LangGraph or Microsoft Agent Framework. Cross-vendor on GCP: ADK with A2A. RAG-heavy: LlamaIndex. And often no framework at all; start with the API and add abstraction only when it pays.

**42. Frameworks vs raw API?**
Frameworks give state management, tracing, handoffs, retries and ecosystem; they add abstraction that can hide prompts and complicate debugging. Prototype raw to understand the loop, then adopt a framework for durability and observability when needed. Also check maintenance risk: AutoGen's move to maintenance mode is an example.

**43. What is LangGraph and why use it?**
A graph-based orchestration library: nodes (steps), edges (control flow, including conditional), shared state, checkpointing, interrupts for human input, time travel, streaming. It makes control flow explicit and the agent durable and inspectable.

**44. What is DSPy?**
A framework where module signatures are declared and optimisers tune prompts, few-shot examples or weights against a metric. It moves prompt iteration from manual to eval-driven.

## Evaluation and benchmarks

**45. How is an agent evaluated?**
Define success as automatically checkable end-state outcomes; sandbox and reset environments; run each task multiple times; report success rate, pass^k, cost and steps; grade trajectory for policy violations and waste; read transcripts and cluster failures; run as CI regression; add online monitoring.

**46. Name key agent benchmarks.**
[SWE-bench Verified/Pro](https://www.swebench.com/) (coding), [Terminal-Bench 2.x](https://www.tbench.ai/) (terminal), [τ/τ²/τ³-bench](https://github.com/sierra-research/tau-bench) (policy-following tool use with pass^k), [OSWorld](https://os-world.github.io/) (desktop), [WebArena](https://webarena.dev/) (web), [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) and [BrowseComp](https://openai.com/index/browsecomp/) (research assistants), TheAgentCompany/ORGWorld (enterprise), [AgentDojo](https://github.com/ethz-spylab/agentdojo) (security).

**47. Why is SWE-bench Verified falling out of favour?**
Saturation (top scores near the ceiling), contamination concerns, and Python-only scope; OpenAI said in Feb 2026 it no longer evaluates frontier models on it. Newer variants like SWE-bench Pro are harder and more diverse.

**48. Can leaderboard numbers be trusted?**
Cautiously. Scores mix model and harness, effort settings, number of attempts and sometimes contaminated data. Compare like for like, prefer reliability metrics, and always run a domain eval.

**49. How is LLM-as-judge used safely?**
Rubrics, reference answers, pairwise comparisons with swapped order, multiple judges, calibration against human labels, and deterministic checks wherever possible, because judges have position, verbosity and self-preference bias.

**50. How is an agent with side effects tested?**
Sandboxed copies of the environment (containers, test clusters, mock APIs), snapshot/reset between runs, dry-run tools, and assertions on final state rather than just text.

## Production and security

**51. What is [prompt injection]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025), and how is it defended?**
Instructions hidden in content the model reads that hijack its behaviour. No filter is sufficient, so use architecture: least privilege, break the [lethal trifecta](https://simonwillison.net/2025/jun/16/the-lethal-trifecta/) (private data + untrusted content + exfiltration channel), isolate untrusted content handling, validate actions in code, human approval for high-impact actions, egress control, monitoring and red-teaming.

**52. What is the "lethal trifecta"?**
An agent with access to private data, exposure to untrusted content, and a way to send data out. If all three are present, an injection can steal data. Remove at least one.

**53. How are code-executing agents sandboxed?**
Ephemeral containers or microVMs (gVisor, Firecracker, Kata), no ambient credentials, deny-by-default network egress, resource limits, read-only mounts where possible, and per-task credentials that expire.

**54. How is cost controlled?**
Budgets per task and user, prompt caching, model routing, trimming context and tool output, parallel tool calls, batch for non-interactive work, caching deterministic results, and tracking cost per successful task.

**55. How is an agent observed in production?**
Trace trees via [OpenTelemetry](https://opentelemetry.io/docs/specs/semconv/) (task → LLM spans → tool spans) with tokens, latency, cost, errors; dashboards for success, step counts, tool failure rates and escalations; replay capability; redacted logging.

**56. How should an agent service be deployed on Kubernetes?**
Stateless workers with external state and queues, an LLM gateway for routing/keys/budgets, MCP servers as separate deployments with NetworkPolicy and scoped ServiceAccounts, sandbox pods for code, Istio mTLS and authorisation, durable execution for long tasks, OTel and Prometheus, GitOps with eval gates and canaries.

**57. How are hallucinations in agents handled?**
Ground in tools and retrieval; require citations; verify against deterministic checks; let the agent abstain; independent reviewer for high stakes; evals that include unanswerable cases; human review for consequential outputs.

**58. How are model upgrades managed?**
Version prompts, tools and harness; run the full eval suite on the new model; canary rollout; re-examine scaffolding that was compensating for old weaknesses (it may now hurt); monitor online metrics; keep rollback ready.

## Judgment and system design

**59. Design a customer-support agent for refunds.**
Router for intent; retrieval over policy docs with ACLs; tools: `lookup_order`, `check_refund_eligibility`, `issue_refund` (gated by amount thresholds and approval above them); policy enforced in code, not just prompt; simulated-user evals with pass^k (τ-bench style); escalation to a human with a full trace; PII redaction; audit logs; metrics: resolution, escalation, policy violations, cost per ticket.

**60. Design a Kubernetes incident-triage agent.**
Read-only tools first: `get`, `describe`, `logs`, `events`, metrics queries. The agent forms hypotheses, gathers evidence, and proposes a remediation as a diff. Mutating tools (`apply`, `rollout restart`, `scale`) are namespace-scoped, require dry-run output and human approval, and run with short-lived least-privilege credentials. Loop budgets, repeated-call detection, a runbook retrieval tool (RAG over postmortems and runbooks), and a verifier step that checks cluster health after the fix. Evaluate on a chaos suite: inject faults (bad image, broken config, etcd issue, resource exhaustion) into a test cluster, reset between runs, score on final cluster state, report success rate, pass^k, time-to-recovery and blast-radius violations. The failure modes to expect: wrong tool choice, noisy logs flooding the context, unsafe commands.

# Part 14 — Quick reference and glossary

## 14.1 The quick reference

**Definition:** agent = LLM + loop + tools (+ memory, harness). Workflow = predefined path; agent = model-directed path.

**Loop:** model → tool call → harness executes → observation → repeat → final answer. Model never executes code.

**Patterns:** chain, route, parallelise, orchestrator-workers, evaluator-optimiser; ReAct, plan-execute, reflection, code-as-action.

**Tool design:** few, high-level, clear descriptions, enums, concise results, instructive errors, mistake-proof, read/write separation, idempotent, test with transcripts.

**[MCP](https://modelcontextprotocol.io):** host/client/server, JSON-RPC, stdio + Streamable HTTP; tools/resources/prompts; Jul 2026: stateless, `server/discover`, Tasks as extension, OAuth 2.1; next spec 30 Mar 2027; governed by AAIF.
**[A2A](https://a2a-protocol.org/):** Agent Card, Task, opaque execution; v1.0 Mar 2026; JSON-RPC/gRPC/REST; AAIF since Aug 2026.
**Skills / AGENTS.md:** portable instructions; progressive disclosure.

**RAG:** parse → chunk → embed → hybrid retrieve (BM25 + dense, RRF) → rerank → grounded generation with citations. Improve: contextual retrieval, query rewriting, parent-child, metadata filters. Agentic RAG = retrieval as tool.

**Context engineering:** minimal high-signal tokens; compaction, clear old tool results, notes, JIT retrieval, sub-agents, prompt caching (stable prefix).

**Multi-agent:** default single; sub-agents for parallel read-heavy work, isolation, independent review. ~15× tokens.

**Evals:** end-state grading, sandbox + reset, repeated runs, pass^k, cost, steps; golden set from real traffic; CI regression; judge calibration.

**Benchmarks:** [SWE-bench Verified](https://www.swebench.com/) (saturated; OpenAI dropped it Feb 2026) → [SWE-bench Pro](https://www.swebench.com/); [Terminal-Bench 2.x](https://www.tbench.ai/) (89 tasks, harness matters ~15–19 pts); [τ-bench](https://github.com/sierra-research/tau-bench) family (pass^k); [OSWorld](https://os-world.github.io/); [WebArena](https://webarena.dev/); [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA); [BrowseComp](https://openai.com/index/browsecomp/); TheAgentCompany; [AgentDojo](https://github.com/ethz-spylab/agentdojo).

**Security:** [injection]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) unsolved → architecture; break the lethal trifecta; least privilege; sandbox; egress control; approvals for high-impact actions; audit.

**Production:** budgets, loop detection, retries, idempotency, checkpoints, OpenTelemetry traces, gateway, cost per successful task, canary + eval gates.

**Frameworks:** OpenAI Agents SDK, Claude Agent SDK, LangGraph, Google ADK, Microsoft Agent Framework (AutoGen in maintenance), CrewAI, LlamaIndex, Pydantic AI, smolagents, DSPy.

**Numbers worth knowing (verify before quoting):** ~15× tokens for multi-agent research; 80% per-run success → ~17% pass^8; >10,000 MCP servers at Dec 2025; >5B MCP SDK downloads by late 2026; Terminal-Bench 2.0 = 89 tasks; SWE-bench Verified = 500 tasks; OSWorld = 369 tasks; A2A had 50+ launch partners.

## 14.2 Glossary (extra terms)

| Term | Meaning |
|---|---|
| **ACI** | Agent–computer interface: the tools and formats an agent uses to act |
| **Agent Card** | A2A JSON describing an agent's identity, skills, endpoint and auth |
| **AAIF** | Agentic AI Foundation under the Linux Foundation; hosts MCP, A2A, Skills, AGENTS.md |
| **BM25** | Classic lexical ranking function |
| **Checkpointer** | Component that saves agent state so runs can pause, resume or replay |
| **Compaction** | Summarising history to reclaim context |
| **Constrained decoding** | Forcing output to match a schema during generation |
| **Contextual retrieval** | Adding situating context to each chunk before indexing |
| **Cross-encoder** | Model that scores a (query, document) pair jointly; used for reranking |
| **Elicitation** | MCP mechanism for a server to request input from the user |
| **Embedding** | Vector representation capturing semantic meaning |
| **Guardrail** | Validation or policy check on inputs, outputs or actions |
| **Harness engineering** | Designing the scaffolding around a model (context, tools, hooks, memory, permissions) |
| **HyDE** | Hypothetical document embeddings for retrieval |
| **Lethal trifecta** | Private data + untrusted content + exfiltration channel |
| **MCP Registry** | Directory of MCP servers with verified owners |
| **Opaque execution** | A2A principle: agents do not expose internal state or tools |
| **Poka-yoke** | Mistake-proofing tool design |
| **Progressive disclosure** | Loading detail only when needed (skills, tools, files) |
| **RRF** | Reciprocal Rank Fusion: merges ranked lists by summing 1/(k+rank) |
| **Sampling (MCP)** | Server asks the host model to generate text (deprecated in 2026-07-28) |
| [**Test-time compute**]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) | Spending more inference compute (thinking) for better answers |
| **Tool search** | Loading tool definitions on demand |
| **Trajectory** | The full sequence of an agent's steps in one run |
| **Worktree (git)** | Separate working directory for parallel agent tasks |

## 14.3 Final checklist

- [ ] Draw the agent loop and the five workflow patterns from memory.
- [ ] Explain pass^k and give the 80% → 17% example.
- [ ] Describe MCP vs A2A in 30 seconds and name two 2026 MCP changes.
- [ ] List five RAG failure modes with fixes.
- [ ] Name five benchmarks and say why SWE-bench Verified is fading.
- [ ] Explain the lethal trifecta and three mitigations.
- [ ] Talk for three minutes about a Kubernetes agent: tools, loop, failures, evals, safety.
- [ ] Re-check every item.
- [ ] Sleep.
