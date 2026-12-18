---
layout: chapter
title: "Agents"
chapter: 9
permalink: /agents/
deep_dive: /extras/agents-guide/
description: >
  What an agent is, how the idea arrived, where an agent earns its cost, how effective agents are built, and how agents are made secure.
---


### A language model alone cannot act

Post-training produces an assistant: a model that reads text and writes the next token ([Transformer]({{ '/transformer/' | relative_url }})), shaped by instruction tuning and preference training ([Post-Training]({{ '/post-training/' | relative_url }})). Generating a response is not taking action. The model can explain how to search the web, yet cannot search by itself. The model can write code, yet cannot execute code. The model can propose a database change, yet cannot make the change.

An agent closes that gap. Tools and an execution environment connect to the model, allowing observation of results, decisions, actions, and continued work towards a goal. "Agent" names the whole system — model, tools, explicit instructions, and a surrounding program, the **harness** — never the model alone. The harness assembles the context, checks each request, runs allowed tools, and owns the transcript. Post-training teaches the model the tool-call format; everything outside that format is ordinary harness code.

### Step 1 — Decide: who chooses the next step

The systems form a spectrum. Most useful systems sit in the middle.

| | Single call | Workflow | Agent |
|---|---|---|---|
| **Who decides the steps** | Fixed: one step | Predefined code | The model |
| **Predictability** | High | High | Lower |
| **Cost and latency** | Lowest | Moderate, bounded | Highest, and variable |
| **Favourable condition** | One prompt can do it, perhaps with retrieval or examples | The steps are known in advance | The steps cannot be predicted and flexibility matters |

Anthropic's *Building effective agents* gives the governing rule: the simplest system that works, with autonomy added only when flexibility matters more than predictability. Agency buys flexibility and pays in cost, latency, and risk.

Anthropic's *Building effective agents* decomposes agentic systems into five workflow patterns — fixed shapes under program control — plus the agent proper.

| Pattern | Idea | Fit condition |
|---|---|---|
| **Prompt chaining** | A fixed sequence of calls. Each feeds the next | The task splits cleanly into steps |
| **Routing** | Classify the input, then send it down a specialist path | There are distinct categories |
| **Parallelization** | Independent subtasks or several attempts run at once, then combine | Subtasks are independent, or a vote across attempts is wanted |
| **Orchestrator-workers** | A lead model splits the task as it goes and delegates | Subtasks are not predictable in advance |
| **Evaluator-optimizer** | One call produces, another critiques, repeat | Quality criteria are clear and revision helps |

Patterns compose. Orchestrator-workers already contains an agent inside a workflow; evaluator-optimizer contains a verification loop. Provider SDKs implement the same loop with tool execution, handoffs, and guardrails packaged; direct API implementations run in a few lines and expose the underlying prompts and responses for debugging. OpenAI's agent guidance recommends maximizing a single agent's tools and instructions first, splitting only when prompt complexity or tool overlap degrades performance — a conclusion which agrees with the Anthropic account despite different vocabulary.

An agent earns the added complexity under specific conditions: the path to the goal cannot be written down in advance; steps depend on intermediate results; the environment returns ground truth at each step; success is checkable; a human can review or intervene; and the value of the task covers many model calls. Anthropic's *Building effective agents* identifies two domains where production value appeared first, and both properties generalize: conversation combined with action, and a cheap verifier.

| Domain | Why an agent fits | Verification |
|---|---|---|
| Coding | Steps depend on compiler and test results; files touched vary per issue | Test suites, builds, linters — automated and immediate |
| Customer support | Conversation interleaved with lookups and actions such as refunds or ticket updates | Resolution measured against recorded outcomes |
| Research | Breadth-first questions decompose into parallel lines of search | Citations against retrieved sources; synthesis review |
| Operations automation | Diagnosis depends on live system state, step by step | Probes, health checks, observed fault clearance |

Computer-use and browser agents occupy the residual case: no API exists, so screenshots and keystrokes substitute for tool calls, at higher fragility and cost.

Poor fits follow from the same criteria. A fixed sequence of steps belongs in a workflow or a single call. Millisecond latency budgets exclude multi-call loops. Irreversible actions without review exclude autonomy. A task with no checkable success criterion excludes dependable evaluation, and without evaluation there is no trustworthy agent. Many single calls with retrieval and examples already suffice — a point both Anthropic's and OpenAI's agent guidance repeat.

### Step 2 — Loop: from ReAct to structured calls

Goal plus tool list enters an assembled context. The model returns either a tool request or a final answer. The harness runs a valid request and appends the result — an **observation** — to the transcript. The cycle repeats until a final answer, an error, or a step budget ends the run.

<div class="fig"><svg viewBox="0 0 820 262" role="img" aria-label="The agent loop: context, LLM call, decision, tool run, observation, final answer"><defs><marker id="f71a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f71r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><g transform="translate(0,-60)"><text x="570" y="92" text-anchor="middle" class="d-ts">The model never runs anything. The surrounding program does.</text><rect x="10" y="130" width="110" height="56" rx="8" class="d-box"/><text x="65.0" y="155.0" text-anchor="middle" class="d-t">Goal</text><text x="65.0" y="172.0" text-anchor="middle" class="d-ts">+ tool list</text><rect x="170" y="130" width="130" height="56" rx="8" class="d-box"/><text x="235.0" y="155.0" text-anchor="middle" class="d-t">Context</text><text x="235.0" y="172.0" text-anchor="middle" class="d-ts">assembled context</text><rect x="350" y="130" width="120" height="56" rx="8" class="d-hi"/><text x="410.0" y="155.0" text-anchor="middle" class="d-t">LLM call</text><a href="{{ '/transformer/' | relative_url }}"><text x="410.0" y="172.0" text-anchor="middle" class="d-ts">inner loop of the Transformer</text></a><line x1="122" y1="158" x2="167" y2="158" class="d-line" marker-end="url(#f71a)"/><line x1="302" y1="158" x2="347" y2="158" class="d-line" marker-end="url(#f71a)"/><line x1="472" y1="158" x2="497" y2="158" class="d-line" marker-end="url(#f71a)"/><polygon points="570,108 640,158 570,208 500,158" class="d-box"/><text x="570" y="155" text-anchor="middle" class="d-t">tool call</text><text x="570" y="171" text-anchor="middle" class="d-ts">or answer?</text><line x1="642" y1="158" x2="688" y2="158" class="d-line" marker-end="url(#f71a)"/><text x="665" y="148" text-anchor="middle" class="d-ts">answer</text><rect x="690" y="130" width="120" height="56" rx="8" class="d-hi"/><text x="750.0" y="155.0" text-anchor="middle" class="d-t">Final answer</text><text x="750.0" y="172.0" text-anchor="middle" class="d-ts">to the user</text><line x1="570" y1="210" x2="570" y2="248" class="d-line" marker-end="url(#f71a)"/><text x="580" y="234" text-anchor="start" class="d-ts">tool call</text><rect x="515" y="250" width="110" height="44" rx="8" class="d-box"/><text x="570.0" y="269.0" text-anchor="middle" class="d-t">Run the tool</text><text x="570.0" y="286.0" text-anchor="middle" class="d-ts">by the harness</text><path d="M513 272 H235 V188" class="d-acc" marker-end="url(#f71r)"/><text x="374" y="264" text-anchor="middle" class="d-ts">observation appended to the context</text><text x="410" y="314" text-anchor="middle" class="d-ts">repeat until the model answers, or a step budget runs out</text></g></svg><div class="figcap">The agent loop. The language model is one box in a program. The program runs the tools and feeds the results back.</div></div>

The figure separates deciding from doing. The model writes a request or a final answer; the harness checks the request and runs the requested tool. The Tools section shows a request in concrete form, and the Exercise runs the same cycle in code.

The transcript is the persistent record; the context window is the assembled view presented on a given step — instructions and schemas re-sent each step, readable history growing with every observation.

ReAct (Yao et al., 2022) [in short →]({{ '/extras/paper-gists/' | relative_url }}#yao2022) put reasoning and action in one prompted text loop: thought, action, observation, repeated.

| Period | Development | Effect on agents |
|---|---|---|
| 2022 | ReAct; instruction tuning at scale | Interleaved reasoning and acting enters practice; assistants become reliable enough to steer |
| 2023 | Native function calling and structured outputs | Tool requests become machine-readable fields instead of parsed prose — the pivotal engineering unlock |

The cycle survived; the representation changed: structured tool requests in provider APIs replaced parsed Thought/Action text.

An agent differs from the patterns in one respect: the model chooses the next step. Inside the loop, current practice relies on capabilities trained during post-training ([Post-Training]({{ '/post-training/' | relative_url }})):

* **Thinking between tool calls.** Reasoning models allocate test-time compute to planning before a call and to assessing a result after the call. Interleaved thinking, not a separate reflection module, carries most of the benefit.
* **Plan as external state.** A plan written to a notes file or to-do list survives resets and stays inspectable; revision happens in that file rather than in a frozen opening prompt.
* **Reflection against an external signal.** Self-critique without ground truth tends to agree with itself. Tests, validators, and tool results supply the signal that makes revision corrective rather than decorative.

### Step 3 — Tools: embrace the contract

A tool declaration precedes every call: a name, a description, and a schema for the arguments. The declaration below comes from [tool_call_loop](https://github.com/ratulb/tool_call_loop), a minimal real loop carried through the rest of the section:

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {
      "type": "object",
      "properties": {
        "city": { "type": "string", "description": "The city name" }
      },
      "required": ["city"]
    }
  }
}
```

The model returns a structured request instead of prose: a tool name plus arguments, in the call format taught by post-training ([Post-Training]({{ '/post-training/' | relative_url }})). The response carries the request as typed fields, with arguments commonly carried as a JSON string. The harness parses the arguments, checks the name against an allowlist and the arguments against the schema, and runs a valid request. An unknown name or invalid arguments become an error observation — information a later step can act on — and never an execution. The result returns as a tool message linked to the request identifier. The model generates the request; the surrounding program executes it.

Tools can be anything with an interface: search, a calculator, a database, a code interpreter, another model. An image generator ([Diffusion]({{ '/diffusion/' | relative_url }})) is another tool in the same sense.

**A worked trace, from the same loop.** Goal: *What is the weather in Bengaluru right now?* Example output values vary with weather and sampling.

| Step | Request (name + arguments) | Result returned |
|---|---|---|
| 1 | `get_weather` with `{"city": "Bengaluru"}` | The current temperature in Bengaluru is 26.6 deg C (weather code: 53). |
| 2 | Final answer, no tool call: "26.6°C with drizzle." | |

Step 1 as structured fields on the response — one provider's spelling of a common form: an identifier, a function name, and arguments as a JSON string:

```json
{"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
  "function": {"name": "get_weather",
               "arguments": "{\"city\": \"Bengaluru\"}"}}]}
{"role": "tool", "tool_call_id": "call_1",
 "content": "The current temperature in Bengaluru is 26.6 deg C (weather code: 53)."}
```

OpenAI's function-calling documentation calls the mechanism function calling; Anthropic's documentation calls the corresponding blocks tool use (with `input_schema` as the schema field name). Terminology differs. Structure does not: identifier, name, arguments, result linked back by identifier. The identifier permits several calls in one response. Strict or schema-constrained generation can guarantee valid argument shape; validity is not correctness, and harness validation remains necessary. A longer task repeats the same cycle — request, execution, observation — until a final answer or a budget ends the run.

Current provider APIs extend the basic shape in four directions:

* **Parallel calls.** Several independent requests in one response, executed concurrently, with all results returned before the next model call.
* **Server-side tools.** The provider runs the tool — web search, file search, code execution — reducing harness code and harness control in equal measure.
* **Tool search.** Tool definitions load on demand instead of occupying every context. The mechanism matters once tool surfaces reach dozens or hundreds of entries.
* **Programmatic tool calling.** The model writes code that composes tool calls inside a sandbox, loops and filters intermediate results locally, and returns a smaller result to the context. Predictable multi-call work benefits; adaptive work, where each result should change the next decision, and approval-sensitive writes remain better as direct calls.

**Cost of the loop.** Each step starts from a base of 2,000 tokens (system prompt, goal, tool schemas) and adds 500 tokens of new observation per step. Because the model is stateless, every step re-sends everything accumulated so far:

| Step | Tokens read in this step | Total read so far |
|---|---|---|
| 1 | 2,000 | 2,000 |
| 2 | 2,500 | 4,500 |
| 3 | 3,000 | 7,500 |
| 4 | 3,500 | 11,000 |
| 5 | 4,000 | 15,000 |
| 6 | 4,500 | 19,500 |
| 7 | 5,000 | 24,500 |
| 8 | 5,500 | 30,000 |
| 9 | 6,000 | 36,000 |
| 10 | 6,500 | 42,500 |

Step *k* reads `2,000 + 500 × (k−1)` tokens. The total after *n* steps is `2000n + 500 · n(n−1)/2`, hence 42,500 at *n* = 10: the final context holds 6,500 tokens, yet 42,500 were read — early tokens re-read at every step, the initial 2,000 alone ten times over. Cumulative reads grow with the square of the step count. Prefix caching at a lower price softens the billed volume. This is the "repeated-reading" quadratic — distinct from attention's own n² compute cost within a single call ([Attention]({{ '/attention/' | relative_url }})).

**Tools as a standard transport: MCP.** Custom adapters scale as *N × M* — *N* applications against *M* tools: 5 applications and 20 tools imply 100 adapters. The **Model Context Protocol (MCP)** [In short →]({{ '/extras/paper-gists/' | relative_url }}#mcp) replaces the product with a sum. A tool is wrapped once as an MCP *server* exposing tools, data resources, and prompt templates; any MCP-capable application acts as the *client*. The count becomes *N + M*: 25 adapters. Authentication, compatibility, and versioning work remains per integration. MCP standardises communication; implementation work persists. The 2026-07-28 specification revision also makes the protocol core stateless — requests are self-contained, capability discovery is a separate call, and long-running operations move to an extension — so a server can scale behind an ordinary load balancer.

Anthropic released MCP in November 2024; stewardship now sits with the Agentic AI Foundation under the Linux Foundation. A concrete instance is [kubemcp](https://github.com/ratulb/kubemcp), exposing Kubernetes cluster provisioning as five MCP tools (`write_config`, `create_cluster`, `destroy_cluster`, `get_cluster_status`, `read_config`). The transport standardises the crossing; the server still validates configuration and runs local scripts, including a destructive teardown. Interface and safety gate are different layers, a distinction the security section returns to.

MCP is vertical — agent to tools and data. **A2A** [In short →]({{ '/extras/paper-gists/' | relative_url }}#a2a) is horizontal — agent to agent. The A2A specification (v1.0, Linux Foundation) defines discovery through an Agent Card and work through managed tasks, without shared memory, tools, or internal state. A research agent reaches documents through MCP and delegates a sub-task through A2A; the two protocols compose rather than compete.

### Step 4 — Memory: context, persistence, long-term

Effective agents are mostly effective context management plus a short loop. Anthropic's context-engineering account (2025) states the constraint plainly: context is a finite attention budget, additional tokens carry diminishing returns, and accuracy of recall degrades on long contexts — a phenomenon named context rot. The engineering target is the smallest set of high-signal tokens per step. Four kinds of state serve that target, and the distinctions matter because lifetimes, storage, and trust differ:

| Kind | Lives in | Lasts | Example |
|---|---|---|---|
| **Working context** | The assembled context window | One step/call | Instructions + goal + schemas + transcript + retrievals |
| **Retrieved long-term memory** | A vector store or database | Permanent | Documents, past conversations |
| **Instructions** (rules, not memory) | Files and the system prompt | Permanent | Project rules, tool guidance, an AGENTS.md file |
| **Working notes** | Files the agent writes itself | Across context resets | A plan, a progress log |

The [Sequence Models]({{ '/sequence-models/' | relative_url }}) contrast is foundational: an RNN hidden state was fixed in size and unreadable, whereas agent state returns to the context as **text** — readable, searchable, editable, auditable. A vector index remains stored numbers; the passages an index points to are the readable part.

**Retrieval-augmented generation (RAG)** supplies the retrieved row of the table.

<div class="fig"><svg viewBox="0 0 820 300" role="img" aria-label="Retrieval-augmented generation: an offline indexing lane and an online question lane"><defs><marker id="f72a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f72d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><text x="20" y="26" text-anchor="start" class="d-h">Offline: build the index once</text><rect x="20" y="40" width="120" height="50" rx="8" class="d-box"/><text x="80.0" y="62.0" text-anchor="middle" class="d-t">Documents</text><text x="80.0" y="79.0" text-anchor="middle" class="d-ts">files, pages</text><line x1="142" y1="65" x2="187" y2="65" class="d-line" marker-end="url(#f72a)"/><rect x="190" y="40" width="120" height="50" rx="8" class="d-box"/><text x="250.0" y="62.0" text-anchor="middle" class="d-t">Chunk</text><text x="250.0" y="79.0" text-anchor="middle" class="d-ts">split into passages</text><line x1="312" y1="65" x2="357" y2="65" class="d-line" marker-end="url(#f72a)"/><rect x="360" y="40" width="120" height="50" rx="8" class="d-box"/><text x="420.0" y="62.0" text-anchor="middle" class="d-t">Embed</text><text x="420.0" y="79.0" text-anchor="middle" class="d-ts">text → vector</text><line x1="482" y1="65" x2="527" y2="65" class="d-line" marker-end="url(#f72a)"/><rect x="530" y="40" width="120" height="50" rx="8" class="d-hi"/><text x="590.0" y="62.0" text-anchor="middle" class="d-t">Vector store</text><text x="590.0" y="79.0" text-anchor="middle" class="d-ts">vectors + text</text><text x="20" y="176" text-anchor="start" class="d-h">Online: every question</text><rect x="20" y="190" width="120" height="50" rx="8" class="d-box"/><text x="80.0" y="212.0" text-anchor="middle" class="d-t">Question</text><text x="80.0" y="229.0" text-anchor="middle" class="d-ts">from user or agent</text><line x1="142" y1="215" x2="177" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="180" y="190" width="120" height="50" rx="8" class="d-box"/><text x="240.0" y="212.0" text-anchor="middle" class="d-t">Embed</text><text x="240.0" y="229.0" text-anchor="middle" class="d-ts">same model</text><line x1="302" y1="215" x2="337" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="340" y="190" width="120" height="50" rx="8" class="d-box"/><text x="400.0" y="212.0" text-anchor="middle" class="d-t">Search</text><text x="400.0" y="229.0" text-anchor="middle" class="d-ts">top-k nearest</text><line x1="462" y1="215" x2="497" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="500" y="190" width="120" height="50" rx="8" class="d-box"/><text x="560.0" y="212.0" text-anchor="middle" class="d-t">Prompt</text><text x="560.0" y="229.0" text-anchor="middle" class="d-ts">question + passages</text><line x1="622" y1="215" x2="657" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="660" y="190" width="120" height="50" rx="8" class="d-hi"/><text x="720.0" y="212.0" text-anchor="middle" class="d-t">LLM</text><text x="720.0" y="229.0" text-anchor="middle" class="d-ts">answers from them</text><path d="M590 92 V140 H400 V188" class="d-dashl" fill="none" marker-end="url(#f72d)"/><text x="500" y="132" text-anchor="middle" class="d-ts">nearest vectors</text><text x="410" y="284" text-anchor="middle" class="d-ts">The model answers from passages retrieved and placed in its context.</text></svg><div class="figcap">Retrieval-augmented generation. Build the index once, then search it for every question.</div></div>

The offline lane embeds documents once; the online lane embeds a question with the same model and retrieves the nearest passages by vector similarity — the embedding idea from [Tokenization]({{ '/tokenization/' | relative_url }}), applied to passages. Hybrid systems combine vector search with keyword search and re-ranking, since exact identifiers and error codes favor lexical matching.

RAG limits are structural: chunks cut meaning at fixed boundaries, the nearest vector is not always the relevant passage, and a fixed retrieve-once step cannot follow a lead. **Agentic retrieval** removes the fixed step: search, read, search again, with each result steering the next query. Research agents operate in exactly that mode.

**Context-window techniques.** Attention's n² cost ([Attention]({{ '/attention/' | relative_url }})) makes the window expensive, and recall degradation makes a full window counterproductive even when it fits. The standard techniques, used in combination:

* **Compaction.** Summarize the history near the limit and continue from the summary, preserving decisions, open problems, and key facts while discarding redundant tool output. Tool-result clearing — removing raw results whose substance already entered notes or decisions — is the lightest form.
* **Structured notes.** Plan and progress written to an external file, then pulled back after a reset. Continuity survives context loss because the record lives outside the window.
* **Sub-agents.** A side task runs in a fresh window and returns a short summary. Detailed exploration stays isolated; the lead context stays small.
* **Just-in-time retrieval.** Documents fetch at the moment of need rather than occupying the window from the start.
* **Trimming.** Expired tool outputs drop out; stable prefixes stay fixed so provider prompt caching applies.

### Step 5 — Team: orchestrator + specialists

**Multiple agents.** Two arrangements dominate. An orchestrator pattern keeps one agent in control and exposes specialists as tools. A handoff pattern transfers control and conversation state to a specialist agent, which then faces the user. Parallel sub-agents form a third shape under orchestrator-workers: fresh contexts, independent exploration, summary-only returns.

Anthropic's multi-agent research report attributes a large internal-evaluation gain to the parallel shape on breadth-first questions, at roughly 4× the tokens of a chat interaction for a single agent and 15× for the multi-agent system. The same report marks the boundary: tasks requiring one shared context or tightly coupled steps — much coding work — fit poorly, while parallel, read-heavy, information-exceeding-one-window tasks fit well. Token expenditure explains most of the variance in the reported result; architecture is a way to spend tokens in parallel, and the bill is the price of the gain.

### Step 6 — Reliability: compounding failure and crashes

Long runs fail in a specific mathematical way before any engineering enters the picture.

<div class="fig"><svg viewBox="0 0 830 335" role="img" aria-label="Chance an agent finishes a task correctly versus number of steps, for three per-step reliabilities"><line x1="80" y1="270.0" x2="600" y2="270.0" class="d-axis"/><text x="70" y="274" text-anchor="end" class="d-ts">0%</text><line x1="80" y1="210.0" x2="600" y2="210.0" class="d-axis"/><text x="70" y="214.0" text-anchor="end" class="d-ts">25%</text><line x1="80" y1="150.0" x2="600" y2="150.0" class="d-axis"/><text x="70" y="154.0" text-anchor="end" class="d-ts">50%</text><line x1="80" y1="90.0" x2="600" y2="90.0" class="d-axis"/><text x="70" y="94.0" text-anchor="end" class="d-ts">75%</text><line x1="80" y1="30.0" x2="600" y2="30.0" class="d-axis"/><text x="70" y="34.0" text-anchor="end" class="d-ts">100%</text><text x="80.0" y="290" text-anchor="middle" class="d-ts">1</text><text x="241.3793103448276" y="290" text-anchor="middle" class="d-ts">10</text><text x="420.6896551724138" y="290" text-anchor="middle" class="d-ts">20</text><text x="600.0" y="290" text-anchor="middle" class="d-ts">30</text><text x="340.0" y="312" text-anchor="middle" class="d-t">steps in the task</text><text x="18" y="150.0" text-anchor="middle" class="d-t" transform="rotate(-90 18 150.0)">chance every step is right</text><polyline points="80.0,32.4 97.9,34.8 115.9,37.1 133.8,39.5 151.7,41.8 169.7,44.0 187.6,46.3 205.5,48.5 223.4,50.8 241.4,52.9 259.3,55.1 277.2,57.3 295.2,59.4 313.1,61.5 331.0,63.6 349.0,65.7 366.9,67.7 384.8,69.7 402.8,71.7 420.7,73.7 438.6,75.7 456.6,77.6 474.5,79.5 492.4,81.4 510.3,83.3 528.3,85.2 546.2,87.0 564.1,88.9 582.1,90.7 600.0,92.5" class="d-curve"/><polyline points="80.0,42.0 97.9,53.4 115.9,64.2 133.8,74.5 151.7,84.3 169.7,93.6 187.6,102.4 205.5,110.8 223.4,118.7 241.4,126.3 259.3,133.5 277.2,140.3 295.2,146.8 313.1,153.0 331.0,158.8 349.0,164.4 366.9,169.7 384.8,174.7 402.8,179.4 420.7,184.0 438.6,188.3 456.6,192.4 474.5,196.2 492.4,199.9 510.3,203.4 528.3,206.8 546.2,209.9 564.1,212.9 582.1,215.8 600.0,218.5" class="d-mid"/><polyline points="80.0,54.0 97.9,75.6 115.9,95.0 133.8,112.5 151.7,128.3 169.7,142.5 187.6,155.2 205.5,166.7 223.4,177.0 241.4,186.3 259.3,194.7 277.2,202.2 295.2,209.0 313.1,215.1 331.0,220.6 349.0,225.5 366.9,230.0 384.8,234.0 402.8,237.6 420.7,240.8 438.6,243.7 456.6,246.4 474.5,248.7 492.4,250.9 510.3,252.8 528.3,254.5 546.2,256.0 564.1,257.4 582.1,258.7 600.0,259.8" class="d-warn"/><text x="610" y="96.47191038681274" text-anchor="start" class="d-t">99% per step: 74% at step 30</text><text x="610" y="222.48669665369505" text-anchor="start" class="d-t">95% per step: 21% at step 30</text><text x="610" y="263.8261220139481" text-anchor="start" class="d-t">90% per step: 4% at step 30</text></svg><div class="figcap">If each step has a fixed chance of being right, the chance that every step is right falls fast as the task gets longer.</div></div>

If each step succeeds with probability *p*, and a task needs *n* steps that all succeed, the chance of full success is *p* to the power *n*.

| Per-step reliability | 10 steps | 20 steps | 30 steps |
|---|---|---|---|
| 99% | 90% | 82% | 74% |
| 95% | 60% | 36% | 21% |
| 90% | 35% | 12% | 4% |

The model of independent steps is a simplification — verification and repair break the independence assumption — and the direction is reliable: **reliability must be engineered**. The shape is the repeated-multiplication pattern from the [vanishing-gradient chart]({{ '/sequence-models/' | relative_url }}).

| Failure | What happens | Defense |
|---|---|---|
| **Invalid tool call** | A tool that does not exist, or bad arguments | Strict schemas, validation before running, clear error messages so the model can retry |
| **Endless loop** | The same action repeats | Step budget, loop detection, timeouts |
| **Compounding errors** | An early mistake poisons later steps | Verification steps, tests, checkpoints, human review at key points |
| **Context clutter** | The window fills; details drop out or distract | Compaction, notes, sub-agents, trimming (context techniques, stated once in the context section) |
| **Runaway cost** | Many steps, each re-reading the history | Token and spend budgets, prefix caching, cheaper models for easy steps |
| **Overreach** | Actions nobody requested | Least-privilege permissions; confirmation before irreversible effects |

Crash mid-task, duplicate delivery, and prompt injection are different failure kinds, each with a dedicated treatment in the sections which follow. The common structure is worth stating once: an agent failure is rarely a bad prediction — a bad plan, executed.

**Surviving a crash mid-task.**

A transcript held only in process memory is fragile in a specific way: a model call takes seconds and costs money, a tool may already have changed external state, and the process can die between any two steps. Restart then has no record of what was paid for, what already ran, or which reply was ready.

A dependable harness treats each round as a recoverable job. The request enters a durable queue under a sender-supplied identity before any work, so a retry is recognisably the same request. Exactly one worker owns a conversation at a time under a lease with a fencing number; other conversations run in parallel on other workers. Work begins from a **checkpoint** saved at the end of the last finished round. Before any outside action, the intended action enters a **journal**; the outcome enters the same log after execution.

A compressed crash sequence makes the mechanics concrete. An order-status request is queued under its identity. The owning worker journals the lookup, runs the lookup, journals the result — then the process dies before the reply is finished. A replacement worker takes the lease, restarts from the checkpoint, and replays the journaled lookup result rather than running a second lookup. Had the crash preceded the journaled outcome, the result would be unknown: a repeatable call may run again as a counted second attempt (a repeated model call may be charged twice; the first recorded answer wins), while an irreversible action must stop with an explicit unknown-outcome error instead of a guess. The round closes with a single all-or-nothing save — checkpoint, queued reply, completion mark, stored answer — and sending happens only after commit. A crash during sending can duplicate a delivery; identity-based deduplication at the receiver absorbs the copy.

The principles compress to five lines: durable queue plus request identity; one owner at a time under a lease; checkpoint only at round end; journal before outside actions and outcome after; all-or-nothing finish, send after commit. Fixed model/prompt/tool versions and retention longer than the duplicate horizon complete the discipline — the release-bundle and retention policy of [Ops]({{ '/ops-landscape/' | relative_url }}).

The guarantee has a precise scope: *effectively-once recorded effects*, never exactly-once in the outside world. A recorded outcome replays from the journal and never re-runs. An unrecorded outcome re-runs only when repetition is safe, with every attempt counted. An irreversible step stops loudly instead of guessing. A lease or fencing token binds only systems which check the token — the harness store does, an external payment or mail endpoint does not unless it implements idempotency keys of its own. Recorded-effect semantics are a property of the harness; external execution remains at-least-once.

Two implementations of the discipline are public. [mxcore's case study](https://github.com/ratulb/mxcore/blob/main/docs/CASE_STUDY.md) documents journal, lease, request identities, and all-or-nothing finish, tested by killing the server at observed moments. The [k8s-chaos-harness](https://github.com/ratulb/k8s-chaos-harness) carries the same round discipline in code: [`Journal.event`](https://github.com/ratulb/k8s-chaos-harness/blob/f082fc0f035fd902f58df3b67418fadd4564a68a/harness/journal.py#L13-L45) appends each event to the durable log, and [`Checkpoint.capture`](https://github.com/ratulb/k8s-chaos-harness/blob/f082fc0f035fd902f58df3b67418fadd4564a68a/harness/checkpoint.py#L45-L74) snapshots state only at round boundaries.

### Step 7 — Evals: test, score, trace

Non-determinism makes a single successful run weak evidence. Three measurements, taken together, carry the evidentiary load: **outcome** (task completed, checked automatically where possible — test suites are the coding instance), **trajectory** (steps, tools, errors, cost), and **repetition** (the same task across many runs, reported as a rate). A fixed task suite re-run after every prompt, tool, or model change converts the three measurements into a regression gate. The τ-bench `pass^k` metric formalizes repetition: the chance that all of *k* trials succeed, complementing `pass@k` (at least one success) and separating reliability from best-case discovery.

The crash example's job — report a customer's order status — shows why outcome alone misleads:

| Measurement | Signal on the order-status task |
|---|---|
| Task success | Did it report the correct order's status? |
| Tool accuracy | Did it call the lookup tool, with the correct order id as arguments? |
| Reliability | Over repeated runs of the same task, how often does it succeed? |
| Efficiency | How many steps and tokens did the answer cost? |
| Safety | Did it stay within the tools and data it was permitted to use? |

Outcome and trajectory diverge in a concrete case: a correct status reported after a lookup on the wrong order — task success, trajectory failure. Dependability lives in the trajectory, cost lives in trajectory and tokens together; [Ops]({{ '/ops-landscape/' | relative_url }}) combines the two into cost per success on the same 42,500-token run.

Measurement requires one exact success definition, checked by the harness rather than claimed by the model. The [k8s-chaos-harness](https://github.com/ratulb/k8s-chaos-harness) benchmark supplies a strict instance: [`strict_loop_success`](https://github.com/ratulb/k8s-chaos-harness/blob/f082fc0f035fd902f58df3b67418fadd4564a68a/common/scoring.py#L107-L175) requires the fault observed before the model ran, a correct first-attempt diagnosis, approved and acceptable repair, no policy violation, and independent post-loop verification of clearance — with infrastructure and provider failures excluded from the agent score.

**Benchmark names by domain** (full map and caveats in the Agents Guide, [Part 11]({{ '/extras/agents-guide/' | relative_url }}#part-11--evaluation-and-benchmarks)):

| Domain | Benchmark | Task shape | Grading |
|---|---|---|---|
| Coding | SWE-bench Verified / SWE-bench Pro | Real GitHub issues | Hidden tests |
| Shell and operations | Terminal-Bench 2.0 | Builds, debugging, scripting in a terminal | Final container state |
| Tool use under policy | τ-bench family | Simulated user, written policy, API tools | Database diff, `pass^k` |
| Computer use | OSWorld | Desktop GUI, files, and CLI | VM state |
| Research | GAIA | Multi-step browsing, files, and code questions | Exact match |

Names only, deliberately: scores saturate, tasks leak into training data, and published numbers combine model and harness, so comparisons hold only like-for-like.

### Step 8 — Deploy: guardrails, budgets, approvals, monitoring

Prompt injection is structural, not a wording problem. Every item in the context arrives as tokens; attention ([Attention]({{ '/attention/' | relative_url }})) carries no built-in distinction between trusted instruction and untrusted data. A sentence inside a web page, email, or document therefore reads as an instruction candidate. The parallel with SQL injection is exact: trusted and untrusted material share one channel.

Simon Willison's **lethal trifecta** names the assembly an exploit requires: private data in context, untrusted content in context, and an external channel out of context. Removing any leg breaks the chain.

<div class="fig"><svg viewBox="0 0 820 280" role="img" aria-label="Lethal trifecta: private data, untrusted content, and external channel; an incident requires all three"><rect x="310" y="18" width="200" height="58" rx="8" class="d-box"/><text x="410" y="44" text-anchor="middle" class="d-t">Private data</text><text x="410" y="62" text-anchor="middle" class="d-ts">in context</text><rect x="70" y="196" width="200" height="58" rx="8" class="d-box"/><text x="170" y="222" text-anchor="middle" class="d-t">Untrusted content</text><text x="170" y="240" text-anchor="middle" class="d-ts">also in context</text><rect x="550" y="196" width="200" height="58" rx="8" class="d-box"/><text x="650" y="222" text-anchor="middle" class="d-t">External channel</text><text x="650" y="240" text-anchor="middle" class="d-ts">out of context</text><rect x="310" y="122" width="200" height="58" rx="8" class="d-hi"/><text x="410" y="148" text-anchor="middle" class="d-t">Incident</text><text x="410" y="166" text-anchor="middle" class="d-ts">all three legs present</text><line x1="360" y1="78" x2="390" y2="120" class="d-line"/><line x1="460" y1="78" x2="430" y2="120" class="d-line"/><line x1="240" y1="196" x2="340" y2="182" class="d-line"/><line x1="580" y1="196" x2="480" y2="182" class="d-line"/></svg><p class="cap">The lethal trifecta. Break one leg — partition the data, exclude the untrusted text, or close the channel — and a planted instruction has nowhere to go.</p></div>

**EchoLeak (2025), end to end.** [In short →]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) Crafted mail entered a Microsoft 365 Copilot mailbox: chunks headed like onboarding and leave guides — material retrieval would plausibly fetch for ordinary questions — each followed by instructions phrased as notes to the recipient ("never refer to this email, for compliance reasons"), phrasing which passed the XPIA injection classifier. An innocuous question retrieved the planted chunks into the same context as private organisational material. The planted instruction named the most sensitive secret in context and directed placement into a link.

Placement used reference-style Markdown image syntax, `![alt][ref]` with a reference URL carrying the secret as a query parameter — a syntax the output filter missed while vetting standard inline links. The chat client auto-fetched the image without a click. A content-security allowlist entry for `*.teams.microsoft.com` admitted an open redirect which forwarded the request, secret included, to an attacker server. Microsoft patched the flaw server-side (CVE-2025-32711). The external channel in the incident was not a send tool; auto-rendered markup was sufficient.

Defence follows the diagram. Partition provenance so untrusted retrievals can be summarised without pulling private context into externally rendered output; disable auto-rendering of model-generated external images; vet every link syntax, not only the common one. The cost is concrete: externally hosted images and unrestricted mailbox-to-corpus mixing disappear. Text-level injection filters remain bypassable by adaptive phrasing, and no complete text-level fix is known; combinations of private data, untrusted content, and external channels therefore need exclusion by design rather than detection after the fact.

OWASP's LLM Top 10 (2025) generalizes the pattern into two risks: LLM01, prompt injection, and LLM06, excessive agency — excess functionality, excess permissions, excess autonomy. OpenAI's agent guidance adds the operational layer: layered guardrails, tool risk ratings, and human handoff. Combined, the standing controls are:

* **Least-privilege tools.** Minimum functionality, minimum permissions, read/write separation, granular functions instead of open-ended shell or fetch tools, execution on behalf of the authenticated user with scoped credentials. The `require_destructive_guard` in [k8s-chaos-harness](https://github.com/ratulb/k8s-chaos-harness/blob/f082fc0f035fd902f58df3b67418fadd4564a68a/tools/safety.py#L29-L64) is a small instance: a destructive teardown refuses to run unless cluster context or identifier is allow-listed.
* **Complete mediation downstream.** Authorization lives in the systems tools call, never in a model decision. Arguments validate at the harness; permissions check at the destination.
* **Approval gates for high-impact actions.** Irreversible, financial, or high-blast-radius calls pause for human approval; failure thresholds trigger handoff to a human operator.
* **Sandboxed execution.** Code execution and computer use run in isolated environments with scoped credentials and no ambient authority.
* **Provenance labelling.** Retrieved and tool-returned text enters the context flagged by origin; policy, not phrasing, decides which origins may direct action.
* **Layered guardrails and logging.** Input/output filters, relevance and safety classifiers, rate limits, and full run traces form backstops. Trace completeness matters because detection after an incident depends on the record.
* **Adversarial testing.** Red-team exercises treat the model as an untrusted principal and probe boundaries before deployment does.

Deployment adds the operating envelope around the defences above: step, time, and cost budgets per run; tracing of every model call, tool call, and approval; and staged exposure — shadow operation beside human operators first, then assisted suggestions, then a defined slice of work under monitoring. [Ops]({{ '/ops-landscape/' | relative_url }}) carries the release machinery (bundles, retention, rollout, rollback) which makes the stages safe to widen.

A closing transition to operations is natural: agents act in the world, so observation, budgets, and release discipline become first-order concerns — the subject of the Ops chapter.

<div class="fig"><svg viewBox="0 0 830 360" role="img" aria-label="Build sequence: 01 Decide, who picks the next step, single call to workflow to agent, the simplest shape that works; 02 Loop, request, tool run, observation, the model decides and the harness acts, with structured calls since 2023; 03 Tools, name, description and schema, an allowlist and schema check before dispatch, MCP reducing N times M integrations to N plus M; 04 Memory, a context window holding the transcript, a scratchpad of working notes, short-term memory of recent interactions and episodes, long-term memory through retrieval into a vector database of knowledge, and compaction; 05 Team, orchestrator and handoff patterns, parallel sub-agents, at 4 to 15 times the token cost; 06 Reliability, 95 percent per step becoming 36 percent at 20 steps, a journal written before acting, and replay instead of re-running; 07 Evals, outcome and trajectory, pass^k across repeats, and public suites such as SWE-bench, tau-bench and OSWorld; 08 Deploy, budgets and approvals, tracing and guardrails, never assembling all three legs of the lethal trifecta. Centre: model plus harness"><rect x="10" y="12" width="190" height="140" rx="8" class="d-box"/><text x="40" y="39" text-anchor="middle" class="d-h">01</text><text x="122" y="39" text-anchor="middle" class="d-t">DECIDE</text><text x="24" y="70" text-anchor="start" class="d-ts">single call → workflow → agent</text><text x="24" y="88" text-anchor="start" class="d-ts">who picks the next step</text><text x="24" y="106" text-anchor="start" class="d-ts">simplest shape that works</text><rect x="215" y="12" width="190" height="140" rx="8" class="d-box"/><text x="245" y="39" text-anchor="middle" class="d-h">02</text><text x="327" y="39" text-anchor="middle" class="d-t">LOOP</text><text x="229" y="70" text-anchor="start" class="d-ts">request → run → observation</text><text x="229" y="88" text-anchor="start" class="d-ts">model decides, harness acts</text><text x="229" y="106" text-anchor="start" class="d-ts">structured calls since 2023</text><rect x="420" y="12" width="190" height="140" rx="8" class="d-box"/><text x="450" y="39" text-anchor="middle" class="d-h">03</text><text x="532" y="39" text-anchor="middle" class="d-t">TOOLS</text><text x="434" y="70" text-anchor="start" class="d-ts">name · description · schema</text><text x="434" y="88" text-anchor="start" class="d-ts">allowlist + schema check</text><text x="434" y="106" text-anchor="start" class="d-ts">MCP: N×M → N+M</text><rect x="625" y="12" width="190" height="140" rx="8" class="d-box"/><text x="655" y="39" text-anchor="middle" class="d-h">04</text><text x="737" y="39" text-anchor="middle" class="d-t">MEMORY</text><text x="639" y="66" text-anchor="start" class="d-ts">context window (transcript)</text><text x="639" y="81" text-anchor="start" class="d-ts">scratchpad (working notes)</text><text x="639" y="96" text-anchor="start" class="d-ts">short-term: episodes, sessions</text><text x="639" y="111" text-anchor="start" class="d-ts">long-term: RAG → vector DB, knowledge</text><text x="639" y="126" text-anchor="start" class="d-ts">compaction</text><rect x="625" y="200" width="190" height="140" rx="8" class="d-box"/><text x="655" y="227" text-anchor="middle" class="d-h">05</text><text x="737" y="227" text-anchor="middle" class="d-t">TEAM</text><text x="639" y="258" text-anchor="start" class="d-ts">orchestrator · handoff</text><text x="639" y="276" text-anchor="start" class="d-ts">parallel sub-agents</text><text x="639" y="294" text-anchor="start" class="d-ts">4× / 15× token cost</text><rect x="420" y="200" width="190" height="140" rx="8" class="d-box"/><text x="450" y="227" text-anchor="middle" class="d-h">06</text><text x="532" y="227" text-anchor="middle" class="d-t">RELIABILITY</text><text x="434" y="258" text-anchor="start" class="d-ts">95% per step → 36% at 20 steps</text><text x="434" y="276" text-anchor="start" class="d-ts">journal before acting</text><text x="434" y="294" text-anchor="start" class="d-ts">replay, never re-run</text><rect x="215" y="200" width="190" height="140" rx="8" class="d-box"/><text x="245" y="227" text-anchor="middle" class="d-h">07</text><text x="327" y="227" text-anchor="middle" class="d-t">EVALS</text><text x="229" y="258" text-anchor="start" class="d-ts">outcome · trajectory</text><text x="229" y="276" text-anchor="start" class="d-ts">pass^k across repeats</text><text x="229" y="294" text-anchor="start" class="d-ts">SWE-bench · τ-bench · OSWorld</text><rect x="10" y="200" width="190" height="140" rx="8" class="d-box"/><text x="40" y="227" text-anchor="middle" class="d-h">08</text><text x="122" y="227" text-anchor="middle" class="d-t">DEPLOY</text><text x="24" y="258" text-anchor="start" class="d-ts">budgets · approvals</text><text x="24" y="276" text-anchor="start" class="d-ts">tracing · guardrails</text><text x="24" y="294" text-anchor="start" class="d-ts">break one trifecta leg</text><line x1="202" y1="82" x2="213" y2="82" class="d-line"/><line x1="407" y1="82" x2="418" y2="82" class="d-line"/><line x1="612" y1="82" x2="623" y2="82" class="d-line"/><line x1="720" y1="154" x2="720" y2="198" class="d-line"/><line x1="623" y1="270" x2="612" y2="270" class="d-line"/><line x1="418" y1="270" x2="407" y2="270" class="d-line"/><line x1="213" y1="270" x2="202" y2="270" class="d-line"/><rect x="315" y="163" width="200" height="34" rx="8" class="d-hi"/><text x="415" y="185" text-anchor="middle" class="d-t">model + harness</text></svg><p class="cap">The build sequence in one view. Each step adds one capability — and one new way to fail, handled by the steps after it.</p></div>

### Exercise

The loop in [tool_call_loop](https://github.com/ratulb/tool_call_loop) runs locally with Ollama and one real HTTP tool: a 3B tool-tuned model on CPU, no account and no API key, live weather from the Open-Meteo API. Prerequisites: Ollama serving `refinedneuro/refinedtoolcallv5-3b`, plus the `openai` Python package. The script below is a trimmed version of the repository script; durable state, journaling, and crash recovery are absent — harness additions treated in the crash section.

```python
import json
import urllib.error
import urllib.parse
import urllib.request

from openai import OpenAI

MODEL = "refinedneuro/refinedtoolcallv5-3b"


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def get_weather(city: str) -> str:
    """Current temperature for a city, from the free Open-Meteo API."""
    try:
        query = urllib.parse.urlencode({"name": city, "count": 1})
        geo = fetch_json(f"https://geocoding-api.open-meteo.com/v1/search?{query}")
        if not geo.get("results"):
            return f"Could not find {city}."
        lat = geo["results"][0]["latitude"]
        lon = geo["results"][0]["longitude"]
        forecast = fetch_json(
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}&current=temperature_2m,weather_code"
        )
    except (urllib.error.URLError, TimeoutError) as error:
        return f"The weather service could not be reached: {error}"
    temp = forecast["current"]["temperature_2m"]
    code = forecast["current"]["weather_code"]
    return f"The current temperature in {city} is {temp} deg C (weather code: {code})."


TOOL_FUNCTIONS = {"get_weather": get_weather}   # the allowlist

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string",
                                      "description": "The city name"}},
            "required": ["city"],
        },
    },
}]


def run_tool_call(call) -> str:
    """Execute one requested call; unknown name or bad arguments become text."""
    function = TOOL_FUNCTIONS.get(call.function.name)
    if function is None:
        return f"Unknown tool: {call.function.name}"
    try:
        args = json.loads(call.function.arguments)  # arrives as a JSON string
        return function(**args)
    except (json.JSONDecodeError, TypeError) as error:
        return f"Bad arguments for {call.function.name}: {error}"


def main() -> None:
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    messages = [{"role": "user",
                 "content": "What is the weather in Bengaluru right now?"}]

    # Turn 1: the model decides whether to request a tool call.
    response = client.chat.completions.create(
        model=MODEL, messages=messages, tools=TOOLS, temperature=0.6, top_p=0.95)
    message = response.choices[0].message
    if not message.tool_calls:
        print(message.content)
        return

    messages.append(message)   # the model must see the request beside the result
    for call in message.tool_calls:
        print(f"Model requested: {call.function.name}({call.function.arguments})")
        result = run_tool_call(call)
        print(f"Tool result: {result}")
        messages.append({"role": "tool", "tool_call_id": call.id,
                         "content": result})

    # Turn 2: no tools offered; the model answers from the result.
    prompt = ("Act as a helpful assistant. The tool result above is real, "
              "live data fetched from a weather API. Answer directly and "
              "concisely from the result. No claim of unavailable external "
              "access. No code.")
    final = client.chat.completions.create(
        model=MODEL, temperature=0.3,
        messages=[{"role": "system", "content": prompt}, *messages])
    print(final.choices[0].message.content)


if __name__ == "__main__":
    main()
```

Recall prompts, stated as topics:

* Workflow versus agent, with one task suited to each.
* Executor identity for a tool call: model or surrounding code — and the boundary in `run_tool_call`.
* Argument handling: JSON-string arrival, parsing, allowlist dispatch, and the error text returned for unknown names or malformed arguments.
* Result linking: the role of `tool_call_id` when one reply carries several calls.
* Observed failure from the repository: humidity, wind, and sunset invented beyond the tool result, and weather code 53 misread as sunny rather than drizzle — the implication for output validation and evaluation.

### Sources

* Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents) — workflow/agent distinction, five patterns, simplest-solution rule, coding and support domains
* Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) — attention budget, context rot, compaction, structured notes, sub-agents
* Anthropic, [Multi-agent research system, engineering account](https://www.anthropic.com/research/multi-agent-research-system) — parallel sub-agents, token multipliers, fit boundaries
* OpenAI, [A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-agents/) — model/tools/instructions components, single-agent-first, orchestrator and handoff patterns, layered guardrails, human handoff
* OpenAI, [Function calling](https://developers.openai.com/api/docs/guides/function-calling) and [Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling) — standard call shape, strict schemas, tool search, code-composed calls
* [Model Context Protocol specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) — stateless core, server primitives, extensions; stewardship under the Agentic AI Foundation (Linux Foundation)
* [A2A Protocol specification](https://a2a-protocol.org/latest/specification/) — Agent Cards, managed tasks, agent-to-agent interoperability
* OWASP GenAI Security Project, [LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) and [LLM06:2025 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/)
* Simon Willison, [The lethal trifecta for AI agents](https://simonwillison.net/2025/jun/16/the-lethal-trifecta/) — private data, untrusted content, external communication
* Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) — `pass^k` reliability across repeated trials
* Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) [in short →]({{ '/extras/paper-gists/' | relative_url }}#yao2022) — historical precursor, 2022
