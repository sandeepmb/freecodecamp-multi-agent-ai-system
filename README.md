# RuleMesh

RuleMesh is a multi-agent study assistant. It checks each new study roadmap against editable rules before asking the learner to approve it.

> Built on [freecodecamp-multi-agent-ai-system](https://github.com/sandeepmb/freecodecamp-multi-agent-ai-system) by Sandeep Bharadwaj Mannapur. See [Credits](#credits).

---

## What it does

Upstream RuleMesh `main` at `2d613a1` provides the four-agent study workflow, CLI and Streamlit interfaces, SQLite checkpoints, and the underlying MCP and A2A integrations. The [Credits](#credits) section lists the original project and contributors.

```
Goal: "Learn Python closures and decorators"
  │
  ▼
Curriculum Planner  →  structured study roadmap
  │
  ▼ (roadmap policy passes)
Human Approval
  │
  ▼ (you approve the plan)
Explainer           →  reads your notes via MCP, explains each topic
  │
  ▼
Quiz Generator      →  tests understanding, grades answers with LLM-as-judge
  │
  ▼
Progress Coach      →  adapts roadmap, calls CrewAI Study Buddy via A2A
  │
  └── loops back to Explainer for next topic
```

### Assignment 2 contribution

Assignment 2 adds an ANTLR grammar and Python evaluator for 13 editable roadmap rules. The planner validates the AI's JSON draft before publishing the roadmap to the workflow. The graph stops on a validation error, and Streamlit displays the error if a replacement draft fails after the learner rejects a plan. The dependency updates add the ANTLR runtime and update LangChain Core for checkpoint deserialization.

---

## Architecture

| Layer | Technology | What it does |
|---|---|---|
| Orchestration | LangGraph | Stateful agent graph with checkpointing |
| Tool integration | MCP | Standardised agent-to-tool protocol |
| Agent coordination | A2A | Cross-framework agent-to-agent protocol |
| Local inference | Ollama | LLM serving at localhost:11434 |
| Cross-framework | CrewAI | Study Buddy agent (called via A2A) |
| Observability | Langfuse | Full trace of every agent and LLM call |
| Evaluation | DeepEval | LLM-as-judge quality metrics |
| Rules | ANTLR and Python | Checks new roadmaps before learner approval |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the base architecture
deep-dive and [docs/FORMAL_MODELS.md](docs/FORMAL_MODELS.md) for presentation-
ready workflow FSM, policy DFA, and telemetry-processing diagrams.

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- Docker Desktop (for Langfuse observability, optional)
- 16 GB RAM minimum, 32 GB recommended
- 8 GB VRAM for `qwen2.5:7b` | 24 GB VRAM for `qwen2.5-coder:32b`

---

## Quick start

```bash
# 1. Set up from the repository root
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Pull your model (choose based on VRAM)
ollama pull qwen2.5:7b          # 8 GB VRAM
ollama pull qwen2.5-coder:32b   # 24 GB VRAM

# 3. Make sure Ollama is running
ollama serve                    # in a separate terminal
# On macOS: start the Ollama app instead

# 4. Configure
cp .env.example .env
# Edit .env: set OLLAMA_MODEL to match what you pulled

# 5. Run
python main.py
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` instead of `source .venv/bin/activate`.

For the full system with A2A services and observability, see [Running all services](#running-all-services).

---

## Project structure

```
rulemesh/
├── src/
│   ├── agents/                 # LangGraph agent nodes
│   │   ├── curriculum_planner.py
│   │   ├── explainer.py
│   │   ├── quiz_generator.py
│   │   ├── progress_coach.py
│   │   └── human_approval.py
│   ├── graph/
│   │   ├── state.py            # Shared AgentState TypedDict
│   │   └── workflow.py         # LangGraph graph definition
│   ├── mcp_servers/            # MCP tool servers
│   │   ├── filesystem_server.py
│   │   └── memory_server.py
│   ├── a2a_services/           # A2A services and client
│   │   ├── quiz_service.py
│   │   └── a2a_client.py
│   ├── crewai_agent/
│   │   └── study_buddy.py      # CrewAI agent served via A2A
│   ├── observability/
│   │   └── langfuse_setup.py   # Langfuse callback handler
│   ├── sc_core/                # Immutable ADTs and concurrent zone simulation
│   └── sc_rules/               # ANTLR grammar, generated parser, evaluator and rules
├── tests/                      # Unit and eval tests
├── study_materials/
│   └── sample_notes/           # Markdown files the agents read
├── docs/
├── data/                       # SQLite checkpoint DB (created at runtime)
├── main.py                     # Entry point
├── docker-compose.yml          # Langfuse self-hosted stack
├── Makefile
├── requirements.txt
└── .env.example
```

---

## Running all services

The full system has three processes. Open three terminal tabs.

**Tab 1: Quiz Generator A2A service**
```bash
source .venv/bin/activate
python src/a2a_services/quiz_service.py
# Serves at http://localhost:9001
```

**Tab 2: CrewAI Study Buddy A2A service**
```bash
source .venv/bin/activate
python src/crewai_agent/study_buddy.py
# Serves at http://localhost:9002
```

**Tab 3: Main LangGraph application**
```bash
source .venv/bin/activate
python main.py
```

Or use the Makefile:
```bash
make services   # starts both A2A services in the background
make run        # runs the main application
```

---

## SC rules

[RoadmapPolicy.g4](src/sc_rules/RoadmapPolicy.g4) defines statements of the form `require field operator value;`. The generated lexer and parser read the statements, and the visitor in [policy.py](src/sc_rules/policy.py) converts them to typed, immutable rules. The evaluator applies plan rules once and topic rules to each topic in order. Restart the app after editing [roadmap.rules](src/sc_rules/roadmap.rules) because the compiled policy is cached for the process.

For the separate concurrent zone simulation and its `zone.*` policy fields, see [Phase 3](docs/PHASE3.md).

| Rules | What they require |
|---|---|
| 1 | A learning goal with text |
| 2–3 | A plan of 1–12 weeks |
| 4–5 | A weekly commitment of 3–10 hours |
| 6 | At least one topic |
| 7–8 | A nonblank title and description for every topic |
| 9–10 | A duration of 30–120 minutes for every topic |
| 11 | Each new topic starts in `pending` status |
| 12 | Unique topic titles |
| 13 | Every prerequisite names a topic earlier in the plan |

For an otherwise valid plan with **Closures** as topic 2, `require topic.minutes <= 120;` accepts a 120-minute estimate because `<=` includes equality. The plan reaches learner approval. At 121 minutes, the planner reports `Topic 2: requires topic.minutes <= 120` and the workflow ends before approval. The [policy tests](tests/test_roadmap_policy.py) exercise both paths with mocked model responses.

### Run the Assignment 2 tests on Fedora

Use Python 3.12 from the repository root. If it is missing, install it with `sudo dnf install python3.12`. In VS Code, use **Python: Select Interpreter** and choose `.venv/bin/python` from this repository.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt 'sentry-sdk<3'
export DEEPEVAL_TELEMETRY_OPT_OUT=YES
.venv/bin/python -m pytest -q tests/test_roadmap_policy.py
.venv/bin/python -m pytest -q
```

The Sentry constraint keeps DeepEval's pytest plugin compatible with the telemetry option it uses at startup. These commands run without Ollama. To use the app interactively, start Ollama and configure the model as described in [Quick start](#quick-start), then run `.venv/bin/python main.py`.

### Verification

Tests ran from `RuleMesh-Bilal` using the existing sibling interpreter `../RuleMesh/.venv/bin/python` (Python 3.12.16, Sentry SDK 2.77.0). DeepEval telemetry was disabled.

| Check | Observed result |
|---|---|
| ANTLR 4.13.2 regeneration | Lexer, parser, and visitor matched the checked-in files byte for byte |
| Default policy | Compiled all 13 rules |
| Focused policy tests | 27 passed, 1 warning |
| Default test suite | 210 passed, 1 skipped, 12 deselected, 10 warnings |

The skipped test could not import the Langfuse callback handler. The default configuration deselected the model-based evaluation tests. The warnings in the pytest summaries came from Starlette and CrewAI.

The generated Python files are included. After editing the grammar, regenerate them from `src/sc_rules` with Java and the ANTLR 4.13.2 complete JAR.

```bash
java -jar /path/to/antlr-4.13.2-complete.jar -Dlanguage=Python3 -visitor -no-listener -o generated RoadmapPolicy.g4
```

---

## Session resume

Every session is checkpointed to `data/checkpoints.db` after each agent node. To resume a stopped session:

```bash
python main.py --resume <session-id>
```

The session ID is printed at the start of every run.

---

## Observability

Start Langfuse locally:
```bash
docker compose up -d
# Open http://localhost:3000
```

Add your API keys to `.env` (from the Langfuse project settings), then run as normal. Every agent call, LLM completion, and tool call appears in the trace UI automatically.

---

## Testing

```bash
# Fast unit tests, run during development
pytest tests/ -m "not eval" -v

# Quality evaluation tests, run before releases (requires Ollama)
pytest tests/test_eval.py -v -s -m eval
```

---

## Adding your own study materials

Replace or add Markdown files in `study_materials/sample_notes/`. The Explainer agent reads every `.md` file in that directory through the MCP filesystem server. No configuration changes needed.

---

## Configuration reference

Copy `.env.example` to `.env` and adjust the settings for your local setup.
The Langfuse keys are optional; leave them blank to run without tracing.
Do not commit real credentials.

| Variable | Default | Effect |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | Model for all agents |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `CHECKPOINT_DB` | `data/checkpoints.db` | SQLite path for checkpoints |
| `NOTES_PATH` | `study_materials/sample_notes` | Directory read by the filesystem MCP server |
| `QUIZ_SERVICE_URL` | `http://localhost:9001` | Quiz A2A service URL |
| `STUDY_BUDDY_URL` | `http://localhost:9002` | Study Buddy A2A service URL |
| `USE_A2A_QUIZ` | `true` | Use the quiz A2A integration; set `false` for local quiz generation |
| `USE_STUDY_BUDDY` | `true` | Enable Study Buddy A2A support for low scores |
| `LANGFUSE_PUBLIC_KEY` | *(empty)* | Optional Langfuse public key |
| `LANGFUSE_SECRET_KEY` | *(empty)* | Optional Langfuse secret key |
| `LANGFUSE_HOST` | `http://localhost:3000` | Langfuse server URL |

See [.env.example](.env.example) for the complete local configuration template.

### Hosted LLM provider configuration

The shared factory loads these settings when `create_chat_client()` is called.
Process environment variables take precedence over the repository's `.env`.
Select a provider by changing these settings. The CLI, Streamlit, and A2A
agents still use Ollama.

| Variable | Effect |
|---|---|
| `LLM_PROVIDER` | `gemini` selects the native Gemini adapter. `openai_compatible` selects the generic Chat Completions adapter and is the default when the variable is absent. |
| `LLM_MODEL` | Exact model ID for the selected provider. |
| `LLM_API_KEY` | API key for that provider. Set it locally in `.env` or the process environment. |
| `LLM_BASE_URL` | Required for `openai_compatible`. Leave it unset or blank for `gemini`, which uses the Gemini Developer API. |

Use one of these configurations and fill in the key for that provider.

**Native Gemini**

```dotenv
LLM_PROVIDER=gemini
LLM_API_KEY=
LLM_MODEL=gemini-3.5-flash-lite
```

Remove any previous `LLM_BASE_URL` from `.env` and the process environment,
or set it to an empty value. Native Gemini uses
`https://generativelanguage.googleapis.com` through the Google SDK. Leave
`GOOGLE_GENAI_USE_VERTEXAI` unset for this configuration.

**Groq**

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=
LLM_MODEL=openai/gpt-oss-20b
```

**OpenAI**

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=
LLM_MODEL=<supported-model>
```

**OpenRouter**

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=
LLM_MODEL=<supported-model>
```

Replace `<supported-model>` with a provider model ID. Verify text output,
JSON Object Mode, and the tool-result round trip for your endpoint and model.
Groq documents one tool call at a time for GPT-OSS 20B. Leave temperature
unset when the selected model restricts sampling parameters.
[Groq tool support](https://console.groq.com/docs/tool-use/overview)

### Hosted LLM client smoke test

Run this from the repository root with the project dependencies installed
and one hosted provider configured. It makes four requests and verifies
the JSON value as well as its syntax.

```bash
PYTHONPATH=src python - <<'PY'
import json

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from llm.client import create_chat_client, message_text

chat = create_chat_client()
assert message_text(chat.invoke("In one short sentence, what is a closure?")).strip()

json_chat = create_chat_client(json_mode=True)
json_prompt = (
    'The study topic is closures. Return exactly one JSON object with one property named '
    '"topic". Its value must be the lowercase string "closures". Do not include any other '
    'properties, commentary, or Markdown.'
)
assert json.loads(message_text(json_chat.invoke(json_prompt))) == {"topic": "closures"}


@tool
def lookup_topic(topic: str) -> str:
    """Return the catalog reference for a study topic."""
    if topic.lower() != "closures":
        raise ValueError("Unexpected topic")
    return "RM-7259"


prompt = HumanMessage(
    "Use lookup_topic to look up closures. Then reply only with the returned catalog reference."
)
assistant = chat.bind_tools([lookup_topic], tool_choice="lookup_topic").invoke([prompt])
assert len(assistant.tool_calls) == 1 and assistant.tool_calls[0]["name"] == "lookup_topic"
result = lookup_topic.invoke(assistant.tool_calls[0])
assert isinstance(result, ToolMessage)
assert result.content == "RM-7259"
reply = chat.bind_tools([lookup_topic], tool_choice="none").invoke([prompt, assistant, result])
assert "RM-7259" in message_text(reply)
print("Text, JSON object output, and the tool round trip passed.")
PY
```

Keep the original `AIMessage` in the conversation when returning a tool
result. It carries Gemini's thought signature. Use `message_text()` when
you need to read the text from a string response or structured content blocks.
[Gemini thought signatures](https://ai.google.dev/gemini-api/docs/thought-signatures)

CrewAI 1.13.0 can replay native Gemini tool calls when the original Google SDK
parts are included as `raw_tool_call_parts` in its assistant history. The
compatibility probe masked the key in the adapter's representation and
serialization, and redacted errors before CrewAI logging and events on the
synchronous path. Study Buddy still needs those protections wired in and
verified when it migrates. For generic endpoints, explicit CrewAI
`provider="openai"` preserves model IDs such as `openai/gpt-oss-20b`.

---

## Contributing

Our team works with feature branches and pull requests.

1. Create a branch: `git checkout -b feature/<short-name>`
2. Commit your changes with a clear message.
3. Push and open a pull request into `main`.
4. A teammate reviews it before merging.

---

## Authors

- Muhammad Ali
- Bilal Ahmad
- Ahmad Masroor

Developed as a team project for SE-314 (Software Construction) @ SEECS NUST.

---

## Credits

RuleMesh is built on the open-source
[freecodecamp-multi-agent-ai-system](https://github.com/sandeepmb/freecodecamp-multi-agent-ai-system)
by **Sandeep Bharadwaj Mannapur**, the companion code for his freeCodeCamp handbook
*How to Build a Local Multi-Agent AI System with LangGraph, MCP, and A2A*.
The base architecture (LangGraph, MCP, A2A, Ollama) comes from his work. The SC rules layer and related changes are our additions.

## License

See [LICENSE](LICENSE). The original project's license and copyright notice are kept, as required.
