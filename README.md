# RuleMesh

**A multi-agent AI system where specialized agents collaborate under a shared set of SC rules.**

RuleMesh runs entirely on your machine: no API keys, no cloud dependencies, no ongoing cost. Specialized agents plan, explain, quiz, and coach, and every agent action and output is checked against SC rules before it reaches the user.

> Built on [freecodecamp-multi-agent-ai-system](https://github.com/sandeepmb/freecodecamp-multi-agent-ai-system) by Sandeep Bharadwaj Mannapur. See [Credits](#credits).

---

## What it does

RuleMesh keeps the base project's four-agent Learning Accelerator workflow and adds a rule layer on top of it.

```
Goal: "Learn Python closures and decorators"
  │
  ▼
Curriculum Planner  →  structured study roadmap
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

        ┌────────────────────────────────────────────┐
        │  SC Rules Layer: checks every agent action │
        │  and output before it is passed on         │
        └────────────────────────────────────────────┘
```

### What we added

- **SC rules layer**: rules that every agent's actions and outputs are validated against.
- **Rule outcomes**: output that breaks a rule is corrected, blocked, or flagged before reaching the user.
- **Configurable policies**: rules are defined in configuration, so they can be changed without editing agent code.
- **Rule-aware coordination**: the workflow graph routes through rule checks between agents.

> Replace or extend this list as your team finishes features.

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
| **Rules** | **RuleMesh SC layer** | **Validates agent actions and outputs** |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the base architecture deep-dive.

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
# 1. Clone and set up
git clone https://github.com/<your-username>/rulemesh
cd rulemesh
python -m venv .venv && source .venv/bin/activate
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
│   └── sc_rules/               # NEW: SC rules layer (update to match your code)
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

RuleMesh checks agent actions and outputs against SC rules. Each check has one of three outcomes:

| Outcome | Meaning |
|---|---|
| **Pass** | The output follows all rules and moves on. |
| **Correct** | The output is revised to comply, then moves on. |
| **Block / Flag** | The output is stopped or marked for review before reaching the user. |

Rule definitions live in `<path to your rules config>`. To add a rule:

1. Define the rule in the rules configuration.
2. Register it with the rules layer.
3. Add a test in `tests/` that covers a passing and a failing case.

> Fill in the exact file names and format once your rules layer is implemented.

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

See `.env.example` for all settings. Key toggles:

| Variable | Default | Effect |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | Model for all agents |
| `USE_A2A_QUIZ` | `true` | Route quiz tasks to the A2A service |
| `USE_STUDY_BUDDY` | `true` | Call CrewAI Study Buddy for low scores |
| `CHECKPOINT_DB` | `data/checkpoints.db` | SQLite path for checkpoints |

Never commit your `.env` file. Keep it in `.gitignore`.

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
