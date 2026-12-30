# LangChain: from zero to a traced chain

[![Python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/langchain-1.7-1C3C3C)](https://docs.langchain.com/)
[![Gemini](https://img.shields.io/badge/LLM-Gemini-4285F4)](https://ai.google.dev/)
[![uv](https://img.shields.io/badge/packaging-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![LangSmith](https://img.shields.io/badge/tracing-LangSmith-F7A41D)](https://docs.langchain.com/langsmith)

A learning log and working starter for building LLM apps with **LangChain**, written while taking a LangChain and LangGraph course. It records what was built, what broke, why it broke, and the exact fix, so the same setup can be repeated in minutes.

> **Status:** working. A prompt → Gemini → parser chain runs locally and every run is traced in LangSmith. LangGraph, RAG and agents come next (see [Roadmap](#roadmap)).

## Contents

- [Projects](#projects)
- [What this repo shows](#what-this-repo-shows)
- [Stack](#stack)
- [Quick start](#quick-start)
- [Core concepts](#core-concepts)
- [The first chain](#the-first-chain)
- [Setup journey, step by step](#setup-journey-step-by-step)
- [Starting a new lesson folder](#starting-a-new-lesson-folder)
- [LangSmith tracing](#langsmith-tracing)
- [Troubleshooting](#troubleshooting)
- [Research notes and lessons learned](#research-notes-and-lessons-learned)
- [Roadmap](#roadmap)
- [Security](#security)
- [References](#references)

## Projects

| Project | What it is |
|---|---|
| [`summary_chain/`](summary_chain/main.py) | The first chain: prompt template → Gemini → output parser, summarising a text |
| [`e_commerce_agent/`](e_commerce_agent/README.md) | The agent loop written by hand: two tools, `bind_tools`, `ToolMessage` and a `for` loop (no `create_agent`) |
| [`search_agent/`](search_agent/README.md) | A tool-calling search agent (Gemini + Tavily), written twice: with a ready-made tool and with a custom tool |
| [`chatbot/`](chatbot/README.md) | A Streamlit web page: type a question, Gemini answers it (prompt \| llm \| parser chain, no memory yet) |
| [`agent_template/`](agent_template/README.md) | A copy-and-change template for any agent: model, tools, `create_agent`, `ask()` |
| [`lang/`](lang/README.md) | Lessons: tools, structured output, memory with `thread_id`, summarization middleware |
| [`pydantic_lesson/`](pydantic_lesson/README.md) | Structured output: Pydantic, TypedDict and dataclass |
| [`fast_api/`](fast_api/README.md) | A chain served as a web API with FastAPI and LangServe |

## What this repo shows

1. A reproducible Python environment with **uv** (no manual venv activation).
2. A first LangChain **chain**: prompt template → chat model → output parser.
3. Running the course on **Gemini** instead of OpenAI or a local Ollama model, because the course examples assume OpenAI or Ollama and this machine has 8 GB of RAM.
4. **LangSmith** tracing on a non-default cloud region (AWS US), including the two configuration traps that cause "No traces yet".
5. A troubleshooting table built from real errors, not from guesses.

## Stack

| Piece | Version | Role |
|---|---|---|
| Python | 3.14 | Runtime |
| uv | current | Environment and dependency manager |
| langchain | 1.7.1 | Chains, prompts, `init_chat_model` |
| langchain-core | 1.9.6 | Prompt templates, output parsers |
| langchain-google-genai | 4.6.1 | Gemini chat model integration |
| python-dotenv | 1.2.4 | Loads secrets from `.env` |
| langsmith | 0.18.3 | Tracing client (installed with LangChain) |
| langgraph | 1.3.6 | Installed as a dependency, not used yet |
| black, isort | 26.12.0, 9.0.2 | Formatting (dev group only) |

Versions come from `uv.lock`. Model used: `gemini-3.5-flash-lite`.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey), and optionally a LangSmith account.

```powershell
git clone https://github.com/RahatVortex98/LangChain.git
cd LangChain/summary_chain
uv sync
```

Create a `.env` file inside `summary_chain/` (it is git-ignored). Use your own values:

```env
GOOGLE_API_KEY=your_gemini_key

# Optional: LangSmith tracing (see the LangSmith section for the region)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
LANGSMITH_AGENT_ID=langchain-course
LANGSMITH_AGENT_ENVIRONMENT=local
```

Run it:

```powershell
uv run python main.py
```

Use `uv run`, not an activated venv. It always picks the project's `.venv`, so there is nothing to forget.

## Core concepts

A LangChain app here is three parts plus the glue:

| Part | What it is | Does it call the AI? |
|---|---|---|
| **Prompt template** | A prompt with blanks, such as `{information}` | No. It only builds text. |
| **Chat model** | The LLM wrapper (Gemini here) | Yes. The only part that does. |
| **Output parser** | Unwraps the model's message into plain text | No |
| **Chain** | The `\|` operator that pipes one step into the next | It only connects the steps |

```mermaid
flowchart LR
    A["input dict<br/>{information: ...}"] --> B[PromptTemplate<br/>fills the blanks]
    B --> C[Chat model<br/>Gemini]
    C --> D[StrOutputParser<br/>message to plain text]
    D --> E[str]
```

Why the parser matters: a chat model returns a message object, not a string. With the Gemini model used here, `.content` is a list of blocks (`[{'type': 'text', 'text': '...', 'extras': {...}}]`). `StrOutputParser` always gives plain text, so the next step in a chain receives a `str`.

Why `|` matters: the left side's output becomes the right side's input. Swapping Gemini for another provider changes one line; the rest of the chain stays the same.

## The first chain

A minimal version of what `main.py` does:

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()  # must run before the model is created

prompt = PromptTemplate.from_template(
    "Given the text below, write a short summary and two facts.\n"
    "Use only the information in the text.\n\n{information}"
)
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")
chain = prompt | llm | StrOutputParser()

print(chain.invoke({"information": "Your text here."}))
```

Notes:
- The key in the input dict (`information`) must match the blank in the template (`{information}`), letter for letter. A mismatch raises a `KeyError`.
- No `temperature` is passed. This Gemini model ignores it and logs a warning.

## Setup journey, step by step

How the project was created, in order, with the reason for each step.

1. **Create the project.** `uv init` in a new folder. *Why:* uv creates `pyproject.toml` and manages the environment.
2. **Rename the project if the folder name is a library name.** If the folder is called `LangChain`, uv names the project `langchain`, and `uv add langchain` fails (see Troubleshooting). Set `name = "langchain-course"` in `pyproject.toml`.
3. **Remove the build system.** Delete the `[build-system]` and `[project.scripts]` sections, and the generated `src/<name>/` folder. *Why:* this is a script project, not a package; uv otherwise tries to build it and fails.
4. **Add dependencies.**
   ```powershell
   uv add langchain langchain-google-genai python-dotenv
   uv add --dev black isort
   ```
   *Why `--dev`:* formatters are tools for development, not needed at runtime.
5. **Get a Gemini key** from Google AI Studio and put it in `.env`. *Why `.env`:* keys must never live in code or in git.
6. **Confirm `.env` is ignored.** `.gitignore` must contain `.env` before the first commit.
7. **Smoke test the model** with a one-line prompt before running bigger code. *Why:* if it works, the key, the packages and the model name are all proven.
8. **Build the chain** (prompt → model → parser) and run it.
9. **Turn on LangSmith tracing** and confirm a trace arrives.

## Starting a new lesson folder

Each lesson lives in its own folder (`summary_chain/`, `search_agent/`, ...). To start the next one (example: `pydantic_lesson`):

1. **Go to the repo folder.**
   ```powershell
   cd F:\LangChain
   ```
2. **Create the project with no git inside it.**
   ```powershell
   uv init --vcs none pydantic_lesson
   ```
   *Why `--vcs none`:* plain `uv init` creates a second `.git` folder inside the folder, and then the main repo treats it as an embedded repo.
   *Why not just `pydantic`:* a folder named after a library makes uv name the project after that library, and `uv add` then fails with a self-dependency error. Use a name like `pydantic_lesson`.
3. **Go inside.**
   ```powershell
   cd pydantic_lesson
   ```
4. **Add the libraries.**
   ```powershell
   uv add langchain langchain-google-genai python-dotenv pydantic
   ```
5. **Create `.gitignore` so the key never reaches git.**
   ```powershell
   Set-Content .gitignore ".env`n.venv`n__pycache__/"
   ```
6. **Create `.env`** with `GOOGLE_API_KEY=your_key`. Never paste the key in chat or commit it.
7. **Run it.**
   ```powershell
   uv run python main.py
   ```
   Seeing `Hello from pydantic-lesson!` means the setup works. Then replace the generated `main.py` with the lesson code.

## LangSmith tracing

LangSmith records every step of a run: the filled prompt, the model call, the output, latency and tokens. It is the observability layer for LLM apps.

For LangChain code no extra Python is needed. Set environment variables and run normally.

### Variables

| Variable | Value | Note |
|---|---|---|
| `LANGSMITH_TRACING` | `true` | Turns tracing on |
| `LANGSMITH_API_KEY` | your key | Create it in the same regional site as the account |
| `LANGSMITH_ENDPOINT` | region API URL | Required for any region except the default |
| `LANGSMITH_AGENT_ID` | `langchain-course` | Matches the agent created in the LangSmith UI |
| `LANGSMITH_AGENT_ENVIRONMENT` | `local` | Selects the agent's `local` environment |

### Regions

The SDK does not detect the region. It defaults to the GCP US API, and a key from another region is rejected there.

| Region | UI | `LANGSMITH_ENDPOINT` |
|---|---|---|
| GCP US (default) | `smith.langchain.com` | `https://api.smith.langchain.com` |
| GCP EU | `eu.smith.langchain.com` | `https://eu.api.smith.langchain.com` |
| GCP APAC | `apac.smith.langchain.com` | `https://apac.api.smith.langchain.com` |
| AWS US | `aws.smith.langchain.com` | `https://aws.api.smith.langchain.com` |

Check the address bar of your LangSmith site to know which one you are on. This project uses **AWS US**. Organizations cannot be migrated between regions, so choose before signing up.

### Verify

```powershell
uv run python -c "from dotenv import load_dotenv; load_dotenv(); from langsmith import utils; print('tracing on:', utils.tracing_is_enabled())"
```

Then run `main.py`, refresh the Tracing page, and open the newest trace to see the prompt → model → parser tree. `list_runs()` is deprecated; use `client.runs.query()` in new diagnostics.

### The two traps (both caused "No traces yet" here)

1. **Agent address plus `LANGSMITH_PROJECT`.** If `LANGSMITH_AGENT_ID` / `LANGSMITH_AGENT_ENVIRONMENT` and a project name are both set, calls that name no destination in code are **not traced**, and the SDK only prints a `LangSmithWarning`. Set one or the other, not both.
2. **`.env` does not override the system environment.** `load_dotenv()` skips variables that already exist. A `LANGSMITH_PROJECT` left in the Windows user environment survived even after it was deleted from `.env`. Check with:
   ```powershell
   Get-ChildItem Env: | Where-Object { $_.Name -like 'LANGSMITH*' -or $_.Name -like 'LANGCHAIN*' } | Select-Object -ExpandProperty Name
   ```
   This prints names only, never values. Remove stray variables in "Edit environment variables for your account", then restart VS Code.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `uv add langchain` → "Requirement name `langchain` matches project name" | `uv init` named the project after the folder | Rename the project in `pyproject.toml` |
| `Failed to build ... Expected a Python module at: src\<name>\__init__.py` | `uv init` created a packaged project with `[build-system]` | Remove `[build-system]`, `[project.scripts]` and the `src/<name>` folder |
| `uv add python-dot env` → `python-dot was not found` | A space split the package name | The package is `python-dotenv`, one word |
| `404 NOT_FOUND ... no longer available to new users` for `gemini-2.5-flash` | Gemini model names are retired often | Use the model named in the error: `gemini-3.5-flash-lite` |
| `UserWarning: ... uses fixed sampling defaults; temperature will be ignored` | The model ignores `temperature` | Remove the `temperature` argument |
| `temparture is not default parameter` | Typo in the argument name; it was passed on as an unknown model option | Spell it `temperature` (or drop it) |
| Output prints as `[{'type': 'text', 'text': ...}]` | The model returns content blocks | End the chain with `StrOutputParser()` |
| The summary contains facts that are not in the input | Models mix in what they already know | Add "Use only the information given" to the prompt and check against the source |
| `uv` hard-link warning, "set `UV_LINK_MODE=copy`" | The project and uv's cache are on different drives | Harmless; ignore it or set `UV_LINK_MODE=copy` |
| LangSmith shows "No traces yet" | Wrong region endpoint, agent address plus project both set, or a stray system variable | See [the two traps](#the-two-traps-both-caused-no-traces-yet-here) |

## Research notes and lessons learned

- **Provider-agnostic code.** `init_chat_model("provider:model")` creates a chat model for most providers. Moving the course from OpenAI or Ollama to Gemini meant changing one line, which is the point of LangChain's model abstraction.
- **The Gemini integration reads `GOOGLE_API_KEY` first, then `GEMINI_API_KEY`.**
- **Model names are not stable.** A name that worked weeks ago can return a 404. The error message names the replacement; read it before searching.
- **A smoke test beats a big script.** A one-line prompt isolates key, package and model-name problems from your own code.
- **Silent failures need a diagnostic.** LangSmith tracing failed without raising an error. Printing `tracing_is_enabled()` and the client's `api_url`, and listing environment variable *names*, found the cause in minutes.
- **Environment precedence:** system environment beats `.env` unless `load_dotenv(override=True)` is used. Prefer one source of truth.
- **Warnings are instructions.** Both the `temperature` and the LangSmith destination problems were stated in a warning that was easy to scroll past.
- **LLM output is not evidence.** A model told to summarize a text will still add outside "facts". Constrain the prompt and verify against the source.
- **Agent addressing creates one project per environment.** The account listed `langchain-course-local`, `-development`, `-staging` and `-production`. `LANGSMITH_AGENT_ENVIRONMENT` picks which environment a run belongs to (which project a given run landed in was not checked).

## Roadmap

- [x] Reproducible environment with uv
- [x] First chain: prompt template → Gemini → output parser
- [x] LangSmith tracing on AWS US
- [ ] Course sections on agents and RAG
- [ ] LangGraph (state, nodes, conditional edges, loops)
- [ ] Trace a LangGraph app in LangSmith
- [ ] Docker for the app
- [ ] CI/CD with GitHub Actions
- [ ] Build an MCP server and use it as an agent tool

## Security

- Secrets live only in `.env`, which is git-ignored. Never paste keys into chats, issues, screenshots or commits.
- If a key leaks, delete it in its dashboard and create a new one.
- LangSmith uploads prompts and outputs to its servers. Do not trace private or customer data unless that is acceptable for your account and region.
- Before pushing, confirm no sample text or file in the repo is something you are not allowed to publish.

## References

- LangChain: [Google Generative AI integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)
- LangChain: [Observability with LangSmith](https://docs.langchain.com/oss/python/langchain/observability)
- LangSmith: [Cloud regions](https://docs.langchain.com/langsmith/cloud-regions) and [regions FAQ](https://docs.langchain.com/langsmith/regions-faq)
- Google: [Gemini API keys](https://ai.google.dev/gemini-api/docs/api-key)
- uv: [documentation](https://docs.astral.sh/uv/)
- Course: [LangChain & LangGraph AI Engineer: Agents, Agentic RAG & MCP (Udemy, Eden Marco)](https://www.udemy.com/course/langchain/)
