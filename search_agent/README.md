# Search agent (LangChain + Gemini + Tavily)

A small **tool-calling agent**. You ask a question, the model decides to search the web, reads the results, and answers. It is built with `create_agent` from LangChain, Gemini as the model, and Tavily as the search backend.

The same agent is written twice, so the two ways of giving an agent a tool can be compared side by side.

| File | Tool | Package | Good for |
|---|---|---|---|
| [`tavily_tool_agent.py`](tavily_tool_agent.py) | Ready-made `TavilySearch` | `langchain-tavily` | Fastest start, no tool code to write |
| [`custom_tool_agent.py`](custom_tool_agent.py) | Hand-written `@tool` wrapping `TavilyClient` | `tavily-python` | Full control over the tool's name, docstring and return value |
| [`structured_agent.py`](structured_agent.py) | Ready-made `TavilySearch` + `response_format` | `pydantic` | The answer comes back as a form (`answer` + `sources`) instead of free text |

Both packages are in `pyproject.toml`, but they are different things: `tavily-python` is Tavily's own client (`from tavily import TavilyClient`), `langchain-tavily` is LangChain's wrapper (`from langchain_tavily import TavilySearch`).

## How it works

```mermaid
flowchart LR
    Q[User question] --> M{Gemini}
    M -- needs the web --> T[Search tool]
    T -- results --> M
    M -- enough information --> A[Final answer]
```

1. The question goes to the model together with a description of the available tool.
2. The model either answers or asks to call the tool with a query.
3. The tool runs, and its result is added to the conversation.
4. The loop repeats until the model answers. This is the ReAct pattern: reason, act, observe.

In the custom version the tool's **docstring is the model's only description of the tool**, so write it clearly, including the `Args:` section.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), a [Gemini API key](https://aistudio.google.com/apikey) and a [Tavily API key](https://app.tavily.com).

```powershell
cd search_agent
uv sync
```

Create `search_agent/.env` (git-ignored) with your own values:

```env
GOOGLE_API_KEY=your_gemini_key
TAVILY_API_KEY=your_tavily_key
```

Run either version:

```powershell
uv run python tavily_tool_agent.py
uv run python custom_tool_agent.py
```

`print(result)` shows the whole message list: the question, the model's tool call, the tool result and the final answer. The answer is the last message.

### Optional: LangSmith tracing

Add these to `.env` (see the [root README](../README.md#langsmith-tracing) for regions and the full explanation):

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
LANGSMITH_AGENT_ID=langchain-course
LANGSMITH_AGENT_ENVIRONMENT=local
```

Do **not** also set `LANGSMITH_PROJECT`: with an agent address it disables tracing. Variables already set in the system environment win over `.env`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'tavily'` | `tavily-python` is not installed (`langchain-tavily` does not provide it) | `uv add tavily-python` |
| `ModuleNotFoundError: No module named 'langchain_tavily'` | `langchain-tavily` is not installed | `uv add langchain-tavily` |
| Tavily authentication error | `TAVILY_API_KEY` missing | Add it to `.env` and call `load_dotenv()` before the tool is created |
| `404 NOT_FOUND` for the model | Gemini model names are retired often | Use the model named in the error message |
| No traces in LangSmith | See the root README | Remove `LANGSMITH_PROJECT`, check system variables |

## Notes

- This is **web search**, not the LinkedIn API. A question such as "find 3 LangChain jobs on LinkedIn" returns whatever Tavily finds; whether those are real, current listings is not guaranteed and was not checked.
- Search results are data from the internet. Do not let an agent with real tools (email, files, payments) act on instructions found inside search results.

## References

- [Tavily Search integration (LangChain docs)](https://docs.langchain.com/oss/python/integrations/tools/tavily_search)
- [Tavily provider page (LangChain docs)](https://docs.langchain.com/oss/python/integrations/providers/tavily)
