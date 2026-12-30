# Lessons: agents, structured output, memory

| File | What it teaches |
|---|---|
| `problem1.py` | The 4 pieces of an agent: model, tools, agent, ask |
| `problem2.py` | Two tools: web search (Tavily) and a calculator |
| `problem3.py` | Nested structured output with Pydantic |
| `problem4.py` | Short-term memory with `thread_id` |
| `middleware.py` | Summarize old chat, counted in messages |
| `middleware2.py` | Summarize old chat, counted in tokens |

## Run

Put `GOOGLE_API_KEY` in `.env` (`problem2.py` also needs `TAVILY_API_KEY`). The `.env` file is git-ignored.

```powershell
cd lang
uv run problem4.py
```
