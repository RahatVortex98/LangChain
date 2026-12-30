# Serve a chain as a web API (FastAPI + LangServe)

| Address | What it does |
|---|---|
| `/gemini` | Plain Gemini model |
| `/essay` | Writes a 100-word essay about `{topic}` |
| `/docs` | Page to try the API |

Put `GOOGLE_API_KEY` in `.env`, then:

```powershell
cd fast_api
uv add uvicorn sse-starlette   # first time only: not yet in pyproject.toml
uv run fastApi.py
```

Open http://localhost:8000/docs
