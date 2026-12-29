# agent_template

A copy-and-change template for any tool-calling agent. Four pieces:

| # | Piece | What you change |
|---|---|---|
| 1 | Model (`init_chat_model`) | almost never |
| 2 | Tools (`@tool` functions) | write your own tools |
| 3 | Agent (`create_agent`) | the `system_prompt` |
| 4 | `ask()` helper + print | your question |

`create_agent` does the whole loop for you: the model asks for a tool, the code runs it, the result goes back to the model, and it repeats until there is a final answer. The by-hand version of that loop is in `e_commerce_agent/`.

## Checklist for writing a tool

1. Start with `@tool`.
2. Use a clear function name.
3. Add type hints for every input and for the return value.
4. Write the docstring as a sentence the model can read: what the tool does and what the input means.
5. Return a string, or something that prints well as text.

## Run it

Use any project that has `langchain`, `langchain-google-genai` and `python-dotenv` installed, with `GOOGLE_API_KEY` in its `.env` (never commit `.env`):

```powershell
uv run python agent_template.py
```

Status: syntax checked, not yet run with a real key.
