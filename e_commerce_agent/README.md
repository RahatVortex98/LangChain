# E-commerce agent: the agent loop, written by hand

A shopping assistant that answers questions like *"what is the price of a laptop in gold tier?"* using two tools. The point of this project is to see the **agent loop** with no `create_agent` hiding it: LangChain's `bind_tools`, `tool_calls` and `ToolMessage`, plus our own `for` loop.

| Tool | What it does |
|---|---|
| `get_product_price(product)` | Looks up a price in a small catalog |
| `apply_discount(price, discount_tier)` | Takes `bronze` 5%, `silver` 10% or `gold` 15% off a price |

## How the loop works

```mermaid
flowchart TD
    Q[Question + rules] --> M[Ask the model with messages]
    M --> D{Did it ask for a tool?}
    D -- no --> A[Final answer]
    D -- yes --> R[Run the tool by name]
    R --> T[Add the request and a ToolMessage to messages]
    T --> M
```

Example, `"what is the price of laptop in gold tier?"`:

1. Round 1: the model asks for `get_product_price("laptop")` and gets `1299.99`.
2. Round 2: it asks for `apply_discount(1299.99, "gold")` and gets `1104.99` (1299.99 × 0.85).
3. Round 3: it asks for no tool, so its text is the final answer.

## The four steps in code

1. **Ask:** `llm_with_tools.invoke(messages)`. `bind_tools` is what tells the model the tools exist.
2. **Check:** if `ai_message.tool_calls` is empty, return the answer.
3. **Run:** find the tool by name in `tools_dict`, then `.invoke(args)`.
4. **Remember:** append the model's message and a `ToolMessage` with the same `tool_call_id`, then repeat.

`MAX_ITERATIONS` (10) stops an endless loop.

## Run

This folder has no `pyproject.toml` of its own yet. It needs `langchain`, `langchain-google-genai`, `langsmith` and `python-dotenv`. Create a project for it first (see the main README, "Starting a new lesson folder"), then:

```powershell
# .env needs GOOGLE_API_KEY (LangSmith variables are optional)
uv run python 1_agent_loop_langchain_tool_calling.py
```

## Known limits (on purpose or not yet fixed)

- An unknown product returns price `0` instead of an error, so the model may report "0". Returning an error message would be better.
- Only the first tool request of each round is handled.
- The system prompt strings are joined without spaces at some line ends. It works, but the words glue together.
- The `MODEL` constant is defined but not used.
- Not yet confirmed here: a successful end-to-end run output.
