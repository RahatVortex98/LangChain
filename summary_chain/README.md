# summary_chain: the first chain

The first LangChain program of this repo. It takes a text and asks Gemini for a short summary and two interesting facts.

```text
text -> PromptTemplate -> Gemini (llm) -> StrOutputParser -> answer
```

| Step | Plain meaning |
|---|---|
| `PromptTemplate` | A question with a blank space (`{information}`) that gets filled in |
| `init_chat_model(...)` | The AI model (Gemini) |
| `StrOutputParser()` | Turns the model's reply into plain text |
| `a \| b \| c` | Joins the steps into one chain |

## Run

```powershell
cd summary_chain
uv sync
# create .env with: GOOGLE_API_KEY=your_key
uv run python main.py
```

Comments in `main.py` are written in very simple English on purpose, so the code is easy to revisit later. The sample text in `main.py` comes from the course; replace it with your own text.

The next project, [`../search_agent`](../search_agent/README.md), adds tools and an agent on top of this idea.
