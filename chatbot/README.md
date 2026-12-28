# chatbot

My first Streamlit app with LangChain. I type a question in a box, Gemini answers it on the web page.

![Demo chatbot answering "What is langchain?"](screenshot.png)

## How it works

```
text box  ->  prompt  ->  Gemini  ->  text parser  ->  shown on the page
```

The chain is one line: `chain = prompt | llm | output_parser`.

## What it is not (yet)

- No memory. Every question is answered alone.
- No tools. It is a chain, not an agent.
- It does not know my own documents. That is what RAG is for (next lessons).

## Run it

1. Put your key in a `.env` file in this folder (never commit it):
   ```
   GOOGLE_API_KEY=your_key_here
   ```
2. Install and run:
   ```powershell
   uv sync
   uv run streamlit run chatBot.py
   ```
3. Open the link Streamlit prints (usually http://localhost:8501).

## Bugs I fixed from the video code

1. `from_messages[ ... ]` needs round brackets: `from_messages([ ... ])`
2. The blank must match: `{question}` in the prompt and `'question'` in `invoke()`
3. `st.title=("...")` should be `st.title("...")`

## Notes

- Model: `google_genai:gemini-3.5-flash-lite`
- Built while following a YouTube LangChain tutorial.
