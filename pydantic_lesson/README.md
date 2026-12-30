# Structured output: 3 ways

All three do the same job: they describe the **form** the model must fill.

| Way | What you get back | Checks the data types? | `with_structured_output` | `create_agent` |
|---|---|---|---|---|
| Pydantic | object (`output.title`) | yes | ✅ | ✅ |
| TypedDict | dictionary (`output["title"]`) | no | ✅ | ✅ |
| dataclass | object (`output.title`) | no | ❌ | ✅ |

Use **Pydantic** almost always: it catches bad data, and FastAPI uses it too.

```python
from dotenv import load_dotenv
load_dotenv()
from dataclasses import dataclass
from typing_extensions import TypedDict
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

llm = init_chat_model("google_genai:gemini-3.5-flash-lite")


# 1) PYDANTIC: a strict form. Wrong data type = error.
class MoviePydantic(BaseModel):
    title: str
    year: int

out1 = llm.with_structured_output(MoviePydantic).invoke("Tell me about Inception")
print(out1.title, out1.year)          # use a dot


# 2) TYPEDDICT: a normal dictionary with named keys. No checking.
class MovieDict(TypedDict):
    title: str
    year: int

out2 = llm.with_structured_output(MovieDict).invoke("Tell me about Inception")
print(out2["title"], out2["year"])    # use ["..."]


# 3) DATACLASS: a simple Python class. Use it with create_agent.
@dataclass
class MovieData:
    title: str
    year: int

agent = create_agent(llm, tools=[], response_format=MovieData)
result = agent.invoke({"messages": [{"role": "user", "content": "Tell me about Inception"}]})
out3 = result["structured_response"]  # the filled form is here
print(out3.title, out3.year)
```

> Note: I checked that LangChain accepts each form. The code has not been run with a real Gemini key.
