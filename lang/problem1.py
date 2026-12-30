# ============================================================
# AGENT TEMPLATE: copy this file, change only the 3 "CHANGE ME" parts
# 4 pieces:  1) model   2) tools   3) agent   4) ask + print
# ============================================================
from dotenv import load_dotenv
load_dotenv()                                   # load keys from .env first

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool

# ---------- PIECE 1: the model (rarely changes) ----------
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")


# ---------- PIECE 2: the tools (CHANGE ME #1) ----------
# A tool = a normal function with 4 things:
#   @tool            -> makes it a tool
#   a clear name     -> get_weather, get_price ...
#   type hints       -> (location: str) -> str
#   a docstring      -> the model reads this to know WHEN to use it
@tool
def get_weather(location: str) -> str:
    """Get the weather at a location"""
    return f"it's sunny in {location}"

# Add more tools by writing more @tool functions, then list them below.
tools = [get_weather]


# ---------- PIECE 3: the agent (CHANGE ME #2: the system_prompt) ----------
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful agent",    # the agent's job description
)


# ---------- PIECE 4: ask and print ----------
# A small helper so you never write the long dictionary again
def ask(question: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].text           # the last message = the final answer


if __name__ == "__main__":
    # CHANGE ME #3: your question
    print(ask("What is the weather like in Banglore?"))