# ============================================================
# Short-term memory with thread_id
# checkpointer = a notebook. thread_id = which page of the notebook.
# Same thread_id = the model sees the old messages.
# InMemorySaver forgets everything when the program stops.
# ============================================================

from dotenv import load_dotenv
load_dotenv()                                   # load keys from .env first

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool

from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage,SystemMessage
# ---------- PIECE 1: the model (rarely changes) ----------
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")


# The agent, with a notebook (memory) attached
agent=create_agent(
    model=llm,
    checkpointer=InMemorySaver()
)

# The page name of this conversation
config={
    "configurable":{
        "thread_id":"test1"
    }
}

# 1st message: tell the name
response = agent.invoke({"messages":[HumanMessage(content="Hi my name is Cristiano Ronaldo")]}, config)
print(response["messages"][-1].text)

# 2nd message: same config = same page of the notebook
response = agent.invoke({"messages":[HumanMessage(content="What is my name?")]}, config)
print(response["messages"][-1].text)