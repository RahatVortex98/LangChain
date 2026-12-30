# ============================================================
# Summarize old chat (counted in MESSAGES)
# A long chat costs more, because every old message is sent again.
# This middleware shortens the old messages into a summary.
# ============================================================

from dotenv import load_dotenv
load_dotenv()                                   # load keys from .env first

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import HumanMessage,SystemMessage
# ---------- PIECE 1: the model (rarely changes) ----------
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")


# The agent with memory + the summary helper
agent=create_agent(
    model=llm,
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model=llm,
            trigger=("messages",10),   # When there are 10 messages -> summarize
            keep=("messages",5)   # Keep the newest 5 as they are
        )
    ]
)

# The page name of this conversation
config={
    "configurable":{
        "thread_id":"test1"
    }
}

# The questions we ask one by one
questions =[
     "what is 8+2?",          # comma after every question
    "egg or hen 1st",
    "who's cr7",
    "where was he born?",
    "name one club he played for",
    "what was my first question?",
]

# Same config every time = one continuous chat
for q in questions:
    response=agent.invoke({"messages":HumanMessage(content=q)},config)
    print("YOU:", q)
    print("AI :", response["messages"][-1].text)    # only the answer
    print("saved messages:", len(response["messages"]))
    print("---")