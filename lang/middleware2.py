# ============================================================
# Summarize old chat (counted in TOKENS)
# Tool results can be very long, so we measure tokens, not messages.
# ============================================================

from dotenv import load_dotenv
load_dotenv()                                   # load keys from .env first

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import HumanMessage
# ---------- PIECE 1: the model (rarely changes) ----------
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")


# A fake hotel search. It returns long text on purpose.
@tool
def search(city:str)->str:
    """Search hostels - returns long response to use more tokens."""
    return f"""Hotel in {city}:
    1.Grand hotel - star pool,gym ,350/night
    2.City inn - 4 star 180/nght,business center
    3.Budget stay- 3 star 50/night, free wifi """

# The agent with a tool, memory and the summary helper
agent = create_agent(
    model=llm,
    tools=[search],
    checkpointer=InMemorySaver(),
    middleware=[SummarizationMiddleware(
        model=llm,
        trigger=("tokens", 300),   # chat bigger than 300 tokens -> summarize
        keep=("tokens", 200),      # keep about 200 newest tokens as they are
    )]
)
config = {"configurable": {"thread_id": "test_1"}}

# rough count: 4 letters is about 1 token
def count_token(messages):
    total_chars = sum(len(str(m.content)) for m in messages)
    return total_chars // 4


# Ask about three cities in the same chat
cities = ["paris", "tokyo", "dubai"]

for city in cities:
    response = agent.invoke({"messages": [HumanMessage(content=f"Find hotels in {city}")]}, config)
    print("CITY:", city)
    print("messages:", len(response["messages"]))
    print("about tokens:", count_token(response["messages"]))
    print("first message:", str(response["messages"][0].content)[:150])
    print("---")