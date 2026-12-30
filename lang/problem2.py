# ============================================================
# Agent with TWO tools: web search + calculator
# Search tool = ready-made (Tavily). Calculator = our own function.
# The model reads each tool's description and picks which one to use.
# Keys needed in .env: GOOGLE_API_KEY and TAVILY_API_KEY
# ============================================================

from langchain_tavily import TavilySearch
from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool


# The brain: Gemini
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# Tool 1: searches the internet, gives back up to 5 results
tavily_search_tool = TavilySearch(
    max_results =5,
    topic = "general"
)


# Tool 2: our own calculator. @tool turns a function into a tool.
# The text inside the triple quotes tells the model how to use it.
@tool
def calculator(a: float, b: float, operation: str) -> str:
    """Do basic math on two numbers.
    operation must be one of: add, subtract, multiply, divide"""
    if operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    elif operation == "multiply":
        result = a * b
    elif operation == "divide":
        # We cannot divide by zero, so we return a message instead of crashing
        if b == 0:
            return "Error: cannot divide by zero"
        result = a / b
    else:
        return "Error: operation must be add, subtract, multiply or divide"
    # Tools should return text, so we turn the number into a string
    return str(result)

# Give the brain both tools
agent = create_agent(
    model= llm,
    tools = [tavily_search_tool,calculator]
)

# Ask the agent a question that needs BOTH tools
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Search the price of a laptop in Bangladesh, then tell me 15% of 120000"}
    ]
})

# The last message in the list is the final answer
print(result["messages"][-1].text)