"""Search agent using a custom tool that wraps Tavily's own client (tavily-python).

Same agent as tavily_tool_agent.py. The difference is that the tool is written by hand,
so you control its name, its docstring (which the model reads) and what it returns.
"""

# ============================================================
# What does this file do? (super simple)
# ------------------------------------------------------------
# In the other file the search machine was ready-made.
# Here we build the machine with our own hands.
# Benefit: the tool's name, its description and what it returns
# are all in our control.
# The robot friend is the same as before: brain (Gemini) + tool = agent
# ============================================================

# Reads secret keys (API keys) from the .env file
from dotenv import load_dotenv

# The machine that builds an agent
from langchain.agents import create_agent

# Builds an AI model from any company in one line
from langchain.chat_models import init_chat_model

# An envelope that marks our question as "a message from a human"
from langchain.messages import HumanMessage

# @tool is a sticker. It turns a normal function into "a tool for the robot".
from langchain.tools import tool

# Tavily's own search car (from the tavily-python package)
from tavily import TavilyClient

# Load the keys from .env. Do this first.
load_dotenv()

# Start Tavily's car. It reads TAVILY_API_KEY from .env by itself.
tavily = TavilyClient()


# With the @tool sticker below, this function becomes a tool for the robot
@tool
def search(query: str) -> str:
    # Careful: the English text below (the docstring) is read by the robot!
    # That is how the robot learns what this tool is for.
    # Do not delete it. If you change it, keep it clear English.
    """
    This is a tool searches over internet.

    Args:
       query: the query is search for.
    Returns:
        The search result.
    """
    # Prints on screen so we can see when the robot searches
    print(f"Search for {query}")

    # Ask Tavily to search this, and give back the result
    return tavily.search(query=query)


# Build the robot's brain (Gemini)
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# Give the robot the tool we built ourselves
tools = [search]

# Put the brain and the tool together to make the robot friend (agent)
agent = create_agent(model=llm, tools=tools)


def main():
    # Send the question to the agent. .invoke means "run this job".
    result = agent.invoke(
        {"messages": HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")}
    )

    # Shows the whole conversation. The final answer is at the very end.
    print(result)


# Runs main() only when you run this file directly
if __name__ == "__main__":
    main()
