"""Search agent using a custom tool that wraps Tavily's own client (tavily-python).

Same agent as tavily_tool_agent.py. The difference is that the tool is written by hand,
so you control its name, its docstring (which the model reads) and what it returns.
"""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()
tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    This is a tool searches over internet.

    Args:
       query: the query is search for.
    Returns:
        The search result.
    """
    print(f"Search for {query}")
    return tavily.search(query=query)


llm = init_chat_model("google_genai:gemini-3.5-flash-lite")
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {"messages": HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")}
    )
    print(result)


if __name__ == "__main__":
    main()
