"""Search agent using the ready-made Tavily tool from the langchain-tavily package."""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_tavily import TavilySearch

load_dotenv()

llm = init_chat_model("google_genai:gemini-3.5-flash-lite")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {"messages": HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")}
    )
    print(result)


if __name__ == "__main__":
    main()
