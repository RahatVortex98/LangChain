"""Search agent using the ready-made Tavily tool from the langchain-tavily package."""

# ============================================================
# What does this file do? (super simple)
# ------------------------------------------------------------
# Imagine a robot friend. You ask it a question.
# It searches the internet by itself, reads what it finds,
# and then tells you the answer.
#   robot's brain  = llm   (Gemini)
#   robot's tool   = tools (a machine that searches the internet: Tavily)
#   robot friend   = agent (brain + tool together)
# In this file the search machine is ready-made. We write nothing for it.
# ============================================================

# Reads secret keys (API keys) from the .env file
from dotenv import load_dotenv

# The machine that builds an agent
from langchain.agents import create_agent

# Builds an AI model from any company in one line
from langchain.chat_models import init_chat_model

# An envelope that marks our question as "a message from a human"
from langchain.messages import HumanMessage

# The ready-made search tool (from the langchain-tavily package)
from langchain_tavily import TavilySearch

# Load the keys from .env. Do this first,
# or the model cannot find its key.
load_dotenv()

# Build the robot's brain (Gemini)
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# Give the robot its tools. The [ ] brackets can hold more than one tool.
tools = [TavilySearch()]

# Put the brain and the tools together to make the robot friend (agent)
agent = create_agent(model=llm, tools=tools)


def main():
    # Send the question to the agent. .invoke means "run this job".
    # The question goes inside a list of messages ("messages").
    result = agent.invoke(
        {"messages": HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")}
    )

    # Shows the whole conversation: the question, the searching, the results,
    # and the final answer. The final answer is at the very end.
    print(result)


# Runs main() only when you run this file directly,
# not when another file imports it.
if __name__ == "__main__":
    main()
