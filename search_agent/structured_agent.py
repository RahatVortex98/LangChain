"""Search agent that answers in a fixed shape (structured output) using Pydantic."""

# ============================================================
# What does this file do? (super simple)
# ------------------------------------------------------------
# Before: the robot friend answered with any text it liked.
# Now: we give the robot a FORM to fill in, and it must answer
# using that form. The form has two boxes:
#   answer  = the answer text
#   sources = a list of links where the answer came from
# A program can read these boxes directly. No text hunting needed.
# ============================================================

# Reads secret keys (API keys) from the .env file
from dotenv import load_dotenv

# The machine that builds an agent
from langchain.agents import create_agent

# Builds an AI model from any company in one line
from langchain.chat_models import init_chat_model

# An envelope that marks our question as "a message from a human"
from langchain.messages import HumanMessage

# Pydantic = the tool for making forms (schemas).
# BaseModel = the base class that turns a class into a form.
# Field     = a label stuck on a box of the form.
from pydantic import BaseModel, Field

# List = says "this box holds a list of things"
from typing import List

# The ready-made search tool (from the langchain-tavily package)
from langchain_tavily import TavilySearch

# Load the keys from .env. Do this first.
load_dotenv()


class Source(BaseModel):
    """Schema for agent to findout source"""

    # One box: the link. The description is the label the MODEL reads
    # to learn what to put here, so keep it clear.
    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent to give answer and sources"""

    # Box 1: the answer text
    answer: str = Field(description="The agent will answer based on query")

    # Box 2: a list of Source forms (so many links are allowed).
    # default_factory=list means: if the model leaves this box empty,
    # put a fresh empty list [] in it. An empty list is safe to loop over.
    sources: List[Source] = Field(
        default_factory=list, description="List the sources and generate the answers"
    )


# Build the robot's brain (Gemini)
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# Give the robot its search tool
tools = [TavilySearch()]

# response_format=AgentResponse is the new part:
# it tells the agent "give your final answer in the AgentResponse form"
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    # Send the question to the agent. .invoke means "run this job".
    result = agent.invoke(
        {"messages": HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")}
    )

    # The filled-in form should sit under the key "structured_response".
    # .get gives None instead of crashing if the key has another name.
    form = result.get("structured_response")

    if form is None:
        # Not found: show everything so we can see the real key names
        print("No structured_response key. Keys are:", list(result.keys()))
        print(result)
    else:
        # Found: read each box of the form
        print("ANSWER:", form.answer)
        for source in form.sources:
            print("SOURCE:", source.url)


# Runs main() only when you run this file directly
if __name__ == "__main__":
    main()
