# ============================================================
# Search agent that answers in a fixed FORM
# The agent searches the web (Tavily), then fills AgentResponse:
# an answer plus a list of source links.
# Keys needed in .env: GOOGLE_API_KEY and TAVILY_API_KEY
# ============================================================

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from pydantic import BaseModel,Field
from typing import List
from langchain_tavily import TavilySearch

# Read the keys from .env
load_dotenv()


# Small form: one web link
class Source(BaseModel):

    """Schema for agent to findout source"""

    url:str=Field(description="The URL of the source")

# Big form: the answer and its links.
# default_factory=list means: start with an empty list
class AgentResponse(BaseModel):

    """Schema for agent to give answer and sources"""

    answer:str=Field(description="The agent will answer based on query")
    sources:List[Source]=Field(default_factory=list, description="List the sources and generate the answers")






# The brain: Gemini
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")
# The hands: web search
tools =[TavilySearch()]
# response_format = the form the final answer must fit
agent=create_agent(model=llm,tools=tools,response_format=AgentResponse)


# Ask one question and print everything that comes back
def main():

    result =agent.invoke({"messages":HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")})
    print(result)

if __name__ =="__main__":
    main()

