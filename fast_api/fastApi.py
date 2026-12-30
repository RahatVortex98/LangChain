# What is this? A web API for our chain, built with FastAPI + LangServe.

from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from fastapi import FastAPI            # builds the web app
from langserve import add_routes       # turns a chain into web addresses
from dotenv import load_dotenv
import uvicorn                         # the program that runs the server

# Load the keys from .env
load_dotenv()

# The web app. The title and description show on the /docs page.
app = FastAPI(
    title="Langchain Server",
    description="Simple Langchain server",
)

# The model must be created before we use it below
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# Route 1: the plain Gemini model
add_routes(app, llm, path="/gemini")

# A prompt with a {topic} blank
prompt1 = ChatPromptTemplate.from_template(
    "Write an essay about {topic} with 100 words"
)

# Route 2: the chain (prompt -> llm)
add_routes(app, prompt1 | llm, path="/essay")

# Start the server when we run this file
if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)