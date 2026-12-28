# ============================================================
# What does this file do? (super simple)
# ------------------------------------------------------------
# A tiny chatbot web page.
#   1. You type a question in a box on the page.
#   2. The question goes to the Gemini AI model.
#   3. The answer is shown on the page.
#
# The page is made with Streamlit (turns Python into a web page).
# The AI part is a "chain": prompt -> model -> text answer.
#
# Limits (good to know):
#   - It has NO memory. Every question is answered alone.
#   - It has NO tools. It is a chain, not an agent.
#
# How to run (from this folder):
#   uv run streamlit run chatBot.py
# ============================================================

# ChatPromptTemplate = a message with {blanks} that we fill in later
from langchain_core.prompts import ChatPromptTemplate

# init_chat_model = builds an AI model in one line (we use Gemini)
from langchain.chat_models import init_chat_model

# StrOutputParser = turns the model's reply into a plain text string
from langchain_core.output_parsers import StrOutputParser

# load_dotenv = reads secret keys (like GOOGLE_API_KEY) from the .env file
from dotenv import load_dotenv

# Load the keys FIRST, before we create the model
load_dotenv()

# Streamlit = the tool that makes the web page
import streamlit as st

# (os is imported but not used in this file. It is safe to delete.)
import os


# --- The prompt (what we tell the AI) ---
# "system" message = the AI's job description
# "user" message   = the question. {question} is a blank that is filled later.
# IMPORTANT: the blank name here ("question") must match the key in invoke() below.
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant to response user's query"),
    ("user", "Question:{question}")
])

# --- The web page ---
# Shows a big title at the top of the page.
# (Fixed: it was st.title=("Demo Chatbot"), which breaks the function and shows no title.)
st.title("Demo Chatbot")

# Shows a text box. Whatever you type is saved in input_text.
input_text = st.text_input("Search the topic")

# --- The AI model ---
# Builds the Gemini model. The key comes from the .env file.
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# The parser that gives us plain text back
output_parser = StrOutputParser()

# --- The chain ---
# The | sign means "send the result to the next step":
#   prompt (fill the blank)  ->  llm (think)  ->  output_parser (plain text)
chain = prompt | llm | output_parser

# --- Run the chain ---
# Only runs when the text box is not empty.
# {'question': input_text} fills the {question} blank in the prompt.
# st.write(...) shows the answer on the page.
if input_text:
    st.write(chain.invoke({'question': input_text}))
