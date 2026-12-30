# ============================================================
# Structured output: make the model fill a FORM
# Instead of free text, we get an object: output.title, output.cast ...
# Nested = a form inside a form (each movie has a list of Cast).
# ============================================================

from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from pydantic import BaseModel,Field


# The brain: Gemini
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")


# class Movie(BaseModel):
#     title : str=Field(description="Find out the details about that movie")
#     year  : int=Field(description= "from given movie title you should findout release date")
#     director  : str=Field(description= "from given movie title you should findout who directed")
#     rating  : float=Field(description= "from given movie title you should findout the ratings")


#nested structured


# Small form: one actor and the role he plays
class Cast(BaseModel):
    actor:str
    role: str
# Big form: the movie. 'cast' holds many small forms
class MovieDetails(BaseModel):
    title:str
    year:int
    director:str
    cast : list[Cast]


# Tell the model: your answer must fit this form
model_with_struc= llm.with_structured_output(MovieDetails)
# model_with_struc= llm.with_structured_output(Movie)

# Ask, and get the filled form back
output = model_with_struc.invoke("Tell me about Inception?")
print(output)