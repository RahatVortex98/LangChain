"""Search agent using a custom tool that wraps Tavily's own client (tavily-python).

Same agent as tavily_tool_agent.py. The difference is that the tool is written by hand,
so you control its name, its docstring (which the model reads) and what it returns.
"""

# ============================================================
# এই ফাইলটা কী করে? (একদম সহজ করে)
# ------------------------------------------------------------
# আগের ফাইলে খোঁজার যন্ত্রটা তৈরি-করা ছিল।
# এই ফাইলে যন্ত্রটা আমরা নিজের হাতে বানাচ্ছি।
# নিজে বানালে সুবিধা: যন্ত্রের নাম, বর্ণনা আর কী ফেরত দেবে, সব আমার হাতে।
# রোবট বন্ধু আগের মতোই: মাথা (Gemini) + যন্ত্র = agent
# ============================================================

# .env ফাইল থেকে গোপন চাবি (API key) পড়ার জন্য
from dotenv import load_dotenv

# agent বানানোর যন্ত্র
from langchain.agents import create_agent

# যেকোনো কোম্পানির AI মডেল এক লাইনে বানানোর যন্ত্র
from langchain.chat_models import init_chat_model

# প্রশ্নটাকে "মানুষের পাঠানো মেসেজ" হিসেবে মুড়ে দেওয়ার খাম
from langchain.messages import HumanMessage

# @tool = একটা সাধারণ ফাংশনকে "রোবটের যন্ত্র" বানানোর স্টিকার
from langchain.tools import tool

# Tavily-র নিজের খোঁজার গাড়ি (tavily-python প্যাকেজ থেকে)
from tavily import TavilyClient

# চাবিগুলো .env থেকে তুলে আনো। এটা সবার আগে চালাতে হয়
load_dotenv()

# Tavily-র গাড়ি চালু করা। এটা TAVILY_API_KEY নিজেই .env থেকে নিয়ে নেয়
tavily = TavilyClient()


# নিচের @tool স্টিকার লাগালে এই ফাংশনটা রোবটের যন্ত্র হয়ে যায়
@tool
def search(query: str) -> str:
    # সাবধান: নিচের ইংরেজি লেখাটা (docstring) রোবট পড়ে!
    # রোবট এটা পড়েই বোঝে যন্ত্রটা কী কাজে লাগে। তাই এটা মুছো না, বদলালে স্পষ্ট ইংরেজিতে লেখো
    """
    This is a tool searches over internet.

    Args:
       query: the query is search for.
    Returns:
        The search result.
    """
    # রোবট কখন খুঁজছে সেটা পর্দায় দেখার জন্য
    print(f"Search for {query}")

    # Tavily-কে বলা: "এটা খোঁজো" এবং ফল ফেরত দেওয়া
    return tavily.search(query=query)


# রোবটের মাথা বানানো (Gemini)
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# রোবটের হাতে আমাদের নিজের বানানো যন্ত্র দেওয়া
tools = [search]

# মাথা + যন্ত্র জুড়ে রোবট বন্ধু (agent) তৈরি
agent = create_agent(model=llm, tools=tools)


def main():
    # agent-কে প্রশ্ন পাঠানো। .invoke মানে "এই কাজটা চালাও"
    result = agent.invoke(
        {"messages": HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")}
    )

    # পুরো কথোপকথন দেখাবে। শেষ উত্তরটা সবার শেষে থাকে
    print(result)


# এই ফাইল সরাসরি চালালে main() চলবে
if __name__ == "__main__":
    main()
