"""Search agent using the ready-made Tavily tool from the langchain-tavily package."""

# ============================================================
# এই ফাইলটা কী করে? (একদম সহজ করে)
# ------------------------------------------------------------
# ধরো একটা রোবট বন্ধু আছে। তুমি তাকে প্রশ্ন করলে।
# সে নিজে নিজে ইন্টারনেটে খোঁজে, উত্তর পড়ে, তারপর তোমাকে বলে।
#   রোবটের মাথা   = llm   (Gemini)
#   রোবটের টুল    = tools (ইন্টারনেটে খোঁজার যন্ত্র, নাম Tavily)
#   রোবট বন্ধু    = agent (মাথা + টুল একসাথে)
# এই ফাইলে খোঁজার যন্ত্রটা তৈরি-করা, আমাদের কিছু লিখতে হয়নি।
# ============================================================

# .env ফাইল থেকে গোপন চাবি (API key) পড়ার জন্য
from dotenv import load_dotenv

# agent বানানোর যন্ত্র
from langchain.agents import create_agent

# যেকোনো কোম্পানির AI মডেল এক লাইনে বানানোর যন্ত্র
from langchain.chat_models import init_chat_model

# প্রশ্নটাকে "মানুষের পাঠানো মেসেজ" হিসেবে মুড়ে দেওয়ার খাম
from langchain.messages import HumanMessage

# তৈরি-করা খোঁজার টুল (langchain-tavily প্যাকেজ থেকে)
from langchain_tavily import TavilySearch

# চাবিগুলো .env থেকে তুলে আনো। এটা সবার আগে চালাতে হয়,
# নইলে মডেল চাবি খুঁজে পাবে না
load_dotenv()

# রোবটের মাথা বানানো (Gemini)
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# রোবটের হাতে যন্ত্র দেওয়া। বন্ধনীর [ ] ভেতরে একাধিক যন্ত্র রাখা যায়
tools = [TavilySearch()]

# মাথা + যন্ত্র জুড়ে রোবট বন্ধু (agent) তৈরি
agent = create_agent(model=llm, tools=tools)


def main():
    # agent-কে প্রশ্ন পাঠানো। .invoke মানে "এই কাজটা চালাও"
    # প্রশ্নটা একটা মেসেজের তালিকায় ("messages") রেখে পাঠাতে হয়
    result = agent.invoke(
        {"messages": HumanMessage(content="Find out 3 jobs from linkedin based on Langchain")}
    )

    # পুরো কথোপকথন দেখাবে: প্রশ্ন, খোঁজা, ফলাফল, আর শেষ উত্তর
    # শেষ উত্তরটা সবার শেষে থাকে
    print(result)


# এই ফাইল সরাসরি চালালে main() চলবে।
# অন্য ফাইল থেকে import করলে চলবে না
if __name__ == "__main__":
    main()
