# ============================================================
# এই ফাইলটা কী করে? (একদম সহজ করে)
# ------------------------------------------------------------
# একটা লম্বা লেখা AI-কে দিলে সে ছোট করে সারাংশ বলে দেয়।
# এটা তৈরি হয় তিন ধাপে, যেন একটা কারখানার লাইন:
#   ধাপ ১  prompt (PromptTemplate)  = ফাঁকা জায়গাওয়ালা প্রশ্নের ফর্ম
#   ধাপ ২  llm (Gemini)             = যে AI ফর্ম পড়ে উত্তর বানায়
#   ধাপ ৩  parser (StrOutputParser) = উত্তরটাকে সাধারণ লেখা বানায়
# তিন ধাপকে | চিহ্ন দিয়ে জুড়লে একটা chain হয়।
# ============================================================

# .env ফাইল থেকে API কী পড়ার জন্য
from dotenv import load_dotenv

# PromptTemplate = ফাঁকা জায়গাওয়ালা প্রম্পট বানানোর ক্লাস
from langchain_core.prompts import PromptTemplate

# init_chat_model = যেকোনো কোম্পানির AI মডেল এক লাইনে তৈরি করে
# (ইন্সট্রাক্টরের ChatOpenAI/ChatOllama এর বদলে আমি এটা ব্যবহার করেছি)
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
# .env পড়ে নেয়, তাই GOOGLE_API_KEY প্রোগ্রামে পাওয়া যায়
# মডেল বানানোর আগেই এটা চালাতে হয়
load_dotenv()


def main():
    print("Hello from langchain-course!")

    # AI-কে যে লেখাটা পড়াব। তিনটা কোটেশন (""") দিলে একাধিক লাইন লেখা যায়।
    # ইন্সট্রাক্টরের পুরো লেখাটা এখানে বসিয়ে দাও (বা নিজের যেকোনো লেখা)
    information = """
   Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal.

In 2002, Musk became an American citizen and founded SpaceX, a space technology company, also becoming its CEO and chief engineer. Musk joined Tesla as an angel investor in 2004 and became its CEO and product architect in 2008. In 2015, Musk co-founded OpenAI to advance artificial intelligence (AI) research, but later left; his growing discontent with the organization's direction and leadership in the 2020s AI boom led him to establish xAI, which became a subsidiary of SpaceX in 2026. In 2022, he acquired a social media company, Twitter, and made significant changes, including re-establishing it as X Corp. and rebranding its social networking service as X in 2023. His other businesses include Neuralink, a neurotechnology company that he co-founded in 2016, and the Boring Company, a tunneling company that he founded in 2017. In November 2025, Tesla approved a pay package worth $1 trillion for Musk, which he is to receive over 10 years if certain milestones are met, such as achieving a market capitalization of $8.5 trillion. Musk became the first US-dollar trillionaire upon the initial public offering of SpaceX in June 2026, though a SpaceX stock collapse brought him under the threshold by the next month.

Musk was the largest donor in the 2024 United States presidential election, in which he supported Republican nominee Donald Trump. After Trump's inauguration in January 2025, Musk served as a Senior Advisor to President Trump and the de facto head of the Department of Government Efficiency (DOGE). Musk left the Trump administration in May 2025 and returned to managing his companies; shortly thereafter he had a public feud with Trump. Musk also became the largest political donor in American history when he supported Republican nominees in the 2026 midterm elections.

Musk is a supporter of global far-right politics, figures, and political parties. His political activities, statements and views have made him a polarizing figure. He has been criticized for making unscientific, false and misleading statements, promoting conspiracy theories, and affirming antisemitic, white nationalist and transphobic comments. His acquisition of Twitter was controversial because, following his pledge to decrease censorship, there was an increase in hate speech and misinformation on the service. His role in the second Trump administration attracted public backlash, particularly in response to DOGE and its cuts to the US Agency for International Development (USAID), which epidemiological modeling estimated had led to hundreds of thousands of deaths.
    """

    # প্রম্পটের লেখা। {information} হলো ফাঁকা জায়গা,
    # চালানোর সময় ওখানে ওপরের লেখাটা বসবে
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    # টেমপ্লেট বানানো। input_variables বলে দেয় কোন ফাঁকাগুলো আছে।
    # নতুন LangChain-এ এটা না লিখলেও চলে, নিজেই {information} খুঁজে নেয়
    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    # AI মডেল তৈরি। temperature=0 মানে এলোমেলো কম, প্রতিবার প্রায় একই উত্তর
    llm = init_chat_model("google_genai:gemini-3.5-flash-lite",temperature=0)

    # chain: আগে টেমপ্লেট ফাঁকা পূরণ করবে, তারপর ফল মডেলে যাবে
    # | চিহ্নের বাঁ দিকের আউটপুট ডান দিকের ইনপুট হয়
    chain = summary_prompt_template | llm | StrOutputParser()

    # chain চালানো। dictionary-র নাম "information" মিলতে হবে {information} ফাঁকার সাথে
    response = chain.invoke(input={"information": information})

    # response একটা মেসেজ অবজেক্ট, আসল উত্তরের লেখা থাকে .content এর ভেতরে
    print(response)


# এই ফাইল সরাসরি চালালে main() চলবে। অন্য ফাইল থেকে ইমপোর্ট করলে চলবে না
if __name__ == "__main__":
    main()