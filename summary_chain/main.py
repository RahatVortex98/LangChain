# ============================================================
# What does this file do? (super simple)
# ------------------------------------------------------------
# Give the AI a long text and it tells you a short summary.
# It is built in three steps, like a factory line:
#   step 1  prompt (PromptTemplate)  = a question form with a blank space
#   step 2  llm (Gemini)             = the AI that reads the form and answers
#   step 3  parser (StrOutputParser) = turns the answer into plain text
# Joining the three steps with the | sign makes one chain.
# ============================================================

# Reads the API key from the .env file
from dotenv import load_dotenv

# PromptTemplate = a class that makes a prompt with blank spaces to fill in
from langchain_core.prompts import PromptTemplate

# init_chat_model = builds an AI model from any company in one line
# (the instructor uses ChatOpenAI / ChatOllama; I use this instead)
from langchain.chat_models import init_chat_model

# Turns the model's reply into plain text
from langchain_core.output_parsers import StrOutputParser

# Reads .env so GOOGLE_API_KEY is available to the program.
# Run it before building the model.
load_dotenv()


def main():
    print("Hello from langchain-course!")

    # The text we want the AI to read. Three quotes (""") let us write many lines.
    # Replace this with any text of your own.
    information = """
   Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal.

In 2002, Musk became an American citizen and founded SpaceX, a space technology company, also becoming its CEO and chief engineer. Musk joined Tesla as an angel investor in 2004 and became its CEO and product architect in 2008. In 2015, Musk co-founded OpenAI to advance artificial intelligence (AI) research, but later left; his growing discontent with the organization's direction and leadership in the 2020s AI boom led him to establish xAI, which became a subsidiary of SpaceX in 2026. In 2022, he acquired a social media company, Twitter, and made significant changes, including re-establishing it as X Corp. and rebranding its social networking service as X in 2023. His other businesses include Neuralink, a neurotechnology company that he co-founded in 2016, and the Boring Company, a tunneling company that he founded in 2017. In November 2025, Tesla approved a pay package worth $1 trillion for Musk, which he is to receive over 10 years if certain milestones are met, such as achieving a market capitalization of $8.5 trillion. Musk became the first US-dollar trillionaire upon the initial public offering of SpaceX in June 2026, though a SpaceX stock collapse brought him under the threshold by the next month.

Musk was the largest donor in the 2024 United States presidential election, in which he supported Republican nominee Donald Trump. After Trump's inauguration in January 2025, Musk served as a Senior Advisor to President Trump and the de facto head of the Department of Government Efficiency (DOGE). Musk left the Trump administration in May 2025 and returned to managing his companies; shortly thereafter he had a public feud with Trump. Musk also became the largest political donor in American history when he supported Republican nominees in the 2026 midterm elections.

Musk is a supporter of global far-right politics, figures, and political parties. His political activities, statements and views have made him a polarizing figure. He has been criticized for making unscientific, false and misleading statements, promoting conspiracy theories, and affirming antisemitic, white nationalist and transphobic comments. His acquisition of Twitter was controversial because, following his pledge to decrease censorship, there was an increase in hate speech and misinformation on the service. His role in the second Trump administration attracted public backlash, particularly in response to DOGE and its cuts to the US Agency for International Development (USAID), which epidemiological modeling estimated had led to hundreds of thousands of deaths.
    """

    # The words of the prompt. {information} is the blank space;
    # when we run the chain, the text above goes in there.
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    # Build the template. input_variables tells it which blanks exist.
    # Newer LangChain finds {information} by itself, so this line is optional.
    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    # Build the AI model. temperature=0 means less randomness,
    # so the answer is almost the same every time.
    # (This Gemini model ignores it and prints a warning.)
    llm = init_chat_model("google_genai:gemini-3.5-flash-lite",temperature=0)

    # The chain: first fill the blank in the template, then send it to the model,
    # then turn the reply into plain text.
    # The output on the left of | becomes the input on the right.
    chain = summary_prompt_template | llm | StrOutputParser()

    # Run the chain. The dictionary key "information" must match the {information} blank.
    response = chain.invoke(input={"information": information})

    # With StrOutputParser the answer is already plain text, so we can just print it
    print(response)


# Runs main() only when you run this file directly,
# not when another file imports it.
if __name__ == "__main__":
    main()
