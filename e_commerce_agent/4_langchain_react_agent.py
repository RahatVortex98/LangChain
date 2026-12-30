# ============================================================
# ReAct agent, the LangChain way (classic package)
# ReAct prompt        = the snippet, pasted below as text
# create_react_agent  = fills the 4 blanks and reads Thought/Action text
# AgentExecutor       = the loop: model -> tool -> Observation -> repeat
# verbose=True prints every Thought / Action / Observation
# ============================================================

# Load secret keys from the .env file
from dotenv import load_dotenv
load_dotenv()

# Build the Gemini model in one line
from langchain.chat_models import init_chat_model

# @tool turns a normal function into a tool the agent can use
from langchain.tools import tool

# The old (classic) parts. In LangChain 1.x they live in langchain_classic
# PromptTemplate = a text with {blanks} that LangChain fills in
from langchain_core.prompts import PromptTemplate
from langchain_classic.agents import AgentExecutor, create_react_agent


# Tool 1: find the price of a product
@tool
def get_product_price(product: str) -> str:
    """Look up the price of a product. Input is the product name, like: laptop"""
    prices = {"laptop": 1299.99, "headphone": 872.96, "mobile": 696.69}
    # Unknown product gives 0. Tools return text.
    return str(prices.get(product.strip(), 0))


# Tool 2: apply a discount.
# ReAct sends ONE text to a tool, so this takes one text like "1299.99, gold"
# and splits it inside the function.
@tool
def apply_discount(price_and_tier: str) -> str:
    """Apply a discount tier to a price. Input is ONE text like: 1299.99, gold
    Tiers: bronze, silver, gold"""
    # "1299.99, gold" -> price_text="1299.99", tier="gold"
    price_text, tier = [x.strip() for x in price_and_tier.split(",")]
    discount_percentages = {"bronze": 5, "silver": 10, "gold": 15}
    # Unknown tier means 0% discount
    discount = discount_percentages.get(tier, 0)
    return str(round(float(price_text) * (1 - discount / 100), 2))


tools = [get_product_price, apply_discount]

# The model
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

# The ReAct snippet, pasted here instead of downloaded.
# The 4 blanks: {tools} {tool_names} {input} {agent_scratchpad}
react_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(react_template)

# Model + tools + prompt = the agent
agent = create_react_agent(llm, tools, prompt)

# The loop runner
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,                # show Thought / Action / Observation
    max_iterations=10,           # safety limit
    handle_parsing_errors=True,  # if the model breaks the format, let it retry
)

if __name__ == "__main__":
    result = executor.invoke({"input": "what is the price of laptop in gold tier?"})
    print("\nFinal Answer:", result["output"])