# ============================================================
# What does this file do? (super simple)
# ------------------------------------------------------------
# A shopping robot that answers: "price of a laptop in gold tier?"
# The robot has two tools (like two helpers):
#   helper 1 = get_product_price -> looks up the price
#   helper 2 = apply_discount    -> takes a discount off a price
# The robot cannot run the helpers itself. It only ASKS for them.
# Our code runs the helper and tells the robot the result.
# This asking -> running -> telling cycle is the "agent loop".
#
# Our example, round by round:
#   Round 1: robot asks get_product_price("laptop")  -> 1299.99
#   Round 2: robot asks apply_discount(1299.99,"gold") -> 1104.99
#   Round 3: robot asks for nothing -> that is the final answer
# ============================================================

# Message types. Think of them as different envelopes:
#   SystemMessage = rules for the robot ("you are a shopping assistant")
#   HumanMessage  = the customer's question
#   ToolMessage   = the answer that comes back from a helper (tool)
from langchain_core.messages import HumanMessage,SystemMessage,ToolMessage

# Builds an AI model (Gemini) in one line
from langchain.chat_models import init_chat_model

# @tool = a sticker that turns a normal function into a helper the robot can ask for
from langchain.tools import tool

# @traceable = lets LangSmith record every step so we can look at it later
from langsmith import traceable

# Reads secret keys (API keys) from the .env file
from dotenv import load_dotenv


# Load the keys first, or the model cannot find its key
load_dotenv()

# Safety limit: the loop can run at most 10 rounds.
# Without it, a confused robot could loop forever and cost money.
MAX_ITERATIONS =10

# The model name. (Not used below, the name is typed again in init_chat_model)
MODEL ="gemini-3.5-flash-lite"

#Tools calling

# ---------------- HELPER 1: find the price ----------------
@tool

def get_product_price(product:str)->float:
    # Careful: the text below (docstring) is read by the robot.
    # It is how the robot learns what this helper is for. Do not delete it.

    """Get price of the product from the catalog
    
       """
    # Shows on screen when this helper runs, so we can follow along
    print(f"Executing the get_product_price(product='{product}')")

    # Our tiny shop catalog: product name -> price
    prices={'laptop':1299.99,'headphone':872.96,'mobile':696.69}

    # .get(name, 0) = find the price; if the product is not in the shop, give 0
    return prices.get(product,0)


# ---------------- HELPER 2: take a discount off ----------------
@tool
def apply_discount(price:float,discount_tier:str)->float:
    # The robot reads this docstring too, so it knows the tier names
    """Apply discount_tier to a price and return a final price
    Available tier:gold,bronze,silver
    """
    # Shows on screen when this helper runs
    print(f"executing apply_discount(price='{price},discount_tier='{discount_tier}')")

    # Table of tier -> discount percent
    discount_percentages ={'bronze':5,'silver':10,'gold':15}

    # discount_tier is the key we search with, e.g. "gold" -> 15.
    # If the tier is unknown, we use 0 (no discount)
    discount = discount_percentages.get(discount_tier,0)

    # Example: 1299.99 * (1 - 15/100) = 1299.99 * 0.85 = 1104.99
    # round(..., 2) keeps 2 digits after the dot
    return round(price*(1-discount/100),2)


#Agent loops

# @traceable records this whole function as one tree in LangSmith
@traceable(name="LangChain Agent loop")
def run_agent(question:str):
    # Put both helpers in a list
    tools =[get_product_price,apply_discount]

    # A lookup table: helper name -> the real helper.
    # The robot gives us only a NAME (text). We use this table to find the real function.
    tools_dict ={t.name: t for t in tools}

    # Build the robot's brain (Gemini)
    llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

    # bind_tools = give the robot the "menu" of helpers.
    # It returns a NEW brain that knows the tools, so we save it in a new name
    llm_with_tools =llm.bind_tools(tools)

    # Show the question and a line of = signs to keep the screen neat
    print(f"Question:{question}")
    print("="*60)

    # The conversation so far. It is a list and it grows every round.
    # The robot has no memory of its own, so we send the whole list each time
    messages =[
        # Rules for the robot. Strings in () with no comma glue into ONE long text
        # (some spaces are missing at the line ends, but it still works)
        SystemMessage(
               content=(
                   "You are a helpful shopping assistant."
                   "You have access to a product catalog tool"
                   "and a discount tool"
                   "STRICT RULES - you must follow these exactly"
                   # Rule 1: never guess a price, always use the price helper
                   "1.Never guess or assume any product price."
                   "You Must call get_product_price first to get the real price"
                   # Rule 2: discount only AFTER we know the real price
                   "2. Only call apply_discount AFTER you have received"
                   "a price from get_product_price.Pass the exact price"
                   "return bt get_product_price-do not pass a made-up number"
                   # Rule 3: robot must not do the maths itself
                   "3. Never calculate discounts yourself using math."
                   "Always use the apply_discount tool"
                   # Rule 4: if no tier was given, ask the customer
                   "4. if the user does not specify a discount tier"
                   "ask them which tier ro use -do not assume one."
                   
               )
           ),
           # The customer's question goes in as the second message
           HumanMessage(
               content=question
           ),
   ]

#Agent Loop

    # Repeat up to 10 times. range(1, 11) gives 1,2,3,...,10
    for iteration in range(1,MAX_ITERATIONS+1):

        # STEP 1: ask the robot. We send the whole conversation list
        ai_message =llm_with_tools.invoke(messages)

        # The list of helpers the robot asked for. Empty list = it asked for none
        tool_calls =ai_message.tool_calls

        # STEP 2: robot asked for nothing -> this is the final answer. Stop here
        if not tool_calls:
            print(f"Final Answer:{ai_message.content}")
            return ai_message.content

        # The robot may ask for several helpers at once.
        # We handle only the first one each round, [0] means "first item"
        #process only the first tool call 
        tool_call=tool_calls[0]

        # A tool request is a dictionary. We pull out 3 things with .get:
        tool_name = tool_call.get("name")        # which helper, e.g. "get_product_price"
        tool_args = tool_call.get("args", {})    # its inputs, e.g. {"product": "laptop"}
        tool_call_id = tool_call.get("id")       # a tag so the answer matches this request

        # Show which helper the robot picked
        print(f"[Tool Selected]{tool_name}with args:{tool_args}")

        # STEP 3: find the real helper by its name
        tool_to_use = tools_dict.get(tool_name)

        # If the robot asked for a helper that does not exist, stop with an error
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}'not found")

        # Run the helper with the inputs the robot gave. .invoke means "run it"
        observation=tool_to_use.invoke(tool_args)

        # Show what the helper returned
        print(f"[Tool Result]{observation}")

        # STEP 4: add two things to the conversation, then the loop starts again
        # (a) what the robot asked for
        messages.append(ai_message)
        # (b) the helper's result, tagged with the same id.
        #     str(...) turns the number into text, because message content must be text
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    # We only get here if all 10 rounds were used and no final answer came
    print("ERROR: Max iterations reached without final answer")
    return None







# Runs only when you run this file directly (not when another file imports it)
if __name__ == "__main__":
    print("hello langchain (.bind_tools)")

    # Start the agent with our question and keep what it returns
    result=run_agent("what is the price of laptop in gold tier?")
