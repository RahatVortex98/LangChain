# ============================================================
# What does this file do? (super simple)
# ------------------------------------------------------------
# Same shopping robot as before, but now there is NO function calling.
# Everything is plain TEXT.
#   1. We write one big prompt that explains the tools and a format:
#        Thought -> Action -> Action Input -> Observation -> ... -> Final Answer
#   2. The model writes text in that format. It asks for a tool by WRITING its name.
#   3. Our code READS that text (with regex), runs the real tool,
#      and writes the result back as "Observation: ...".
#   4. We call the model again. Repeat until it writes "Final Answer:".
# The prompt is the SCRIPT. The code is the ACTOR that follows the script.
#
# Credit: based on the instructor's code from the course. Changed only
# the model (Gemini instead of Ollama) and the data (our catalog), plus comments.
# Status: NOT yet run end to end.
# ============================================================

# re = regex, a tool to find patterns inside text (we use it to read the model's text)
import re

# inspect = lets us look at a function's name, inputs and docstring
import inspect

# Reads secret keys (API keys) from the .env file
from dotenv import load_dotenv

# Load the keys first
load_dotenv()

# --- OUR MODEL (changed): Gemini through LangChain instead of Ollama ---
from langchain.chat_models import init_chat_model

# --- INSTRUCTOR'S ORIGINAL MODEL (kept here as a comment, to switch back later) ---
# import ollama
# MODEL = "qwen3:1.7b"

# @traceable = lets LangSmith record every step
from langsmith import traceable

# Safety limit: at most 10 rounds
MAX_ITERATIONS = 10

# Our model name
MODEL = "google_genai:gemini-3.5-flash-lite"

# Build the model once
llm = init_chat_model(MODEL)


# --- Tools (our catalog) ---
# Note: these are plain functions now. No @tool sticker, because there is no function calling.
# @traceable(run_type="tool") only tells LangSmith "this is a tool".

@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Get price of the product from the catalog"""
    # Shows on screen when this tool runs
    print(f"    >> Executing get_product_price(product='{product}')")
    # Our tiny shop catalog
    prices = {"laptop": 1299.99, "headphone": 872.96, "mobile": 696.69}
    # If the product is unknown, give 0
    return prices.get(product, 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply discount_tier to a price and return a final price
    Available tier:gold,bronze,silver"""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    # IMPORTANT: the price arrives as TEXT (we split it from a text line),
    # so we turn it into a number first
    price = float(price)
    # tier -> discount percent
    discount_percentages = {"bronze": 5, "silver": 10, "gold": 15}
    # Unknown tier means 0% discount
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# Lookup table: tool name (text) -> real function.
# The model writes only a NAME, so we use this table to find the real function.
tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}

# Instructor's note: there are no JSON schemas anymore.
# The tools live INSIDE the prompt as plain text.
# We build that text from the functions themselves, using inspect.


def get_tool_descriptions(tools_dict):
    # One line of text per tool will be collected here
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        # @traceable wraps the function in another one.
        # __wrapped__ gives back the ORIGINAL function, so we see its real inputs
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        # The inputs as text, e.g. (product: str) -> float
        signature = inspect.signature(original_function)
        # The docstring text, or empty text if there is none
        docstring = inspect.getdoc(tool_function) or ""
        # One line per tool: name + inputs + description
        descriptions.append(f"{tool_name}{signature} - {docstring}")
    # Join all lines into one text, one tool per line
    return "\n".join(descriptions)


# Text for the {tools} blank of the prompt
tool_descriptions = get_tool_descriptions(tools)
# Text for the {tool_names} blank: "get_product_price, apply_discount"
tool_names = ", ".join(tools.keys())

# The big ReAct prompt. It starts with f so {tool_descriptions} and {tool_names} are filled now.
# {{question}} has double brackets so it stays as {question} for later.
react_prompt = f"""
STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""


# Ask the model, and record it in LangSmith as an "llm" step.
# stop=["\nObservation"] means: "stop writing before you write Observation".
# Why? The model must NOT invent a tool result. We will put the real one in.
@traceable(name="Gemini Chat", run_type="llm")
def llm_chat_traced(prompt):
    return llm.invoke(prompt, stop=["\nObservation"])

# --- INSTRUCTOR'S ORIGINAL (Ollama) version of the function above ---
# @traceable(name="Ollama Chat", run_type="llm")
# def ollama_chat_traced(model, messages, options):
#     return ollama.chat(model=model, messages=messages, options=options)


# --- Agent Loop ---

@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    print(f"Question: {question}")
    print("=" * 60)

    # Put the question into the {question} blank. This is the starting prompt.
    prompt = react_prompt.format(question=question)

    # The scratchpad is the memory. It starts empty and GROWS every round.
    # (It replaces the messages list we used with function calling.)
    scratchpad = ""

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        # Everything the model sees this round: the prompt + all the history so far
        full_prompt = prompt + scratchpad

        # STEP 1: ask the model
        response = llm_chat_traced(full_prompt)

        # The model's reply as plain text
        output = response.text
        print(f"LLM Output:\n{output}")

        # STEP 2: did the model write "Final Answer:"? Then we are done.
        print(f"  [Parsing] Looking for Final Answer in LLM output...")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            # group(1) = the text after "Final Answer:"
            final_answer = final_answer_match.group(1).strip()
            print(f"  [Parsed] Final Answer: {final_answer}")
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer

        # STEP 3: no final answer yet, so find which tool it wants.
        # This is fragile: if the model does not follow the format, the pattern finds nothing.
        print(f"  [Parsing] Looking for Action and Action Input in LLM output...")

        # Find the line "Action: something" and the line "Action Input: something"
        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        # If either line is missing, we cannot continue
        if not action_match or not action_input_match:
            print(
                "  [Parsing] ERROR: Could not parse Action/Action Input from LLM output"
            )
            break

        # The tool name and its inputs, as text
        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        print(f"  [Tool Selected] {tool_name} with args: {tool_input_raw}")

        # Split "1299.99, gold" into ["1299.99", "gold"].
        # If the model writes key=value (price=1299.99), keep only the value after "=".
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        # STEP 4: run the real tool
        print(f"  [Tool Executing] {tool_name}({args})...")
        if tool_name not in tools:
            # Unknown tool: do not crash. Tell the model, so it can fix itself
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            # *args spreads the list into separate inputs. The result becomes text.
            observation = str(tools[tool_name](*args))

        print(f"  [Tool Result] {observation}")

        # STEP 5: remember. Add what the model wrote + the real result to the scratchpad.
        # Then the loop starts again and the model sees the whole story.
        scratchpad += f"{output}\nObservation: {observation}\nThought:"

    # We only get here if all rounds were used, or parsing failed
    print("ERROR: Max iterations reached without a final answer")
    return None


# Runs only when you run this file directly
if __name__ == "__main__":
    # (Leftover name from the instructor's earlier lesson, kept as it was)
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    # Our question, with the tier included
    result = run_agent("what is the price of laptop in gold tier?")
