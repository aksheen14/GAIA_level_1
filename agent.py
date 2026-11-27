from typing import Annotated, TypedDict, Literal
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
import operator
#from dotenv import load_dotenv
#import os
#load_dotenv()  
#HF_TOKEN = os.getenv("HF_TOKEN")


# --- 1. Agent State ---
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# --- 2. Tools ---

search = DuckDuckGoSearchRun()
@tool
def search_tool(query: str) -> str:
    """Search the web using DuckDuckGo for up-to-date information."""
    try: 
        result = search.invoke(query)
    except Exception as e:
        result = f"DuckDuckGO search tool keeps failing because {e}"
    return result

@tool
def calculator_tool(
    a: float, 
    b: float, 
    operation: Literal["add", "subtract", "multiply", "divide", "power", "modulo"]
    ) -> float | str:
    """
    Performs basic arithmetic operations on two numbers.
    
    Args:
        a: The first number.
        b: The second number.
        operation: The operation to perform. Must be one of: 
                   'add', 'subtract', 'multiply', 'divide', 'power', 'modulo'.
    """
    operations = {
        "add": operator.add,
        "subtract": operator.sub,
        "multiply": operator.mul,
        "divide": operator.truediv,
        "power": operator.pow,
        "modulo": operator.mod,
    }
    operation = operation.strip().lower()

    if operation not in operations:
        return f"Error: Unsupported operation '{operation}'. Choose from {list(operations.keys())}."
    
    if operation in ("divide", "modulo") and b == 0:
        return "Error: Division by zero is undefined."

    try:
        return operations[operation](a, b)
    except Exception as e:
        return f"Calculation error: {str(e)}"

# @tool
# def wikipedia_tool(query: str) -> str:
#     """Search wikipedia _______."""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"DuckDuckGO search tool keeps failing because {e}"
#     return result

# @tool
# def fetch_a_web_page_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

# @tool
# def download_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

# @tool
# def vision_model_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

# @tool
# def speech_to_text_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result


# @tool
# def youtube_transcription_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

tools = [search_tool, calculator_tool]


# --- 3. LLM Setup ---
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",  # example model
    task="text-generation",
)
chat = ChatHuggingFace(llm=llm, verbose=True)
chat_with_tools = chat.bind_tools(tools)


# --- 4. Nodes ---
def assistant(state: AgentState):
    sys_msg = SystemMessage(
        content=(
            "You are a helpful assistant. Use the provided tools when needed, "
            "and return a concise, direct final answer."
        )
    )
    response = chat_with_tools.invoke([sys_msg] + state["messages"])
    return {"messages": [response]}



# --- 5. Avon Class (imported by app.py) ---
class Avon:
    def __init__(self):
        builder = StateGraph(AgentState)

        builder.add_node("assistant", assistant)
        builder.add_node("tools", ToolNode(tools))

        builder.add_edge(START, "assistant")
        builder.add_conditional_edges("assistant", tools_condition)
        builder.add_edge("tools", "assistant")

        self.graph = builder.compile()
        print("Avon initialized.")

    def __call__(self, question: str) -> str:
        print(f"Avon has received question (first 50 chars): {question[:50]}...")
        initial_state = {"messages": [HumanMessage(content=question)]}
        result = self.graph.invoke(initial_state)
        final_answer = result["messages"][-1].content

        print(f"Avon is returning an answer: {final_answer}")
        return final_answer