from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
import subprocess
import sys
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
def python_tool(code: str) -> str:
    """
    Performs written code for arithmetic expressions and returns a deterministic answer. 
    
    IMPORTANT: You MUST print the final calculated value.
    Example: 
    'import math
    def f(x):
        return math.sqrt(x)
    print(f(16))'

    Args:
        code: Valid Python code that assigns the final answer to `result`.
    """

    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],  # run this code with the same Python that's running your agent
            capture_output=True,           # collect what it prints (stdout) and its errors (stderr)
            text=True,                     # get strings back instead of bytes
            timeout=10,                    # stop after 10 seconds
        )
        print("exit code:", completed.returncode)  # 0 = it worked, anything else = it raised an error
        print("stdout:", completed.stdout)         # "4.0\n"
        print("stderr:", completed.stderr)         # traceback text if it failed, otherwise ""
    except subprocess.TimeoutExpired:
        print("timed out")

wiki_search = WikipediaQueryRun()
@tool
def wikipedia_tool(query: str) -> str:
    """Search wikipedia _______."""
    try: 
        result = wiki_search.invoke(query)
    except Exception as e:
        result = f"Wikipedia search tool keeps failing because {e}"
    return result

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

tools = [search_tool, python_tool, wikipedia_tool]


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