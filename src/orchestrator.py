
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.graph import (
    StateGraph,
    START,
    END,
    MessagesState
)

from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

# Import all four registered tools.
from src.agent_tools import fde_tools


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

# Get the directory containing this file.
script_dir = Path(__file__).resolve().parent

# Get the main project directory.
project_root = script_dir.parent

# Load environment variables from .env.
load_dotenv(project_root / ".env")

# Read Groq API key.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Read model name.
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

# Stop execution if API key is missing.
if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in .env")


# ==========================================
# 2. LOAD SYSTEM PROMPT
# ==========================================

prompt_path = (
    project_root
    / "src"
    / "prompts"
    / "system_prompt.txt"
)

# Check whether the prompt file exists.
if not prompt_path.exists():
    raise FileNotFoundError(
        f"System prompt not found: {prompt_path}"
    )

# Read the complete system prompt.
SYSTEM_PROMPT = prompt_path.read_text(
    encoding="utf-8"
)


# ==========================================
# 3. INITIALIZE GROQ LLM
# ==========================================

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0,
    max_tokens=4096,
    max_retries=2,
    timeout=60
)

# Bind registered tools to the LLM.
llm_with_tools = llm.bind_tools(fde_tools)

print("Groq LLM initialized successfully.")


# ==========================================
# 4. DEFINE AGENT NODE
# ==========================================

def agent_node(state: MessagesState):

    print("\n--- AGENT NODE EXECUTED ---")

    # Add system instructions before conversation messages.
    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ] + state["messages"]

    # Invoke the LLM.
    # The LLM can generate an answer or request a tool.
    response = llm_with_tools.invoke(messages)

    # Display requested tool calls.
    print("\nTool calls:", response.tool_calls)

    # Display normal text response if available.
    if response.content:
        print("\nAgent response:", response.content)

    # Return the LLM response to LangGraph.
    return {
        "messages": [response]
    }


# ==========================================
# 5. CREATE LANGGRAPH WORKFLOW
# ==========================================

workflow = StateGraph(MessagesState)


# ==========================================
# 6. ADD GRAPH NODES
# ==========================================

# Agent node handles reasoning and tool selection.
workflow.add_node(
    "agent",
    agent_node
)

# ToolNode executes the requested Python tools.
workflow.add_node(
    "tools",
    ToolNode(fde_tools)
)


# ==========================================
# 7. DEFINE GRAPH EDGES
# ==========================================

# Start execution at the agent node.
workflow.add_edge(
    START,
    "agent"
)

# Route execution based on the LLM response.
workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)

# Return tool results to the agent.
workflow.add_edge(
    "tools",
    "agent"
)


# ==========================================
# 8. COMPILE LANGGRAPH AGENT
# ==========================================

# Create in-memory conversation checkpoint storage.
memory = MemorySaver()

# Compile the workflow.
fde_agent = workflow.compile(
    checkpointer=memory
)

print("LangGraph agent compiled successfully.")


# ==========================================
# 9. HELPER FUNCTION FOR AGENT EXECUTION
# ==========================================

def execute_agent(
    user_query: str,
    thread_id: str | None = None
):
    """
    Execute the LangGraph agent.

    user_query:
        Question entered by the user.

    thread_id:
        Unique conversation ID.
        Reuse the same ID to continue a conversation.
        Use a different ID for a separate conversation.
    """

    # Validate user input.
    if not user_query or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    # Generate a new thread ID if one is not supplied.
    if not thread_id:
        thread_id = str(uuid4())

    # Configure conversation memory.
    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 20
    }

    # Invoke the compiled LangGraph agent.
    response = fde_agent.invoke(
        {
            "messages": [
                HumanMessage(content=user_query.strip())
            ]
        },
        config=config
    )

    # Get the final message.
    final_message = response["messages"][-1]

    return {
        "response": final_message.content,
        "thread_id": thread_id
    }


# ==========================================
# 10. TERMINAL CHAT INTERFACE
# ==========================================

def run_agent():

    print("\n======================================")
    print("COLD CHAIN LOGISTICS AI AGENT")
    print("======================================")

    # Display registered tools.
    print("\nAvailable tools:")

    for agent_tool in fde_tools:
        print(f"- {agent_tool.name}")

    print("\nType 'exit' to stop the agent.")
    print("Enter your query across multiple lines.")
    print("Press Enter twice to submit your query.")

    # Create one thread for this terminal session.
    terminal_thread_id = str(uuid4())

    while True:

        print("\nYou (multiline input):")

        query_lines = []

        # Collect multiline user input.
        while True:

            try:
                line = input()

            except EOFError:
                print("\nInput interrupted.")
                return

            # Empty line submits the query.
            if not line.strip():

                if query_lines:
                    break

                continue

            query_lines.append(line)

        # Combine all input lines.
        user_query = "\n".join(query_lines).strip()

        if not user_query:
            continue

        # Exit condition.
        if user_query.lower() in ["exit", "quit"]:

            print("Agent session ended.")
            break

        try:

            # Execute the agent using the terminal session ID.
            result = execute_agent(
                user_query=user_query,
                thread_id=terminal_thread_id
            )

            print("\n========== AI AGENT RESPONSE ==========\n")

            print(result["response"])

            print("\n=======================================\n")

        except Exception as e:

            print(
                f"\nAgent Execution Error: {str(e)}"
            )


# ==========================================
# 11. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    run_agent()
