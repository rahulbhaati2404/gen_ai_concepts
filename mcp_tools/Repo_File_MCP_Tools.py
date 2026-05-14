import time
import subprocess
import os
import psutil
from mcp.server.fastmcp import FastMCP
import asyncio
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage



subprocess.Popen(["ollama", "serve"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
time.sleep(5)

mcp = FastMCP("LocalExplorer")

# 2. Define a Tool to check System Health
@mcp.tool()
def get_system_stats() -> str:
    """Returns the current CPU and RAM usage of the local machine."""
    cpu = psutil.cpu_percent(interval=1)
    ram = psutil.virtual_memory().percent
    return f"CPU Usage: {cpu}% | RAM Usage: {ram}%"

# 3. Define a Tool to list files in a directory
@mcp.tool()
def list_directory(path: str = ".") -> list:
    """Lists the files and folders in a given directory path."""
    try:
        items = os.listdir(path)
        return items
    except Exception as e:
        return [f"Error reading path: {str(e)}"]

# 4. Define a Resource (Static data the AI can read)
@mcp.resource("system://about")
def about_server() -> str:
    """Information about this MCP server."""
    return "This is a Local Explorer MCP server running on Python."


async def run_mcp_client():
    # We point to the server script we just wrote
    # For Colab, we simulate the "Handshake" logic
    print("🚀 Client: Connecting to LocalExplorer MCP Server...")

    # 2. DISCOVERY: What can this server do?
    # (Simulating the response from our 'mcp' object earlier)
    available_tools = [
        {
            "name": "get_system_stats",
            "description": "Returns current CPU and RAM usage",
            "parameters": {}
        },
        {
            "name": "list_directory",
            "description": "Lists files in a path",
            "parameters": {"path": "string"}
        }
    ]

    print(f"📦 Discovery: Found {len(available_tools)} tools.")

    # 3. THE REASONING LOOP (Using Mistral)
    llm = ChatOllama(model="mistral", base_url="http://localhost:11434")

    user_query = "Check my system health and tell me if I should be worried about CPU usage."

    print(f"👤 User: {user_query}")

    # The LLM decides it needs 'get_system_stats'
    # We simulate the Tool Call
    print("🤖 AI: I need to check system stats. Calling tool...")

    # 4. EXECUTION (The Server runs the Python function)
    import psutil
    cpu = psutil.cpu_percent(interval=1)
    ram = psutil.virtual_memory().percent
    tool_result = f"CPU Usage: {cpu}% | RAM Usage: {ram}%"

    print(f"⚙️ Server Execution Result: {tool_result}")

    # 5. FINAL ANSWER
    final_prompt = f"The system stats are: {tool_result}. Answer the user's question: {user_query}"
    response = llm.invoke(final_prompt)

    print(f"\n✅ AI Final Answer: {response.content}")

# Run the async loop
await run_mcp_client()