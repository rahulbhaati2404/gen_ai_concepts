import subprocess
import time
import gradio as gr

subprocess.Popen(["ollama", "serve"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
time.sleep(5)

from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

class AgentState(TypedDict):
    joke: str
    feedback: str
    attempt_count: int

# --- 2. INITIALIZE LOCAL LLM ---
llm = ChatOllama(model="mistral", base_url="http://localhost:11434")

# --- 3. DEFINE THE NODES (Optimized for User Input) ---

def comic_node(state: AgentState):
    """If feedback exists, rewrite the joke. Otherwise, use what exists."""
    count = state.get("attempt_count", 0) + 1
    feedback = state.get("feedback", "")

    # If there's feedback, the comedian must rewrite it.
    if feedback and "BAD" in feedback.upper():
        print(f"\n[Node: Comic] Rewriting based on feedback: {feedback}")
        prompt = (
            f"You are a stand-up comedian. The user's joke was bad. "
            f"Rewrite it to be funny about AI. User joke: '{state['joke']}'. "
            f"Critic's feedback to fix it: {feedback}"
        )
        response = llm.invoke(prompt)
        return {"joke": response.content.strip(), "attempt_count": count}

    # First time through, we just accept the user's joke and increment count.
    print(f"\n[Node: Comic] Accepting initial user joke.")
    return {"attempt_count": count}

def critic_node(state: AgentState):
    """Evaluates the current joke."""
    print(f"[Node: Critic] Judging the joke: '{state['joke']}'")
    joke = state["joke"]

    prompt = (
        f"You are a comedy critic. Evaluate this joke: '{joke}'. "
        f"If it's funny, respond *only* with 'GOOD'. "
        f"If it's bad, respond with 'BAD:' followed by one sentence of feedback."
    )

    response = llm.invoke(prompt)
    return {"feedback": response.content.strip()}

# --- 4. DEFINE THE ROUTER (The Decision Logic) ---

def should_continue(state: AgentState):
    """Decides whether to loop back to the Comic or finish."""
    feedback = state["feedback"].upper()

    # Exit condition: Critic liked it OR we tried too many times
    if "GOOD" in feedback or state["attempt_count"] >= 3:
        print("--- DECISION: EXITING GRAPH ---")
        return "end"
    else:
        print("--- DECISION: RE-ROUTING FOR IMPROVEMENT ---")
        return "continue"

# --- 5. ASSEMBLE AND COMPILE THE GRAPH ---

workflow = StateGraph(AgentState)
workflow.add_node("comic", comic_node)
workflow.add_node("critic", critic_node)
workflow.set_entry_point("comic")
workflow.add_edge("comic", "critic")
workflow.add_conditional_edges(
    "critic",
    should_continue,
    {"continue": "comic", "end": END}
)
app = workflow.compile()

def improve_my_joke(user_joke):
    """Initializes the graph with the user's joke."""
    if not user_joke:
        return "Please enter a joke!"

    initial_inputs = {
        "joke": user_joke,  # <-- The user's input is injected here
        "feedback": "",
        "attempt_count": 0
    }

    # Execute the graph
    final_state = app.invoke(initial_inputs)

    summary = f"""
### Final Report
*   **Original Joke:** {user_joke}
*   **Total Improve Cycles:** {final_state['attempt_count'] - 1}
*   **Final Verdict:** {final_state['feedback']}

### The New & Improved Joke:
> **{final_state['joke']}**
"""
    return summary

# --- 7. LAUNCH GRADIO ---

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 LangGraph Local Joke Improver")
    gr.Markdown("Submit a bad AI joke, and the Mistral agents will loop until it's funny.")

    with gr.Row():
        joke_input = gr.Textbox(
            label="Your AI Joke",
            placeholder="Why did the AI cross the road? Because it was programmed to.",
            lines=2
        )

    submit_btn = gr.Button("Improve My Joke", variant="primary")

    output_md = gr.Markdown(label="Result")

    submit_btn.click(fn=improve_my_joke, inputs=joke_input, outputs=output_md)

demo.launch(share=True)