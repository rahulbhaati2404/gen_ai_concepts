import subprocess
import time
import time
import subprocess
import autogen
import gradio as gr

# Start server and redirect logs to a file
subprocess.Popen(["ollama", "serve"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
time.sleep(5)



# Define the config for our local Mistral model
config_list = [
    {
        "model": "mistral",
        "base_url": "http://localhost:11434/v1", # Local Ollama endpoint
        "api_key": "ollama",                    # Placeholder key
    }
]

llm_config = {
    "config_list": config_list,
    "temperature": 0.1, # Keep it low for coding accuracy
}


strategist = autogen.AssistantAgent(
    name="Data_Strategist",
    llm_config=llm_config,
    system_message="""You are a senior data scientist.
    Plan the steps needed to solve a data problem.
    Do not write code yourself. Suggest libraries and logic."""
)

# 2. The Engineer: Focuses on the "Code"
engineer = autogen.AssistantAgent(
    name="Python_Engineer",
    llm_config=llm_config,
    system_message="""You are a Python Expert.
    Based on the Strategist's plan, write code blocks.
    Wrap your code in python markdown blocks.
    If you get an error from the proxy, debug it and provide a fix."""
)

# 3. The Proxy: The "Hands" that run the code
user_proxy = autogen.UserProxyAgent(
    name="User_Proxy",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=5,
    code_execution_config={"work_dir": "coding", "use_docker": False},
)

def run_autogen_task(user_mission):
    # This function captures the conversation logs to show in the UI
    # We clear the 'coding' directory to start fresh
    import os, shutil
    if os.path.exists("coding"):
        shutil.rmtree("coding")
    os.makedirs("coding")

    # Initiate the chat
    chat_history = user_proxy.initiate_chat(
        strategist,
        message=user_mission,
        clear_history=True
    )

    # Return the summary of the conversation to the Gradio UI
    return chat_history.summary

# Create the Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 AutoGen + Ollama Local Lab")
    gr.Markdown("Type a task below (e.g., 'Analyze the current weather trends' or 'Write a snake game in Python').")

    with gr.Row():
        with gr.Column():
            mission_input = gr.Textbox(label="Enter Mission", placeholder="What should the agents do?")
            run_btn = gr.Button("Launch Agents", variant="primary")

        with gr.Column():
            output_text = gr.Textbox(label="Agent Summary Output")

    run_btn.click(fn=run_autogen_task, inputs=mission_input, outputs=output_text)

demo.launch(share=True, debug=True)