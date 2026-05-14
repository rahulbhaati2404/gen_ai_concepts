
import time
import subprocess

subprocess.Popen(["ollama", "serve"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
time.sleep(5)

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List
import gradio as gr

# --- 1. DEFINE THE DATA SCHEMA (The "Rules") ---
# We use Pydantic to tell the AI exactly what we want.
class TechnicalProfile(BaseModel):
    name: str = Field(description="The full name of the person")
    programming_languages: List[str] = Field(description="A list of programming languages mentioned")
    years_of_experience: int = Field(description="Total years of professional experience as an integer")
    current_role: str = Field(description="The person's current job title or 'Student' if applicable")

# --- 2. INITIALIZE THE PARSER & PROMPT ---
# The JsonOutputParser will automatically inject formatting instructions into the prompt.
parser = JsonOutputParser(pydantic_object=TechnicalProfile)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert HR Data Extractor. Extract information from the text accurately."),
    ("user", "Extract data from the following text:\n\n{text}\n\n{format_instructions}")
]).partial(format_instructions=parser.get_format_instructions())

# --- 3. INITIALIZE LOCAL LLM (Mistral) ---
llm = ChatOllama(model="mistral", base_url="http://localhost:11434", temperature=0)

# --- 4. THE LCEL CHAIN (The Pipe Syntax) ---
# This is the heart of LangChain!
# Input -> Prompt -> LLM -> Parser
chain = prompt | llm | parser


def extract_data(input_text):
    try:
        # Run the chain
        result = chain.invoke({"text": input_text})
        return result
    except Exception as e:
        return f"Error: {str(e)}. The model might have failed to generate valid JSON."

demo = gr.Interface(
    fn=extract_data,
    inputs=gr.Textbox(lines=10, label="Paste Resume/Bio Text Here", placeholder="Example: Hi, I'm Alex. I've been a Java dev for 5 years and currently work as a Senior Engineer..."),
    outputs=gr.JSON(label="Structured JSON Data"),
    title="🚀 LangChain Structured Data Extractor",
    description="This project uses LCEL and Pydantic to turn messy text into validated JSON using local Mistral."
)

demo.launch(share=True)
