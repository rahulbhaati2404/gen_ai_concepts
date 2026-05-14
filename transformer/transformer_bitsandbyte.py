import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


print(f"Is GPU available? {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0)}")

model_id = "unsloth/mistral-7b-v0.3-bnb-4bit" # Pre-quantized for speed

# 2. QUANTIZATION CONFIGURATION (The "Shrink" Logic)
# This tells the system how to compress the weights
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4", # Normal Float 4 (industry standard)
    bnb_4bit_compute_dtype=torch.bfloat16 # Speeds up computation
)

# 3. LOADING THE BRAIN (AutoModel)
print("Loading model into VRAM with 4-bit quantization...")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto" # Automatically decides what goes to GPU vs RAM
)

# 4. LOADING THE TRANSLATOR (AutoTokenizer)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 5. INSPECTING THE MODEL STRUCTURE
print("\n--- Model Architecture ---")
print(f"Model Memory Footprint: {model.get_memory_footprint() / 1e6:.2f} MB")
# This prints the first few layers so you can see the 'Attention' blocks
print(list(model.children())[0])

# 6. INFERENCE (The Thought Process)
text = "The future of AI agents is"
inputs = tokenizer(text, return_tensors="pt").to("cuda")

# Generate
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30)

print("\n--- AI Generation ---")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))