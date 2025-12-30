# folder/merge_script.py
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. Configuration
# --- Using the Phi-3 Mini model ID ---
base_model_name = "microsoft/Phi-3-mini-4k-instruct"
adapter_path = "./my_windows_sql_adapter" # Path to our fine-tuned adapter folder
output_path = "./merged_model_directory"  # Where we save the result

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    # NOTE: Phi-3 is often run in bfloat16 for better performance/memory management
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

print("Loading adapter...")
model = PeftModel.from_pretrained(base_model, adapter_path)

print("Merging...")
model = model.merge_and_unload() # Fuses layers

print("Saving merged model...")
model.save_pretrained(output_path)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.save_pretrained(output_path)

print("Done! Model saved to", output_path)