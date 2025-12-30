"""
This file contains LoRA Adapters, which act as a small "add-on" or specialized "expert layer" for the base model. 
Instead of saving a massive new version of the entire model, it stores only the tiny mathematical changes (the weights) needed to master SQL tasks.
In short, this capables the original model to turn it into a specialized SQL Expert without needing extra disk space or memory
"""
import torch
import os
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

# Setting the number of threads for optimal performance
os.environ["OMP_NUM_THREADS"] = "4"

# --- 1. Configuration ---
# The smallest efficient model
model_name = "microsoft/Phi-3-mini-4k-instruct" 
# Folder to save the small LoRA adapter files
output_adapter_path = "./my_windows_sql_adapter" 

# --- 2. Quantization Config (For low VRAM) ---
bnb_config = BitsAndBytesConfig(
    # Essential for QLoRA
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    # Use bfloat16 for better memory and performance with newer GPUs/Phi-3
    bnb_4bit_compute_dtype=torch.bfloat16 
)

# --- 3. Loading Model and Tokenizer ---
print("Loading model and tokenizer...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure you have successfully run the download script and all dependencies are installed.")
    exit()

tokenizer = AutoTokenizer.from_pretrained(model_name)
# Phi-3 requires specific padding setup
tokenizer.pad_token = tokenizer.eos_token 
tokenizer.padding_side = "right"

# --- 4. Preparing for LoRA Training ---
print("Preparing model for training...")
model = prepare_model_for_kbit_training(model)

# LoRA configuration (r=16, alpha=32 is a standard balance)
lora_config = LoraConfig(
    r=16, 
    lora_alpha=32, 
    # Target all linear layers for maximum effect
    target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"], 
    lora_dropout=0.05, 
    bias="none", 
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters() 

# --- 5. Preparing Data (Subset for Speed) ---
# We use only the first 1000 examples for fast CV proof:
dataset = load_dataset("b-mc2/sql-create-context", split="train[:1000]") 

# Defining the instruction format used in the training data
prompt_style = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{question}

### Input:
{context}

### Response:
{answer}"""

def formatting_func(example):
    # Format the example into the structured prompt
    text = prompt_style.format(question=example['question'], context=example['context'], answer=example['answer']) + tokenizer.eos_token
    return {"text": text}

# Applying the formatting and tokenize the data
dataset = dataset.map(formatting_func, remove_columns=['question', 'context', 'answer'])

# --- 6. Trainer Arguments and Run ---
print("Setting up Trainer arguments...")
training_args = TrainingArguments(
    output_dir=output_adapter_path,
    per_device_train_batch_size=1,        # Batch size of 1 is critical for low VRAM
    gradient_accumulation_steps=8,        # Compensate for batch size (Effective batch size = 8)
    max_steps=125,                        # ~1 epoch on 1000 examples (1000/8 = 125 steps)
    learning_rate=2e-4,                   # Standard Lora learning rate
    bf16=True,                            # Use bfloat16 training (requires GPU support)
    fp16=False,                           # Explicitly disable fp16 if bf16 is supported
    logging_steps=10,
    optim="paged_adamw_8bit",             # Memory-efficient optimizer
    save_strategy="steps",
    save_steps=125,
    save_total_limit=1,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

print("Starting QLoRA Fine-tuning...")
trainer.train()

# --- 7. Saving the Adapter ---
# This saves the small LoRA adapter files, not the whole model:
trainer.model.save_pretrained(output_adapter_path)
tokenizer.save_pretrained(output_adapter_path)

print(f"Fine-tuning complete! Adapter saved to: {output_adapter_path}")