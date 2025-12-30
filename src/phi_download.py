# download_phi.py
from huggingface_hub import snapshot_download

model_id = "microsoft/Phi-3-mini-4k-instruct"
local_directory = "D:/LLAMA_MODELS/Phi-3-Mini" # Ensure this folder exists

print(f"Starting download of {model_id} to {local_directory}...")

# This function downloads all files in the repository
snapshot_download(
    repo_id=model_id,
    local_dir=local_directory,
    # This ensures files are placed directly in your folder, not just the cache
    local_dir_use_symlinks=False
)

print("Download complete!")