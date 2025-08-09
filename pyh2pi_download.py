from huggingface_hub import snapshot_download

# Download and save Phi-2 locally
snapshot_download(
    repo_id="microsoft/phi-2",
    local_dir="phi2-model"
)
