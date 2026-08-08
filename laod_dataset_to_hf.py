import os
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()
huggingface_token = os.getenv("HUGGINGFACE_API_KEY")

if not huggingface_token:
    raise ValueError("HUGGINGFACE_API_KEY is not set in the environment.")

# Load your local JSONL file
dataset = load_dataset("json", data_files={"train": "train.jsonl", "test": "test.jsonl"})

# Push to Hugging Face Hub after verifying the dataset loads correctly.
dataset.push_to_hub(
    repo_id="umutagrmn/duzce-bm-staj-sikca-sorulan-sorular",
    token=huggingface_token,
    private=False,  # Set to True if you want a private repository
)