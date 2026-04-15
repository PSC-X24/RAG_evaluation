from transformers import AutoTokenizer


def tokenizer_mistral_7b() -> AutoTokenizer:
    return AutoTokenizer.from_pretrained("Mistralai/Mistral-7B-Instruct-v0.2")
