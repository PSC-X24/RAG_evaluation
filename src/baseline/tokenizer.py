from transformers import AutoTokenizer


def tokenizer_mistral_7B() -> AutoTokenizer:
    return AutoTokenizer.from_pretrained("Mistralai/Mistral-7B-Instruct-v0.2")
