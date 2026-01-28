from os import getenv

from dotenv import load_dotenv
from mistralai import Mistral


class MistralPipelineWrapper:
    def __init__(self, client: Mistral, model: str):
        self.client = client
        self.model = model

    def __call__(self, prompt: str):
        response = self.client.chat.complete(model=self.model, messages=[{"role": "user", "content": prompt}])
        content = response.choices[0].message.content
        return [{"generated_text": f"{prompt}{content}"}]


def llm_mistral_medium() -> MistralPipelineWrapper:
    load_dotenv()
    api_key = getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file.")

    return MistralPipelineWrapper(Mistral(api_key=api_key), "mistral-medium")
