from os import getenv
from time import sleep, time

from dotenv import load_dotenv
from mistralai import Mistral


class MistralPipelineWrapper:
    last_query_time = time()

    def __init__(self, client: Mistral, model: str):
        self.client = client
        self.model = model

    def __call__(self, prompt: str):
        print(f"Sending prompt to Mistral model '{self.model}': {prompt}")
        content = self.send_request(prompt)
        print(f"Received response: {content}\n")
        return [{"generated_text": f"{prompt}{content}"}]

    def send_request(self, prompt: str, retries_left=10) -> str:
        time_since_last = time() - self.last_query_time
        if time_since_last < 0.3:
            sleep(0.3 - time_since_last)  # Rate limit to ~3.33 requests per second
        self.last_query_time = time()
        try:
            response = self.client.chat.complete(model=self.model, messages=[{"role": "user", "content": prompt}])
        except Exception as e:
            if retries_left > 0:
                return self.send_request(prompt, retries_left - 1)
            else:
                print("Max retries reached in Mistral LLM call. Raising exception.")
                raise e
        return response.choices[0].message.content


def llm_mistral_medium() -> MistralPipelineWrapper:
    load_dotenv()
    api_key = getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file.")

    return MistralPipelineWrapper(Mistral(api_key=api_key), "mistral-medium")
