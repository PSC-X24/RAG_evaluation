import os

from dotenv import load_dotenv
from mistralai import Mistral

load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")

if __name__ == "__main__":
    client = Mistral(api_key=api_key)
    messages = [{"role": "user", "content": "Say hello"}]
    resp = client.chat.complete(model="mistral-medium", messages=messages)  # type: ignore
    print(resp.choices[0].message.content)
