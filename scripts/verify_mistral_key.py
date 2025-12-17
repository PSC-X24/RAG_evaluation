import os
from mistralai import Mistral
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")

if __name__ == "__main__":
    client = Mistral(api_key=api_key)
    messages = [{"role": "user", "content": "Say hello"}]
    resp = client.chat.complete(model="mistral-medium", messages=messages)
    print(resp.choices[0].message.content)