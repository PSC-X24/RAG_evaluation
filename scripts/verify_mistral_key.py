from src.pipelines.llm_client import get_llm_client

if __name__ == "__main__":
    client = get_llm_client()
    messages = [{"role": "user", "content": "Say hello"}]
    resp = client.chat.complete(model="mistral-medium", messages=messages)
    print(resp.choices[0].message.content)
