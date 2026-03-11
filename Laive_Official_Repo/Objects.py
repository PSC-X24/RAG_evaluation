import langchain_core.documents
from pydantic import BaseModel
from datetime import datetime
from typing import Literal
import requests
import json
import ast
import re



class Document(BaseModel):
    id: str 
    title: str
    extension: Literal[".pdf", ".txt"]
    complete_content: str
    description: str | dict
    labels: list[str]
    pages_content: list[str] = []
    language: str = "ENG"
    created_ts: datetime | None = datetime.now()
    modified_ts: datetime | None = datetime.now()

    def cast_to_langchain(self):
        """
        Casts a DocumentChunk class object into a langchain.Document object
        """

        document = langchain_core.documents.Document(
        page_content=self.complete_content,
        metadata={"id": self.id,"context": self.description, "title" : self.title}
        )
        return document



class DocumentChunk(BaseModel):
    id: str
    document_id: str
    type: Literal["text", "image"]
    text_content: str | None = None
    base64_content: str | None = None
    context_description: str | dict
    created_ts: datetime | None = datetime.now()
    modified_ts: datetime | None = datetime.now()

    def cast_to_langchain(self):
        """
        Casts a DocumentChunk class object into a langchain.Document object
        """

        document = langchain_core.documents.Document(
                            page_content=self.text_content,
                            metadata={"id": self.id, 
                                      "context": self.context_description})
        return document
    

    def chunk_document(document : Document) -> list:
        """
        Chunks a Document class object given the chunk_size and chunk_overlap arguments
        """

        res = [DocumentChunk(
                        id = f'{document.id}.{i+1}',
                        document_id = document.id,
                        type = 'text',
                        text_content = page,
                        context_description= {"Page": i+1 , "doc": document.title}
                        )
                for i, page in enumerate(document.pages_content)]
        return res
        


class AzureMistralConfig(BaseModel):
    """
    Configuration for a Mistral model on Azure.
    """
    api_key: str
    endpoint: str = "https://mistral-medium-2505-jozlq.eastus2.models.ai.azure.com/v1/chat/completions"
    temperature: float = 1.0
    max_tokens: int = 8192
    top_p: float = 0.95
    model: str | None = None


    def call_mistral_api(self, sys_msg: str, user_msg : str) -> dict|None :
        """
        Responds to the query user_msg by the prompt sys_msg
        """
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg}
        ]

        payload = {
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }

        if self.model:
            payload["model"] = self.model

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        try:

            resp = requests.post(
                self.endpoint,
                headers=headers,
                data=json.dumps(payload),
                timeout=100
            )
            resp.raise_for_status()
            data = resp.json()

            content = data["choices"][0]["message"]["content"]
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)     
            try:
                response = json.loads(content)
            except json.JSONDecodeError:
                response = ast.literal_eval(content)
                
        except Exception as e:
            print(f"[Mistral] API error : {e}")
            response = None

        return response
                
