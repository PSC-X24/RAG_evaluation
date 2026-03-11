from Objects import  AzureMistralConfig
from pathlib import Path
import json, os

current_dirpath = Path(__file__).resolve().parent


class QueryProcessor:
    """
        Object that preprocesses the query by correcting its language.
        
        Args:
            - api_key (str): The API key for Azure LLMs.
            - temperature (float): Temperature for LLM calls.
            - language (str, optional): The query language, either 'ENG' or 'FR'. Defaults to "ENG".
    """
    def __init__(
            self,
            api_key: str,
            temperature: float,
            language: str = 'ENG',):

        self.language = language
        self.llm = AzureMistralConfig(api_key= api_key, temperature= temperature)

        with open(os.path.join(current_dirpath, "preprocessor_prompts.json"), "r", encoding="utf-8") as f:
            self.prompts = json.load(f)


    def process_query(self, query : str) -> str:
        """
        Process the query by correcting the typos, and use an LLM to decide either using the initial query or the processed one.
        """

        typo_prompt = self.prompts[self.language]["typo_prompt"]

        if self.language == "ENG":
            typo_user_msg = (
                f"Original query: {query}\n\n"
                "Corrected query:")
        else:
            typo_user_msg = (
                f"Requête originale : {query}\n\n"
                "Requête corrigée :")

        response = self.llm.call_mistral_api(typo_prompt, typo_user_msg)

        if response : 
            replaced_query = response.get("new_query","")

            if replaced_query != "":
                judgement_prompt = self.prompts[self.language]["judgement_prompt"]

                if self.language == 'ENG':
                    judgement_user_msg = (
                        f"Original query: {query}\n"
                        f"Modified query: {replaced_query}\n\n"
                        "judgement: ") 
                else:
                    judgement_user_msg = (
                        f"Requête originale : {query}\n"
                        f"Requête modifiée : {replaced_query}\n\n"
                        "jugement : ")

                response = self.llm.call_mistral_api(judgement_prompt, judgement_user_msg) 

                judgement = response.get("judgement", "") if response else ""
                if judgement == "same meaning" :
                    query = replaced_query
            
        return query 

