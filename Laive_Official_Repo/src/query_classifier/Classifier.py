from pathlib import Path
import json, os

from Objects import AzureMistralConfig

current_dirpath = Path(__file__).resolve().parent


class QueryClassifier:
    """
    Class for a classifier that uses LLM to classify questions
    as 'simple' or 'complex', and decompose complex questions into sub-questions.

    Args:
        - api_key (str): The API key for Azure LLMs.
        - language (str): The query language, either 'ENG' or 'FR'.
        - temperature (float, optional): Temperature for LLM calls. Defaults to "ENG"
        - dataset_description (str, optional):  An optional argument intended to make the prompt more specific to a given dataset.
            Defaults to empty string.
    """
    def __init__(
            self, 
            api_key: str,  
            temperature: float,
            language: str = 'ENG',
            dataset_description: str = "",):

        self.language = language
        self.mistral_config = AzureMistralConfig(api_key=api_key, temperature=temperature)

        with open(os.path.join(current_dirpath, "classifier_prompts.json"), "r", encoding="utf-8") as f:
            prompts = json.load(f)

        self.SYSTEM_PROMPT = prompts[language] + dataset_description


    def classify_and_decompose(self,query: str) -> list:
        """
        Passes the query to the LLM and returns a list of subqueries if the query is complex; 
        otherwise, returns the original query.
        """

        user_msg = f"Question to analyze : {query}" if self.language == 'ENG' else f'Question à analyser : {query}'

        response = self.mistral_config.call_mistral_api( self.SYSTEM_PROMPT, user_msg)
        if response:
            return response["queries"]
        
        return [query]


