from Objects import AzureMistralConfig
from pathlib import Path
import json, os

current_dirpath = Path(__file__).resolve().parent


class FeatureExtractor: 
    """
        A class to extract fixed and well-described features from a given dataset documents.
        Args:
            - api_key (str): The API key for Azure LLMs.
            - temperature (float): Temperature parameter for the LLM.
            - language (str, optional): The query language, either 'ENG' or 'FR'. Defaults to "ENG".
    """
    def __init__(
            self,
            api_key: str,
            temperature: float,
            language: str = 'ENG',):

        self.language = language
        self.llm = AzureMistralConfig(api_key= api_key, temperature= temperature)

        with open(os.path.join(current_dirpath, "feature_extractor_prompts.json"), "r", encoding="utf-8") as f:
            self.prompts = json.load(f)
        
        
    def extract_features(
            self, 
            features_description: dict[str, str], 
            document_title: str, 
            document_content: str) -> dict:
        """
            Extracts fixed, well-defined features from a document.

            Args:
                - features_description (Dict[str, str]): A mapping where each key is a feature name and each value is the feature’s description.
                - document_title (str): The document title.
                - document_content (str): The document content. Typically only the first pages are provided to reduce token usage.

            Returns:
                Dict[str, Any]: The extracted features keyed by feature name.
        """

        sys_prompt = self.prompts[self.language].format(attributes = str(features_description))

        if self.language == 'ENG':
            user_prompt = f"""
                - Here is the name of the document to analyze: {document_title}
                
                - Here is the content of the document to analyze:
                
                {document_content}
            """
        else:
            user_prompt = f"""
                - Voici le nom du document à analyser : {document_title} 

                - Voici le contenu du document à analyser : 

                {document_content}
            """

        return self.llm.call_mistral_api(sys_msg = sys_prompt, user_msg = user_prompt)






