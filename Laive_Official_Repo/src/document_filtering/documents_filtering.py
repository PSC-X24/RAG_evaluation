from pathlib import Path
import pandas as pd
import json, os

from Objects import AzureMistralConfig

current_dirpath = Path(__file__).resolve().parent


class DocumentFilter:
    """
        An object that filters documents from a dataset based on the query.

        Args:
            - api_key (str): The API key for Azure LLMs.
            - docs_data (pd.DataFrame): A DataFrame containing the document features.
            - dataset_name (str): The name of the dataset.
            - attributes_description (dict): A mapping where each key is a feature name and each value is the feature’s description.
            - temperature (floatl): Temperature for LLM calls.
            - language (str, optional): The query language, either 'ENG' or 'FR'. Defaults to "ENG".
    """
    def __init__(
            self, 
            api_key: str,
            docs_data: pd.DataFrame,
            dataset_name: str,
            attributes_description: dict,
            temperature: float,
            language: str = 'ENG'
        ):

        self.language = language
        self.docs_data = docs_data
        self.mistral_config = AzureMistralConfig(api_key= api_key, temperature=temperature)

        with open(os.path.join(current_dirpath, "document_filtering_prompts.json"), "r", encoding="utf-8") as f:
            prompts = json.load(f)

        # Formatting Features description 
        for key, value in attributes_description.items():
            possible_values = self.docs_data[key].unique().tolist() + [None]
            if language == 'ENG': 
                attributes_description[key] = value + ' The possible values of this feature are:' + str(possible_values) + '\n'
            else:
                attributes_description[key] = value + ' Les valeurs possibles de cet attribut sont:' + str(possible_values) + '\n'            

        if language == 'ENG':
             self.SYSTEM_PROMPT = prompts[language].format(dataset_name = dataset_name, attributes = attributes_description)  
        else:
            self.SYSTEM_PROMPT = prompts[language].format(dataset_name = dataset_name, attributes = attributes_description)


    def filter(self, query: str) -> list[str]:
        """
            A method that returns filtered documents for a query.
        """
        if self.language == 'ENG':
            return self.filter_english(query)
        else:
            return self.filter_french(query)
        

    def filter_english(self, query: str) -> list[str]:
        """
            A method that returns filtered documents for a query for english datasets.
        """
        user_msg = f"Query to filter : {query}" 

        filters = self.mistral_config.call_mistral_api( self.SYSTEM_PROMPT, user_msg)

        if (not filters) or filters == {}:
            return filters, self.docs_data['document_id'].tolist()
        
        data_copy = self.docs_data.copy()

        # Appliquer les filtres présents
        for key, value in filters.items():
            if key not in data_copy.columns:
                continue
            if isinstance(value, list):
                data_copy = data_copy[data_copy[key].isin(value)]
            else:
                data_copy = data_copy[data_copy[key] == value]

        res_docs = data_copy['document_id'].tolist()
        
        return filters, res_docs


    def filter_french(self,query: str) -> list[str]: 
        """
            A method that returns filtered documents for a query for french datasets.
        """
        user_msg = f"Question à filtrer : {query}" 

        filters = self.mistral_config.call_mistral_api( self.SYSTEM_PROMPT, user_msg)

        if (not filters) or filters == {}:
            return filters, self.docs_data['document_id'].tolist()
        
        data_copy = self.docs_data.copy()

        for key, value in filters.items():
            if key not in data_copy.columns:
                continue

            temp_data = data_copy.copy()

            if key == "Année":
                try:
                    year_val = int(value)
                    temp_data = temp_data[
                        (pd.to_numeric(temp_data["Année"], errors="coerce") <= year_val) |
                        (temp_data["Année"].isna())
                    ]                                        
                except:
                    continue

            elif key == "Mois":
                try:
                    month_val = int(value)
                    if "Année" in filters:
                        year_val = int(filters["Année"])
                        temp_data = temp_data[
                            (pd.to_numeric(temp_data["Année"], errors="coerce") < year_val) |
                            (
                                (pd.to_numeric(temp_data["Année"], errors="coerce") == year_val) &
                                (
                                    pd.to_numeric(temp_data["Mois"], errors="coerce") <= month_val |
                                    temp_data["Mois"].isna()
                                )
                            )
                        ]
                    else:
                        temp_data = temp_data[
                            (pd.to_numeric(temp_data["Mois"], errors="coerce") <= month_val) |
                            (temp_data["Mois"].isna()) 
                        ]

                except:
                    continue

            else:
                if isinstance(value, list):
                    temp_data = temp_data[
                        (temp_data[key].isin(value)) |
                        (temp_data[key].isna())    
                    ]
                else:
                    temp_data = temp_data[
                        (temp_data[key] == value) |
                        (temp_data[key].isna())    
                    ]

            if not temp_data.empty:
                data_copy = temp_data

        res_docs = data_copy['document_id'].tolist()
        
        return filters, res_docs



