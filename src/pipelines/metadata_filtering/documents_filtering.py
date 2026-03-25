from pathlib import Path
import ast
import json
import os
import re
from typing import Any, Dict, Mapping

import pandas as pd
from dotenv import load_dotenv
from mistralai import Mistral

current_dirpath = Path(__file__).resolve().parent


def features_map_to_dataframe(features_by_file: Mapping[str, Mapping[str, Any] | None]) -> pd.DataFrame:
    """
    Convert a mapping of file name → feature dict into a pandas DataFrame.

    This is intended to bridge the output of
    `FeatureExtractor.extract_features_from_path` with the `docs_data`
    argument expected by `DocumentFilter`.

    Parameters
    ----------
    features_by_file:
        Mapping from file name (or document id) to a dict of feature values.
        Entries with value `None` are ignored.

    Returns
    -------
    pd.DataFrame
        A DataFrame where each row corresponds to a document and contains a
        `document_id` column (set to the file name key) plus one column per
        feature returned by the extractor.
    """
    rows: list[Dict[str, Any]] = []
    for file_name, feats in features_by_file.items():
        if not feats:
            continue
        row: Dict[str, Any] = {"document_id": file_name}
        row.update(dict(feats))
        rows.append(row)

    return pd.DataFrame(rows)


class DocumentFilter:
    """
        An object that filters documents from a dataset based on the query.

        Args:
            - api_key (str): The API key for Azure LLMs.
            - feature_file: Either the raw feature map returned by
                `FeatureExtractor.extract_features_from_path` (a mapping of
                `{file_name: {feature_name: value, ...} | None}`), a path to a JSON
                file containing that mapping, or a pre-built `pd.DataFrame` with a
                `document_id` column plus one column per feature.
            - dataset_name (str): The name of the dataset.
            - attributes_description (dict): A mapping where each key is a feature name and each value is the feature’s description.
            - temperature (floatl): Temperature for LLM calls.
            - language (str, optional): The query language, either 'ENG' or 'FR'. Defaults to "ENG".
    """
    def __init__(
            self, 
            api_key: str | None,
            feature_file: (
                pd.DataFrame
                | Mapping[str, Mapping[str, Any] | None]
                | str
                | Path
            ),
            dataset_name: str,
            attributes_description: dict,
            temperature: float,
            language: str = 'ENG'
        ):

        self.language = language
        self.temperature = temperature

        load_dotenv()
        resolved_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not resolved_key:
            raise ValueError("MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file.")

        self.client = Mistral(api_key=resolved_key)

        # Accept either a DataFrame, the raw feature map produced by the extractor,
        # or a path to a JSON file containing that same feature map.
        if isinstance(feature_file, pd.DataFrame):
            self.docs_data = feature_file
        else:
            if isinstance(feature_file, (str, Path)):
                features_by_file = self._load_feature_json(Path(feature_file))
            else:
                features_by_file = feature_file

            self.docs_data = features_map_to_dataframe(features_by_file)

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
            self.SYSTEM_PROMPT = prompts[language].format(dataset_name=dataset_name, attributes=attributes_description)
        else:
            self.SYSTEM_PROMPT = prompts[language].format(dataset_name=dataset_name, attributes=attributes_description)

    @staticmethod
    def _load_feature_json(path: Path) -> Mapping[str, Mapping[str, Any] | None]:
        """
        Load a JSON file produced by `FeatureExtractor.extract_features_from_path`.

        The JSON is expected to be a mapping:
        `{file_name: {feature_name: value, ...} | null, ...}`
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def _call_mistral(self, sys_msg: str, user_msg: str) -> dict | None:
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]

        try:
            resp = self.client.chat.complete(  # type: ignore
                model="mistral-medium",
                messages=messages,
                temperature=self.temperature,
            )
            content = str(resp.choices[0].message.content)
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return ast.literal_eval(content)
        except Exception as e:
            print(f"[Mistral] API error : {e}")
            return None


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

        filters = self._call_mistral(self.SYSTEM_PROMPT, user_msg)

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

        filters = self._call_mistral(self.SYSTEM_PROMPT, user_msg)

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



