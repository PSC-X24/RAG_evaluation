from pathlib import Path
import ast
import json
import os
import re
from typing import Any, Dict

from pathlib import Path

import pdfplumber
from dotenv import load_dotenv
from mistralai import Mistral

current_dirpath = Path(__file__).resolve().parent


class FeatureExtractor: 
    """
        A class to extract fixed and well-described features from a given dataset documents.
        Args:
            - api_key (str | None): Mistral API key. If None, loaded from `.env` / environment as `MISTRAL_API_KEY`.
            - model (str): Mistral chat model name.
            - temperature (float): Temperature parameter for the LLM.
            - language (str, optional): The query language, either 'ENG' or 'FR'. Defaults to "ENG".
    """
    def __init__(
            self,
            api_key: str | None,
            temperature: float,
            model: str = "mistral-medium",
            language: str = 'ENG'):
        """
        Initialize a `FeatureExtractor` backed by the Mistral chat completion API.

        Parameters
        ----------
        api_key:
            Optional Mistral API key. If `None`, `MISTRAL_API_KEY` is loaded from the environment or `.env`.
        temperature:
            Sampling temperature for the Mistral model.
        model:
            Name of the Mistral chat model to use (e.g. `"mistral-medium"`).
        language:
            Language of the prompts, `"ENG"` or `"FR"`.
        """
        self.language = language
        self.temperature = temperature
        self.model = model

        load_dotenv()
        resolved_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not resolved_key:
            raise ValueError("MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file.")

        self.client = Mistral(api_key=resolved_key)

        with open(os.path.join(current_dirpath, "feature_extractor_prompts.json"), "r", encoding="utf-8") as f:
            self.prompts = json.load(f)
        
    def _call_mistral(self, sys_msg: str, user_msg: str) -> dict | None:
        """
        Call the Mistral chat completion API with a system and user message.

        The response is expected to contain a JSON-like structure which is
        parsed into a Python `dict`. If parsing fails or the API call errors,
        `None` is returned.

        Parameters
        ----------
        sys_msg:
            System prompt describing the task and expected output format.
        user_msg:
            User content containing the document text and metadata.
        """
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]

        try:
            resp = self.client.chat.complete(  # type: ignore
                model=self.model,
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

        
    def extract_features(
            self, 
            features_description: dict[str, str], 
            document_title: str, 
            document_content: str) -> dict:
        """
        Extract fixed, well-defined features from a single document string.

        Parameters
        ----------
        features_description:
            Mapping from feature name to its natural-language description.
        document_title:
            Title of the document being analysed.
        document_content:
            Text content of the document (typically only the first pages to save tokens).

        Returns
        -------
        dict
            Extracted feature values keyed by feature name, as returned by the model.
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


        return self._call_mistral(sys_msg=sys_prompt, user_msg=user_prompt)

    def _read_document_first_pages(self, file_path: Path, max_pages: int) -> str:
        """
        Read and return only the first `max_pages` pages of a document.

        For PDF files, pages are counted using `pdfplumber`. For text-like files,
        a simple character-based approximation of pages is used instead.

        Parameters
        ----------
        file_path:
            Path to the document on disk.
        max_pages:
            Maximum number of pages (or page-equivalents) to include.

        Returns
        -------
        str
            Concatenated text of the first `max_pages` pages.
        """
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            text_parts: list[str] = []
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    if i >= max_pages:
                        break
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        text_parts.append(page_text)
            return "\n\n".join(text_parts)

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except UnicodeDecodeError:
            content = file_path.read_text(errors="ignore")

        approx_chars_per_page = 2000
        limit = max_pages * approx_chars_per_page
        return content[:limit]

    def extract_features_from_file(
        self,
        file_path: str | Path,
        features_description: dict[str, str],
        max_pages: int = 5,
    ) -> Dict[str, Any] | None:
        """
        Extract features from a single file on disk, using only its first pages.

        The file can be a PDF or a text-like format. Content is truncated to
        at most `max_pages` pages before being sent to the LLM.

        Parameters
        ----------
        file_path:
            Path to the file to analyse.
        features_description:
            Mapping from feature name to its natural-language description.
        max_pages:
            Maximum number of pages to read from the file (default: 5).

        Returns
        -------
        dict | None
            Extracted features for this file, or `None` if the file could not be
            read or produced no usable text.
        """
        path_obj = Path(file_path)
        if not path_obj.is_file():
            return None

        document_content = self._read_document_first_pages(path_obj, max_pages=max_pages)
        if not document_content.strip():
            return None

        return self.extract_features(
            features_description=features_description,
            document_title=path_obj.name,
            document_content=document_content,
        )

    def extract_features_from_path(
        self,
        path: str | Path,
        features_description: dict[str, str],
        max_pages: int = 5,
        save_features: bool = True,
        reset_feature_table: bool = False,
    ) -> Dict[str, Dict[str, Any] | None]:
        """
        Extract features for a single file or for all supported files in a directory.

        If `path` is a file, features are extracted only for that file. If it is a
        directory, all PDF and text-like files in the top level are processed.

        Parameters
        ----------
        path:
            File or directory path to process.
        features_description:
            Mapping from feature name to its natural-language description.
        max_pages:
            Maximum number of pages per file to send to the LLM (default: 5).

        Returns
        -------
        dict
            A mapping from file name to the corresponding extracted feature dict
            (or `None` when extraction failed for that file).

        Notes
        -----
        If `save_features=True`, this function also writes a JSON feature table
        under `./feature_table/` (relative to this module), with a filename of
        the form `features_by_file_<path_root>.json`.
        """
        base_path = Path(path)
        results: Dict[str, Dict[str, Any] | None] = {}

        if base_path.is_file():
            results[base_path.name] = self.extract_features_from_file(
                base_path, features_description, max_pages=max_pages
            )
        elif base_path.is_dir():
            for child in base_path.iterdir():
                if not child.is_file():
                    continue
                if child.suffix.lower() not in {".pdf", ".txt", ".md", ".markdown"}:
                    continue
                results[child.name] = self.extract_features_from_file(
                    child, features_description, max_pages=max_pages
                )
        else:
            return results

        # Optionally persist a features table (JSON mapping) for `DocumentFilter`.
        # The JSON must follow this schema:
        #   { "<file_name>": { "<feature_name>": <value>, ... } | null, ... }
        if save_features:
            feature_table_dir = current_dirpath / "feature_table"
            feature_table_dir.mkdir(parents=True, exist_ok=True)

            # Keep one feature-table file per input path "root" so multiple
            # datasets can coexist under the same `feature_table/` directory.
            table_key = base_path.stem if base_path.is_file() else base_path.name
            feature_table_path = feature_table_dir / f"features_by_file_{table_key}.json"

            if reset_feature_table or not feature_table_path.exists():
                features_table: Dict[str, Dict[str, Any] | None] = {}
            else:
                try:
                    with open(feature_table_path, "r", encoding="utf-8") as f:
                        features_table = json.load(f)
                except json.JSONDecodeError:
                    features_table = {}

            # Merge: only overwrite existing entries when extraction succeeded.
            # This avoids wiping previously extracted values with a transient `None`.
            for file_name, extracted in results.items():
                if extracted is not None:
                    features_table[file_name] = extracted
                else:
                    features_table.setdefault(file_name, None)

            with open(feature_table_path, "w", encoding="utf-8") as f:
                json.dump(features_table, f, indent=2, ensure_ascii=False)

        return results