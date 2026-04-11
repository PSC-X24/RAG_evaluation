# Metadata filtering: feature extraction + document filter

## Prerequisites

- Set `MISTRAL_API_KEY` in your environment or in a `.env` file at the project root.
- Install dependencies from the repo’s `requirements.txt` (includes `mistralai`, `pdfplumber`, `pandas`, `dotenv`).

## What each piece does

- **`FeatureExtractor`** reads PDFs / text files (first N pages by default), calls Mistral, and returns a **dict per file** (feature name → value).
- **`DocumentFilter`** takes the extractor’s raw feature map (or a JSON feature file), converts it to a **`pandas.DataFrame`** internally (adds a `document_id` column), then turns a natural-language query into filters and returns matching `document_id`s.
- **`features_map_to_dataframe`** is still available as a helper if you need the DataFrame yourself.

Use the **same keys** in `attributes_description` as you want as columns in the table (and as the model returns in JSON).

## Minimal example

```python
from pathlib import Path

from src.components.retrieval.metadata_filtering.features_generation import FeatureExtractor
from src.components.retrieval.metadata_filtering.documents_filtering import DocumentFilter

# Same schema for extraction and filtering
attributes_description = {
    "topic": "Short label for the main subject.",
    "year": "Publication year as an integer or None.",
}

docs_dir = Path("path/to/your/documents")  # or a single file path

extractor = FeatureExtractor(api_key=None, temperature=0.0, language="ENG")
features_by_file = extractor.extract_features_from_path(
    docs_dir,
    features_description=attributes_description,
    max_pages=5,
)

filt = DocumentFilter(
    api_key=None,
    feature_file=features_by_file,
    dataset_name="my_corpus",
    attributes_description=attributes_description,
    temperature=0.0,
    language="ENG",
)

filters, document_ids = filt.filter("Show only documents about climate from 2020.")
# filters: JSON-like dict of applied filters; document_ids: list of document_id values
```

Run the script from the **repository root** with the repo on `PYTHONPATH` (e.g. `PYTHONPATH=.` on Unix, or `$env:PYTHONPATH='.'` in PowerShell before `python your_script.py`), or install the project in editable mode if you configure it that way.
