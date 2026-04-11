from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

from src.components.retrieval.metadata_filtering import (
    DocumentFilter,
    FeatureExtractor,
    features_map_to_dataframe,
)

load_dotenv()

# Ensure `src/` is importable when tests are run from repository root.
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

pytest.skip("Dataset not available yet", allow_module_level=True)


@pytest.mark.skipif(
    not os.getenv("MISTRAL_API_KEY"),
    reason="MISTRAL_API_KEY not set — skipping end-to-end Mistral metadata filtering test",
)
def test_metadata_filtering_feature_extractor_and_filtering_mistral_end_to_end():
    repo_root = Path(__file__).parent.parent
    polys_dir = repo_root / "tests" / "polys"

    pdfs = sorted(polys_dir.glob("*.pdf"))
    assert pdfs, f"No PDF files found in {polys_dir}"

    # Keep the test fast: extract only from 1 small sample file.
    sample_pdf = pdfs[0]

    # Must match the schema expected/used by both extractor and filter.
    attributes_description = {
        "topic": "Short label for the main subject of the document (or None if unknown).",
        "year": "Publication year as an integer or None if unknown.",
    }

    extractor = FeatureExtractor(
        api_key=None,  # Uses MISTRAL_API_KEY from env/.env
        temperature=0.0,
        model="mistral-medium",
        language="ENG",
    )

    features_by_file = extractor.extract_features_from_path(
        sample_pdf,
        features_description=attributes_description,
        max_pages=1,
        save_features=True,
        reset_feature_table=False,
    )

    # If Mistral fails to return valid JSON for the sample, treat the run as
    # non-actionable in tests (avoid hard failures due to transient LLM issues).
    non_empty = [v for v in features_by_file.values() if isinstance(v, dict) and v]
    if not non_empty:
        pytest.skip("Mistral did not return usable feature JSON for the sample PDF.")

    feature_df = features_map_to_dataframe(features_by_file)
    assert "document_id" in feature_df.columns
    assert len(feature_df) >= 1

    # Copy since DocumentFilter mutates the dict in-place.
    filt = DocumentFilter(
        api_key=None,
        feature_file=feature_df,
        dataset_name="polys_sample",
        attributes_description=dict(attributes_description),
        temperature=0.0,
        language="ENG",
    )

    # Ask for an explicit constraint so the filter call returns a JSON object
    # (or an empty one if it can't determine values).
    filters, document_ids = filt.filter("Filter documents where year is 2020.")
    print(filters)
    print(document_ids)

    assert isinstance(document_ids, list)
    all_ids = feature_df["document_id"].tolist()
    assert set(document_ids).issubset(set(all_ids))

    assert (filters is None) or isinstance(filters, dict)
    if filters:
        assert set(filters.keys()).issubset(set(attributes_description.keys()))
