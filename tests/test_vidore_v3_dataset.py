from __future__ import annotations

from pathlib import Path

from src.core.models import RagDataset, RagDatasetQuestion, ValidationScores
from src.datasets.vidore_v3 import (
    VidoreV3ComputerScience,
    VidoreV3Energy,
    VidoreV3FinanceEn,
    VidoreV3FinanceFr,
    VidoreV3Hr,
    VidoreV3Industrial,
    VidoreV3Pharmaceuticals,
    VidoreV3Physics,
)


def _build_dummy_dataset() -> RagDataset:
    """Build a minimal valid RagDataset for unit tests."""
    question = RagDatasetQuestion(
        member_of_dataset="vidore_v3_hr",
        id="q1",
        context="ctx",
        question="What is tested?",
        answer="dataset class",
        relevant_chunks=["1.1"],
        validation_scores=ValidationScores(
            overall_quality=5,
            question_clarity=5,
            chunk_relevance=5,
            answer_accuracy=5,
            rationale="test",
            reviewed_by_human=False,
        ),
    )
    return RagDataset(
        dataset_name="vidore_v3_hr",
        version="1.0",
        description="dummy dataset",
        creation_date="2026-01-01T00:00:00",
        created_by="test",
        reviewed_by_human=False,
        total_questions=1,
        questions={"q1": question},
    )


def test_vidore_v3_hr_check_integrity(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "vidore_v3_hr"
    documents_dir = dataset_dir / "documents"
    documents_dir.mkdir(parents=True)
    (dataset_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (dataset_dir / "index.csv").write_text("id,title,extension\n", encoding="utf-8")
    (documents_dir / "doc1.pdf").write_bytes(b"%PDF-1.4\n")

    assert VidoreV3Hr.check_integrity(root=tmp_path)


def test_vidore_v3_hr_constructor_returns_specialized_instance(monkeypatch, tmp_path: Path) -> None:
    dataset_dir = tmp_path / "vidore_v3_hr"
    documents_dir = dataset_dir / "documents"
    documents_dir.mkdir(parents=True)
    (dataset_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (dataset_dir / "index.csv").write_text("id,title,extension\n", encoding="utf-8")
    (documents_dir / "doc1.pdf").write_bytes(b"%PDF-1.4\n")

    dummy_dataset = _build_dummy_dataset()

    def fake_load_dataset(dataset_name: str, data_dir: Path) -> RagDataset:
        assert dataset_name == "vidore_v3_hr"
        assert data_dir == tmp_path
        return dummy_dataset

    monkeypatch.setattr("src.datasets.vidore_v3.load_dataset", fake_load_dataset)

    dataset = VidoreV3Hr(root=tmp_path, download=False)

    assert isinstance(dataset, VidoreV3Hr)
    assert dataset.dataset_name == "vidore_v3_hr"
    assert dataset.total_questions == 1


def test_vidore_v3_repo_mapping() -> None:
    expected = {
        VidoreV3Hr: "vidore/vidore_v3_hr",
        VidoreV3FinanceEn: "vidore/vidore_v3_finance_en",
        VidoreV3Industrial: "vidore/vidore_v3_industrial",
        VidoreV3Pharmaceuticals: "vidore/vidore_v3_pharmaceuticals",
        VidoreV3ComputerScience: "vidore/vidore_v3_computer_science",
        VidoreV3Energy: "vidore/vidore_v3_energy",
        VidoreV3Physics: "vidore/vidore_v3_physics",
        VidoreV3FinanceFr: "vidore/vidore_v3_finance_fr",
    }
    for cls, repo in expected.items():
        assert cls.HF_REPO_ID == repo
        assert cls.DATASET_NAME == repo.split("/", maxsplit=1)[1]


def test_vidore_v3_filters_queries_by_language_set() -> None:
    rows = [
        {"query_id": 1, "query": "What is X?", "language": "english"},
        {"query_id": 2, "query": "Qu'est-ce que X?", "language": "french"},
        {"query_id": 3, "query": "¿Qué es X?", "language": "spanish"},
        {"query_id": 4, "query": "No language key present"},
    ]

    filtered_en = VidoreV3Hr._filter_queries_by_language(rows, question_languages={"english"})
    filtered_fr_es = VidoreV3Hr._filter_queries_by_language(rows, question_languages={"french", "spanish"})

    assert [int(r["query_id"]) for r in filtered_en] == [1, 4]
    assert [int(r["query_id"]) for r in filtered_fr_es] == [2, 3, 4]


def test_vidore_v3_language_aliases_are_supported() -> None:
    rows = [
        {"query_id": 1, "query": "What is X?", "language": "en"},
        {"query_id": 2, "query": "Qu'est-ce que X?", "language": "fr"},
        {"query_id": 3, "query": "No language key present"},
    ]

    filtered_en = VidoreV3Hr._filter_queries_by_language(rows, question_languages={"en"})
    filtered_fr = VidoreV3Hr._filter_queries_by_language(rows, question_languages={"fr"})

    assert [int(r["query_id"]) for r in filtered_en] == [1, 3]
    assert [int(r["query_id"]) for r in filtered_fr] == [2, 3]


def test_vidore_v3_rejects_unsupported_language() -> None:
    try:
        VidoreV3Hr._normalize_requested_languages({"japanese"})
        assert False, "Expected ValueError for unsupported language"
    except ValueError as exc:
        assert "Unsupported language" in str(exc)
