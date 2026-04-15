from pathlib import Path

from src.core.models import RagDataset, RagDatasetQuestion, ValidationScores
from src.datasets.laive import FinanceQA, InsuranceQA, LaFontaineQA, PaulGrahamQA


def _build_dummy_dataset(dataset_name: str) -> RagDataset:
    """Build a minimal valid RagDataset for unit tests."""
    question = RagDatasetQuestion(
        member_of_dataset=dataset_name,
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
        dataset_name=dataset_name,
        version="1.0",
        description="dummy dataset",
        creation_date="2026-01-01T00:00:00",
        created_by="test",
        reviewed_by_human=False,
        total_questions=1,
        questions={"q1": question},
    )


def test_laive_check_integrity(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "financeQA"
    documents_dir = dataset_dir / "documents"
    documents_dir.mkdir(parents=True)
    (dataset_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (dataset_dir / "index.csv").write_text("id,title,extension\n", encoding="utf-8")
    assert FinanceQA.check_integrity(root=tmp_path)


def test_laive_constructor_returns_specialized_instance(monkeypatch, tmp_path: Path) -> None:
    dataset_dir = tmp_path / "financeQA"
    documents_dir = dataset_dir / "documents"
    documents_dir.mkdir(parents=True)
    (dataset_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (dataset_dir / "index.csv").write_text("id,title,extension\n", encoding="utf-8")

    dummy_dataset = _build_dummy_dataset(dataset_name="financeQA")

    def fake_load_dataset(dataset_name: str, data_dir: Path) -> RagDataset:
        assert dataset_name == "financeQA"
        assert data_dir == tmp_path
        return dummy_dataset

    monkeypatch.setattr("src.datasets.laive.load_dataset", fake_load_dataset)

    dataset = FinanceQA(root=tmp_path, download=False)
    assert isinstance(dataset, FinanceQA)
    assert dataset.dataset_name == "financeQA"
    assert dataset.total_questions == 1


def test_laive_repo_mapping() -> None:
    expected = {
        FinanceQA: "laive/financeQA",
        InsuranceQA: "laive/insuranceQA",
        PaulGrahamQA: "laive/paulgrahamQA",
        LaFontaineQA: "laive/lafontaineQA",
    }
    for cls, repo in expected.items():
        assert cls.HF_REPO_ID == repo
