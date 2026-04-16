"""Laive dataset classes with shared download logic."""

from pathlib import Path
from typing import ClassVar

from huggingface_hub import snapshot_download

from src.core.models import RagDataset
from src.datasets.datasets_loader import load_dataset


class LaiveDataset(RagDataset):
    """Base class for datasets hosted under `laive/*`."""

    DATASET_NAME: ClassVar[str]
    HF_REPO_ID: ClassVar[str]

    def __init__(
        self,
        root: str | Path = "data",
        download: bool = False,
        force_download: bool = False,
        **data: object,
    ) -> None:
        """Initialize a Laive dataset from local files.

        Args:
            root: Base directory where dataset folders are stored.
            download: Whether to download the dataset if needed.
            force_download: Whether to force re-download from Hub.
            **data: Internal pydantic payload for direct model construction.
        """
        if data:
            super().__init__(**data)
            return

        if download:
            self.download(root=root, force_download=force_download)

        if not self.check_integrity(root=root):
            raise RuntimeError(
                f"Dataset not found or incomplete at '{Path(root) / self.DATASET_NAME}'. "
                "Use download=True to download it."
            )

        loaded = load_dataset(self.DATASET_NAME, data_dir=Path(root))
        if loaded is None:
            raise RuntimeError(f"Failed to load dataset '{self.DATASET_NAME}'.")
        super().__init__(**loaded.model_dump())

    @classmethod
    def dataset_dir(cls, root: str | Path = "data") -> Path:
        """Return local dataset directory.

        Args:
            root: Base directory where dataset folders are stored.

        Returns:
            Dataset directory path.
        """
        return Path(root) / cls.DATASET_NAME

    @classmethod
    def check_integrity(cls, root: str | Path = "data") -> bool:
        """Return True when core dataset files are present.

        Args:
            root: Base directory where dataset folders are stored.

        Returns:
            Whether dataset files look loadable by project loaders.
        """
        dataset_dir = cls.dataset_dir(root)
        return (
            dataset_dir.exists()
            and (dataset_dir / "dataset.json").exists()
            and (dataset_dir / "index.csv").exists()
            and (dataset_dir / "documents").exists()
        )

    @classmethod
    def download(cls, root: str | Path = "data", force_download: bool = False) -> None:
        """Download the dataset from Hugging Face Hub.

        Args:
            root: Base directory where dataset folders are stored.
            force_download: Whether to force re-download from Hub.
        """
        dataset_dir = cls.dataset_dir(root)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=cls.HF_REPO_ID,
            repo_type="dataset",
            local_dir=str(dataset_dir),
            force_download=force_download,
        )


class FinanceQA(LaiveDataset):
    DATASET_NAME: ClassVar[str] = "financeQA"
    HF_REPO_ID: ClassVar[str] = "laive/financeQA"


class InsuranceQA(LaiveDataset):
    DATASET_NAME: ClassVar[str] = "insuranceQA"
    HF_REPO_ID: ClassVar[str] = "laive/insuranceQA"


class PaulGrahamQA(LaiveDataset):
    DATASET_NAME: ClassVar[str] = "paulgrahamQA"
    HF_REPO_ID: ClassVar[str] = "laive/paulgrahamQA"


class LaFontaineQA(LaiveDataset):
    DATASET_NAME: ClassVar[str] = "lafontaineQA"
    HF_REPO_ID: ClassVar[str] = "laive/lafontaineQA"
