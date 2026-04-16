"""Dataset loading and dataset-specific wrappers."""

from .datasets_loader import load_dataset, load_documents_from_dataset
from .laive import FinanceQA, InsuranceQA, LaFontaineQA, LaiveDataset, PaulGrahamQA
from .vidore_v3 import (
    VidoreV3,
    VidoreV3ComputerScience,
    VidoreV3Energy,
    VidoreV3FinanceEn,
    VidoreV3FinanceFr,
    VidoreV3Hr,
    VidoreV3Industrial,
    VidoreV3Pharmaceuticals,
    VidoreV3Physics,
)

__all__ = [
    "FinanceQA",
    "InsuranceQA",
    "LaFontaineQA",
    "LaiveDataset",
    "PaulGrahamQA",
    "VidoreV3",
    "VidoreV3ComputerScience",
    "VidoreV3Energy",
    "VidoreV3FinanceEn",
    "VidoreV3FinanceFr",
    "VidoreV3Hr",
    "VidoreV3Industrial",
    "VidoreV3Pharmaceuticals",
    "VidoreV3Physics",
    "load_dataset",
    "load_documents_from_dataset",
]

assert sorted(__all__) == __all__, "__all__ must be sorted"
