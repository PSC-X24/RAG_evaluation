# Script to download datasets systematically

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

# Add project root to sys.path so `import src` works
project_root = Path().resolve().parents[0]
# add "/RAG_Evaluation"
project_root = project_root / "RAG_Evaluation"
print(str(project_root))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.datasets import (  # noqa: E402
    FinanceQA,
    InsuranceQA,
    LaFontaineQA,
    PaulGrahamQA,
    VidoreV3ComputerScience,
    VidoreV3Energy,
    VidoreV3FinanceEn,
    VidoreV3FinanceFr,
    VidoreV3Hr,
    VidoreV3Industrial,
    VidoreV3Pharmaceuticals,
    VidoreV3Physics,
)

load_dotenv()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    DATASET_CLASSES = {
        "lafontaineQA": LaFontaineQA,
        "insuranceQA": InsuranceQA,
        "paulgrahamQA": PaulGrahamQA,
        "financeQA": FinanceQA,
        "vidore_v3_hr": VidoreV3Hr,
        "vidore_v3_finance_en": VidoreV3FinanceEn,
        "vidore_v3_industrial": VidoreV3Industrial,
        "vidore_v3_pharmaceuticals": VidoreV3Pharmaceuticals,
        "vidore_v3_computer_science": VidoreV3ComputerScience,
        "vidore_v3_energy": VidoreV3Energy,
        "vidore_v3_physics": VidoreV3Physics,
        "vidore_v3_finance_fr": VidoreV3FinanceFr,
    }
    DATASETS = list(DATASET_CLASSES.keys())

    parser.add_argument(
        "-d",
        "--dataset",
        "--ds",
        help="dataset to download",
        type=str,
        choices=DATASETS,
        nargs="+",
    )

    parser.add_argument(
        "-f",
        "--force",
        help="Force download from scratch",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()

    if not args.dataset:
        print("Error: No dataset specified. Use --dataset to specify one or more datasets.")
        parser.print_help()
        exit(1)

    for ds in args.dataset:
        print(f"Downloading {ds}...")
        DATASET_CLASSES[ds].download(root="data", force_download=args.force)

    print("Downloaded each dataset succesfully")
    exit(0)
