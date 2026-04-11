# Script to download datasets systematically

import argparse

from dotenv import load_dotenv

from src.datasets import (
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
