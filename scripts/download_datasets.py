## Script to download datasets systematically

import argparse

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    DATASETS = ["lafontaineQA", "insuranceQA", "paulgrahamQA", "financeQA"]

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
        print(
            "Error: No dataset specified. Use --dataset to specify one or more datasets."
        )
        parser.print_help()
        exit(1)

    for ds in args.dataset:
        print(f"Downloading {ds}...")
        REPO_ID = f"laive/{ds}"
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=f"./data/{ds}/",
            force_download=args.force,
        )

    print("Downloaded each dataset succesfully")
    exit(0)
