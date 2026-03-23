import os
import sys
from pathlib import Path

# Add project root to path so we can import src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "lafontaineQA" / "documents" / "LIVRE_PREMIER.txt"
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def load_env_file(path: Path) -> None:
    """Load .env file into environment variables."""
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()


load_env_file(ENV_PATH)


def load_excerpt(path: Path, start_line: int = 1, end_line: int = 40) -> str:
    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    # clamp
    start = max(1, start_line) - 1
    end = min(len(lines), end_line)
    return "".join(lines[start:end]).strip()


def main():
    text = load_excerpt(DATA_PATH, start_line=1, end_line=40)

    api_key = os.getenv("MISTRAL_API_KEY")

    resolver = None
    use_real_api = False

    # Try to use real Mistral API if available
    if api_key:
        try:
            from src.extensions.ReferenceResolver.ReferenceResolver import ReferenceResolver

            resolver = ReferenceResolver(api_key=api_key)
            use_real_api = True
            print("[Using real Mistral API]")
        except Exception as e:
            print(f"[Failed to load real resolver: {e}]")
            resolver = None
    else:
        print("[MISTRAL_API_KEY not found, using mock resolver]")

    # Fall back to mock resolver
    if not resolver:

        class SimpleTextResolver:
            def resolve_references(self, text: str) -> str:
                # Very simple mock: just mark as resolved and return as-is
                return text

        resolver = SimpleTextResolver()

    resolved = resolver.resolve_references(text)

    print("=== ORIGINAL ===\n")
    print(text)
    print("\n=== RESOLVED ===\n")
    print(resolved)
    print("\n=== API MODE ===")
    print(f"Using real API: {use_real_api}")


if __name__ == "__main__":
    main()
