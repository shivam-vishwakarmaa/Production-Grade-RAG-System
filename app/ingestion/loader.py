import os
import subprocess
from pathlib import Path

from app.config import settings

CORPUS_DIR = Path("/tmp/fastapi_docs") if os.name != 'nt' else Path(os.environ.get('TEMP', '/tmp')) / "fastapi_docs"

def load_corpus(source_url: str = settings.docs_source_url) -> list[Path]:
    """Clones the repository if not present and returns a list of markdown file paths."""
    if not CORPUS_DIR.exists():
        CORPUS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Cloning {source_url} into {CORPUS_DIR}...")
        subprocess.run(
            ["git", "clone", "--depth", "1", source_url, str(CORPUS_DIR)],
            check=True
        )
    else:
        print(f"Corpus already exists at {CORPUS_DIR}, skipping clone.")
        
    docs_path = CORPUS_DIR / "docs" / "en" / "docs"
    if not docs_path.exists():
        # Fallback to entire repo if docs/en/docs is missing for some reason
        docs_path = CORPUS_DIR

    md_files = list(docs_path.rglob("*.md"))
    print(f"Found {len(md_files)} markdown files in {docs_path}")
    return md_files

if __name__ == "__main__":
    load_corpus()
