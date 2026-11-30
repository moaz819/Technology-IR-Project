import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

def tokenize(text):
    return text.lower().split()

def process_dataset():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    documents = {}

    for file in sorted(DATA_DIR.glob("d*.txt")):
        document_id = file.stem

        with open(file, "r", encoding="utf-8") as f:
            text = f.read()

        documents[document_id] = tokenize(text)

    if len(documents) != 10:
        raise ValueError(f"Expected 10 documents, found {len(documents)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokens_json = RESULTS_DIR / "tokens.json"
    tokens_txt = RESULTS_DIR / "tokens.txt"

    with open(tokens_json, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=4, ensure_ascii=False)

    with open(tokens_txt, "w", encoding="utf-8") as f:
        for document_id, tokens in documents.items():
            for position, token in enumerate(tokens, start=1):
                f.write(f"{document_id}\t{position}\t{token}\n")

    print(f"Processed documents: {len(documents)}")
    print(f"Tokens JSON saved to: {tokens_json}")
    print(f"Tokens TXT saved to: {tokens_txt}")

    return documents

if __name__ == "__main__":
    process_dataset()