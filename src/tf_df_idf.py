import json
import math
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
INDEX_FILE = RESULTS_DIR / "positional_index.json"
OUTPUT_FILE = RESULTS_DIR / "tf_df_idf.json"


def get_documents(index):
    """All document ids found in the index, sorted numerically."""
    docs = {d for postings in index.values() for d in postings}
    return sorted(docs, key=lambda d: int(d[1:]))


def compute_tf(index, DOCS):
    """TF(term, doc) = number of positions of the term in that doc."""
    return {
        term: {
            d: len(postings.get(d, []))
            for d in DOCS
        }
        for term, postings in index.items()
    }


def compute_df(index):
    """DF(term) = number of documents that contain the term."""
    return {
        term: len(postings)
        for term, postings in index.items()
    }


def compute_idf(df, N):
    """IDF(term) = log10(N / DF)."""
    return {
        term: math.log10(N / d)
        for term, d in df.items()
    }


def main():
    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"Index file not found: {INDEX_FILE}")

    with open(INDEX_FILE, encoding="utf-8") as f:
        index = json.load(f)

    terms = sorted(index)
    DOCS = get_documents(index)
    N = len(DOCS)

    print("Number of documents N =", N, "\n")

    tf = compute_tf(index, DOCS)
    df = compute_df(index)
    idf = compute_idf(df, N)

    print("TERM FREQUENCY (TF)")
    print(f"{'term':<14}" + "".join(f"{d:>5}" for d in DOCS))

    for t in terms:
        print(f"{t:<14}" + "".join(f"{tf[t][d]:>5}" for d in DOCS))

    print("\nDF and IDF (IDF = log10(N/DF), N = %d)" % N)
    print(f"{'term':<14}{'DF':>4}{'IDF':>10}")

    for t in terms:
        print(f"{t:<14}{df[t]:>4}{idf[t]:>10.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {"tf": tf, "df": df, "idf": idf},
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

