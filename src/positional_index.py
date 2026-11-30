"""Build the Spark-based positional index."""

import json
import os
import shutil
import sys
from pathlib import Path

from pyspark.sql import SparkSession


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_TXT = OUTPUT_DIR / "positional_index.txt"
OUTPUT_JSON = OUTPUT_DIR / "positional_index.json"

EXPECTED_DOCUMENT_COUNT = 10


def get_document_id(file_path):
    file_name = file_path.replace("\\", "/").split("/")[-1]
    return file_name.rsplit(".", 1)[0].lower()


def tokenize_document(path_and_text):
    file_path, text = path_and_text
    document_id = get_document_id(file_path)
    tokens = text.lower().split()

    return [
        (token, (document_id, position))
        for position, token in enumerate(tokens, start=1)
    ]


def group_positions_by_document(postings):
    positions_per_document = {}

    for document_id, position in postings:
        positions_per_document.setdefault(document_id, []).append(position)

    sorted_documents = sorted(
        positions_per_document.items(),
        key=lambda item: int(item[0][1:])
    )

    return [
        (document_id, sorted(set(positions)))
        for document_id, positions in sorted_documents
    ]


def check_java():
    if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
        sys.exit(
            "ERROR: Java was not found. Spark needs a JDK.\n"
            "Install it, reopen the terminal, and check with: java -version"
        )


def check_dataset():
    if not DATA_DIR.is_dir():
        sys.exit(f"ERROR: data folder not found: {DATA_DIR}")

    files = sorted(DATA_DIR.glob("d*.txt"))

    if not files:
        sys.exit(f"ERROR: no d*.txt files found in {DATA_DIR}")

    empty = [
        file.name
        for file in files
        if not file.read_text(encoding="utf-8").strip()
    ]

    if empty:
        sys.exit(f"ERROR: these files are empty: {', '.join(empty)}")

    if len(files) != EXPECTED_DOCUMENT_COUNT:
        sys.exit(
            f"ERROR: expected {EXPECTED_DOCUMENT_COUNT} documents "
            f"but found {len(files)} in {DATA_DIR}"
        )


def build_positional_index(spark):
    sc = spark.sparkContext

    data_pattern = DATA_DIR.as_uri() + "/d*.txt"
    documents_rdd = sc.wholeTextFiles(data_pattern)

    records_rdd = documents_rdd.flatMap(tokenize_document)
    grouped_rdd = records_rdd.groupByKey()
    index_rdd = grouped_rdd.mapValues(group_positions_by_document)
    sorted_index_rdd = index_rdd.sortByKey()

    return sorted_index_rdd.collect(), documents_rdd.count()


def format_index_line(term, postings):
    parts = [
        f"{doc}: {', '.join(str(position) for position in positions)}"
        for doc, positions in postings
    ]

    return f"{term} " + "; ".join(parts)


def save_results(index):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as file:
        for term, postings in index:
            file.write(format_index_line(term, postings) + "\n")

    as_dict = {
        term: {
            doc: positions
            for doc, positions in postings
        }
        for term, postings in index
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(as_dict, file, indent=2, ensure_ascii=False)


def main():
    check_java()
    check_dataset()

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName("PositionalIndex_Technology")
        .master("local[*]")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        index, document_count = build_positional_index(spark)
    finally:
        spark.stop()

    save_results(index)

    print(f"\nDocuments read : {document_count}")
    print(f"Unique terms   : {len(index)}\n")

    print("POSITIONAL INDEX (term  document: positions)")
    print("-" * 60)

    for term, postings in index:
        print(format_index_line(term, postings))

    print("-" * 60)
    print(f"Saved to: {OUTPUT_TXT}")
    print(f"Saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()