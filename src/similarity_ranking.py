import json
import math
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results"

NORMALIZED_MATRIX_PATH = RESULTS_DIR / "normalized_matrix.json"
DF_IDF_PATH = RESULTS_DIR / "df_idf.json"
QUERIES_PATH = RESULTS_DIR / "queries_results.json"

OUTPUT_JSON_PATH = RESULTS_DIR / "similarity_ranking.json"
OUTPUT_TXT_PATH = RESULTS_DIR / "similarity_ranking.txt"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_document_vectors(normalized_matrix):
    document_vectors = {}

    for row in normalized_matrix:
        term = row["term"]

        for doc_id, weight in row.items():
            if doc_id != "term":
                document_vectors.setdefault(doc_id, {})[term] = weight

    return document_vectors


def build_idf_dictionary(df_idf_data):
    return {
        row["term"]: row["idf"]
        for row in df_idf_data
    }


def build_query_vector(query_terms, idf_dictionary):
    query_term_counts = {}

    for term in query_terms:
        query_term_counts[term] = query_term_counts.get(term, 0) + 1

    query_vector = {}

    for term, count in query_term_counts.items():
        if term not in idf_dictionary:
            continue

        tf_weight = 1 + math.log10(count)
        query_vector[term] = tf_weight * idf_dictionary[term]

    vector_length = math.sqrt(
        sum(weight ** 2 for weight in query_vector.values())
    )

    if vector_length > 0:
        query_vector = {
            term: weight / vector_length
            for term, weight in query_vector.items()
        }

    return query_vector


def calculate_similarity(query_vector, document_vector):
    score = sum(
        query_weight * document_vector.get(term, 0.0)
        for term, query_weight in query_vector.items()
    )

    return round(score, 6)


def rank_query(query_data, document_vectors, idf_dictionary):
    query_terms = query_data.get("query_terms", [])
    candidate_documents = query_data.get("documents", [])

    query_vector = build_query_vector(
        query_terms,
        idf_dictionary
    )

    rankings = []

    for doc_id in candidate_documents:
        document_vector = document_vectors.get(doc_id, {})

        score = calculate_similarity(
            query_vector,
            document_vector
        )

        rankings.append({
            "document": doc_id,
            "score": score
        })

    rankings.sort(
        key=lambda item: (-item["score"], item["document"])
    )

    return {
        "query": query_data["query"],
        "type": query_data["type"],
        "candidate_documents": candidate_documents,
        "query_vector": query_vector,
        "ranking": rankings
    }


def save_json(results):
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


def save_txt(results):
    with open(OUTPUT_TXT_PATH, "w", encoding="utf-8") as file:

        for result in results:
            file.write("=" * 70 + "\n")
            file.write(f"Query: {result['query']}\n")
            file.write(f"Query Type: {result['type']}\n")
            file.write(
                f"Candidates: {', '.join(result['candidate_documents'])}\n"
            )
            file.write("-" * 70 + "\n")
            file.write("Ranked Results:\n")

            for rank, item in enumerate(result["ranking"], start=1):
                file.write(
                    f"{rank}. {item['document']} "
                    f"| Score: {item['score']:.6f}\n"
                )

            file.write("\n")


def main():
    normalized_matrix = load_json(NORMALIZED_MATRIX_PATH)
    df_idf_data = load_json(DF_IDF_PATH)
    queries_data = load_json(QUERIES_PATH)

    document_vectors = build_document_vectors(normalized_matrix)
    idf_dictionary = build_idf_dictionary(df_idf_data)

    results = [
        rank_query(
            query_data,
            document_vectors,
            idf_dictionary
        )
        for query_data in queries_data
    ]

    save_json(results)
    save_txt(results)

    print(f"Queries ranked: {len(results)}")
    print(f"JSON saved: {OUTPUT_JSON_PATH}")
    print(f"TXT saved: {OUTPUT_TXT_PATH}")

    for result in results:
        print(f"\nQuery: {result['query']}")

        for rank, item in enumerate(result["ranking"], start=1):
            print(
                f"{rank}. {item['document']} "
                f"| Score: {item['score']:.6f}"
            )


if __name__ == "__main__":
    main()
