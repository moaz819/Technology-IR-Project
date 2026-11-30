# Technology Information Retrieval Project

An Information Storage and Retrieval project developed using Python and Apache PySpark. The project implements text preprocessing, positional indexing, TF-IDF weighting, Boolean and phrase queries, and document similarity ranking, with an interactive desktop GUI.

## Project Structure

```text
Technology-IR-Project/
│
├── data/
│   ├── d1.txt
│   ├── d2.txt
│   ├── ...
│   └── d10.txt
│
├── src/
│   ├── dataset_processing.py
│   ├── positional_index.py
│   ├── validate_index.py
│   ├── tf_df_idf.py
│   ├── weighting.py
│   ├── queries.py
│   └── similarity_ranking.py
│
├── gui/
│   └── app.py
│
├── results/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python 3.10
- Apache PySpark 4.0.1
- CustomTkinter
- Java JDK
- JSON

## Requirements

- Python 3.10
- Java JDK compatible with your Spark installation
- PySpark
- CustomTkinter

## Installation

Install the required dependencies:

```powershell
py -3.10 -m pip install -r requirements.txt
```

## Running the Project

### 1. Run the Complete Pipeline

Configure the Python interpreter used by PySpark:

```powershell
$env:PYSPARK_PYTHON = (py -3.10 -c "import sys; print(sys.executable)")
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
```

Run the pipeline:

```powershell
py -3.10 main.py
```

### 2. Launch the Desktop GUI

```powershell
py -3.10 .\gui\app.py
```

## GUI Features

The desktop application provides the following pages:

- **Dashboard:** Project overview and statistics.
- **Run Pipeline:** Execute the complete processing pipeline and view execution logs.
- **Search:** Perform phrase and Boolean searches and view ranked documents.
- **Index Explorer:** Explore indexed terms, document frequency, and token positions.
- **TF-IDF Analysis:** Explore TF, weighted TF, DF, IDF, TF-IDF, and normalized matrices.
- **Document Viewer:** View the original text of the ten documents.
- **About:** Project information.

## Processing Pipeline

The project performs the following operations:

1. Dataset loading and text tokenization.
2. Positional index construction using Apache Spark.
3. Positional index validation.
4. Term Frequency (TF), Document Frequency (DF), and Inverse Document Frequency (IDF) calculation.
5. TF weighting and TF-IDF calculation.
6. Document vector normalization.
7. Phrase and Boolean query processing.
8. Cosine similarity calculation and document ranking.

## Calculation Conventions

- Convert all terms to lowercase.
- Tokenize documents using whitespace.
- Token positions start at 1.
- Total number of documents: N = 10.
- IDF(t) = log10(N / DF(t)).
- Weighted TF = 1 + log10(TF), for nonzero TF.
- TF-IDF = Weighted TF × IDF.
- L2 normalization is used for document and query vectors.

## Required Queries

The project supports the following required queries:

- `machine learning`
- `data science`
- `machine learning AND data science`
- `machine learning AND NOT data science`

## Generated Results

The pipeline generates JSON and TXT files inside the `results/` directory, including:

- Tokenized documents.
- Positional index.
- TF and weighted TF matrices.
- DF and IDF values.
- TF-IDF matrix.
- Normalized document vectors.
- Query results.
- Similarity ranking results.

Generated result files are excluded from Git tracking, while the `results/.gitkeep` file preserves the directory.

## Team Responsibilities

The project is divided into six main implementation areas:

1. Dataset Processing and Tokenization.
2. Positional Index Construction.
3. TF, DF, and IDF Calculation.
4. TF-IDF Weighting and Normalization.
5. Phrase and Boolean Query Processing.
6. Similarity Calculation and Document Ranking.

---

**Course:** Information Storage and Retrieval
**Dataset:** Technology
**Documents:** 10
**Implementation:** Python and Apache PySpark