import customtkinter as ctk
import subprocess
import threading
import queue
import os
import sys
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
RESULTS_DIR = PROJECT_DIR / "results"
DATA_DIR = PROJECT_DIR / "data"

sys.path.insert(0, str(SRC_DIR))

from queries import load_positional_index, run_query
from similarity_ranking import (
    build_document_vectors,
    build_idf_dictionary,
    build_query_vector,
    calculate_similarity
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class IRSearchApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Information Retrieval System")
        self.geometry("1400x850")
        self.minsize(1100, 700)
        self.configure(fg_color="#0B1120")

        self.current_page = "Dashboard"

        self.create_sidebar()
        self.create_main_area()

        self.show_page("Dashboard")

    # ==========================================
    # SIDEBAR
    # ==========================================

    def create_sidebar(self):

        self.sidebar = ctk.CTkFrame(
            self,
            width=240,
            corner_radius=0,
            fg_color="#111827"
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        ctk.CTkLabel(
            self.sidebar,
            text="IR SYSTEM",
            font=("Arial", 25, "bold"),
            text_color="#2389F5"
        ).pack(pady=(35, 5))

        ctk.CTkLabel(
            self.sidebar,
            text="Information Retrieval",
            font=("Arial", 12),
            text_color="#9CA3AF"
        ).pack(pady=(0, 35))

        self.nav_buttons = {}

        pages = [
            "Dashboard",
            "Run Pipeline",
            "Search",
            "Index Explorer",
            "TF-IDF Analysis",
            "Document Viewer",
            "About"
        ]

        for page in pages:

            button = ctk.CTkButton(
                self.sidebar,
                text=page,
                height=45,
                corner_radius=8,
                anchor="w",
                font=("Arial", 14),
                fg_color="transparent",
                hover_color="#1F2937",
                text_color="#D1D5DB",
                command=lambda p=page: self.show_page(p)
            )

            button.pack(fill="x", padx=15, pady=5)
            self.nav_buttons[page] = button

        ctk.CTkLabel(
            self.sidebar,
            text="Technology Dataset\n10 Documents",
            font=("Arial", 12),
            text_color="#6B7280"
        ).pack(side="bottom", pady=25)

    # ==========================================
    # MAIN AREA
    # ==========================================

    def create_main_area(self):

        self.main_area = ctk.CTkFrame(
            self,
            corner_radius=0,
            fg_color="#0B1120"
        )
        self.main_area.pack(side="right", fill="both", expand=True)

        self.header = ctk.CTkFrame(
            self.main_area,
            height=75,
            corner_radius=0,
            fg_color="#111827"
        )
        self.header.pack(fill="x")
        self.header.pack_propagate(False)

        self.page_title = ctk.CTkLabel(
            self.header,
            text="Dashboard",
            font=("Arial", 23, "bold"),
            text_color="#F9FAFB"
        )
        self.page_title.pack(side="left", padx=30)

        self.content = ctk.CTkFrame(
            self.main_area,
            corner_radius=0,
            fg_color="#0B1120"
        )
        self.content.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=20
        )

    # ==========================================
    # CLEAR CONTENT
    # ==========================================

    def clear_content(self):

        for widget in self.content.winfo_children():
            widget.destroy()

    # ==========================================
    # DASHBOARD
    # ==========================================

    def show_dashboard(self):

        self.clear_content()

        ctk.CTkLabel(
            self.content,
            text="Welcome to Information Retrieval System",
            font=("Arial", 25, "bold"),
            text_color="#F9FAFB"
        ).pack(anchor="w", pady=(10, 5))

        ctk.CTkLabel(
            self.content,
            text="Search, explore and analyze the Technology dataset.",
            font=("Arial", 14),
            text_color="#9CA3AF"
        ).pack(anchor="w", pady=(0, 25))

        stats_frame = ctk.CTkFrame(
            self.content,
            fg_color="transparent"
        )
        stats_frame.pack(fill="x", pady=10)

        stats = [
            ("Total Documents", "10"),
            ("Unique Terms", self.get_unique_terms_count()),
            ("Dataset", "Technology"),
            ("Search Engine", "Boolean + Phrase")
        ]

        for title_text, value in stats:

            card = ctk.CTkFrame(
                stats_frame,
                fg_color="#171F30",
                corner_radius=12
            )
            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=7
            )

            ctk.CTkLabel(
                card,
                text=title_text,
                font=("Arial", 13),
                text_color="#9CA3AF"
            ).pack(pady=(20, 8))

            ctk.CTkLabel(
                card,
                text=str(value),
                font=("Arial", 22, "bold"),
                text_color="#2389F5"
            ).pack(pady=(0, 20))

        actions_frame = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        actions_frame.pack(fill="x", pady=25)

        ctk.CTkLabel(
            actions_frame,
            text="Quick Actions",
            font=("Arial", 19, "bold")
        ).pack(anchor="w", padx=20, pady=(20, 15))

        buttons_frame = ctk.CTkFrame(
            actions_frame,
            fg_color="transparent"
        )
        buttons_frame.pack(fill="x", padx=15, pady=(0, 20))

        actions = [
            ("Run Pipeline", "Run Pipeline"),
            ("Search Documents", "Search"),
            ("Explore Index", "Index Explorer")
        ]

        for text, page in actions:

            ctk.CTkButton(
                buttons_frame,
                text=text,
                height=45,
                command=lambda p=page: self.show_page(p)
            ).pack(
                side="left",
                expand=True,
                fill="x",
                padx=5
            )

        info_frame = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        info_frame.pack(fill="both", expand=True, pady=10)

        ctk.CTkLabel(
            info_frame,
            text="Project Overview",
            font=("Arial", 19, "bold")
        ).pack(anchor="w", padx=20, pady=(20, 10))

        overview = (
            "This project implements an Information Retrieval System.\n\n"
            "Main Components:\n"
            "• Dataset Processing\n"
            "• Positional Indexing using Apache Spark\n"
            "• TF, DF and IDF Calculation\n"
            "• TF-IDF Weighting\n"
            "• Phrase and Boolean Queries\n"
            "• Cosine Similarity Ranking"
        )

        ctk.CTkLabel(
            info_frame,
            text=overview,
            justify="left",
            font=("Arial", 14),
            text_color="#D1D5DB"
        ).pack(anchor="w", padx=20, pady=(0, 20))

    # ==========================================
    # UNIQUE TERMS COUNT
    # ==========================================

    def get_unique_terms_count(self):

        path = RESULTS_DIR / "positional_index.json"

        if not path.is_file():
            return "Not Available"

        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            return len(data)

        except Exception:
            return "Error"

    # ==========================================
    # RUN PIPELINE PAGE
    # ==========================================

    def show_pipeline_page(self):

        self.clear_content()

        ctk.CTkLabel(
            self.content,
            text="Run Data Processing Pipeline",
            font=("Arial", 23, "bold")
        ).pack(anchor="w", pady=(10, 10))

        ctk.CTkLabel(
            self.content,
            text="Execute all project processing and indexing steps.",
            font=("Arial", 14),
            text_color="#9CA3AF"
        ).pack(anchor="w", pady=(0, 25))

        self.pipeline_status = ctk.CTkLabel(
            self.content,
            text="Status: Ready",
            font=("Arial", 16),
            text_color="#2389F5"
        )
        self.pipeline_status.pack(anchor="w", pady=10)

        self.pipeline_progress = ctk.CTkProgressBar(
            self.content,
            height=12
        )
        self.pipeline_progress.pack(fill="x", pady=10)
        self.pipeline_progress.set(0)

        self.pipeline_log = ctk.CTkTextbox(
            self.content,
            font=("Consolas", 12),
            fg_color="#111827",
            text_color="#D1D5DB",
            corner_radius=10
        )
        self.pipeline_log.pack(fill="both", expand=True, pady=15)

        self.pipeline_log.insert("end", "Pipeline is ready.\n")

        self.pipeline_button = ctk.CTkButton(
            self.content,
            text="Start Pipeline",
            height=45,
            font=("Arial", 15, "bold"),
            command=self.run_pipeline
        )
        self.pipeline_button.pack(fill="x", pady=10)

    # ==========================================
    # RUN PIPELINE
    # ==========================================

    def run_pipeline(self):

        self.pipeline_button.configure(
            state="disabled",
            text="Running..."
        )

        self.pipeline_status.configure(
            text="Status: Running...",
            text_color="#F59E0B"
        )

        self.pipeline_progress.configure(mode="indeterminate")
        self.pipeline_progress.start()

        self.pipeline_log.delete("1.0", "end")
        self.pipeline_log.insert("end", "Starting project pipeline...\n\n")

        self.pipeline_queue = queue.Queue()

        threading.Thread(
            target=self.execute_pipeline,
            daemon=True
        ).start()

        self.after(100, self.check_pipeline_output)

    # ==========================================
    # EXECUTE PIPELINE
    # ==========================================

    def execute_pipeline(self):

        try:

            env = os.environ.copy()
            python_executable = sys.executable

            env["PYSPARK_PYTHON"] = python_executable
            env["PYSPARK_DRIVER_PYTHON"] = python_executable

            process = subprocess.Popen(
                [
                    python_executable,
                    str(PROJECT_DIR / "main.py")
                ],
                cwd=str(PROJECT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env
            )

            for line in process.stdout:
                self.pipeline_queue.put(("log", line))

            process.wait()

            self.pipeline_queue.put(
                ("finished", process.returncode)
            )

        except Exception as error:

            self.pipeline_queue.put(("error", str(error)))

    # ==========================================
    # CHECK PIPELINE OUTPUT
    # ==========================================

    def check_pipeline_output(self):

        finished = False

        while not self.pipeline_queue.empty():

            message_type, message = self.pipeline_queue.get()

            if message_type == "log":

                self.pipeline_log.insert("end", message)
                self.pipeline_log.see("end")

            elif message_type == "finished":

                finished = True

                self.pipeline_progress.stop()
                self.pipeline_progress.configure(mode="determinate")
                self.pipeline_progress.set(1)

                self.pipeline_button.configure(
                    state="normal",
                    text="Run Again"
                )

                if message == 0:

                    self.pipeline_status.configure(
                        text="Status: Pipeline Completed Successfully!",
                        text_color="#22C55E"
                    )

                    self.pipeline_log.insert(
                        "end",
                        "\nPIPELINE COMPLETED SUCCESSFULLY!\n"
                    )

                else:

                    self.pipeline_status.configure(
                        text="Status: Pipeline Failed",
                        text_color="#EF4444"
                    )

                    self.pipeline_log.insert(
                        "end",
                        f"\nPipeline exited with code: {message}\n"
                    )

            elif message_type == "error":

                finished = True

                self.pipeline_progress.stop()
                self.pipeline_progress.configure(mode="determinate")
                self.pipeline_progress.set(0)

                self.pipeline_button.configure(
                    state="normal",
                    text="Try Again"
                )

                self.pipeline_status.configure(
                    text="Status: Error",
                    text_color="#EF4444"
                )

                self.pipeline_log.insert(
                    "end",
                    f"\nERROR: {message}\n"
                )

        if not finished:
            self.after(100, self.check_pipeline_output)

    # ==========================================
    # SEARCH PAGE
    # ==========================================

    def show_search_page(self):

        self.clear_content()

        ctk.CTkLabel(
            self.content,
            text="Search Documents",
            font=("Arial", 23, "bold")
        ).pack(anchor="w", pady=(10, 5))

        ctk.CTkLabel(
            self.content,
            text="Search using terms, phrases and Boolean operators.",
            font=("Arial", 14),
            text_color="#9CA3AF"
        ).pack(anchor="w", pady=(0, 20))

        search_frame = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        search_frame.pack(fill="x", pady=10)

        self.search_entry = ctk.CTkEntry(
            search_frame,
            height=45,
            font=("Arial", 15),
            placeholder_text="Example: machine learning"
        )
        self.search_entry.pack(
            side="left",
            fill="x",
            expand=True,
            padx=15,
            pady=15
        )

        self.search_entry.bind(
            "<Return>",
            lambda event: self.perform_search()
        )

        ctk.CTkButton(
            search_frame,
            text="Search",
            width=130,
            height=45,
            command=self.perform_search
        ).pack(side="right", padx=15, pady=15)

        self.search_output = ctk.CTkTextbox(
            self.content,
            font=("Consolas", 13),
            fg_color="#111827",
            text_color="#D1D5DB",
            corner_radius=12
        )
        self.search_output.pack(fill="both", expand=True, pady=15)

        self.search_output.insert(
            "end",
            "Enter a query to search the Technology dataset.\n\n"
            "Examples:\n"
            "machine\n"
            "machine learning\n"
            "data science\n"
            "machine learning AND data science\n"
            "machine learning AND NOT data science\n"
        )

    # ==========================================
    # PERFORM SEARCH
    # ==========================================

    def perform_search(self):

        query_text = self.search_entry.get().strip()

        if not query_text:

            self.search_output.delete("1.0", "end")
            self.search_output.insert("end", "Please enter a search query.")
            return

        index_path = RESULTS_DIR / "positional_index.json"
        normalized_path = RESULTS_DIR / "normalized_matrix.json"
        idf_path = RESULTS_DIR / "df_idf.json"

        required_files = [
            index_path,
            normalized_path,
            idf_path
        ]

        for path in required_files:

            if not path.is_file():

                self.search_output.delete("1.0", "end")
                self.search_output.insert(
                    "end",
                    f"Required file not found:\n{path}\n\n"
                    "Please run the pipeline first."
                )
                return

        try:

            index = load_positional_index(str(index_path))

            with open(normalized_path, "r", encoding="utf-8") as file:
                normalized_matrix = json.load(file)

            with open(idf_path, "r", encoding="utf-8") as file:
                df_idf_data = json.load(file)

            query_result = run_query(index, query_text)

            document_vectors = build_document_vectors(
                normalized_matrix
            )

            idf_dictionary = build_idf_dictionary(
                df_idf_data
            )

            query_vector = build_query_vector(
                query_result["query_terms"],
                idf_dictionary
            )

            candidates = query_result["documents"]
            ranked_results = []

            for document in candidates:

                document_vector = document_vectors.get(
                    document,
                    {}
                )

                score = calculate_similarity(
                    query_vector,
                    document_vector
                )

                ranked_results.append((document, score))

            ranked_results.sort(
                key=lambda item: item[1],
                reverse=True
            )

            self.display_search_results(
                query_result,
                ranked_results
            )

        except Exception as error:

            self.search_output.delete("1.0", "end")
            self.search_output.insert("end", f"Search Error:\n{error}")

    # ==========================================
    # DISPLAY SEARCH RESULTS
    # ==========================================

    def display_search_results(self, query_result, ranked_results):

        self.search_output.delete("1.0", "end")

        self.search_output.insert(
            "end",
            f"QUERY: {query_result['query']}\n"
        )

        self.search_output.insert(
            "end",
            f"QUERY TYPE: {query_result['type']}\n"
        )

        self.search_output.insert("end", "=" * 75 + "\n\n")

        documents = query_result["documents"]

        self.search_output.insert(
            "end",
            f"Matching Documents: {len(documents)}\n"
        )

        if not documents:

            self.search_output.insert(
                "end",
                "\nNo matching documents found."
            )
            return

        self.search_output.insert(
            "end",
            "\nRETRIEVAL RESULTS\n"
        )

        self.search_output.insert("end", "-" * 75 + "\n")

        matches = query_result.get("matches", {})

        for document in documents:

            self.search_output.insert(
                "end",
                f"\nDOCUMENT: {document}\n"
            )

            document_matches = matches.get(document, {})

            for phrase, details in document_matches.items():

                positions = details.get("starting_positions", [])
                ranges = details.get("token_ranges", [])

                self.search_output.insert(
                    "end",
                    f"  Phrase: {phrase}\n"
                )

                self.search_output.insert(
                    "end",
                    f"  Starting Positions: {positions}\n"
                )

                self.search_output.insert(
                    "end",
                    f"  Token Ranges: {ranges}\n"
                )

        self.search_output.insert(
            "end",
            "\n\nTF-IDF COSINE SIMILARITY RANKING\n"
        )

        self.search_output.insert("end", "=" * 75 + "\n")

        for rank, (document, score) in enumerate(
            ranked_results,
            start=1
        ):

            self.search_output.insert(
                "end",
                f"{rank}. {document:<12} Score: {score:.6f}\n"
            )

    # ==========================================
    # INDEX EXPLORER PAGE
    # ==========================================

    def show_index_explorer(self):

        self.clear_content()

        index_path = RESULTS_DIR / "positional_index.json"

        if not index_path.is_file():

            ctk.CTkLabel(
                self.content,
                text="Positional Index not found. Run the Pipeline first.",
                font=("Arial", 16),
                text_color="#EF4444"
            ).pack(pady=50)

            return

        try:

            with open(index_path, "r", encoding="utf-8") as file:
                self.index_data = json.load(file)

        except Exception as error:

            ctk.CTkLabel(
                self.content,
                text=f"Error loading index: {error}",
                font=("Arial", 15),
                text_color="#EF4444"
            ).pack(pady=50)

            return

        header_frame = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        header_frame.pack(fill="x", pady=10)

        ctk.CTkLabel(
            header_frame,
            text=f"Total Unique Terms: {len(self.index_data)}",
            font=("Arial", 20, "bold"),
            text_color="#2389F5"
        ).pack(anchor="w", padx=20, pady=15)

        search_frame = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        search_frame.pack(fill="x", pady=10)

        self.index_search_entry = ctk.CTkEntry(
            search_frame,
            placeholder_text="Search for a term...",
            height=42
        )
        self.index_search_entry.pack(
            side="left",
            fill="x",
            expand=True,
            padx=15,
            pady=15
        )

        self.index_search_entry.bind(
            "<Return>",
            lambda event: self.search_index_term()
        )

        ctk.CTkButton(
            search_frame,
            text="Search",
            width=120,
            command=self.search_index_term
        ).pack(side="right", padx=15, pady=15)

        ctk.CTkButton(
            search_frame,
            text="Show All",
            width=100,
            fg_color="#374151",
            hover_color="#4B5563",
            command=self.display_index_terms
        ).pack(side="right", padx=(0, 5), pady=15)

        self.index_output = ctk.CTkTextbox(
            self.content,
            font=("Consolas", 13),
            fg_color="#111827",
            text_color="#D1D5DB",
            corner_radius=12
        )
        self.index_output.pack(fill="both", expand=True, pady=10)

        self.display_index_terms()

    # ==========================================
    # DISPLAY INDEX TERMS
    # ==========================================

    def display_index_terms(self, search_term=None):

        self.index_output.delete("1.0", "end")

        terms = sorted(self.index_data.keys())

        if search_term:

            terms = [
                term for term in terms
                if search_term.lower() in term.lower()
            ]

        self.index_output.insert(
            "end",
            "POSITIONAL INDEX EXPLORER\n"
        )

        self.index_output.insert("end", "=" * 65 + "\n")
        self.index_output.insert(
            "end",
            f"Displayed Terms: {len(terms)}\n\n"
        )

        if not terms:

            self.index_output.insert(
                "end",
                "No matching terms found."
            )
            return

        for term in terms:

            documents = self.index_data[term]

            self.index_output.insert(
                "end",
                f"\nTERM: {term}\n"
            )

            self.index_output.insert(
                "end",
                f"Document Frequency: {len(documents)}\n"
            )

            self.index_output.insert("end", "-" * 65 + "\n")

            for document, positions in sorted(documents.items()):

                self.index_output.insert(
                    "end",
                    f"{document:<12} Positions: {positions}\n"
                )

            self.index_output.insert("end", "\n")

    # ==========================================
    # SEARCH INDEX TERM
    # ==========================================

    def search_index_term(self):

        term = self.index_search_entry.get().strip()

        if not term:
            self.display_index_terms()
            return

        self.display_index_terms(term)

    # ==========================================
    # TF-IDF ANALYSIS PAGE
    # ==========================================

    def show_tfidf_page(self):

        self.clear_content()

        ctk.CTkLabel(
            self.content,
            text="TF-IDF Analysis",
            font=("Arial", 23, "bold")
        ).pack(anchor="w", pady=(10, 5))

        ctk.CTkLabel(
            self.content,
            text="Explore term frequencies, IDF values and document weights.",
            font=("Arial", 14),
            text_color="#9CA3AF"
        ).pack(anchor="w", pady=(0, 20))

        controls = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        controls.pack(fill="x", pady=10)

        ctk.CTkLabel(
            controls,
            text="Select Analysis:",
            font=("Arial", 14, "bold")
        ).pack(side="left", padx=15, pady=15)

        self.tfidf_options = {
            "TF Matrix": "tf_matrix.json",
            "TF Weight Matrix": "tf_weight_matrix.json",
            "DF & IDF": "df_idf.json",
            "TF-IDF Matrix": "tfidf_matrix.json",
            "Normalized Matrix": "normalized_matrix.json"
        }

        self.tfidf_selection = ctk.StringVar(
            value="TF-IDF Matrix"
        )

        self.tfidf_menu = ctk.CTkOptionMenu(
            controls,
            values=list(self.tfidf_options.keys()),
            variable=self.tfidf_selection,
            width=230,
            height=40,
            command=self.display_tfidf_data
        )
        self.tfidf_menu.pack(side="left", padx=10, pady=15)

        ctk.CTkButton(
            controls,
            text="Load Data",
            width=120,
            height=40,
            command=lambda: self.display_tfidf_data(
                self.tfidf_selection.get()
            )
        ).pack(side="left", padx=10, pady=15)

        self.tfidf_info = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        self.tfidf_info.pack(fill="x", pady=10)

        self.tfidf_info_label = ctk.CTkLabel(
            self.tfidf_info,
            text="Select an analysis to display its data.",
            font=("Arial", 14),
            text_color="#2389F5"
        )
        self.tfidf_info_label.pack(anchor="w", padx=20, pady=15)

        self.tfidf_output = ctk.CTkTextbox(
            self.content,
            font=("Consolas", 12),
            fg_color="#111827",
            text_color="#D1D5DB",
            corner_radius=12,
            wrap="none"
        )
        self.tfidf_output.pack(fill="both", expand=True, pady=10)

        self.display_tfidf_data("TF-IDF Matrix")

    # ==========================================
    # DISPLAY TF-IDF DATA
    # ==========================================

    def display_tfidf_data(self, analysis_name):

        self.tfidf_output.delete("1.0", "end")

        filename = self.tfidf_options.get(analysis_name)

        if not filename:
            return

        file_path = RESULTS_DIR / filename

        if not file_path.is_file():

            self.tfidf_info_label.configure(
                text=f"{filename} not found. Run the Pipeline first.",
                text_color="#EF4444"
            )

            self.tfidf_output.insert(
                "end",
                "Required result file was not found."
            )
            return

        try:

            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, list):
                raise ValueError("Unexpected JSON format. Expected a list.")

            if not data:

                self.tfidf_info_label.configure(
                    text="The selected file contains no data.",
                    text_color="#F59E0B"
                )
                return

            self.tfidf_info_label.configure(
                text=(
                    f"Analysis: {analysis_name}    |    "
                    f"Total Terms: {len(data)}"
                ),
                text_color="#2389F5"
            )

            if analysis_name == "DF & IDF":
                self.display_df_idf_table(data)
            else:
                self.display_matrix_table(data, analysis_name)

        except Exception as error:

            self.tfidf_info_label.configure(
                text="Error loading analysis data.",
                text_color="#EF4444"
            )

            self.tfidf_output.insert(
                "end",
                f"Error: {error}"
            )

    # ==========================================
    # DISPLAY DF & IDF TABLE
    # ==========================================

    def display_df_idf_table(self, data):

        self.tfidf_output.insert(
            "end",
            "DOCUMENT FREQUENCY AND INVERSE DOCUMENT FREQUENCY\n"
        )

        self.tfidf_output.insert("end", "=" * 65 + "\n\n")

        self.tfidf_output.insert(
            "end",
            f"{'TERM':<25}{'DF':<15}{'IDF':<15}\n"
        )

        self.tfidf_output.insert("end", "-" * 55 + "\n")

        for row in sorted(
            data,
            key=lambda item: item.get("term", "")
        ):

            term = str(row.get("term", ""))
            df = row.get("df", 0)
            idf = row.get("idf", 0)

            self.tfidf_output.insert(
                "end",
                f"{term:<25}{df:<15}{float(idf):<15.4f}\n"
            )

    # ==========================================
    # DISPLAY MATRIX TABLE
    # ==========================================

    def display_matrix_table(self, data, analysis_name):

        documents = [f"d{i}" for i in range(1, 11)]

        self.tfidf_output.insert(
            "end",
            f"{analysis_name.upper()}\n"
        )

        self.tfidf_output.insert("end", "=" * 135 + "\n\n")

        header = f"{'TERM':<20}"

        for document in documents:
            header += f"{document:<11}"

        self.tfidf_output.insert("end", header + "\n")
        self.tfidf_output.insert("end", "-" * 135 + "\n")

        for row in sorted(
            data,
            key=lambda item: item.get("term", "")
        ):

            term = str(row.get("term", ""))
            line = f"{term:<20}"

            for document in documents:

                value = row.get(document, 0)

                try:
                    formatted_value = f"{float(value):.4f}"
                except (ValueError, TypeError):
                    formatted_value = str(value)

                line += f"{formatted_value:<11}"

            self.tfidf_output.insert("end", line + "\n")

    # ==========================================
    # DOCUMENT VIEWER
    # ==========================================

    def show_document_viewer(self):

        self.clear_content()

        ctk.CTkLabel(
            self.content,
            text="Document Viewer",
            font=("Arial", 23, "bold")
        ).pack(anchor="w", pady=(10, 20))

        documents = sorted(DATA_DIR.glob("d*.txt"))

        if not documents:

            ctk.CTkLabel(
                self.content,
                text="No documents found in the data folder.",
                font=("Arial", 15),
                text_color="#EF4444"
            ).pack(pady=50)
            return

        controls = ctk.CTkFrame(
            self.content,
            fg_color="#171F30",
            corner_radius=12
        )
        controls.pack(fill="x", pady=10)

        document_names = [document.name for document in documents]

        self.selected_document = ctk.StringVar(
            value=document_names[0]
        )

        self.document_menu = ctk.CTkOptionMenu(
            controls,
            values=document_names,
            variable=self.selected_document,
            width=200,
            height=40,
            command=self.display_document
        )
        self.document_menu.pack(side="left", padx=15, pady=15)

        self.document_output = ctk.CTkTextbox(
            self.content,
            font=("Consolas", 14),
            fg_color="#111827",
            text_color="#D1D5DB",
            corner_radius=12
        )
        self.document_output.pack(fill="both", expand=True, pady=15)

        self.display_document(document_names[0])

    # ==========================================
    # DISPLAY DOCUMENT
    # ==========================================

    def display_document(self, document_name):

        document_path = DATA_DIR / document_name

        self.document_output.delete("1.0", "end")

        try:

            with open(document_path, "r", encoding="utf-8") as file:
                content = file.read()

            self.document_output.insert(
                "end",
                f"DOCUMENT: {document_name}\n"
            )

            self.document_output.insert("end", "=" * 65 + "\n\n")
            self.document_output.insert("end", content)

        except Exception as error:

            self.document_output.insert(
                "end",
                f"Error reading document:\n{error}"
            )

    # ==========================================
    # ABOUT PAGE
    # ==========================================

    def show_about_page(self):

        self.clear_content()

        ctk.CTkLabel(
            self.content,
            text="About The Project",
            font=("Arial", 25, "bold"),
            text_color="#2389F5"
        ).pack(anchor="w", pady=(10, 20))

        about_text = (
            "Information Storage and Retrieval Project\n\n"
            "Dataset: Technology\n"
            "Number of Documents: 10\n\n"
            "Technologies Used:\n"
            "• Python\n"
            "• Apache Spark / PySpark\n"
            "• CustomTkinter\n"
            "• TF-IDF\n"
            "• Cosine Similarity\n\n"
            "Main Features:\n"
            "• Dataset Processing\n"
            "• Positional Index\n"
            "• Phrase Queries\n"
            "• Boolean Queries\n"
            "• Document Ranking\n"
        )

        ctk.CTkLabel(
            self.content,
            text=about_text,
            font=("Arial", 16),
            justify="left",
            text_color="#D1D5DB"
        ).pack(anchor="w", padx=10, pady=10)

    # ==========================================
    # PAGE ROUTING
    # ==========================================

    def show_page(self, page):

        self.current_page = page

        self.page_title.configure(text=page)

        for name, button in self.nav_buttons.items():

            if name == page:

                button.configure(
                    fg_color="#1D4ED8",
                    text_color="#FFFFFF"
                )

            else:

                button.configure(
                    fg_color="transparent",
                    text_color="#D1D5DB"
                )

        if page == "Dashboard":
            self.show_dashboard()

        elif page == "Run Pipeline":
            self.show_pipeline_page()

        elif page == "Search":
            self.show_search_page()

        elif page == "Index Explorer":
            self.show_index_explorer()

        elif page == "TF-IDF Analysis":
            self.show_tfidf_page()

        elif page == "Document Viewer":
            self.show_document_viewer()

        elif page == "About":
            self.show_about_page()


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    app = IRSearchApp()
    app.mainloop()