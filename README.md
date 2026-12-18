# Document Q&A with Citations (RAG)

[![Open the live Streamlit app](https://img.shields.io/badge/Live%20demo-Open%20app-ff4b4b?logo=streamlit&logoColor=white)](https://p7k9p33xmywtvcdkbnxifh.streamlit.app/)

A beginner-friendly local project for asking questions about multiple PDFs. It extracts
text page by page, stores page-aware chunks in ChromaDB, retrieves relevant evidence,
and asks a Groq chat model to answer with filename and page citations.

## Live demo

Try the [deployed Streamlit app](https://p7k9p33xmywtvcdkbnxifh.streamlit.app/). It has
three tabs: **Upload PDFs** to index documents, **Ask a question** to get answers with
citations and retrieved evidence, and **Documents** to list or delete indexed PDFs.
Chunk size, overlap, top-k, and the backend URL are adjustable in the sidebar.

The deployed UI's backend URL defaults to `http://localhost:8000`. For the live app to
index and answer questions, set this to a publicly reachable FastAPI URL; `localhost`
in the hosted app is not your local WSL machine.

## What this project does

1. The Streamlit UI sends PDF uploads and questions to the FastAPI backend.
2. PyMuPDF extracts selectable text from each page and records the original filename
   and one-based page number. Scanned PDFs need OCR before they can be used.
3. LangChain's recursive character splitter makes configurable, overlapping chunks.
   The metadata is copied to every chunk.
4. FastEmbed generates local ONNX text embeddings for the chunks. ChromaDB stores
   them in a local persistent collection so an API restart does not remove the index.
5. A question is embedded and compared with stored vectors; the configured top-k
   chunks are returned with relevance scores.
6. If no retrieved score clears the relevance threshold, the API refuses to answer.
   Otherwise a zero-temperature chat model receives only the retrieved evidence and
   must cite each factual claim as `[filename, page N]`.
7. The UI shows the answer, source pages, retrieved text, latency, and Groq cost note.

The reference excerpts are explicitly treated as untrusted data rather than instructions.
This helps reduce prompt-injection risk but is not a security guarantee.

## Application visualization

The deployed interface and the RAG request flow are represented below:

```mermaid
flowchart LR
    subgraph UI["Deployed Streamlit UI"]
        direction TB
        Controls["Sidebar<br/>Backend URL / chunk size / overlap / top-k"]
        Upload["Upload PDFs tab"]
        Ask["Ask a question tab"]
        Library["Documents tab"]
    end

    Upload -->|"PDF + chunk settings"| API["FastAPI"]
    API --> PDF["PyMuPDF<br/>page extraction"]
    PDF --> Split["Chunking<br/>with page citations"]
    Split --> Embed["FastEmbed<br/>local embeddings"]
    Embed --> Chroma[("ChromaDB")]

    Ask -->|"question + top-k"| API
    API --> Retrieve["Similarity retrieval"]
    Chroma --> Retrieve
    Retrieve -->|"relevant excerpts"| Groq["Groq chat model"]
    Groq -->|"answer + citations"| Ask

    Library <-->|list / delete| API
    Controls -. configures requests .-> API
```

## Project layout

| Path | Purpose |
| --- | --- |
| `app/__init__.py` | Marks `app` as the Python package used by the API modules. |
| `app/config.py` | Validates environment settings and provides the Groq key. |
| `app/logging_config.py` | Sets a consistent, content-safe log format. |
| `app/pdf_processing.py` | Sanitizes filenames, extracts PDF pages, and splits chunks. |
| `app/rag.py` | Implements Chroma persistence, ingestion, retrieval, answering, and deletion. |
| `app/main.py` | Exposes health, upload, question, list, and delete FastAPI routes. |
| `streamlit_app.py` | Provides PDF upload, question-answering, citations, and document management UI. |
| `scripts/create_sample_pdfs.py` | Creates two synthetic, ten-page PDFs for trying the project and evaluation. |
| `scripts/evaluate.py` | Runs the 20-question retrieval and LLM-judge evaluation. |
| `scripts/__init__.py` | Marks `scripts` as a package so its tools run with `python -m`. |
| `evaluation/questions.json` | Contains 20 questions with expected source pages. |
| `tests/test_pdf_processing.py` | Checks extraction, one-based page metadata, chunking, and filename safety. |
| `tests/test_rag.py` | Checks refusal when no retrieved chunk passes the relevance threshold. |
| `tests/test_evaluation.py` | Checks source-page hit logic and the 20-case dataset. |
| `requirements.txt` | Runtime and test dependencies. |
| `.env.example` | Template for local environment variables. |
| `.gitignore` | Excludes credentials, the local index, generated sample PDFs, and caches. |

## Local setup

Python 3.11 or newer is recommended. From the project root in WSL Ubuntu:

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install -r requirements.txt
```

If you do not already have a `.env`, copy `.env.example` to `.env` and set
`GROQ_API_KEY` to your own key. Do not commit `.env`. Embeddings run locally; Groq is
used for answer generation and evaluation.

Create sample PDFs (optional):

```bash
python -m scripts.create_sample_pdfs
```

Run the API and UI in separate WSL terminals, both from the project root. Activate the
virtual environment in each terminal:

```bash
source .venv-linux/bin/activate
python -m uvicorn app.main:app --reload --host 0.0.0.0
```

```bash
source .venv-linux/bin/activate
python -m streamlit run streamlit_app.py --server.address 0.0.0.0
```

Open the Streamlit URL printed by the command (normally `http://localhost:8501`). The
FastAPI health endpoint is `http://localhost:8000/health`, and interactive API docs
are at `http://localhost:8000/docs`.

The sample PDF generator creates `sample_pdfs/sample_employee_handbook.pdf` and
`sample_pdfs/sample_it_guide.pdf`. Upload them in the UI to try the questions in
`evaluation/questions.json`. The generated PDFs are ignored by git.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | unset | Required for answer generation and evaluation. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq-served chat model for answers and the faithfulness judge; no OpenAI credentials are used. |
| `CHROMA_DIR` | `chroma_db` | Local persistent vector database directory. |
| `CHROMA_COLLECTION` | `document_pages_hf` | Chroma collection for local FastEmbed vectors. |
| `DEFAULT_CHUNK_SIZE` | `800` | Default chunk length in characters. |
| `DEFAULT_CHUNK_OVERLAP` | `120` | Default overlap in characters. |
| `DEFAULT_TOP_K` | `4` | Default number of chunks retrieved. |
| `RELEVANCE_THRESHOLD` | `0.25` | Minimum LangChain relevance score to generate an answer. |
| `MAX_UPLOAD_MB` | `25` | Maximum size allowed for each PDF. |

The upload screen can override chunk size and overlap for new PDFs. The question screen
can override top-k. The relevance threshold is an application setting and should be
calibrated against your own corpus and embedding model.

The embedding model change makes previous vectors incompatible. The new collection
name keeps the old collection untouched; re-upload PDFs to build the local-embedding
index.

## Evaluation

The evaluation makes real Groq calls. First start the API and index the two sample
PDFs, then run:

```bash
python -m scripts.evaluate
```

The runner reports:

- **Retrieval hit rate:** fraction of questions where an expected filename and page
  appear among the top-k retrieved chunks.
- **Faithfulness:** average 0-to-1 score from an additional Groq judge call checking
  whether factual answer claims are supported by retrieved chunks. This is an LLM
  estimate, not a human-verified guarantee. A refusal with no factual claims is scored
  as fully faithful (1.0).
- **Latency:** mean API-reported question latency, including retrieval and answer
  generation.
- **API cost:** not estimated by this application. Check Groq's current pricing and
  usage dashboard. Question and PDF embeddings run locally.

An optional report path can be supplied with `--output evaluation/report.json`.
No evaluation results are claimed here; run the command against the documents you
indexed to produce actual measurements. Results depend on the corpus, chunking,
threshold, models, and network.

## Tests

The tests do not need a Groq key or a running server:

```bash
python -m pytest -q
```

They verify PDF page extraction, source metadata preservation, invalid chunk-overlap
handling, scanned/blank PDF refusal, filename sanitization, relevance-threshold
refusal, and evaluation dataset / retrieval-hit behavior. They do not prove answer
quality or API integration behavior. If the local operating system blocks PyMuPDF's
native library, the PDF test module is skipped; the remaining offline tests still run.

## Deployment notes

For a small hosted demo, deploy the FastAPI app and Streamlit app as separate services.
Set the Streamlit **Backend URL** to the public API URL, set environment variables in
the hosting provider's secret manager, and mount persistent storage at `CHROMA_DIR`.
Use HTTPS, authentication, rate limiting, and upload restrictions before exposing an
instance to the public internet. Streamlit's backend URL field is configurable, but
the sample setup has no user authentication or tenant isolation.

For production, prefer managed persistent vector storage or a backed-up durable volume.
Do not run multiple writers against a local Chroma directory without validating its
concurrency guarantees. Add monitoring, retention controls, authentication, and a
reviewed OCR strategy as required by your data.

## Limitations and failure cases

- Scanned/image-only PDFs are rejected; there is no OCR pipeline.
- Tables, columns, unusual fonts, and complex layouts can extract in a confusing order.
- A fixed character chunk size is simple but does not respect semantic boundaries;
  overlap can duplicate information and increase embedding cost.
- Similarity is not proof of relevance. Thresholds vary by embedding model and corpus,
  so false refusals and irrelevant retrieval are possible.
- The model can still produce unsupported statements despite grounding instructions.
  Verify citations and evidence for high-stakes use.
- Citations point to a source page, not an exact text span. Retrieved text is shown so
  the user can inspect the basis of an answer.
- There is no authentication, authorization, OCR, document versioning, or tenant
  isolation in this teaching project.
- PDF text can contain malicious prompt instructions. Retrieved text is labeled as
  untrusted, but this alone cannot eliminate prompt injection.
- Cost values are estimates from LangChain's known model pricing, not billing records.
  Unknown model pricing is displayed as unavailable rather than zero.

## Interview-relevant trade-offs

- **Chunk size and overlap:** larger chunks retain context but reduce retrieval
  precision; overlap can preserve boundary facts but adds storage and embedding cost.
- **Top-k:** too few chunks can miss evidence, while too many dilute prompts and raise
  latency and generation cost.
- **Relevance threshold:** improves abstention but can hide useful evidence; calibrate
  using labeled queries rather than choosing a universal threshold.
- **Vector-only retrieval:** this starter uses dense similarity. A hybrid keyword /
  vector retriever, reranker, or metadata filters may help on specialized corpora.
- **Citation fidelity:** page metadata supports page citations, but exact-span
  validation or citation-aware answer parsing would provide stronger guarantees.
- **Persistent local Chroma:** easy to learn and run, but local files require backup
  and are not a multi-user production database.
- **Faithfulness evaluation:** the LLM judge is scalable but can be inconsistent;
  compare with human labels and track retrieval and answer metrics separately.

## Module walkthrough

- `app/config.py`: `Settings` declares and validates environment values;
  `require_groq_api_key()` gives a setup message when the secret is missing;
  `get_settings()` caches settings.
- `app/logging_config.py`: `configure_logging()` sets timestamped logs without
  writing question text or document text.
- `app/pdf_processing.py`: `safe_filename()` strips uploaded path components;
  `extract_pdf_pages()` emits one LangChain `Document` per text-bearing page;
  `split_pages()` validates chunk parameters and copies provenance metadata into
  every chunk.
- `app/rag.py`: `RagService._store()` lazily opens persistent Chroma;
  `ingest_pdf()` extracts, splits, embeds, and saves an upload;
  `list_documents()` groups chunks by uploaded document;
  `delete_document()` removes all chunks for one upload;
  `answer_question()` retrieves evidence, abstains below threshold, prompts the model
  with retrieved context, and returns citations, raw chunks, and latency;
  `_unique_sources()` removes duplicate page citations.
- `app/main.py`: `get_rag_service()` reuses one service per process;
  `health()` exposes the liveness check; `upload_documents()` indexes multiple files
  and returns each file's outcome; `list_documents()` and `delete_document()` manage
  the library; `ask_question()` validates and returns a grounded answer. The
  `QuestionRequest` model constrains question length and top-k.
- `streamlit_app.py`: `api_request()` centralizes HTTP error display; the three UI
  tabs handle upload, question answering, and document listing/deletion.
- `scripts/create_sample_pdfs.py`: `create_sample_pdfs()` generates two synthetic
  PDFs with one known fact per page so the expected citations are reproducible.
- `scripts/evaluate.py`: `retrieval_hit()` checks expected source pages;
  `judge_faithfulness()` calls an LLM judge; `load_dataset()` validates exactly 20
  cases; `run_evaluation()` aggregates measured metrics; `main()` exposes CLI options.
- `tests/test_pdf_processing.py`: `make_two_page_pdf()` creates deterministic in-memory
  test input; its tests cover page extraction, metadata, overlap validation, blank
  input, and path-safe filenames.
- `tests/test_rag.py`: the fake low-relevance store lets the test verify abstention
  without making a paid model call.
- `tests/test_evaluation.py`: its tests cover exact filename/page hit matching and
  the required dataset size.

## Major design decisions

- **A page is the provenance unit.** Text is extracted one page at a time and the
  filename/page metadata is copied to every chunk, so answer sources remain traceable.
- **The service is lazy.** Chroma and model clients are created only when an operation
  needs them; importing the API does not require an immediate Groq request. Embeddings
  are computed locally with FastEmbed and ONNX Runtime.
- **The model sees only retrieved evidence.** The system prompt prohibits outside
  knowledge, retrieved excerpts are marked as untrusted data, and low-relevance
  retrieval short-circuits to a fixed refusal. Prompt instructions are not a formal
  guarantee that a model can never hallucinate.
- **Each uploaded PDF gets a UUID.** This avoids filename collisions and allows
  deleting one upload without affecting another PDF with the same name.
- **Evaluation uses separate signals.** Retrieval hit rate checks expected pages,
  faithfulness uses an LLM judge, and latency measures the API request; a single score
  would obscure which stage failed.
- **Costs are deliberately conservative.** Groq call costs are not estimated by the
  application; query and document embedding runs are local.
