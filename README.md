# RAG-Based Requirements Extraction & Evaluation from Specification Documents

> **Notebook project** — `rag_app.ipynb`

## 📌 At a Glance

| | |
|---|---|
| **Type** | Jupyter Notebook / RAG evaluation pipeline |
| **Domain** | Requirements Engineering × Retrieval-Augmented Generation (RAG) |
| **Input** | Tenders, specification documents ("Lasten-/Pflichtenhefte"), business descriptions (PDF) |
| **Output** | Structured, classified requirements (JSON) + quality report |
| **Standards used** | ISO/IEC 25010 (quality characteristics), ISO/IEC/IEEE 29148 (requirements quality criteria) |
| **Core tech stack** | LangChain, OpenAI (`gpt-4o`, `text-embedding-3-large`), FAISS |
| **Core metrics** | Precision, Recall, duplicate rate, groundedness |

---

## ❓ What

This notebook evaluates a **Retrieval-Augmented Generation (RAG) system** that automatically **extracts**, **classifies**, and **validates** requirements from documents such as tenders, specification documents, and business descriptions.

For every requirement found, the system:
- normalizes it into a consistent form ("The system MUST …"),
- classifies it as **functional (FR)** or **non-functional (NFR)** — non-functional requirements are further mapped to **ISO/IEC 25010** quality characteristics,
- checks it against **ISO/IEC/IEEE 29148** quality criteria,
- returns it as **structured JSON** with source traceability (document, page, character position).

The results are then matched against an original/gold document to compute measurable quality metrics — most importantly **precision** (few false positives) and **recall** (few false negatives) — closing the loop from raw document to a verifiable extraction quality score.

---

## 🤔 Why

Manually reading large tenders or specification documents to extract every functional and non-functional requirement is **slow, inconsistent, and error-prone** — different reviewers will find different requirements, in different formats, with no easy way to verify completeness.

This project addresses that gap by making LLM-assisted requirements extraction:

- **Standardized** — every requirement follows the same normalized phrasing and is classified against recognized standards (ISO/IEC 25010, ISO/IEC/IEEE 29148) instead of free-form text.
- **Traceable** — every extracted requirement keeps a pointer back to its source document, page, and position.
- **Measurable** — instead of just trusting the LLM output, the pipeline matches results against a gold/original document and reports precision, recall, duplicate rate, and groundedness, so extraction quality can be tracked and improved over time.
- **Repeatable** — the same documented pipeline (chunking → retrieval → extraction → validation → matching → metrics) can be re-run on new documents or after a prompt/model change, enabling controlled before/after comparisons.

---

## 🛠️ How

### End-to-end workflow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#ffffff', 'primaryBorderColor': '#000000', 'primaryTextColor': '#000000', 'lineColor': '#000000', 'secondaryColor': '#ffffff', 'tertiaryColor': '#ffffff', 'mainBkg': '#ffffff', 'clusterBkg': '#ffffff', 'clusterBorder': '#000000', 'edgeLabelBackground': '#ffffff', 'textColor': '#000000' }}}%%
flowchart TD
    A["Start"] --> B["Load Documents (PDF)"]
    B --> C["Preprocessing<br/>(OCR, Parsing, Chunking, Tables/Lists)"]
    C --> D["Retrieval & Reranking<br/>(Embeddings, Top-k)"]
    D --> E["LLM Extraction<br/>(FR/NFR, ISO 25010, 29148, JSON)"]
    E --> F["Schema Validation<br/>(JSON, Required Fields)"]
    F --> G["Match Against Original/Gold<br/>(Matching, Normalization)"]
    G --> M["End: Metrics & Report"]
```

### Component architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#ffffff', 'primaryBorderColor': '#000000', 'primaryTextColor': '#000000', 'lineColor': '#000000', 'secondaryColor': '#ffffff', 'tertiaryColor': '#ffffff', 'mainBkg': '#ffffff', 'clusterBkg': '#ffffff', 'clusterBorder': '#000000', 'edgeLabelBackground': '#ffffff', 'textColor': '#000000' }}}%%
classDiagram
  class DocumentLoader {
    +load_pdf(path)
    +load_md(path)
    +load_json(path)
  }

  class Preprocessor {
    +ocr_if_needed(pages)
    +parse_tables_lists(pages)
    +chunk(blocks, overlap, size)
  }

  class Retriever {
    +embed(chunks)
    +search(query, k)
    +rerank(chunks, query)
  }

  class Extractor {
    +to_requirements(chunks)
    +normalize_requirement(text)
    +classify_nfr_iso25010(text)
    +check_29148(req)
  }

  class Validator {
    +validate_schema(req_json)
    +repair_json(raw_text)
  }

  class Matcher {
    +match(req_json, original)
    +compute_tp_fp_fn()
  }

  class Metrics {
    +precision(tp, fp)
    +recall(tp, fn)
    +dup_rate(req_json)
    +groundedness(req_json, ctx)
  }

  class Report {
    +to_table(results)
    +export_csv(path)
    +export_json(path)
    +summary_by_doc(results)
  }

  DocumentLoader --> Preprocessor
  Preprocessor --> Retriever
  Retriever --> Extractor
  Extractor --> Validator
  Validator --> Matcher
  Matcher --> Metrics
  Metrics --> Report
```

### Step-by-step pipeline

**1. Document processing**
A PDF is uploaded and stored temporarily; text is extracted with `PyPDFLoader`.

**2. Chunking**
Text is split into overlapping chunks with `RecursiveCharacterTextSplitter` (`chunk_size=1200`, `chunk_overlap=180`) so that related requirement sentences are not cut apart.

**3. Embeddings & vector store**
Each chunk is embedded with `text-embedding-3-large` and stored in a **FAISS** vector index.

**4. Retriever**
The retriever uses **MMR (Maximal Marginal Relevance)** to surface diverse but relevant chunks (`k=40`, `fetch_k=100`, `lambda_mult=0.3`).

**5. LLM query**
`ChatOpenAI` (`gpt-4o`, `temperature=0`, `max_tokens=4096`) processes the retrieved chunks through a **RetrievalQA chain** in `map_reduce` mode, combining answers across all chunks.

**6. Prompting**
The prompt instructs the model to:
- extract and normalize requirements,
- distinguish functional from non-functional requirements,
- map non-functional requirements to **ISO/IEC 25010** quality characteristics,
- check requirements against **ISO/IEC/IEEE 29148** quality criteria,
- return the result **exclusively as JSON**.

**7. Output**
Results are saved as a Markdown report (`save_markdown`) with an optional JSON export for downstream tooling.

### Tech stack

| Component | Library / Model |
|---|---|
| PDF loading | `langchain_community.document_loaders.PyPDFLoader` |
| Chunking | `langchain.text_splitter.RecursiveCharacterTextSplitter` |
| Embeddings | `langchain_openai.OpenAIEmbeddings` (`text-embedding-3-large`) |
| Vector store | `langchain_community.vectorstores.FAISS` |
| LLM | `langchain_openai.ChatOpenAI` (`gpt-4o`) |
| QA chain | `langchain.chains.RetrievalQA` (`map_reduce`) |
| File handling | `tempfile`, `shutil` |

---

## ✅ Key Takeaways

| # | Takeaway |
|---|---|
| 1 | **Extraction quality is measured, not assumed** — precision/recall against a gold document keep the pipeline honest |
| 2 | **Standards-based classification** (ISO/IEC 25010, ISO/IEC/IEEE 29148) gives extracted requirements a common, comparable structure |
| 3 | **Traceability is built in** — every requirement keeps a pointer back to its source document, page, and position |
| 4 | **The pipeline is repeatable** — the same documented steps can be re-run after a prompt or model change to compare results objectively |
