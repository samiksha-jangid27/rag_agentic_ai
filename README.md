# Document + web research assistant

A Streamlit learning project combining PDF retrieval with Serper web search and Gemini answer generation. The embedding model runs locally; answer generation and web search use external APIs.

## How it works

PDF → text extraction → overlapping chunks → sentence-transformer embeddings → in-memory FAISS retrieval. Relevant text and web snippets are passed to Gemini. The interface shows retrieved chunks and web URLs alongside the answer.

## Run locally

Use Python 3.12 in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill GEMINI_API_KEY, SERPER_API_KEY and GEMINI_MODEL in .env.
streamlit run app.py
```

Choose a Gemini model available to your account. No OpenAI key is used. The embedding model downloads on first use. Upload a text-based PDF, select **Process PDF**, and then ask a question. Scanned PDFs require OCR first.

## Validation

```sh
python -m unittest discover -s tests -v
python -m compileall -q app.py retrieval.py
```

The deterministic tests cover empty/scanned PDFs, small retrieval indexes, invalid neighbor indices and empty documents. CI runs these tests without provider credentials. They do not validate live Gemini or Serper availability.

## Scope and limitations

- Session state and the index are in memory; restarting clears the document.
- Answer citations are model-generated; inspect the displayed source text and URLs.
- This is a retrieval demo, not an autonomous planning agent or an evaluated factuality system.
- Provider quotas, model availability and network errors can prevent answers.
- A dependency lock and a larger, page-labeled evaluation set remain future work.

## Source map

`app.py` contains the interface and integrations; `retrieval.py` contains provider-independent guards; `tests/` contains regressions. Keep API keys in a local `.env` file.
