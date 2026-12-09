# PDF RAG Assistant

A beginner-friendly app for asking questions about a PDF. Upload a document, and the app finds relevant passages before asking an AI model to answer from them.

## What is RAG?

**RAG** means **Retrieval-Augmented Generation**. It combines two steps:

1. **Retrieval:** Find passages in your document that are relevant to your question.
2. **Generation:** Give those passages and your question to an AI model, which writes an answer based on that context.

The app does not train the AI model on your PDF. It searches the PDF when you ask a question and provides matching text to the model.

## How the app works

1. You upload a PDF and click **Process PDF**.
2. The app extracts text and page numbers from the PDF.
3. It splits the text into overlapping chunks. By default, chunks are up to 1,000 characters with 150 characters of overlap.
4. Sentence Transformers converts each chunk into an **embedding**—a list of numbers representing the chunk's meaning.
5. FAISS stores those embeddings in an in-memory search index.
6. When you ask a question, Groq rewrites it as a search query. The app searches using both your original question and the rewrite, then selects up to four relevant chunks.
7. Groq receives the selected passages and your original question, and generates an answer using the passages as context.

The first question in a session may take longer because the app loads the embedding model and asks Groq to rewrite the question. Rewrites are cached for repeated questions during that Streamlit session.

## Project structure

```text
RAG-PDF-Chatbot/
├── app.py              # Streamlit interface and main workflow
├── pdf_processing.py   # PDF text extraction and chunk creation
├── vector_store.py     # Embedding model, FAISS index, and retrieval
├── llm.py              # Groq client, query rewriting, and answer generation
├── requirements.txt    # Python packages used by the app
├── .env                # Your local API key; create this yourself
└── .venv/              # Local Python environment; created during setup
```

### What each Python file does

- **`app.py`** displays the upload and question interface and connects the other modules.
- **`pdf_processing.py`** extracts text from each PDF page and splits it into chunks.
- **`vector_store.py`** loads the Sentence Transformers model, creates embeddings, builds the FAISS index, and finds matching chunks.
- **`llm.py`** communicates with Groq to rewrite search questions and generate answers.

## Set up and run (Windows PowerShell)

You need Python 3.11 and an internet connection. The embedding model is downloaded the first time it is needed.

1. Open PowerShell in this project folder.
2. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the project packages:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Create a file named `.env` in the project folder and add your Groq API key:

   ```text
   GROQ_API_KEY=put_your_groq_api_key_here
   ```

   The app uses `openai/gpt-oss-20b` by default. To choose another model supported by your Groq account, add this optional line to `.env`:

   ```text
   MODEL_NAME=your_supported_model_name
   ```

   Keep `.env` private. Do not share it or commit it to source control.

5. Start the app:

   ```powershell
   streamlit run app.py
   ```

6. In the browser, upload a PDF, click **Process PDF**, enter a question, and click **Get Answer**.

## Important notes

- **Scanned PDFs:** The app extracts selectable text; it does not currently perform OCR. A scanned PDF may need OCR before it can be searched.
- **Temporary index:** The chunks and FAISS index are held in Streamlit session memory. They are not saved to a database or disk, so process the PDF again after the session ends or the app restarts.
- **Sources display:** Retrieved passages are used to generate answers, but the Retrieved Sources UI is currently commented out in `app.py`.
- **Answer quality:** The answer depends on the text extracted and passages retrieved. If it says it cannot find enough information, check whether the PDF has readable text and whether the relevant section was retrieved. Verify important answers against the PDF.
- **Groq access:** Both question rewriting and answer generation use the Groq API, so a valid `GROQ_API_KEY` and network access are required.
- **Hugging Face:** The embedding model is public and the app loads it without a Hugging Face token. The first download still requires internet access.
