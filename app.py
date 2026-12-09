import streamlit as st
from dotenv import load_dotenv
from llm import expand_search_query, generate_answer
from pdf_processing import create_chunks, extract_pdf_pages
from vector_store import (
    build_vector_index,
    load_embedding_model,
    retrieve_chunks,
)


# 1. APP CONFIGURATION

load_dotenv()

st.set_page_config(
    page_title="Chat with PDF | RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("Chat With PDF")

st.write(
    "Upload a pdf, ask a question, and get an answer"
    "Based on the document's content"
)

st.caption(
    "Built with Python,"
    "based on the document's contents"
)

st.caption(
    "Built with Python, Streamlit, Sentence Transformers,"
    "FAISS, and the OpenAI API."
)


# ==================================================
# 8. PDF UPLOAD AND PROCESSING
# ==================================================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"],
)

if uploaded_file is not None:

    st.info(f"Selected file: {uploaded_file.name}")

    if st.button("Process PDF", type="primary"):

        try:
            pdf_bytes = uploaded_file.getvalue()

            with st.spinner("Extracting PDF text..."):
                pages = extract_pdf_pages(pdf_bytes)

            if not pages:
                st.error(
                    "No readable text was found in the PDF. "
                    "Try a text-based PDF. Scanned documents "
                    "require OCR."
                )

            else:
                with st.spinner("Creating text chunks..."):
                    chunks = create_chunks(pages)

                if not chunks:
                    st.error("No usable text chunks were created.")

                else:
                    with st.spinner(
                        "Loading embedding model and "
                        "building vector index..."
                    ):
                        embedding_model = load_embedding_model()

                        vector_index = build_vector_index(
                            chunks,
                            embedding_model,
                        )

                    # Store the processed PDF data in session state.
                    st.session_state["chunks"] = chunks
                    st.session_state["vector_index"] = vector_index
                    st.session_state["pdf_name"] = uploaded_file.name

                    # Clear old answers when processing a new PDF.
                    st.session_state.pop("last_answer", None)

                    st.success(
                        "PDF processed successfully! "
                        f"Pages with text: {len(pages)} | "
                        f"Chunks created: {len(chunks)}"
                    )

        except Exception as error:
            st.error(f"Error processing PDF: {error}")


# ==================================================
# 9. QUESTION AND ANSWER SECTION
# ==================================================

if "vector_index" in st.session_state:

    st.divider()

    st.subheader("Ask questions about your PDF")

    st.write(
        f"Currently indexed document: "
        f"**{st.session_state['pdf_name']}**"
    )

    with st.form("question_form"):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What is this document about?",
        )

        submitted = st.form_submit_button("Get Answer")

    if submitted:

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                embedding_model = load_embedding_model()
                query_rewrites = st.session_state.setdefault(
                    "query_rewrites",
                    {},
                )
                query_key = question.strip().casefold()

                with st.spinner(
                    "Expanding the question and searching..."
                ):
                    if query_key not in query_rewrites:
                        query_rewrites[query_key] = expand_search_query(
                            question
                        )

                    retrieved_chunks = retrieve_chunks(
                        question=question,
                        chunks=st.session_state["chunks"],
                        index=st.session_state["vector_index"],
                        model=embedding_model,
                        top_k=4,
                        expanded_question=query_rewrites[query_key],
                    )

                if not retrieved_chunks:
                    st.warning(
                        "No relevant passages were retrieved."
                    )

                else:
                    with st.spinner(
                        "Generating answer using Groq..."
                    ):
                        answer = generate_answer(
                            question,
                            retrieved_chunks,
                        )

                    st.session_state["last_answer"] = {
                        "question": question,
                        "answer": answer,
                        "sources": retrieved_chunks,
                    }

            except Exception as error:
                st.error(
                    "Unable to generate the answer. "
                    "Check your API key, model availability, "
                    "API limits, and internet connection. "
                    f"Details: {error}"
                )

    # Display the answer after Streamlit reruns.
    if "last_answer" in st.session_state:

        result = st.session_state["last_answer"]

        st.subheader("Answer")
        st.markdown(result["answer"])


# ==================================================
# 10. SIDEBAR
# ==================================================

with st.sidebar:

    st.header("About this project")

    st.write(
        "This application demonstrates Retrieval-Augmented "
        "Generation (RAG). It searches an uploaded PDF for "
        "relevant information before asking an AI model "
        "to generate an answer."
    )

    st.subheader("RAG Pipeline")

    st.write("1. Extract PDF text")
    st.write("2. Split text into chunks")
    st.write("3. Generate embeddings")
    st.write("4. Search using FAISS")
    st.write("5. Retrieve relevant passages")
    st.write("6. Generate an answer using Groq")

    st.caption(
        "Scanned PDFs require OCR. "
        "Always verify answers against the source document."
    )

