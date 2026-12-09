import pymupdf


def extract_pdf_pages(pdf_bytes):
    """
    Extract text from each PDF page.
    Page numbers start at 1.
    """
    pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append(
                    {
                        "page": page_number,
                        "text": text,
                    }
                )

    return pages


def create_chunks(pages, chunk_size=1000, overlap=150):
    """
    Split each page into smaller overlapping text chunks.
    chunk_size: Maximum number of characters per chunk.
    overlap: Number of characters shared between chunks.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "chunk_size must be positive and overlap must be non-negative "
            "and smaller than chunk_size"
        )

    chunks = []

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "page": page["page"],
                        "text": chunk_text,
                    }
                )

            if end == len(text):
                break

            start = end - overlap

    return chunks
