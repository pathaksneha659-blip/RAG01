"""Streamlit interface for uploading documents and asking cited questions."""

import requests
import streamlit as st

st.set_page_config(page_title="Document Q&A", page_icon="📚", layout="wide")

API_URL = st.sidebar.text_input(
    "Backend URL",
    value="http://localhost:8000",
    help="The FastAPI server URL.",
).rstrip("/")
REQUEST_TIMEOUT = 120


def api_request(method: str, path: str, **kwargs):
    """Call the backend and turn network and HTTP errors into visible UI messages."""
    try:
        response = requests.request(
            method,
            f"{API_URL}{path}",
            timeout=REQUEST_TIMEOUT,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        st.error(f"Could not reach the API: {error}")
    except ValueError as error:
        st.error(f"The API returned an invalid response: {error}")
    return None


st.title("📚 Document Q&A with Citations")
st.caption("Ask questions about your PDFs and see the evidence used for every answer.")

with st.sidebar:
    st.header("Chunking options")
    chunk_size = st.slider("Chunk size (characters)", 100, 2000, 800, step=100)
    chunk_overlap = st.slider(
        "Chunk overlap (characters)",
        0,
        min(500, chunk_size - 1),
        min(120, chunk_size - 1),
        step=20,
    )
    st.header("Retrieval")
    top_k = st.slider("Relevant chunks to retrieve", 1, 10, 4)

upload_tab, ask_tab, library_tab = st.tabs(["Upload PDFs", "Ask a question", "Documents"])

with upload_tab:
    st.subheader("Add one or more text-based PDFs")
    uploads = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Scanned PDFs need OCR before upload.",
    )
    if st.button("Index selected PDFs", disabled=not uploads):
        files = [
            ("files", (uploaded.name, uploaded.getvalue(), "application/pdf"))
            for uploaded in uploads or []
        ]
        with st.spinner("Extracting, splitting, and indexing PDFs..."):
            result = api_request(
                "POST",
                "/documents",
                files=files,
                params={
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                },
            )
        if result is not None:
            for item in result["results"]:
                if item["ok"]:
                    st.success(
                        f"Indexed {item['filename']}: {item['page_count']} pages, "
                        f"{item['chunk_count']} chunks."
                    )
                else:
                    st.error(f"{item['filename']}: {item['error']}")

with ask_tab:
    st.subheader("Ask about the indexed documents")
    question = st.text_area(
        "Question",
        placeholder="What does the document say about ...?",
        max_chars=2000,
    )
    if st.button("Get answer", type="primary", disabled=not question.strip()):
        with st.spinner("Searching documents and drafting a cited answer..."):
            result = api_request(
                "POST",
                "/ask",
                json={"question": question, "top_k": top_k},
            )
        if result is not None:
            st.markdown("### Answer")
            st.write(result["answer"])
            st.caption(
                f"Latency: {result['latency_seconds']:.2f} seconds · "
                + (
                    f"Estimated answer cost: ${result['api_cost_usd']:.6f}"
                    if result["api_cost_usd"] is not None
                    else "Answer cost unavailable for this model"
                )
            )
            st.caption(result["cost_note"])
            if result["sources"]:
                st.markdown("### Sources")
                for source in result["sources"]:
                    st.write(f"- {source['filename']}, page {source['page_number']}")
            with st.expander("Retrieved source chunks"):
                if not result["retrieved_chunks"]:
                    st.info("No chunks were retrieved. Upload a PDF first.")
                for index, chunk in enumerate(result["retrieved_chunks"], start=1):
                    st.markdown(
                        f"**{index}. {chunk['filename']} · page "
                        f"{chunk['page_number']} · relevance {chunk['score']:.3f}**"
                    )
                    st.write(chunk["content"])

with library_tab:
    st.subheader("Indexed document library")
    if st.button("Refresh documents"):
        st.session_state["documents"] = api_request("GET", "/documents")
    library = st.session_state.get("documents")
    if library is None:
        st.info("Select Refresh documents to load the indexed PDF library.")
    else:
        documents = library["documents"]
        if not documents:
            st.info("No PDFs have been indexed yet.")
        for document in documents:
            columns = st.columns([4, 2, 1])
            columns[0].write(f"**{document['filename']}**")
            columns[1].write(
                f"{document['page_count']} pages · {document['chunk_count']} chunks"
            )
            if columns[2].button("Delete", key=f"delete-{document['document_id']}"):
                deleted = api_request(
                    "DELETE",
                    f"/documents/{document['document_id']}",
                )
                if deleted is not None:
                    st.success(f"Deleted {document['filename']}.")
                    st.session_state.pop("documents", None)
                    st.rerun()
