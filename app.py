

import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
import numpy as np

st.set_page_config(page_title="RAG Assistant")
st.title("RAG Document Assistant")
st.write("Ask questions from your own PDF documents.")

@st.cache_resource
def load_models():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-small"
    )
    return embedder, generator

def make_chunks(pdf):
    reader = PdfReader(pdf)
    chunks = []

    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        words = text.split()

        for i in range(0, len(words), 100):
            part = " ".join(words[i:i+100])
            if part:
                chunks.append({
                    "text": part,
                    "page": page_no
                })

    return chunks

uploaded = st.file_uploader("Upload your PDF", type="pdf")

if uploaded:
    chunks = make_chunks(uploaded)

    if not chunks:
        st.error("No readable text found in this PDF.")
        st.stop()

    with st.spinner("Creating document embeddings..."):
        model, generator = load_models()

        texts = [c["text"] for c in chunks]
        vectors = model.encode(texts, normalize_embeddings=True)

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.array(vectors, dtype="float32"))

    st.success("Document processed successfully!")

    question = st.text_input("Enter your question")

    if question:
        query = model.encode(
            [question], normalize_embeddings=True
        ).astype("float32")

        scores, ids = index.search(query, min(3, len(chunks)))

        if scores[0][0] < 0.25:
            st.warning(
                "This information is not available in the provided documents."
            )
        else:
            results = [chunks[i] for i in ids[0] if i >= 0]

            context = "\n".join(c["text"] for c in results)

            prompt = (
                "Answer the question using only the context below. "
                "If the answer is missing, say: "
                "Not available in the provided documents.\n\n"
                f"Context: {context}\n"
                f"Question: {question}\n"
                "Answer:"
            )

            with st.spinner("Generating answer..."):
                response = generator(
                    prompt, max_new_tokens=120
                )[0]["generated_text"]

            st.subheader("Answer")
            st.write(response)

            st.subheader("Retrieved Passages")

            for result in results:
                st.write(result["text"])
                st.caption(
                    f"Source: {uploaded.name}, "
                    f"Page: {result['page']}"
                )
                
