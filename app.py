
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

st.title("RAG Document Assistant")
st.write("Upload a PDF and ask questions about it.")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    words = text.split()
    chunks = [
        " ".join(words[i:i+100])
        for i in range(0, len(words), 100)
    ]

    if not chunks:
        st.error("No readable text found in PDF.")
    else:
        with st.spinner("Processing document..."):
            model = SentenceTransformer("all-MiniLM-L6-v2")
            embeddings = model.encode(chunks)

            index = faiss.IndexFlatL2(embeddings.shape[1])
            index.add(np.array(embeddings).astype("float32"))

        st.success("Document processed successfully!")

        question = st.text_input("Ask your question")

        if question:
            query = model.encode([question])
            distances, indices = index.search(
                np.array(query).astype("float32"), 3
            )

            if distances[0][0] > 1.5:
                st.warning(
                    "This information is not available in the document."
                )
            else:
                st.subheader("Retrieved Passages")

                for i in indices[0]:
                    st.write(chunks[i])

                st.subheader("Answer")
                st.write(
                    "Based on the retrieved document passages, "
                    "the relevant information is shown above."
                )

                st.caption("Source: " + uploaded_file.name)
