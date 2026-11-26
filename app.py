
import os
import re
import numpy as np
import streamlit as st

from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Semantica AI",
    page_icon="🧠",
    layout="wide"
)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

client = genai.Client(api_key=API_KEY) if API_KEY else None


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1020;
    color: #ffffff;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #151d30;
}

.source-card {
    background-color: #17243a;
    border: 1px solid #40516e;
    border-left: 4px solid #8b7cff;
    padding: 20px;
    border-radius: 12px;
}

.answer-card {
    background-color: #172b3b;
    border: 1px solid #47718a;
    padding: 22px;
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD SEMANTIC MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")



# ==========================================
# 4. EXTRACT TEXT FROM PDF
# ==========================================

def extract_pdf(file):

    reader = PdfReader(file)
    records = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            records.append({
                "text": text,
                "source": file.name,
                "page": page_number
            })

    return records


# ==========================================
# 5. EXTRACT TEXT FROM TXT
# ==========================================

def extract_txt(file):

    text = file.getvalue().decode(
        "utf-8",
        errors="ignore"
    )

    return [{
        "text": text,
        "source": file.name,
        "page": None
    }]


# ==========================================
# 6. EXTRACT TEXT FROM DOCX
# ==========================================

def extract_docx(file):

    document = Document(file)

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    return [{
        "text": text,
        "source": file.name,
        "page": None
    }]


# ==========================================
# 7. DOCUMENT EXTRACTION
# ==========================================

def extract_document(file):

    filename = file.name.lower()

    if filename.endswith(".pdf"):
        return extract_pdf(file)

    elif filename.endswith(".txt"):
        return extract_txt(file)

    elif filename.endswith(".docx"):
        return extract_docx(file)

    return []


# ==========================================
# 8. TEXT CHUNKING
# ==========================================

def create_chunks(text, chunk_size=1000, overlap=150):

    text = re.sub(r"\r", "", text)

    paragraphs = [
        p.strip()
        for p in re.split(r"\n+", text)
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(paragraph) > chunk_size:

            if current:
                chunks.append(current.strip())
                current = ""

            start = 0

            while start < len(paragraph):

                piece = paragraph[start:start + chunk_size]

                if piece.strip():
                    chunks.append(piece.strip())

                start += chunk_size - overlap

            continue

        if not current:
            current = paragraph

        elif len(current) + len(paragraph) + 2 <= chunk_size:
            current += "\n\n" + paragraph

        else:
            chunks.append(current.strip())

            previous = current[-overlap:] if overlap else ""
            current = previous + "\n\n" + paragraph

    if current.strip():
        chunks.append(current.strip())

    return chunks


# ==========================================
# 9. BUILD KNOWLEDGE BASE
# ==========================================

def build_knowledge_base(files):

    records = []

    for file in files:

        documents = extract_document(file)

        for document in documents:

            chunks = create_chunks(document["text"])

            for chunk in chunks:

                records.append({
                    "text": chunk,
                    "source": document["source"],
                    "page": document["page"]
                })

    if not records:
        return [], None

    texts = [record["text"] for record in records]


    texts = [record["text"] for record in records]

    embedding_model = load_embedding_model()

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return records, embeddings


# ==========================================
# 10. SEMANTIC RETRIEVAL
# ==========================================


def retrieve_paragraphs(
    question,
    records,
    embeddings,
    top_k=4,
    min_similarity=0.25
):
    # Check whether documents are available
    if not records or embeddings is None:
        return []

    # Convert question into an embedding
    query_embedding = load_embedding_model().encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    # Calculate cosine similarity
    scores = np.dot(embeddings, query_embedding)

    # Get the highest scoring paragraphs
    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices:
        score = float(scores[index])

        # Reject paragraphs with low similarity
        if score < min_similarity:
            continue

        results.append({
            "text": records[index]["text"],
            "source": records[index]["source"],
            "page": records[index]["page"],
            "score": score
        })

        if len(results) >= top_k:
            break

    return results



# ==========================================
# 11. GEMINI ANSWER GENERATION
# ==========================================

def generate_answer(question, results):

    context = "\n\n".join(
        f"""
SOURCE: {item['source']}
PAGE: {item['page'] if item['page'] is not None else 'Not available'}

ORIGINAL RETRIEVED TEXT:
{item['text']}
"""
        for item in results
    )

    prompt = f"""
You are Semantica AI, an intelligent document
question-answering assistant.

Answer the user's question using the retrieved
document context provided below.

STRICT INSTRUCTIONS:

1. Use the retrieved context as your factual source.
2. Do not invent information.
3. Do not use unsupported outside facts.
4. Give a direct answer first.
5. Explain in simple and clear language.
6. Combine multiple passages when necessary.
7. If the answer is not present in the context,
   say that the uploaded documents do not contain
   enough information to answer.
8. Do not unnecessarily repeat entire paragraphs.

RETRIEVED DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

GENERATED ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty answer.")

    return response.text


# ==========================================
# 12. APPLICATION HEADER
# ==========================================

st.title("🧠 Semantica AI")

st.subheader("Search by meaning. Discover answers.")

st.write(
    "Upload documents, ask questions in natural language, "
    "and receive the original retrieved paragraphs "
    "along with AI-generated answers."
)

st.divider()


# ==========================================
# 13. SIDEBAR AND DOCUMENT UPLOAD
# ==========================================

with st.sidebar:

    st.header("📚 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "⚡ Process Documents",
        type="primary",
        use_container_width=True
    )

    if process_button:

        if not uploaded_files:

            st.warning("Please upload documents first.")

        else:

            try:

                with st.spinner(
                    "Extracting text and creating embeddings..."
                ):

                    records, embeddings = build_knowledge_base(
                        uploaded_files
                    )

                if not records:

                    st.error(
                        "No readable text found in the uploaded files."
                    )

                else:

                    st.session_state["records"] = records
                    st.session_state["embeddings"] = embeddings

                    st.session_state["file_names"] = list(
                        dict.fromkeys(
                            item["source"] for item in records
                        )
                    )

                    st.success(
                        "Documents processed successfully!"
                    )

            except Exception as error:

                st.error(f"Document processing failed: {error}")

    if "records" in st.session_state:

        st.divider()

        st.success("Knowledge Base Ready")

        st.write(
            f"Documents: {len(st.session_state['file_names'])}"
        )

        st.write(
            f"Indexed chunks: {len(st.session_state['records'])}"
        )

        for filename in st.session_state["file_names"]:
            st.caption("📄 " + filename)

        if st.button("🗑️ Clear Knowledge Base"):

            for key in [
                "records",
                "embeddings",
                "file_names"
            ]:
                st.session_state.pop(key, None)

            st.rerun()


# ==========================================
# 14. QUESTION INPUT
# ==========================================

st.markdown("## 💬 Ask a Question")

question = st.text_area(
    "Enter your question:",
    placeholder=(
        "Example: What are the main functions "
        "of an operating system?"
    ),
    height=110
)

search_button = st.button(
    "🔎 Search and Generate Answer",
    type="primary"
)


# ==========================================
# 15. PROCESS THE QUESTION
# ==========================================

if search_button:

    if not API_KEY:

        st.error(
            "Gemini API key not found. "
            "Please check your .env file."
        )

    elif not question.strip():

        st.warning("Please enter a question.")

    elif "records" not in st.session_state:

        st.warning(
            "Please upload and process documents first."
        )

    else:

        try:

            # SEMANTIC SEARCH

            with st.spinner(
                "Searching documents by meaning..."
            ):

                results = retrieve_paragraphs(
                    question,
                    st.session_state["records"],
                    st.session_state["embeddings"],
                    top_k=4
                )

            # OUTPUT 1: RETRIEVED SOURCE PARAGRAPHS

            st.markdown("## 📖 Retrieved Source Paragraphs")

            st.caption(
                "Original text retrieved from your uploaded documents."
            )

            for number, item in enumerate(results, start=1):

                page_label = (
                    f"Page {item['page']}"
                    if item["page"] is not None
                    else "Page unavailable"
                )

                with st.expander(
                    f"Source {number} | {item['source']} | "
                    f"{page_label} | "
                    f"Similarity: {item['score']:.3f}",
                    expanded=(number == 1)
                ):

                    st.markdown(
                        '<div class="source-card">',
                        unsafe_allow_html=True
                    )

                    st.write(item["text"])

                    st.markdown(
                        "</div>",
                        unsafe_allow_html=True
                    )

                    st.caption(
                        f"Source file: {item['source']}"
                    )

                    if item["page"] is not None:

                        st.caption(
                            f"PDF page: {item['page']}"
                        )

            # OUTPUT 2: GEMINI ANSWER

            st.markdown("## ✨ Actual AI Answer")

            with st.spinner(
                "Gemini is generating your answer..."
            ):

                answer = generate_answer(
                    question,
                    results
                )

            st.markdown(
                '<div class="answer-card">',
                unsafe_allow_html=True
            )

            st.markdown(answer)

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

            st.text_area(
                "Copy your answer",
                value=answer,
                height=150
            )

        except Exception as error:

            st.error(
                "An error occurred while processing your question."
            )

            st.code(str(error))


# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.caption(
    "Semantica AI | Semantic Retrieval + Google Gemini API"
)


