
import streamlit as st
import json
import re
import html

from pathlib import Path
from PIL import Image
from io import BytesIO

from src.ocr import OCRPredictor
from src.document_processor import (
    pdf_to_images,
    predict_page
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0B1020;
    color: #E8EDF7;
}

[data-testid="stSidebar"] {
    background: #10182A;
    border-right: 1px solid #25304A;
}

[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
    color: #F1F5FF;
}

.hero {
    padding: 28px 30px;
    border-radius: 18px;
    background: linear-gradient(
        120deg,
        #172744,
        #17203A,
        #25204A
    );
    border: 1px solid #34415E;
    margin-bottom: 24px;
}

.hero-label {
    color: #8FA8D8;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 34px;
    font-weight: 700;
    margin-top: 8px;
    color: #F1F5FF;
}

.hero-subtitle {
    color: #AAB8D2;
    font-size: 14px;
    margin-top: 8px;
}

.metric-card {
    background: #131D32;
    border: 1px solid #273550;
    border-radius: 14px;
    padding: 18px;
    min-height: 110px;
}

.metric-label {
    color: #91A2C1;
    font-size: 12px;
}

.metric-value {
    font-size: 25px;
    font-weight: 700;
    margin-top: 10px;
    color: #F2F5FC;
    overflow-wrap: anywhere;
}

.section-card {
    background: #121C30;
    border: 1px solid #273550;
    border-radius: 15px;
    padding: 20px;
}

div.stButton > button {
    border-radius: 9px;
    background: #667DF5;
    color: white;
    border: none;
    font-weight: 600;
    min-height: 42px;
}

div.stButton > button:hover {
    background: #8193FF;
    color: white;
    border: none;
}

.stTextArea textarea {
    background: #101A2D;
    color: #E8EDF7;
    border: 1px solid #33415D;
    border-radius: 10px;
}

[data-testid="stFileUploader"] {
    background: #131D32;
    border: 1px dashed #52658B;
    border-radius: 14px;
    padding: 15px;
}

hr {
    border-color: #273550;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# PATHS AND SESSION STATE
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "crnn_best.pth"

st.session_state.setdefault("history", [])
st.session_state.setdefault("extracted_text", "")
st.session_state.setdefault("last_filename", "")
st.session_state.setdefault("editor_version", 0)
st.session_state.setdefault("navigate_workspace", False)


# ==================================================
# LOAD OCR MODEL
# ==================================================

@st.cache_resource
def load_ocr_model(model_path):

    return OCRPredictor(
        model_path=str(model_path),
        num_classes=46
    )


# ==================================================
# SMART FIELD EXTRACTION
# ==================================================

def extract_fields(text):

    fields = {
        "Date": None,
        "Total": None,
        "Invoice Number": None,
        "Email": None,
        "Phone": None
    }

    date_match = re.search(
        r'\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b',
        text
    )

    total_match = re.search(
        r'(?:GRAND\s+TOTAL|TOTAL|AMOUNT\s+DUE)\s*[:\-]?\s*(?:INR|RS\.?|₹)?\s*([0-9,]+(?:\.\d{1,2})?)',
        text,
        re.IGNORECASE
    )

    invoice_match = re.search(
        r'(?:INVOICE|INV)\s*(?:NO|NUMBER|#)?\s*[:\-]?\s*([A-Z0-9/-]+)',
        text,
        re.IGNORECASE
    )

    email_match = re.search(
        r'[\w.+-]+@[\w-]+\.[\w.-]+',
        text
    )

    phone_match = re.search(
        r'\b(?:\+91[\s-]?)?[6-9]\d{9}\b',
        text
    )

    if date_match:
        fields["Date"] = date_match.group(0)

    if total_match:
        fields["Total"] = total_match.group(1)

    if invoice_match:
        fields["Invoice Number"] = invoice_match.group(1)

    if email_match:
        fields["Email"] = email_match.group(0)

    if phone_match:
        fields["Phone"] = phone_match.group(0)

    return fields


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <h2 style='font-family:Space Grotesk'>
            DocuMind <span style='color:#8193FF'>AI</span>
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.caption("DOCUMENT INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Document Workspace",
            "History",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**SYSTEM STATUS**")

    st.success("Application online")

    st.caption("OCR Engine: CRNN")
    st.caption("Classification: Not enabled")
    st.caption("Version 1.0.0")

    st.divider()

    st.caption("DocuMind AI | Built with PyTorch")


# ==================================================
# MAIN HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">
        DOCUMENT INTELLIGENCE PLATFORM
    </div>

    <div class="hero-title">
        Turn documents into data.
    </div>

    <div class="hero-subtitle">
        Upload, process, extract and organize information
        from your documents using deep learning.
    </div>
</div>
""", unsafe_allow_html=True)


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.subheader("Workspace Overview")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">
                DOCUMENTS PROCESSED
            </div>
            <div class="metric-value">
                {len(st.session_state.history)}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">
                OCR ENGINE
            </div>
            <div class="metric-value">
                CRNN
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">
                CLASSIFICATION
            </div>
            <div class="metric-value">
                Coming Soon
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class="section-card">
        <h3>Document Workspace</h3>
        <p style="color:#AAB8D2">
            Upload a document and let DocuMind AI extract
            its text and identify useful information.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "Open Document Workspace",
        use_container_width=True
    ):

        st.session_state.navigate_workspace = True
        st.rerun()


# ==================================================
# DOCUMENT WORKSPACE
# ==================================================

elif page == "Document Workspace" or st.session_state.navigate_workspace:

    st.session_state.navigate_workspace = False

    st.subheader("Document Workspace")

    uploaded_file = st.file_uploader(
        "Upload your document",
        type=["png", "jpg", "jpeg", "pdf"],
        help="Supported formats: PNG, JPG, JPEG and PDF"
    )

    if uploaded_file:

        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name

        st.markdown("#### Document Preview")

        # PDF PROCESSING

        if filename.lower().endswith(".pdf"):

            pages = pdf_to_images(file_bytes)

            if not pages:
                st.error("No pages found in this PDF.")
                st.stop()

            st.caption(
                f"PDF contains {len(pages)} page(s)."
            )

            preview_page = st.selectbox(
                "Preview page",
                range(len(pages)),
                format_func=lambda x: f"Page {x + 1}"
            )

            st.image(
                pages[preview_page],
                use_container_width=True
            )

        # IMAGE PROCESSING

        else:

            image = Image.open(
                BytesIO(file_bytes)
            ).convert("RGB")

            pages = [image]

            st.image(
                image,
                use_container_width=True
            )

        st.write("")

        # OCR BUTTON

        if st.button(
            "Run OCR Extraction",
            use_container_width=True
        ):

            if not MODEL_PATH.exists():

                st.error(
                    f"Model checkpoint not found: {MODEL_PATH}"
                )

                st.stop()

            try:

                with st.spinner("Loading CRNN OCR engine..."):

                    ocr = load_ocr_model(MODEL_PATH)

                all_page_text = []

                progress = st.progress(0)

                status = st.empty()

                for index, page_image in enumerate(pages):

                    status.write(
                        f"Processing page {index + 1} "
                        f"of {len(pages)}..."
                    )

                    lines = predict_page(
                        page_image,
                        ocr
                    )

                    page_text = "\n".join(lines)

                    all_page_text.append(
                        f"--- Page {index + 1} ---\n{page_text}"
                    )

                    progress.progress(
                        (index + 1) / len(pages)
                    )

                extracted_text = "\n\n".join(
                    all_page_text
                )

                st.session_state.extracted_text = extracted_text

                st.session_state.last_filename = filename

                st.session_state.editor_version += 1

                editor_key = (
                    f"editable_extracted_text_"
                    f"{st.session_state.editor_version}"
                )

                st.session_state[editor_key] = extracted_text

                st.session_state.history.append({
                    "filename": filename,
                    "text": extracted_text,
                    "pages": len(pages)
                })

                status.success(
                    "OCR processing completed."
                )

            except Exception as error:

                st.error(
                    f"OCR processing failed: {error}"
                )

    # ==================================================
    # EXTRACTION RESULTS
    # ==================================================

    if st.session_state.extracted_text:

        st.divider()

        st.subheader("Extraction Results")

        editor_key = (
            f"editable_extracted_text_"
            f"{st.session_state.editor_version}"
        )

        extracted_text = st.text_area(
            "Extracted text",
            height=300,
            key=editor_key
        )

        st.session_state.extracted_text = extracted_text

        # FIELD EXTRACTION

        fields = extract_fields(extracted_text)

        st.subheader("Smart Field Extraction")

        field_columns = st.columns(2)

        for index, (key, value) in enumerate(fields.items()):

            with field_columns[index % 2]:

                display_value = (
                    html.escape(str(value))
                    if value
                    else "Not detected"
                )

                st.markdown(
                    f"""
                    <div class="metric-card"
                         style="margin-bottom:12px">

                        <div class="metric-label">
                            {html.escape(key.upper())}
                        </div>

                        <div style="font-size:17px;margin-top:9px">
                            {display_value}
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

        # EXPORT

        st.subheader("Export Results")

        json_data = {
            "filename": st.session_state.last_filename,
            "extracted_text": extracted_text,
            "fields": fields
        }

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download TXT",
                data=extracted_text,
                file_name="documind_extraction.txt",
                mime="text/plain",
                use_container_width=True
            )

        with col2:

            st.download_button(
                "Download JSON",
                data=json.dumps(
                    json_data,
                    indent=4,
                    ensure_ascii=False
                ),
                file_name="documind_extraction.json",
                mime="application/json",
                use_container_width=True
            )


# ==================================================
# HISTORY
# ==================================================

elif page == "History":

    st.subheader("Processing History")

    if not st.session_state.history:

        st.info(
            "No documents have been processed yet."
        )

    else:

        for item in reversed(st.session_state.history):

            with st.expander(item["filename"]):

                st.write(
                    f"Pages processed: {item['pages']}"
                )

                st.text(item["text"][:3000])


# ==================================================
# ABOUT
# ==================================================

elif page == "About":

    st.subheader("About DocuMind AI")

    st.markdown("""
    DocuMind AI is a deep learning-based document
    intelligence application.

    **Core Technologies**

    - Python
    - PyTorch
    - Convolutional Recurrent Neural Network
    - Connectionist Temporal Classification
    - OpenCV
    - Streamlit
    - PyMuPDF

    **Current Capabilities**

    - Document image processing
    - PDF processing
    - Text-line segmentation
    - OCR inference
    - Rule-based field extraction
    - Structured JSON export

    Document classification and trained entity extraction
    are planned for future versions.
    """)
