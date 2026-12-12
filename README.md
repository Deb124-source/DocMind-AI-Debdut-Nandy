
# DocuMind AI

DocuMind AI is a deep learning-based document intelligence application that extracts text and structured information from uploaded documents.

## Features

- Document image and PDF upload
- Text-line segmentation
- CRNN-based OCR
- Editable extracted text
- Rule-based field extraction
- TXT and JSON export
- Session-based processing history

## Technology Stack

- Python
- PyTorch
- CRNN
- Connectionist Temporal Classification (CTC)
- OpenCV
- Streamlit
- PyMuPDF

## Project Structure

```text
DocuMind-AI/
├── app.py
├── app/
├── src/
│   ├── model.py
│   ├── preprocessing.py
│   ├── decoder.py
│   ├── ocr.py
│   └── document_processor.py
├── models/
│   └── crnn_best.pth
├── requirements.txt
├── packages.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/DocuMind-AI.git
cd DocuMind-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the trained checkpoint at:

```text
models/crnn_best.pth
```

Run the application:

```bash
streamlit run app.py
```

## Current Limitations

- OCR performance depends on document quality and layout.
- The CRNN was trained on synthetic receipt text-line images.
- Complex multi-column layouts may not be segmented correctly.
- Document classification is not yet implemented.
- Structured field extraction currently uses regular expressions.

## Future Improvements

- Document classification
- Named Entity Recognition
- Improved document layout analysis
- Table extraction
- Model evaluation on real-world documents
- API integration
- Docker deployment

## Author

Debdut Nandy
