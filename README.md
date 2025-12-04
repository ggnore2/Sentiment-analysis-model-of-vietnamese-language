# Vietnamese Sentiment Analyzer

## Mô tả
Ứng dụng phân tích cảm xúc văn bản tiếng Việt sử dụng mô hình PhoBERT fine-tuned.

## Cài đặt

### 1. Cài đặt dependencies:
pip install streamlit pandas underthesea transformers torch sqlite3

### 2. Tải model về cục bộ:
python download_model.py

### 3. Chạy ứng dụng:
streamlit run SeminarChuyenDe.py