import streamlit as st
import sqlite3
import pandas as pd
from underthesea import word_tokenize
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


# -------------------------
# Preprocessing
# -------------------------
def lowercase(text):
    return text.lower()


def tokenize(text):
    return word_tokenize(text, format="text")


def replace(text):
    replacement_dict = {
        "rat": "rất",
        "nhieu": "nhiều",
        "dc": "được",
        "thik": "thích",
        "dang": "đang",
        "hocj": "học",
        "gioi": "giỏi",
        "tot": "tốt",
        "xau": "xấu",
        "vuii": "vui",
        "buon": "buồn",
        "nhuw": "như",
        "coi": "có",
        "diu": "dịu",
        "khoang": "khoảng",
        "dungj": "đúng",
        "hoanthien": "hoàn thiện",
        "camon": "cảm ơn",
        "moi": "mới",
    }
    for key, value in replacement_dict.items():
        text = text.replace(key, value)
    return text


def limit_characters(text, length=50):
    return text[:length]


# -------------------------
# Sentiment Analyzer
# -------------------------
class VietnameseSentimentAnalyzer:
    def __init__(self):
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                "./models/phobert-sentiment", local_files_only=True
            )
            tokenizer = AutoTokenizer.from_pretrained(
                "./models/phobert-sentiment", local_files_only=True
            )
        except:
            model = AutoModelForSequenceClassification.from_pretrained(
                "vinai/phobert-base"
            )
            tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")

        sentiment_pipeline = pipeline(
            "sentiment-analysis", model=model, tokenizer=tokenizer
        )
        self.sentiment_analyzer = sentiment_pipeline

    def preprocess_text(self, text):
        for processor in [lowercase, replace, tokenize, limit_characters]:
            text = processor(text)
        return text

    def map_label(self, label):
        label = label.lower()
        if "pos" in label or "positive" in label:
            return "POSITIVE"
        elif "neg" in label or "negative" in label:
            return "NEGATIVE"
        else:
            return "NEUTRAL"

    def analyze_sentiment(self, text):
        text = self.preprocess_text(str(text))
        result = self.sentiment_analyzer(text)[0]
        predicted_label = self.map_label(result["label"])
        if result["score"] < 0.5:
            predicted_label = "NEUTRAL"
        return predicted_label

    def analyze(self, text):
        text = str(text).strip()
        if len(text) == 0:
            return {"error": True, "message": "Trường trống"}
        elif len(text) < 5:
            return {"error": True, "message": "Số ký tự dưới 5 ký tự"}

        try:
            sentiment = self.analyze_sentiment(text)
            return {"text": text, "sentiment": sentiment, "error": False}
        except Exception as e:
            return {"error": True, "message": f"Lỗi phân tích: {str(e)}"}


# -------------------------
# Database
# -------------------------
class SentimentDatabase:
    def __init__(self):
        self.conn = sqlite3.connect("SentimentDatabase.db", check_same_thread=False)
        self.cur = self.conn.cursor()
        self.cur.execute(
            """
            CREATE TABLE IF NOT EXISTS Sentiment (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """
        )
        self.conn.commit()

    def insert(self, text, sentiment):
        self.cur.execute(
            "INSERT INTO Sentiment (text, sentiment) VALUES (?, ?)", (text, sentiment)
        )
        self.conn.commit()

    def get_records(self, limit=50):
        return self.cur.execute(
            "SELECT id, text, sentiment, timestamp FROM Sentiment ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()


# -------------------------
# Test Cases from Requirements
# -------------------------
TEST_CASES = [
    {"input": "Hôm nay tôi rất vui", "expected": "POSITIVE"},
    {"input": "Món ăn này dở quá", "expected": "NEGATIVE"},
    {"input": "Thời tiết binh thường", "expected": "NEUTRAL"},
    {"input": "Rất vui hôm nay", "expected": "POSITIVE"},
    {"input": "Công việc ổn định", "expected": "NEUTRAL"},
    {"input": "Phim này hay lắm", "expected": "POSITIVE"},
    {"input": "Tôi buồn vì thất bại", "expected": "NEGATIVE"},
    {"input": "Ngày mai đi học", "expected": "NEUTRAL"},
    {"input": "Cảm ơn bạn rất nhiều", "expected": "POSITIVE"},
    {"input": "Mệt mỏi quá hôm nay", "expected": "NEGATIVE"},
]


# -------------------------
# Loading model
# -------------------------
loading_model_info = st.empty()
loading_model_info.info("Đang triển khai mô hình...")


@st.cache_resource
def load_analyzer():
    return VietnameseSentimentAnalyzer()


analyzer = load_analyzer()

loading_model_info.empty()

# -------------------------
# Loading database
# -------------------------
loading_database_info = st.empty()
loading_database_info.info("Đang triển khai database...")

db = SentimentDatabase()

loading_database_info.empty()

# -------------------------
# Streamlit App with Tabs
# -------------------------
st.set_page_config(page_title="Vietnamese Sentiment Analyzer", layout="centered")
st.title("Vietnamese Sentiment Analyzer")

# Create tabs
tab1, tab2, tab3 = st.tabs(["Phân tích", "Bộ Test Case", "Lịch sử"])

with tab1:
    st.header("Phân tích Cảm xúc")
    st.write("Nhập văn bản tiếng việt để phân tích cảm xúc")

    # Input section
    user_input = st.text_area("Nhập văn bản:", height=120, key="main_input")

    if st.button("Phân tích", key="analyze_btn"):
        result = analyzer.analyze(user_input)
        if result["error"]:
            st.error(result["message"])
        else:
            st.success(f"Kết quả: {result['sentiment']}")
            db.insert(result["text"], result["sentiment"])

            # Show preprocessing details
            with st.expander("Xem chi tiết tiền xử lý"):
                processed = analyzer.preprocess_text(user_input)
                st.write(f"Văn bản gốc: {user_input}")
                st.write(f"Sau tiền xử lý: {processed}")

with tab2:
    st.header("Bộ Test Case (10 Câu)")
    st.write("Kiểm tra hiệu suất mô hình trên 10 câu")

    if st.button("Chạy Toàn bộ Test Case", type="primary"):
        results = []
        correct_count = 0

        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, test_case in enumerate(TEST_CASES):
            status_text.text(f"Đang kiểm tra câu {i+1}/10: '{test_case['input']}'")

            # Analyze sentiment
            actual = analyzer.analyze_sentiment(test_case["input"])
            is_correct = actual == test_case["expected"]

            if is_correct:
                correct_count += 1

            results.append(
                {
                    "STT": i + 1,
                    "Câu đầu vào": test_case["input"],
                    "Kết quả mong đợi": test_case["expected"],
                    "Kết quả thực tế": actual,
                    "Trạng thái": "Đúng" if is_correct else "Sai",
                }
            )

            progress_bar.progress((i + 1) / 10)

        status_text.text("Hoàn thành!")

        # Display results table
        st.subheader("Kết quả kiểm tra")
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Calculate and display accuracy
        accuracy = (correct_count / len(TEST_CASES)) * 100
        st.metric("Độ chính xác", f"{accuracy:.1f}%")

        # Performance assessment
        col1, col2 = st.columns(2)
        with col1:
            if accuracy >= 65:
                st.success("ĐẠT: Mô hình đạt yêu cầu (≥65%)")
            else:
                st.error("KHÔNG ĐẠT: Mô hình cần cải thiện")

        with col2:
            st.info(f"Đúng: {correct_count}/10 | Sai: {10-correct_count}/10")

        # Error analysis
        errors = [r for r in results if r["Trạng thái"] == "Sai"]
        if errors:
            st.subheader("Phân tích Lỗi")
            for error in errors:
                st.write(f"- Câu {error['STT']}: '{error['Câu đầu vào']}'")
                st.write(
                    f"  - Mong đợi: {error['Kết quả mong đợi']}, Thuc te: {error['Kết quả thực tế']}"
                )

    st.divider()
    st.subheader("Kiểm tra Cá nhân")
    selected_test = st.selectbox(
        "Chon cau kiem tra:",
        options=range(len(TEST_CASES)),
        format_func=lambda x: f"{x+1}. {TEST_CASES[x]['input']}",
        key="test_selector",
    )

    if st.button("Kiểm tra Câu này"):
        test_case = TEST_CASES[selected_test]
        actual = analyzer.analyze_sentiment(test_case["input"])

        col1, col2 = st.columns(2)
        with col1:
            st.write("Kết quả mong đợi:")
            st.info(test_case["expected"])
        with col2:
            st.write("Kết quả thực tế:")
            if actual == test_case["expected"]:
                st.success(actual)
            else:
                st.error(actual)

        # Show preprocessing
        processed = analyzer.preprocess_text(test_case["input"])
        st.write(f"Sau tiền xử lý: {processed}")

with tab3:
    st.header("Lịch sử Phân tích")
    records = db.get_records(limit=50)

    if records:
        st.write(f"Hiện thị {len(records)} bản ghi gần nhất:")

        for id, text, sentiment, timestamp in records:

            st.write(f"#{id} — {timestamp}")
            st.write(f"- Văn bản: {text}")
            st.write(f"- Kết quả: {sentiment}")
            st.write("---")
    else:
        st.info("Chưa có lịch sử phân tích nào")
