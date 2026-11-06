# Assignment 3.8 — Golden set và 3 RAG evals

`golden_questions.json` chứa **20 câu tiếng Anh** cho corpus Attention Is All You Need của 3.2: 10 câu cũ và 10 câu mới về FFN, head dimensions, positional encodings, training và regularization. Mỗi câu có answer, evidence nguyên văn, offsets; checksum buộc bộ câu hỏi khớp corpus.

## Chạy

```bash
source .venv/bin/activate
python -m pip install -r phase3/3.8_RAG_Evals/requirements.txt

# Kiểm tra wiring cả 20 câu: retrieval/BGE thật, answer + judge dùng fixture:
python phase3/3.8_RAG_Evals/evaluate.py --demo

# Kiểm tra trước 2 câu bằng LLM thật:
python phase3/3.8_RAG_Evals/evaluate.py --limit 2

# Chạy đủ 20 câu thật, khoảng 60 LLM calls (1 answer + 2 judge / câu):
python phase3/3.8_RAG_Evals/evaluate.py

# Có thể thêm --langfuse để gửi traces như bài 3.7
```

Dùng `.env` và BGE cache chung. Lần đầu chưa có cache thì model được tải. Kết quả ở `outputs/results.json`, log ở `outputs/events.jsonl`. Mỗi lần ghi đè results; JSONL append để giữ lịch sử. Không có điểm “đạt” tùy tiện; xem từng chỉ số và các trường hợp lỗi.

## Ba chỉ số

| Chỉ số | Cách tính |
|---|---|
| Faithfulness | LLM tách answer thành factual claims, chấm từng claim có được context hỗ trợ không. Score = supported claims / total claims. Không có claim thì `null`. |
| Answer Relevance | Cosine giữa BGE embeddings của question và answer, cùng encoding không có query prefix; khoảng [-1, 1]. |
| Context Precision | LLM gắn relevant true/false cho từng chunk theo question. Score = số chunk hữu ích / số chunk trả về. |

Faithfulness chỉ dựa vào retrieved context, không đưa gold answer cho judge. Context precision chấm toàn bộ chunk, không đòi mỗi chunk chứa trọn đáp án. Đây là tỷ lệ relevance theo đề bài, không phải rank-weighted average precision. Empty retrieval được chấm precision bằng 0.

Answer relevance đo tương đồng ngữ nghĩa, **không chứng minh đáp án đúng**. Faithfulness không đồng nghĩa đúng ngoài đời nếu corpus sai. LLM-as-judge có thể sai hoặc bị ảnh hưởng cách viết, nên lưu claims, relevance labels và lý do để kiểm tra thủ công. Dùng cùng endpoint/model cho answer và judge cho đơn giản; không coi judge là đánh giá độc lập tuyệt đối.

`--demo` dùng gold answer và judge fixtures dựa trên evidence containment để kiểm tra luồng. Nó vẫn chạy retrieval và cosine embeddings thật, nhưng điểm faithfulness/precision demo **không phải kết quả LLM-as-judge**. Chế độ thật mới dùng model sinh answer và chấm nội dung. Lỗi API/JSON của một câu được ghi riêng, không đổi thành điểm 0 hoặc âm thầm bỏ qua; averages chỉ trên câu thành công, kèm tổng số lỗi.

Để xem dashboard cho evals:

```bash
python phase3/3.7_Observability/dashboard.py \
  --input phase3/3.8_RAG_Evals/outputs/events.jsonl \
  --output phase3/3.8_RAG_Evals/outputs/dashboard.html
```
