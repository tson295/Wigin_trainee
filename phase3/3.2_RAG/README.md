# Assignment 3.2 — RAG from scratch

Pipeline: lấy HTML của **Attention Is All You Need** → làm sạch → chia chunk theo 3 cách → embedding bằng BGE → lưu vector trong NumPy → tìm top-5 bằng brute-force hoặc HNSW tự cài → ghép prompt và gọi LLM API.


## Chạy bằng venv hiện có

Từ **gốc repo `Wigin_training`**, kích hoạt `.venv` đã có:

```bash
source .venv/bin/activate
python phase3/3.2_RAG/rag_from_scratch.py evaluate
```

Các dependency cần thiết đã được cài trong venv này. [`requirements.txt`](./requirements.txt) ghi lại đúng các phiên bản đang dùng; không cần tạo môi trường mới hay cài lại khi chạy bài. Model BGE tải một lần vào cache Hugging Face, sau đó dùng lại. Không lưu weights trong repo.

Lệnh `evaluate` chạy **đủ 6 cấu hình**, không cần LLM API key. Kết quả được ghi vào [`results.json`](./results.json) và [`run_results.md`](./run_results.md).

## Kiến trúc

```mermaid
flowchart TD
    A[Attention Is All You Need — arXiv HTML v7] --> B[requests + BeautifulSoup]
    B --> C[Clean text + source checksum]
    C --> D[Fixed-256]
    C --> E[Fixed-512]
    C --> F[Recursive — tối đa 300 token]
    D --> G[BGE-small-en-v1.5 — 384 chiều]
    E --> G
    F --> G
    G --> H[NumPy vectors + chunk metadata trong RAM]
    Q[Câu hỏi + BGE query instruction] --> V[Query vector]
    H --> I[Brute-force cosine]
    H --> J[HNSW tự cài]
    V --> I
    V --> J
    I --> K[Top-5 chunks]
    J --> K
    K --> L[Recall@5 so với ground truth]
    K --> M[System prompt + Context + Question]
    M --> N[LLM API → Answer]
```

Mỗi cách chunking có một bộ vector riêng. Brute-force và HNSW của **cùng cách chunking** dùng chung bộ vector, cùng query vector và cùng top-k = 5. Không có reranker, fine-tuning hay vector database bên ngoài.

## Dữ liệu và chunking

- Nguồn: [Attention Is All You Need, arXiv HTML v7](https://arxiv.org/html/1706.03762v7). HTML gốc, clean text và metadata nằm trong [`data/`](./data/). Chạy lại sử dụng snapshot đã lưu; checksum giúp phát hiện dữ liệu bị sửa.
- Parser chỉ lấy nội dung trong article, bỏ menu, tác giả, footnote và bibliography. Công thức MathML được thay bằng `alttext` LaTeX để không lặp phần hiển thị và annotation. Các bảng được giữ dưới dạng dòng văn bản.
- **Fixed-256 / Fixed-512:** chia theo cửa sổ token liên tiếp, không overlap. Con số 256/512 là giới hạn của **toàn bộ input**, gồm hai token đặc biệt của BGE; tương ứng tối đa 254/510 token nội dung. Chunk cuối có thể ngắn hơn.
- **Recursive:** tách lần lượt theo đoạn → dòng → câu → khoảng trắng; mảnh vẫn quá dài được chia theo token. Sau đó gộp các mảnh liền kề tới tối đa 300 token input. Không overlap.
- Mỗi chunk giữ `id`, `start`, `end`, `text` và `tokens`. `start`/`end` là offset ký tự trong clean text, theo khoảng `[start, end)`. Ghép tất cả chunk theo thứ tự phải khôi phục nguyên văn tài liệu.

Giới hạn 512 token và vector 384 chiều của model được xác nhận trong [model card BGE](https://huggingface.co/BAAI/bge-small-en-v1.5). Script kiểm tra token trước khi embed để tránh bị cắt âm thầm. Query thêm instruction `Represent this sentence for searching relevant passages: `; passage không thêm prefix. Cả hai được chuẩn hóa L2, nên dot product bằng cosine similarity.

Để tải lại nguồn có chủ đích:

```bash
python phase3/3.2_RAG/rag_from_scratch.py fetch --refresh
```

Nếu clean text thay đổi, bộ câu hỏi cũ sẽ bị từ chối vì checksum không còn khớp; cần cập nhật ground truth trước khi đánh giá lại.

## Brute-force và HNSW

[`rag_from_scratch.py`](./rag_from_scratch.py) tính brute-force bằng `vectors @ query`. Điểm giảm dần quyết định thứ hạng; khi bằng điểm thì ưu tiên ID nhỏ hơn.

[`hnsw.py`](./hnsw.py) tự cài đồ thị HNSW bằng Python/NumPy, theo [Malkov & Yashunin](https://arxiv.org/abs/1603.09320):

1. Gán tầng ngẫu nhiên theo phân phối giảm mũ, có seed cố định.
2. Chèn từng vector: đi greedy ở tầng trên, tìm ứng viên bằng hai heap ở từng tầng dưới.
3. Chọn láng giềng có xét độ đa dạng, thêm liên kết hai chiều rồi giới hạn số cạnh. Bước pruning có thể làm liên kết không còn đối xứng.
4. Khi query: đi greedy từ tầng cao nhất, rồi tìm best-first ở tầng 0 với `efSearch`; trả về tối đa 5 kết quả.

Không dùng FAISS, hnswlib, LangChain hoặc LlamaIndex; không có bước fallback sang brute-force bên trong HNSW. Store và index hoạt động trong RAM, được xây lại mỗi lần chạy.

Tham số mặc định: `M=8`, `efConstruction=64`, `efSearch=32`, `seed=42`. Có thể truyền các giá trị khác:

```bash
python phase3/3.2_RAG/rag_from_scratch.py evaluate \
  --m 8 --ef-construction 64 --ef-search 16 --seed 42 \
  --output /tmp/rag_ef16.json --report /tmp/rag_ef16.md
```

Corpus này chỉ có 16–32 chunk; `efSearch=32` có thể khiến HNSW duyệt cả tập vector. Kết quả của corpus nhỏ này chưa thể hiện lợi thế tốc độ của HNSW trên dữ liệu lớn.

## Ground truth và Recall@5

[`questions.json`](./questions.json) chứa **10 câu hỏi tiếng Anh**, mỗi câu có đáp án chuẩn, evidence nguyên văn và offset ký tự. Q08 có thêm hai evidence thay thế vì thông tin về GPU xuất hiện ở nhiều chỗ trong bài báo. Dùng tiếng Anh để phù hợp với tài liệu và model `bge-small-en`. Cùng bộ câu hỏi được dùng cho cả 6 cấu hình.

**Recall@5 của bài:** một câu được tính trúng nếu **một chunk trong top-5 chứa trọn ít nhất một evidence được chấp nhận**.

```text
Recall@5 = số câu trúng / 10
```

Chỉ số này cũng được gọi là Hit@5/Success@5. Ground truth không gắn với chunk ID vì mỗi chiến lược chia ra các chunk khác nhau. Báo cáo phân biệt `evidence_split` (không chunk nào chứa trọn một evidence hợp lệ) và `retrieval_miss` (có chunk chứa trọn nhưng không nằm trong top-5).

Brute-force và HNSW đều được chấm **Recall@5 so với cùng ground truth**. Mỗi cách search tự lấy top-5 rồi kiểm tra evidence; brute-force không được mặc định điểm 100%. Phép đo này chưa đánh giá chất lượng câu trả lời do LLM sinh ra.

Cột token context là tổng số token BGE của các chunk top-5, dùng để so sánh lượng văn bản giữa các cấu hình; đây không phải số token prompt do API LLM tính phí.

## Truy vấn và sinh câu trả lời

Xem top-5 trước, không cần API:

```bash
python phase3/3.2_RAG/rag_from_scratch.py ask \
  "How many attention heads does the base Transformer use?" \
  --strategy recursive --search hnsw --retrieve-only
```

Có thể đổi `--strategy` thành `fixed_256`/`fixed_512`, hoặc `--search` thành `brute_force`.

Để sinh câu trả lời, cấu hình `LLM_API_URL` là URL đầy đủ của endpoint **Chat Completions-compatible**, `LLM_MODEL` là model ID mà dịch vụ hỗ trợ, và `LLM_API_KEY` là key nếu dịch vụ yêu cầu. Script cũng nhận `OPENAI_API_KEY` nếu `LLM_API_KEY` chưa được đặt. Sau đó chạy:

```bash
python phase3/3.2_RAG/rag_from_scratch.py ask \
  "How many attention heads does the base Transformer use?" \
  --strategy recursive --search hnsw
```

Cũng có thể truyền endpoint/model qua `--api-url` và `--llm-model`. Prompt yêu cầu chỉ trả lời từ context, dẫn chunk ID, và nói không biết nếu thiếu bằng chứng. Hàm API gửi HTTP POST gồm `model` và `messages`, rồi lấy `choices[0].message.content`.

### Dùng Gemini free tier

Gemini hỗ trợ [endpoint Chat Completions-compatible](https://ai.google.dev/gemini-api/docs/openai), nên dùng trực tiếp với phần HTTP hiện có, không cần thêm SDK. `gemini-3.1-flash-lite` có [free tier](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.1-flash-lite); khả năng gọi còn phụ thuộc quota của project.

Từ gốc repo, sao chép cấu hình mẫu:

```bash
cp .env.example .env
```

Điền key của bạn vào `LLM_API_KEY` trong `.env` ở gốc repo. Nếu đã có `.env` dùng chung thì dùng lại, không cần sao chép mẫu.

Script tự nạp file này bằng `python-dotenv`, kể cả khi chạy từ thư mục khác. Biến môi trường đã đặt sẵn được ưu tiên. `.env` được ignore bởi Git và dùng chung cho tất cả phase.

**Trạng thái kiểm chứng:** đã chạy retrieval với model thật và toàn bộ 6 cấu hình. 12 bài kiểm thử đã qua, gồm parser, chunking bằng tokenizer BGE thật, HNSW trên 400 vector, phép đo và HTTP API cục bộ. Đã gọi Gemini thật với `gemini-3.1-flash-lite`, dùng Recursive + HNSW; câu hỏi về số attention head nhận đáp án **8**, kèm `[Chunk 10]`. Kết quả lưu tại [generation_result.json](./generation_result.json); đây là một câu kiểm chứng luồng RAG, chưa phải đánh giá generation trên cả 10 câu. API key chỉ được dùng trong process kiểm chứng và không lưu vào file dự án.

## Các file chính

| File/thư mục | Vai trò |
|---|---|
| `rag_from_scratch.py` | Fetch/parse, chunking, embedding, brute-force, evaluation, prompt và LLM API |
| `hnsw.py` | Index HNSW tự cài |
| `data/` | Snapshot HTML, clean text, nguồn và checksum |
| `questions.json` | 10 câu hỏi và ground truth |
| `results.json` | Kết quả thực chạy, gồm chi tiết top-5 từng câu |
| `run_results.md` | Bảng so sánh và cách diễn giải |
| `generation_result.json` | Kết quả gọi Gemini thật, không chứa key |
| `../../.env.example` | Cấu hình mẫu để tạo `.env` dùng chung ở gốc repo |
| `requirements.txt` | Phiên bản dependency của venv hiện tại |
