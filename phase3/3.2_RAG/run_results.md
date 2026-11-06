# Kết quả Assignment 3.2 — RAG from scratch

Chạy lúc `2026-10-11T06:04:53.847605+00:00` trên [Attention Is All You Need v7](https://arxiv.org/html/1706.03762v7). Bản clean text có 31,283 ký tự; SHA-256: `269f60bca3f422162471983ddef37003484326761e4347ba62e1317eb86aa504`.

Embedding: [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), 384 chiều, CPU; vector L2-normalized. Mỗi chiến lược tạo embedding một lần rồi dùng chung cho hai cách search. Không overlap, reranker hay fine-tuning.

HNSW tự cài: `M=8`, `efConstruction=64`, `efSearch=32`, `seed=42`.

## Sáu cấu hình retrieval

| Chunking | Search | Số chunk | Token TB/chunk | Recall@5 | Search p50 (ms) | Token context TB |
|---|---|---:|---:|---:|---:|---:|
| fixed_256 | brute_force | 32 | 248.3 | 7/10 | 0.0036 | 1280.0 |
| fixed_256 | hnsw | 32 | 248.3 | 7/10 | 0.0676 | 1280.0 |
| fixed_512 | brute_force | 16 | 494.5 | 8/10 | 0.0033 | 2560.0 |
| fixed_512 | hnsw | 16 | 494.5 | 8/10 | 0.0354 | 2560.0 |
| recursive | brute_force | 31 | 256.2 | 9/10 | 0.0037 | 1269.4 |
| recursive | hnsw | 31 | 256.2 | 9/10 | 0.0605 | 1269.4 |

## Cách đo

- **Recall@5:** tỷ lệ trong 10 câu hỏi có ít nhất một chunk top-5 chứa trọn một evidence được chấp nhận. Đây là Hit@5/Success@5. Ground truth dùng offset ký tự và checksum tài liệu, không dùng chunk ID. Q08 có thêm hai evidence thay thế vì thông tin GPU được nhắc lại ở nhiều vị trí.
- Brute-force và HNSW được chấm độc lập bằng cùng bộ ground truth, cùng quy tắc chứa evidence và cùng top-k = 5.
- Token/chunk tính bằng tokenizer BGE, gồm token đặc biệt; Fixed-512 có tối đa 512 token input. Query được thêm instruction của BGE; passage không thêm prefix.
- Token context là tổng số token BGE của các chunk top-5, không phải số token prompt do API LLM tính phí.
- Latency chỉ tính search sau warmup, loại thời gian embedding/API; mỗi cấu hình đo 200 lượt tìm kiếm.

## Các câu trượt

- **fixed_256 / brute_force:** Q02 (evidence_split), Q04 (evidence_split), Q09 (retrieval_miss).
- **fixed_256 / hnsw:** Q02 (evidence_split), Q04 (evidence_split), Q09 (retrieval_miss).
- **fixed_512 / brute_force:** Q05 (retrieval_miss), Q09 (retrieval_miss).
- **fixed_512 / hnsw:** Q05 (retrieval_miss), Q09 (retrieval_miss).
- **recursive / brute_force:** Q09 (retrieval_miss).
- **recursive / hnsw:** Q09 (retrieval_miss).

## Chi phí index

| Chunking | Embed (ms) | Xây HNSW (ms) | Vector NumPy (bytes) | Cạnh đồ thị có hướng | Khoảng cách HNSW TB/query |
|---|---:|---:|---:|---:|---:|
| fixed_256 | 505.5 | 3.3 | 49152 | 415 | 32.0 |
| fixed_512 | 562.2 | 0.6 | 24576 | 184 | 16.0 |
| recursive | 602.9 | 2.4 | 47616 | 408 | 31.0 |

## Giới hạn của phép đo

Top-5 chunk dài có thể chứa nhiều văn bản hơn top-5 chunk ngắn; cần đọc Recall@5 cùng lượng token context. Quy tắc chứa trọn evidence sẽ tính trượt nếu evidence bị cắt đôi, kể cả khi cả hai nửa đều được retrieve.

Đây là một bài báo với 10 câu hỏi; mỗi câu tương ứng 10 điểm phần trăm. HNSW bằng Python có overhead và có thể chậm hơn phép nhân NumPy trên corpus nhỏ này. Không suy rộng thành kết luận về tốc độ ANN trên dữ liệu lớn.

Bảng trên chỉ đo retrieval; lệnh evaluate không gọi LLM. Luồng ghép prompt và gọi API có kiểm thử bằng HTTP server cục bộ. Kết quả gọi LLM thật được ghi riêng khi kiểm chứng dịch vụ.

Chi tiết từng câu, top-5 ID, score, phiên bản thư viện và số phép tính khoảng cách nằm trong [results.json](./results.json).

Trong lần chạy này, HNSW đã tính khoảng cách tới toàn bộ vector cho mỗi query. Với số chunk nhỏ hơn hoặc bằng efSearch, lần chạy này chưa thể hiện mức tiết kiệm tìm kiếm của HNSW.

## Kiểm chứng LLM API thật

Gọi Gemini / `gemini-3.1-flash-lite` lúc `2026-10-10T21:26:01.803971+00:00` với `recursive + hnsw` thành công. Câu hỏi về số attention head nhận được đáp án 8, kèm dẫn nguồn chunk. Đây là một câu kiểm chứng luồng RAG, chưa phải đánh giá generation trên cả 10 câu hỏi.

Chi tiết: [generation_result.json](./generation_result.json). File không chứa API key.
