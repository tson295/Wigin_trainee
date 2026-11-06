# Assignment 3.1 — DPO với model nhỏ

Mục tiêu: chọn dataset preference, train DPO và hiểu loss. Không tối ưu chất lượng model.

- **Model:** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), train toàn bộ trọng số.
- **Dataset:** [TRL UltraFeedback Binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized), nguồn khoảng 62 nghìn cặp; shuffle seed 42, lọc lấy 2.000 train + 200 eval. Chỉ giữ cặp có điểm chosen cao hơn rejected, đáp án khác nhau, cùng prompt; loại prompt trùng. Giữ nguyên đáp án, tối đa 256 token prompt và 256 token mỗi đáp án. Đây là tập con thiên về các câu ngắn, không phải toàn bộ dataset.
- **Chạy:** batch size **4 cặp** (8 sequences chosen/rejected), 500 optimizer steps/epoch, tối đa 3 epoch. Learning rate `5e-6`, beta `0.1`, seed 42. Lưu loss batch mỗi step; đo mean loss trên **200 train cố định + 200 val cố định** ở bước 0 và mỗi **25 steps**, rồi vẽ hai đường đó. Early stopping patience 3 lần eval, chỉ được dừng sau ít nhất 1 epoch. Checkpoint giữ eval loss thấp nhất, kể cả checkpoint ban đầu nếu training không cải thiện.
- **Code:** [notebook độc lập](assignment-3-1.ipynb) hoặc [script](dpo_manual.py).

## Vì sao DPO loss như vậy?

```text
policy_gap = log P_policy(chosen|prompt) - log P_policy(rejected|prompt)
ref_gap    = log P_ref(chosen|prompt)    - log P_ref(rejected|prompt)
margin     = beta * (policy_gap - ref_gap)
loss       = -log(sigmoid(margin))
```

Reward ngầm có dạng `beta * log(P_policy / P_ref) + C(prompt)`. Theo Bradley–Terry, xác suất chosen thắng là sigmoid của hiệu hai reward. Hai câu dùng cùng prompt nên `C(prompt)` triệt tiêu; lấy negative log của xác suất này thu được loss trên. [Bài báo DPO](https://arxiv.org/abs/2305.18290).

Policy phải tăng mức ưu tiên chosen so với reference. Ban đầu hai model giống nhau nên margin bằng 0 và loss bằng `ln(2) ≈ 0.693`. Log-prob chỉ cộng token câu trả lời, không tính prompt. Reference được cache trước khi train và giữ cố định.

## Chạy trên Kaggle

[Notebook Kaggle](https://www.kaggle.com/code/zangorg/wigin-assignment-3-1-dpo), bật GPU và Internet. Không cần Gemini API key.

Từ gốc repo, dùng CLI đã đăng nhập:

```bash
kaggle2 kernels push -p phase3/3.1_DPO --accelerator NvidiaTeslaT4
kaggle2 kernels status zangorg/wigin-assignment-3-1-dpo
kaggle2 kernels output zangorg/wigin-assignment-3-1-dpo -p phase3/3.1_DPO
```

Chạy local: cài `requirements.txt`, rồi `python phase3/3.1_DPO/dpo_manual.py`.

## Kết quả Kaggle — version 5

Đã chạy thành công **500 optimizer steps**, batch size **4**, học đủ **2.000 cặp trong 1 epoch**. Hai đường trên biểu đồ là mean loss đo lại trên cùng **200 train cố định + 200 validation cố định**, tại bước 0 và mỗi 25 steps. Không dùng loss batch để vẽ biểu đồ chính.

| Mốc | Train cố định (200 cặp) | Validation cố định (200 cặp) |
|---|---:|---:|
| Ban đầu | 0.693147 | 0.693147 |
| Best checkpoint, bước 300 | 0.449395 | 0.623745 |
| Bước cuối, 500 | 0.299435 | 0.624741 |

![DPO loss trên hai bộ cố định](outputs/loss.png)

200 mẫu train được chọn một lần bằng seed **123**, độc lập với seed **42** dùng cho training. Danh sách chỉ số lưu trong `train_probe_indices`. Các lần đo tắt dropout, không tính gradient và không cập nhật trọng số. Validation luôn tách khỏi dữ liệu học. Training vẫn duyệt đủ toàn bộ 2.000 cặp.

`history` lưu 21 mốc train/val cố định; `batch_history` vẫn lưu đủ 500 loss batch để kiểm tra. Train giảm rõ hơn val; checkpoint chọn theo **val loss thấp nhất**, không lấy model ở bước cuối. Chưa đo trực tiếp chất lượng sinh câu trả lời.

[Metrics](outputs/metrics.json) · [Log Kaggle](outputs/kaggle.log) · [Nhận xét](run_results.md). Checkpoint và tokenizer ở `outputs/best_model/`.
