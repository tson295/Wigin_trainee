# Kết quả Kaggle — đo train/val cố định, version 5

Nguồn: [zangorg/wigin-assignment-3-1-dpo](https://www.kaggle.com/code/zangorg/wigin-assignment-3-1-dpo), **version 5**, trạng thái COMPLETE. Output tải bằng `kaggle2 kernels output zangorg/wigin-assignment-3-1-dpo/5`.

SmolLM2-135M-Instruct, UltraFeedback, 2.000 train + 200 val; batch size 4, learning rate `5e-6`, beta `0.1`, seed training 42. Đã học đủ 2.000 cặp trong 500 optimizer steps; early stopping sau một epoch.

## Cách đo

Chọn một lần 200 mẫu train bằng seed 123 độc lập với seed training; giữ nguyên toàn bộ 200 mẫu validation. Sau cập nhật tại bước 0 và mỗi 25 steps, đo mean DPO loss trên cùng hai bộ đó, không tính gradient hoặc cập nhật trọng số. Danh sách mẫu đo train lưu trong `train_probe_indices`.

Biểu đồ chính dùng 21 mốc đo cố định trong `history`. Loss từng batch ở mọi step vẫn lưu riêng trong `batch_history`, không dùng để vẽ hai đường chính. Train loss và val loss đều là trung bình theo cặp chosen/rejected, chỉ cộng log-prob token câu trả lời.

![Loss trên hai bộ cố định](outputs/loss.png)

Train loss giảm từ 0.693147 xuống 0.299435; val loss tốt nhất 0.623745 ở bước 300, bước cuối 0.624741. Checkpoint lưu là bước 300. Train cải thiện nhiều hơn val; kết quả này chưa đánh giá trực tiếp chất lượng sinh câu trả lời.

## Các mốc đo

| Optimizer step | Train cố định | Val cố định |
|---|---:|---:|
| 0 | 0.693147 | 0.693147 |
| 25 | 0.672962 | 0.681985 |
| 50 | 0.655853 | 0.676178 |
| 75 | 0.638315 | 0.681477 |
| 100 | 0.612267 | 0.679849 |
| 125 | 0.596388 | 0.685501 |
| 150 | 0.559821 | 0.662092 |
| 175 | 0.537209 | 0.650320 |
| 200 | 0.525094 | 0.643937 |
| 225 | 0.513249 | 0.636227 |
| 250 | 0.484104 | 0.631624 |
| 275 | 0.471989 | 0.635704 |
| 300 | 0.449395 | 0.623745 |
| 325 | 0.426924 | 0.631071 |
| 350 | 0.419560 | 0.646765 |
| 375 | 0.398284 | 0.642164 |
| 400 | 0.375603 | 0.644699 |
| 425 | 0.361561 | 0.650813 |
| 450 | 0.344783 | 0.631970 |
| 475 | 0.323623 | 0.627104 |
| 500 | 0.299435 | 0.624741 |

Output: [metrics](outputs/metrics.json), [hình](outputs/loss.png), [log gốc](outputs/kaggle.log), checkpoint và tokenizer tại `outputs/best_model/`. Output version 3 trước thay đổi cách đo được giữ trong `.codex/dpo-zangorg-version3-outputs/`.
