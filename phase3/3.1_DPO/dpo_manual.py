"""DPO tối giản: dataset preference -> log-prob -> loss -> train -> loss.png."""
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET = "trl-lib/ultrafeedback_binarized"
BETA, LR = 0.1, 5e-6
TRAIN_PAIRS, EVAL_PAIRS = 2000, 200
BATCH_SIZE, LOG_STEPS, EVAL_STEPS = 4, 1, 25
EPOCHS, PATIENCE = 3, 3
MAX_PROMPT_TOKENS, MAX_RESPONSE_TOKENS = 256, 256


def dpo_loss(policy, reference):
    # Mỗi hàng là [log P(chosen|prompt), log P(rejected|prompt)].
    policy_gap = policy[:, 0] - policy[:, 1]
    reference_gap = reference[:, 0] - reference[:, 1]
    margin = BETA * (policy_gap - reference_gap)
    return -F.logsigmoid(margin).mean()


def load_pairs(tokenizer):
    # Shuffle toàn bộ nguồn trước khi lọc; không chỉ lấy prefix 500 hàng.
    rows = load_dataset(DATASET, split="train").shuffle(seed=42)
    pairs, seen_prompts = [], set()
    for row in rows:
        chosen, rejected = row["chosen"], row["rejected"]
        if (row["score_chosen"] <= row["score_rejected"] or len(chosen) != 2
                or len(rejected) != 2 or chosen[:-1] != rejected[:-1]
                or chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant"):
            continue
        prompt = tokenizer.apply_chat_template(chosen[:-1], tokenize=True, return_dict=False, add_generation_prompt=True)
        prompt_key = tuple(prompt)
        if prompt_key in seen_prompts or len(prompt) > MAX_PROMPT_TOKENS:
            continue
        answers = [tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False) for messages in (chosen, rejected)]
        if (all(ids[:len(prompt)] == prompt and 0 < len(ids)-len(prompt) <= MAX_RESPONSE_TOKENS for ids in answers)
                and answers[0] != answers[1]):
            seen_prompts.add(prompt_key)
            pairs.append((len(prompt), answers))
        if len(pairs) == TRAIN_PAIRS + EVAL_PAIRS:
            random.Random(42).shuffle(pairs)
            return pairs
    raise RuntimeError(f"Chỉ tìm được {len(pairs)}/{TRAIN_PAIRS + EVAL_PAIRS} cặp hợp lệ.")


def log_probs(model, pairs, pad_id, device):
    # Một batch B cặp thành 2B sequences: chosen0, rejected0, chosen1, rejected1...
    width = max(len(answer) for _, answers in pairs for answer in answers)
    ids = torch.full((2 * len(pairs), width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    completion = torch.zeros_like(ids, dtype=torch.bool)
    for i, (prompt_len, answers) in enumerate(pairs):
        for j, answer in enumerate(answers):
            row, n = 2 * i + j, len(answer)
            ids[row, :n] = torch.tensor(answer, device=device)
            attention[row, :n] = 1
            completion[row, prompt_len:n] = True
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits[:, :-1]
    token_logps = F.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    # Shift một token; chỉ cộng completion, loại cả prompt lẫn padding.
    return (token_logps * completion[:, 1:]).sum(dim=-1).reshape(len(pairs), 2)


def main():
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(device)
    model.eval()  # Tắt dropout; vẫn tính gradient và cập nhật trọng số bình thường.
    pairs = load_pairs(tokenizer)
    train, evaluation = pairs[:TRAIN_PAIRS], pairs[TRAIN_PAIRS:]
    output = Path("/kaggle/working/outputs") if Path("/kaggle/working").exists() else Path(globals().get("__file__", "assignment-3-1.ipynb")).parent / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    print(f"Loaded train={len(train)}, eval={len(evaluation)}; caching reference", flush=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    # Cache reference cố định theo batch trước khi cập nhật bất kỳ trọng số nào.
    with torch.no_grad():
        reference = torch.cat([log_probs(model, pairs[i:i+BATCH_SIZE], pad_id, device)
                               for i in range(0, len(pairs), BATCH_SIZE)]).detach()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    # Seed riêng với training: tránh tương quan giữa mẫu đo và thứ tự học.
    train_probe_ids = sorted(random.Random(123).sample(range(len(train)), EVAL_PAIRS))
    train_probe = [train[i] for i in train_probe_ids]

    @torch.no_grad()
    def evaluate(subset, ref_scores):
        scores = torch.cat([log_probs(model, subset[i:i+BATCH_SIZE], pad_id, device)
                            for i in range(0, len(subset), BATCH_SIZE)])
        return dpo_loss(scores, ref_scores).item()

    def measure():
        return {"train_loss": evaluate(train_probe, reference[train_probe_ids]),
                "eval_loss": evaluate(evaluation, reference[TRAIN_PAIRS:])}

    initial = measure()
    assert all(abs(value - math.log(2)) < 1e-5 for value in initial.values())
    batch_history, history = [], [{"step": 0, **initial}]
    best_loss, best_step, stale, step, seen_pairs = initial["eval_loss"], 0, 0, 0, 0
    checkpoint = output / "best_model"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    stop = False
    for epoch in range(EPOCHS):
        indices = list(range(len(train)))
        random.shuffle(indices)
        for start in range(0, len(indices), BATCH_SIZE):
            batch_ids = indices[start:start+BATCH_SIZE]
            batch = [train[i] for i in batch_ids]
            optimizer.zero_grad(set_to_none=True)
            loss = dpo_loss(log_probs(model, batch, pad_id, device), reference[batch_ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()  # Một optimizer step cập nhật từ một batch 4 cặp.
            step += 1
            seen_pairs += len(batch)
            epoch_end = start + BATCH_SIZE >= len(indices)
            # Ghi trực tiếp loss của batch vừa dùng để cập nhật trọng số.
            row = {"step": step, "batch_loss": loss.item()}
            batch_history.append(row)
            print(json.dumps(row), flush=True)
            if step % EVAL_STEPS == 0 or epoch_end:
                row = {"step": step, **measure()}
                history.append(row)
                print(json.dumps(row), flush=True)
                if row["eval_loss"] < best_loss:
                    best_loss, best_step, stale = row["eval_loss"], step, 0
                    model.save_pretrained(checkpoint)
                else:
                    stale += 1
                # Luôn duyệt hết ít nhất một epoch trước khi cho dừng sớm.
                if seen_pairs >= len(train) and stale >= PATIENCE:
                    print(f"Early stopping: step={step}, best={best_step}, seen_pairs={seen_pairs}", flush=True)
                    stop = True
                    break
        if stop:
            break

    result = {"model": MODEL, "dataset": DATASET, "device": device,
              "train_pairs": len(train), "eval_pairs": len(evaluation), "steps": step,
              "batch_size": BATCH_SIZE, "log_steps": LOG_STEPS, "seen_pairs": seen_pairs,
              "max_epochs": EPOCHS, "eval_steps": EVAL_STEPS, "patience": PATIENCE,
              "min_epochs": 1, "best_step": best_step, "best_eval_loss": best_loss,
              "initial_eval_loss": initial["eval_loss"],
              "train_probe_pairs": len(train_probe), "train_probe_seed": 123,
              "train_probe_indices": train_probe_ids, "max_prompt_tokens": MAX_PROMPT_TOKENS,
              "max_response_tokens": MAX_RESPONSE_TOKENS,
              "beta": BETA, "lr": LR, "seed": 42,
              "batch_history": batch_history, "history": history}
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, label in [("train_loss", "Train: fixed 200 pairs"),
                       ("eval_loss", "Validation: fixed 200 pairs")]:
        ax.plot([r["step"] for r in history], [r[key] for r in history], "o-", label=label)
    ax.scatter([best_step], [best_loss], marker="*", s=150, color="red", zorder=5, label=f"Best checkpoint: step {best_step}")
    ax.axhline(math.log(2), color="gray", linestyle="--", label="Initial loss = ln(2)")
    ax.set(xlabel="Optimizer step", ylabel="Mean DPO loss", title="SmolLM2-135M — DPO on UltraFeedback")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=160)
    print(f"Saved {output}/metrics.json and loss.png", flush=True)


if __name__ == "__main__":
    main()
