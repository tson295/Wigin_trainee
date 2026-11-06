"""DPO trên adapter SFT: tiếp tục train adapter SFT bằng cặp (chosen, rejected); model tham chiếu = adapter SFT gốc.

Chạy trên GPU (vast): python train_dpo.py --sft /workspace/cs/out/sft --data /workspace/cs/data/dpo.jsonl
Data: mỗi dòng {"messages": [system, user], "chosen": "<JSON đúng>", "rejected": "<JSON sai>"} (mine_dpo.py sinh ra).
Adapter kết quả lưu ở <out>/policy (vLLM nạp như một LoRA riêng: cs-dpo).
"""
import argparse
import json

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

parser = argparse.ArgumentParser()
parser.add_argument('--base', default='/workspace/models/qwen2.5-3b')
parser.add_argument('--sft', default='/workspace/cs/out/sft')
parser.add_argument('--data', default='/workspace/cs/data/dpo.jsonl')
parser.add_argument('--out', default='/workspace/cs/out/dpo')
parser.add_argument('--epochs', type=float, default=2)
parser.add_argument('--lr', type=float, default=2e-5)
parser.add_argument('--beta', type=float, default=0.1)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.base)
model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
# Hai bản của cùng adapter SFT: "policy" được cập nhật, "reference" đứng yên làm model tham chiếu của DPO.
model = PeftModel.from_pretrained(model, args.sft, adapter_name='policy', is_trainable=True)
model.load_adapter(args.sft, adapter_name='reference')
model.enable_input_require_grads()

rows = [json.loads(line) for line in open(args.data, encoding='utf-8')]
dataset = Dataset.from_list([{'prompt': r['messages'],
                              'chosen': [{'role': 'assistant', 'content': r['chosen']}],
                              'rejected': [{'role': 'assistant', 'content': r['rejected']}]} for r in rows])
config = DPOConfig(
    output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr, beta=args.beta,
    per_device_train_batch_size=1, gradient_accumulation_steps=16, lr_scheduler_type='cosine', warmup_ratio=0.1,
    max_length=4096, max_prompt_length=3584, bf16=True, gradient_checkpointing=True, logging_steps=5,
    save_strategy='no', report_to='none', model_adapter_name='policy', ref_adapter_name='reference',
)
trainer = DPOTrainer(model=model, ref_model=None, args=config, train_dataset=dataset, processing_class=tokenizer)
trainer.train()
model.save_pretrained(args.out, selected_adapters=['policy'])
json.dump(trainer.state.log_history, open(f'{args.out}/log_history.json', 'w'), indent=1)
print('DPO_DONE', args.out)
