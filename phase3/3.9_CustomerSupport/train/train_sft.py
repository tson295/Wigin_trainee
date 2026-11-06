"""SFT LoRA cho orchestrator: Qwen2.5-3B-Instruct học sinh JSON quyết định từ prompt state.

Chạy trên GPU (vast): python train_sft.py --data /workspace/cs/data/train.jsonl --out /workspace/cs/out/sft
Data: mỗi dòng {"messages": [system, user], "completion": "<JSON quyết định>"} (build_sft.py sinh ra).
Loss chỉ tính trên phần completion (dataset dạng prompt-completion của TRL).
"""
import argparse
import json

from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

parser = argparse.ArgumentParser()
parser.add_argument('--base', default='/workspace/models/qwen2.5-3b')
parser.add_argument('--data', default='/workspace/cs/data/train.jsonl')
parser.add_argument('--out', default='/workspace/cs/out/sft')
parser.add_argument('--epochs', type=float, default=2)
parser.add_argument('--lr', type=float, default=2e-4)
args = parser.parse_args()

rows = [json.loads(line) for line in open(args.data, encoding='utf-8')]
dataset = Dataset.from_list([{'prompt': r['messages'],
                              'completion': [{'role': 'assistant', 'content': r['completion']}]} for r in rows])
split = dataset.train_test_split(test_size=0.05, seed=0)

config = SFTConfig(
    output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
    per_device_train_batch_size=1, gradient_accumulation_steps=16, per_device_eval_batch_size=1, lr_scheduler_type='cosine', warmup_ratio=0.05,
    max_length=4096, bf16=True, gradient_checkpointing=True, logging_steps=5, eval_strategy='epoch',
    save_strategy='no', report_to='none', model_init_kwargs={'torch_dtype': 'bfloat16'},
)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules='all-linear', task_type='CAUSAL_LM')
trainer = SFTTrainer(model=args.base, args=config, train_dataset=split['train'], eval_dataset=split['test'],
                     peft_config=lora)
trainer.train()
trainer.save_model(args.out)
json.dump(trainer.state.log_history, open(f'{args.out}/log_history.json', 'w'), indent=1)
print('SFT_DONE', args.out)
