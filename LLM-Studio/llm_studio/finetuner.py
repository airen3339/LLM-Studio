"""Fine-tuning module - supports LoRA and QLoRA fine-tuning."""

import json
import os
from pathlib import Path
from typing import Optional, Callable
from dataclasses import dataclass, field


@dataclass
class FineTuneArgs:
    """Fine-tuning arguments."""
    model_path: str = ""
    dataset_path: str = ""
    output_dir: str = ""
    method: str = "lora"               # lora or qlora
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.03
    max_seq_length: int = 512
    save_steps: int = 100
    logging_steps: int = 10
    fp16: bool = True
    bf16: bool = False

    @classmethod
    def from_config(cls, config_dict: dict, **overrides) -> "FineTuneArgs":
        """Create from config dict with optional overrides."""
        merged = {**config_dict, **overrides}
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in merged.items() if k in valid_fields}
        return cls(**filtered)


class DatasetProcessor:
    """Process datasets into the format needed for fine-tuning."""

    @staticmethod
    def load_dataset(path: str, format: str = "auto") -> list[dict]:
        """
        Load dataset from file. Supported formats:
        - jsonl: one JSON object per line with 'instruction', 'input', 'output' fields
        - json: JSON array of objects
        - alpaca: Alpaca-style format
        - sharegpt: ShareGPT conversation format
        """
        p = Path(path)
        if format == "auto":
            if p.suffix == ".jsonl":
                format = "jsonl"
            elif p.suffix == ".json":
                format = "json"
            else:
                format = "jsonl"

        data = []
        if format == "jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data.append(json.loads(line))
        elif format == "json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data = data.get("data", data.get("items", [data]))

        return data

    @staticmethod
    def format_for_training(
        data: list[dict], tokenizer, max_seq_length: int = 512
    ) -> list[dict]:
        """Format dataset items into chat-template format for training."""
        formatted = []
        for item in data:
            # Support multiple formats
            if "conversations" in item:
                # ShareGPT format
                messages = []
                for conv in item["conversations"]:
                    role = conv.get("from", conv.get("role", "user"))
                    content = conv.get("value", conv.get("content", ""))
                    if role in ("human", "user"):
                        messages.append({"role": "user", "content": content})
                    elif role in ("gpt", "assistant"):
                        messages.append({"role": "assistant", "content": content})
                    elif role == "system":
                        messages.insert(0, {"role": "system", "content": content})
            else:
                # Alpaca format
                instruction = item.get("instruction", "")
                input_text = item.get("input", "")
                output_text = item.get("output", "")

                if input_text:
                    user_msg = f"{instruction}\n\n{input_text}"
                else:
                    user_msg = instruction

                messages = [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": output_text},
                ]

            # Apply chat template
            if hasattr(tokenizer, "apply_chat_template"):
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            else:
                # Fallback
                text = "\n".join(
                    f"{m['role']}: {m['content']}" for m in messages
                )

            formatted.append({"text": text})

        return formatted


class FineTuner:
    """Fine-tune LLMs using LoRA / QLoRA."""

    def __init__(self, args: FineTuneArgs):
        self.args = args
        self.model = None
        self.tokenizer = None
        self.trainer = None

    def prepare_model(self):
        """Load and prepare model for fine-tuning."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.args.model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Quantization config for QLoRA
        quant_config = None
        if self.args.method == "qlora":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        # Load model
        load_kwargs = {
            "pretrained_model_name_or_path": self.args.model_path,
            "trust_remote_code": True,
            "device_map": "auto",
        }
        if quant_config:
            load_kwargs["quantization_config"] = quant_config
            load_kwargs["torch_dtype"] = torch.float16
        elif self.args.fp16:
            load_kwargs["torch_dtype"] = torch.float16
        elif self.args.bf16:
            load_kwargs["torch_dtype"] = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(**load_kwargs)

        if self.args.method == "qlora":
            self.model = prepare_model_for_kbit_training(self.model)

        # Apply LoRA
        lora_config = LoraConfig(
            r=self.args.lora_r,
            lora_alpha=self.args.lora_alpha,
            lora_dropout=self.args.lora_dropout,
            target_modules=self.args.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def prepare_dataset(self, dataset_path: str):
        """Load and prepare the training dataset."""
        from datasets import Dataset

        processor = DatasetProcessor()
        raw_data = processor.load_dataset(dataset_path)
        formatted_data = processor.format_for_training(
            raw_data, self.tokenizer, self.args.max_seq_length
        )

        dataset = Dataset.from_list(formatted_data)

        def tokenize_function(examples):
            outputs = self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=self.args.max_seq_length,
                padding="max_length",
            )
            outputs["labels"] = outputs["input_ids"].copy()
            return outputs

        tokenized = dataset.map(
            tokenize_function, batched=True, remove_columns=dataset.column_names
        )
        return tokenized

    def train(
        self,
        dataset_path: str,
        progress_callback: Optional[Callable] = None,
    ) -> str:
        """
        Run the fine-tuning training loop.

        Returns:
            Path to the saved fine-tuned model.
        """
        from transformers import TrainingArguments, Trainer, TrainerCallback

        self.prepare_model()
        train_dataset = self.prepare_dataset(dataset_path)

        output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.args.num_epochs,
            per_device_train_batch_size=self.args.batch_size,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            learning_rate=self.args.learning_rate,
            warmup_ratio=self.args.warmup_ratio,
            logging_steps=self.args.logging_steps,
            save_steps=self.args.save_steps,
            save_total_limit=3,
            fp16=self.args.fp16,
            bf16=self.args.bf16,
            optim="paged_adamw_8bit" if self.args.method == "qlora" else "adamw_torch",
            report_to="none",
            remove_unused_columns=False,
        )

        # Custom callback for progress
        callbacks = []
        if progress_callback:
            class ProgressCallback(TrainerCallback):
                def on_log(self, args, state, control, logs=None, **kwargs):
                    if logs and state.global_step > 0:
                        progress_callback({
                            "step": state.global_step,
                            "max_steps": state.max_steps,
                            "loss": logs.get("loss", 0),
                            "learning_rate": logs.get("learning_rate", 0),
                            "epoch": logs.get("epoch", 0),
                        })

            callbacks.append(ProgressCallback())

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            callbacks=callbacks,
        )

        self.trainer.train()

        # Save the final model
        final_path = os.path.join(output_dir, "final")
        self.model.save_pretrained(final_path)
        self.tokenizer.save_pretrained(final_path)

        return final_path

    def merge_and_save(self, output_path: str) -> str:
        """Merge LoRA weights into the base model and save."""
        from peft import PeftModel
        import torch

        merged_model = self.model.merge_and_unload()
        merged_model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)

        return output_path
