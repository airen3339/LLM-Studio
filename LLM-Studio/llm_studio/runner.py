"""Model runner - supports both Transformers and llama.cpp (GGUF) backends."""

import os
from pathlib import Path
from typing import Optional, Generator

from .config import Config, get_device


class BaseRunner:
    """Base class for model runners."""

    def __init__(self, model_path: str, config: Config):
        self.model_path = model_path
        self.config = config
        self.model = None
        self.tokenizer = None

    def load(self):
        raise NotImplementedError

    def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        raise NotImplementedError

    def unload(self):
        raise NotImplementedError


class TransformersRunner(BaseRunner):
    """Run models using HuggingFace Transformers."""

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = get_device()
        dtype = torch.float16 if device != "cpu" else torch.float32

        # Try bitsandbytes 4-bit quantization on CUDA for large models
        quantization_config = None
        if device == "cuda":
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError:
                pass

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )

        load_kwargs = {
            "pretrained_model_name_or_path": self.model_path,
            "torch_dtype": dtype,
            "device_map": "auto" if device != "cpu" else None,
            "trust_remote_code": True,
        }
        if quantization_config:
            load_kwargs["quantization_config"] = quantization_config

        self.model = AutoModelForCausalLM.from_pretrained(**load_kwargs)

        if device == "cpu":
            self.model = self.model.to(device)

        self.model.eval()

    def generate(self, prompt: str, **kwargs) -> str:
        import torch

        inf_config = self.config.inference
        max_tokens = kwargs.get("max_tokens", inf_config.get("max_tokens", 2048))
        temperature = kwargs.get("temperature", inf_config.get("temperature", 0.7))
        top_p = kwargs.get("top_p", inf_config.get("top_p", 0.9))
        top_k = kwargs.get("top_k", inf_config.get("top_k", 40))
        repetition_penalty = kwargs.get(
            "repetition_penalty", inf_config.get("repeat_penalty", 1.1)
        )

        # Format as chat if model supports it
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=temperature > 0,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        import torch
        from transformers import TextIteratorStreamer
        from threading import Thread

        inf_config = self.config.inference
        max_tokens = kwargs.get("max_tokens", inf_config.get("max_tokens", 2048))
        temperature = kwargs.get("temperature", inf_config.get("temperature", 0.7))
        top_p = kwargs.get("top_p", inf_config.get("top_p", 0.9))
        top_k = kwargs.get("top_k", inf_config.get("top_k", 40))

        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        generation_kwargs = {
            **inputs,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "do_sample": temperature > 0,
            "streamer": streamer,
        }

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        for text_chunk in streamer:
            yield text_chunk

        thread.join()

    def unload(self):
        import torch
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class GGUFRunner(BaseRunner):
    """Run GGUF models using llama-cpp-python."""

    def load(self):
        from llama_cpp import Llama

        device = get_device()
        n_gpu_layers = -1 if device in ("cuda", "mps") else 0
        ctx_length = self.config.inference.get("context_length", 4096)

        self.model = Llama(
            model_path=self.model_path,
            n_ctx=ctx_length,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def generate(self, prompt: str, **kwargs) -> str:
        inf_config = self.config.inference
        max_tokens = kwargs.get("max_tokens", inf_config.get("max_tokens", 2048))
        temperature = kwargs.get("temperature", inf_config.get("temperature", 0.7))
        top_p = kwargs.get("top_p", inf_config.get("top_p", 0.9))
        top_k = kwargs.get("top_k", inf_config.get("top_k", 40))
        repeat_penalty = kwargs.get(
            "repetition_penalty", inf_config.get("repeat_penalty", 1.1)
        )

        response = self.model.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
        )
        return response["choices"][0]["message"]["content"]

    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        inf_config = self.config.inference
        max_tokens = kwargs.get("max_tokens", inf_config.get("max_tokens", 2048))
        temperature = kwargs.get("temperature", inf_config.get("temperature", 0.7))
        top_p = kwargs.get("top_p", inf_config.get("top_p", 0.9))
        top_k = kwargs.get("top_k", inf_config.get("top_k", 40))

        stream = self.model.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stream=True,
        )
        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content", "")
            if content:
                yield content

    def unload(self):
        del self.model
        self.model = None


def create_runner(model_path: str, config: Config) -> BaseRunner:
    """Factory function to create the appropriate model runner."""
    p = Path(model_path)
    if p.suffix == ".gguf" or (p.is_file() and ".gguf" in p.name.lower()):
        return GGUFRunner(model_path, config)
    else:
        return TransformersRunner(model_path, config)
