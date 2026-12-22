"""Loads the local model and wraps it in the OpenAI-style client CatMiner expects."""
import os
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"


class LocalTransformersClient:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

        # Mimic the OpenAI client interface expected by CatMiner
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=self.create_completion
            )
        )

    def create_completion(
        self,
        model=None,
        messages=None,
        temperature=0,
        max_tokens=100,
        **kwargs
    ):

        # Convert conversation messages into a Qwen prompt
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)

        input_tokens = inputs["input_ids"].shape[1]

        # Generate response locally
        with torch.inference_mode():

            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Extract only newly generated tokens
        output_ids = generated[0][input_tokens:]

        answer = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True
        ).strip()

        # Return an OpenAI-compatible response structure
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=answer
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=input_tokens,
                completion_tokens=len(output_ids)
            )
        )


def load_client(model_name=MODEL_NAME):
    # Check GPU availability
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")

    print("GPU:", torch.cuda.get_device_name(0))

    # 4-bit quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16
    )

    model.eval()

    print("Model loaded successfully:", MODEL_NAME)

    os.environ["model"] = model_name   # read by CatMiner
    return LocalTransformersClient(model=model, tokenizer=tokenizer)
