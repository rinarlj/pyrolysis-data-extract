import os

from types import SimpleNamespace

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)


class LocalTransformersClient:
    """
    Adapt a local Hugging Face model to the OpenAI client interface
    expected by CatMiner.
    """

    def __init__(self, model, tokenizer):

        self.model = model
        self.tokenizer = tokenizer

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

        # Convert conversation messages into Qwen input tokens.
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)

        input_tokens = inputs["input_ids"].shape[1]

        # Generate the response locally.
        with torch.inference_mode():

            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Keep only newly generated tokens.
        output_ids = generated[0][input_tokens:]

        answer = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True
        ).strip()

        # Return an OpenAI-compatible response.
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


def load_local_model(model_name: str):
    """
    Load the Qwen model using 4-bit NF4 quantization.
    """

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-enabled GPU is required for this configuration."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16
    )

    model.eval()

    # CatMiner's OpenAI-compatible helper reads this environment variable.
    os.environ["model"] = model_name

    client = LocalTransformersClient(
        model=model,
        tokenizer=tokenizer
    )

    return client


def test_local_client(client, model_name: str):
    """
    Simple test using the same kind of artificial question
    as in the original notebook.
    """

    test_messages = [
        {
            "role": "system",
            "content": (
                "You are a scientific information extraction assistant."
            )
        },
        {
            "role": "user",
            "content": (
                "What is the difference between "
                "polypropylene and polyethylene?"
            )
        }
    ]

    response = client.chat.completions.create(
        model=model_name,
        messages=test_messages,
        temperature=0,
        max_tokens=200
    )

    print(response.choices[0].message.content)
    print("Input tokens:", response.usage.prompt_tokens)
    print("Output tokens:", response.usage.completion_tokens)