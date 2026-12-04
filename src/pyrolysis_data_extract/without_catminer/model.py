import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)


MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"


def load_model(model_name=MODEL_NAME):
    """Load the model using 4-bit quantization."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Please enable a CUDA GPU."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    model.eval()

    print(
        "Model loaded successfully:",
        model_name,
    )

    return model, tokenizer