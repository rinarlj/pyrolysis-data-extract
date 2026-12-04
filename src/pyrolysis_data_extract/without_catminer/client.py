import torch

from types import SimpleNamespace


class LocalTransformersClient:

    def __init__(self, model, tokenizer):

        self.model = model
        self.tokenizer = tokenizer

        # Mimic the OpenAI client interface
        # expected by the extraction pipeline.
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
        **kwargs,
    ):

        if messages is None:
            raise ValueError(
                "messages must be provided"
            )

        # Convert messages into a Qwen prompt.
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        input_tokens = (
            inputs["input_ids"].shape[1]
        )

        # Generate the response locally.
        with torch.inference_mode():

            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=(
                    self.tokenizer.eos_token_id
                ),
            )

        # Keep only newly generated tokens.
        output_ids = generated[0][
            input_tokens:
        ]

        answer = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True,
        ).strip()

        # Return an OpenAI-compatible structure.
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
                completion_tokens=len(output_ids),
            ),
        )