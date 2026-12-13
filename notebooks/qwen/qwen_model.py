"""Independent, order-invariant pair scoring with the Qwen3 text reranker."""

import numpy as np

MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
# The official Qwen3-Reranker protocol expects an assistant answer of yes or no.
PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    '<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK = (
    "For an item-to-item marketplace recommendation, decide whether the buyer is likely "
    "to send a first message on the candidate within 24 hours. Use the prior interactions "
    "and candidate evidence. All times represent hours before the recommendation cutoff."
)


class QwenPairs:
    def __init__(self, model_path, revision=None, batch_size=32, max_length=512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU accelerator in Kaggle and restart the session.")
        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, revision=revision, padding_side="left", trust_remote_code=False,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            revision=revision,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            trust_remote_code=False,
        ).to("cuda").eval()
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        by_label = []
        for label in ("no", "yes"):
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Expected a single token for {label!r}")
            by_label.append(ids[0])
        head = self.model.get_output_embeddings()
        self.answer_weights = head.weight.detach()[by_label]
        self.answer_bias = None if head.bias is None else head.bias.detach()[by_label]
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision or model_path

    def score(self, queries, documents):
        if len(queries) != len(documents):
            raise ValueError("Every candidate needs a matching query")
        result = []
        offset = 0
        size = self.batch_size
        torch = self.torch
        while offset < len(queries):
            prompts = [
                f"<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {doc}"
                for q, doc in zip(queries[offset:offset + size], documents[offset:offset + size], strict=True)
            ]
            cap = self.max_length - len(self.prefix) - len(self.suffix)
            if cap <= 0:
                raise ValueError("Context length smaller than the prompt wrapper")
            enc = self.tokenizer(prompts, add_special_tokens=False, truncation=False)["input_ids"]
            if any(len(ids) > cap for ids in enc):
                raise ValueError("Prompt exceeds max_length. Increase MAX_LENGTH or lower HISTORY_LENGTH.")
            buf = self.tokenizer.pad(
                {"input_ids": [self.prefix + ids + self.suffix for ids in enc]},
                padding=True, return_tensors="pt",
            ).to("cuda")
            try:
                with torch.inference_mode():
                    hidden = self.model.model(**buf, use_cache=False).last_hidden_state[:, -1]
                    logits = torch.nn.functional.linear(hidden, self.answer_weights, self.answer_bias)
                    result.extend((logits[:, 1].float() - logits[:, 0].float()).cpu().tolist())
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(size // 2, 1)
                del buf
                torch.cuda.empty_cache()
                print("Retrying Qwen with batch size", size, flush=True)
                continue
            offset += len(prompts)
        values = np.asarray(result, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Qwen scores contain non-finite values")
        return values
