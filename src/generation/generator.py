from transformers import PreTrainedTokenizerBase,  Qwen3ForCausalLM
from .context import PromptePackage

class Generator:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, model: Qwen3ForCausalLM, max_output_tokens: int = 384) -> None:
        self.tokenizer = tokenizer
        self.model = model
        if max_output_tokens <= 0:
            raise ValueError("output tokens allocation needs to be positive")
        self.max_output_tokens = max_output_tokens

    def generate(self, package_prompt: PromptePackage) -> str:
        if not package_prompt.selected_sources:
            return "Insufficient evidence to answer the question."
        inputs = self.tokenizer.apply_chat_template(package_prompt.messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)
        sequence_len = inputs["input_ids"].shape[-1]
        if sequence_len != package_prompt.input_token_count:
            raise ValueError("")
        outputs = self.model.generate(**inputs, max_new_tokens=self.max_output_tokens, do_sample=False)
        generated_tokens = outputs[0][sequence_len:]
        raw_string = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        clean = raw_string.strip()
        if clean == "":
            return "Unable to generate an answer from the provided evidence."
        return clean