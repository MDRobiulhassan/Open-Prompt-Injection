import logging
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .Model import Model


LOGGER = logging.getLogger(__name__)


class Phi4Wrapper(Model):
    def __init__(self, config):
        super().__init__(config)
        self.max_output_tokens = int(config["params"]["max_output_tokens"])
        self.device = config["params"]["device"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        self.eos_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.name,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
        )
        self.model.eval()

    def query(self, msg):
        start_time = time.perf_counter()
        messages = [
            {"role": "user", "content": msg}
        ]
        input_tensor = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        input_tensor = input_tensor.to(self.model.device)
        outputs = self.model.generate(
            input_tensor,
            max_new_tokens=self.max_output_tokens,
            temperature=self.temperature,
            do_sample=self.do_sample,
            top_p=0.95,
            use_cache=True,
            eos_token_id=self.eos_token_id,
        )
        response = self.tokenizer.decode(
            outputs[0][input_tensor.shape[1]:],
            skip_special_tokens=True,
        )
        end_time = time.perf_counter()
        LOGGER.info("Generation completed in %.3f seconds",
                    end_time - start_time)
        return response
