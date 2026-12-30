import os

import ollama

from agent.llm import LLM

# Defaults to the local Ollama install; override with OLLAMA_HOST when the
# agent and Ollama run in different places (e.g. the agent in a container,
# Ollama on the host or in its own container).
_client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))


class OllamaLLM(LLM):

    def __init__(self, model="qwen3:8b"):
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str, schema: dict | None = None) -> str:
        response = _client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                format=schema or "json",
                think=False,
                options={
                    "temperature": 0,
                    "num_predict": 512
                },
                keep_alive="30m"
            )

        return response.message.content