import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq

load_dotenv()


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    provider: str


class LLMClient:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is required. Add it to .env or export it before running.")
        self.provider = "groq"
        self.model = os.getenv("MME_MODEL", "llama-3.3-70b-versatile")
        self.client = Groq(api_key=api_key)

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 700) -> LLMResult:
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        latency = time.perf_counter() - start
        usage = response.usage
        return LLMResult(
            text=response.choices[0].message.content or "",
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency_s=latency,
            model=self.model,
            provider=self.provider,
        )
