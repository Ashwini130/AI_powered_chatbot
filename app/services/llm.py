from __future__ import annotations

from abc import ABC, abstractmethod

from app.config import Settings

try:
    from huggingface_hub import InferenceClient
except ImportError:  # pragma: no cover - dependency is installed in the full runtime
    InferenceClient = None


class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str, contexts: list[str], question: str) -> str:
        raise NotImplementedError


class HuggingFaceAPILLM(BaseLLM):
    """Generates answers through the hosted Hugging Face inference API."""

    def __init__(self, model_name: str, token: str | None, max_new_tokens: int = 400):
        if InferenceClient is None:
            raise RuntimeError(
                "huggingface-hub is required for Hugging Face API generation. "
                "Install it in the project venv with: python -m pip install huggingface-hub"
            )
        if not token:
            raise RuntimeError(
                "HF_API_TOKEN is required for Hugging Face API generation. "
                "Create a token at https://huggingface.co/settings/tokens."
            )
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.client = InferenceClient(token=token)
        print(f"[LLM]   ✓ Hugging Face API configured with model: {model_name}")

    def generate(self, prompt: str, contexts: list[str], question: str) -> str:
        if not contexts:
            return "I do not have enough information in the provided medical knowledge base to answer that."

        try:
            result = self.client.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a careful medical assistant. Use related information in the provided context as evidence, do not invent facts, and say the context is insufficient only when it is empty or unrelated.",
                    },
                    {"role": "user", "content": prompt},
                ],
                model=self.model_name,
                max_tokens=self.max_new_tokens,
                temperature=0.2,
            )
            generated = result.choices[0].message.content.strip()
            return generated if generated else "No response from model."
        except Exception as e:
            return f"Error calling Hugging Face API: {e}"


def build_llm(settings: Settings) -> BaseLLM:
    provider = settings.llm_provider.strip().lower()
    if provider in {"hf_api", "huggingface_api", "hf", "huggingface", "default"}:
        return HuggingFaceAPILLM(
            model_name=settings.hf_llm_model,
            token=settings.hf_api_token,
            max_new_tokens=settings.hf_llm_max_new_tokens,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
