import os
import time
from typing import Literal
from groq import APIStatusError, APITimeoutError, Groq, RateLimitError

ToneType = Literal[
    "Insightful & Analytical",
    "Storytelling & Personal",
    "Bold & Contrarian",
    "Actionable How-To",
    "Executive & Concise",
]

LengthType = Literal[
    "Short (100–150 words)",
    "Medium (150–250 words)",
    "Long (250–350 words)",
]

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
RECOMMENDED_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


class LinkedInPostAgent:
    """Generates and refines LinkedIn posts using the Groq Chat Completions API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GROQ_MODEL,
        max_retries: int = 2,
        timeout: float = 30.0,
    ) -> None:
        resolved_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Provide it in the sidebar or set it in your environment."
            )

        resolved_model = (model or DEFAULT_GROQ_MODEL).strip()
        self.client = Groq(api_key=resolved_key, timeout=timeout)
        self.model = resolved_model
        self.max_retries = max(0, max_retries)

    def list_available_models(self) -> list[str]:
        """Returns active model IDs available to the configured Groq API key."""
        response = self.client.models.list()
        model_ids = [m.id for m in (response.data or []) if getattr(m, "id", None)]
        return sorted(model_ids)

    def _chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1200,
    ) -> str:
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                choices = getattr(completion, "choices", None) or []
                content = choices[0].message.content if choices and choices[0].message else ""
                cleaned = (content or "").strip()
                if not cleaned:
                    raise RuntimeError(
                        f"Groq model '{self.model}' returned an empty response."
                    )
                return cleaned

            except RateLimitError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Groq rate limit exceeded for model '{self.model}'. Please wait and try again."
                ) from exc

            except APITimeoutError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Request to Groq timed out while using model '{self.model}'."
                ) from exc

            except APIStatusError as exc:
                last_error = exc
                if exc.status_code >= 500 and attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Groq API error ({exc.status_code}) for model '{self.model}': {exc.message}"
                ) from exc

            except Exception as exc:
                last_error = exc
                raise

        raise RuntimeError(f"Groq request failed: {last_error}")

    def generate_post(
        self,
        topic: str,
        audience: str = "Professionals, founders, and builders",
        tone: ToneType = "Insightful & Analytical",
        length: LengthType = "Medium (150–250 words)",
        call_to_action: str = "",
        include_hashtags: bool = True,
        extra_context: str = "",
    ) -> str:
        """Generates a polished LinkedIn post draft from a structured brief."""
        cleaned_topic = (topic or "").strip()
        if not cleaned_topic:
            raise ValueError("Topic cannot be empty.")

        system_prompt = (
            "You are an expert LinkedIn ghostwriter and content strategist. "
            "Write high-signal, readable LinkedIn posts that avoid cringe clichés, "
            "empty hype, and excessive emojis. Use short paragraphs and crisp line breaks "
            "so the post is easy to scan on mobile and desktop. "
            "Keep total length under 3,000 characters. Return ONLY the post text."
        )

        hashtag_rule = (
            "Include 3 to 5 relevant, non-spammy hashtags at the very end."
            if include_hashtags
            else "Do NOT include any hashtags."
        )

        cta_line = (
            f"Call to action to weave in naturally: {call_to_action.strip()}"
            if call_to_action and call_to_action.strip()
            else "End with a thoughtful, low-friction question or takeaway."
        )

        context_block = (
            f"\nSupporting context / facts to ground the post:\n{extra_context.strip()}"
            if extra_context and extra_context.strip()
            else ""
        )

        user_prompt = (
            "Create a LinkedIn post using these requirements:\n"
            f"- Core Topic: {cleaned_topic}\n"
            f"- Target Audience: {(audience or 'Professionals, founders, and builders').strip()}\n"
            f"- Tone: {tone}\n"
            f"- Target Length: {length}\n"
            f"- {cta_line}\n"
            f"- {hashtag_rule}"
            f"{context_block}"
        )

        return self._chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.7,
            max_tokens=1200,
        )

    def revise_post(self, current_draft: str, revision_instruction: str) -> str:
        """Revises an existing LinkedIn post draft according to an edit instruction."""
        cleaned_draft = (current_draft or "").strip()
        cleaned_instruction = (revision_instruction or "").strip()

        if not cleaned_draft:
            raise ValueError("Cannot revise an empty draft.")
        if not cleaned_instruction:
            raise ValueError("Revision instruction cannot be empty.")

        system_prompt = (
            "You are a precision LinkedIn editor. Revise the provided draft according to "
            "the requested instruction while preserving effective structure, clarity, "
            "and clean line spacing. Keep total length under 3,000 characters. "
            "Return ONLY the revised post text."
        )

        user_prompt = (
            f"Current Draft:\n---\n{cleaned_draft}\n---\n\n"
            f"Revision Instruction:\n{cleaned_instruction}"
        )

        return self._chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.5,
            max_tokens=1200,
        )
