from abc import ABC, abstractmethod


class LLM(ABC):

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, schema: dict | None = None) -> str:
        """Return the model's reply to user_prompt, following system_prompt's
        rules. Kept as two separate strings (not one combined prompt) so an
        implementation can pass them as distinct roles - the model is trained
        to weigh a "system" role's rules over a "user" role's content, which
        plain prompt text can't force on its own. If a JSON schema is given,
        the reply must conform to it (structured output)."""
        pass
