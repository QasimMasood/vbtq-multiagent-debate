from dataclasses import dataclass

from .model_client import generate_response


@dataclass
class DebateAgent:
    name: str
    role: str

    def respond(self, question: str, debate_history: str = "") -> str:
        """Generate an agent's response to a debate question."""

        prompt = f"""
You are {self.name}, participating in a multi-agent debate.

Your role: {self.role}

Question:
{question}

Previous debate:
{debate_history if debate_history else "No previous arguments."}

Provide your reasoning and answer.
Consider previous arguments critically when available.
"""

        return generate_response(prompt)