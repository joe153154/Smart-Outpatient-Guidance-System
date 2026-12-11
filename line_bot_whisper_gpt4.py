"""LINE bot: Taiwanese voice message -> fine-tuned Whisper -> GPT-4o triage reply.

This is the final system described in the thesis.
"""

import logging
import os

from openai import OpenAI

from common import SessionStore, WhisperTranscriber, cancel_turn, create_app, end_turn, require_env, start_turn

WHISPER_MODEL_PATH = os.getenv("WHISPER_MODEL_PATH", "audio_model_mix")
WHISPER_PROCESSOR = os.getenv("WHISPER_PROCESSOR", "openai/whisper-large-v3")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")


def make_reply(client, sessions: SessionStore, model: str = OPENAI_MODEL):
    """Return a reply(user_id, text) function that keeps one GPT conversation per user."""

    def reply(user_id: str, text: str) -> str:
        session = sessions.get(user_id)
        messages = start_turn(session, text)
        try:
            response = client.chat.completions.create(model=model, messages=messages)
        except Exception:
            cancel_turn(session)
            raise
        return end_turn(session, response.choices[0].message.content.strip())

    return reply


def main():
    logging.basicConfig(level=logging.INFO)
    client = OpenAI(api_key=require_env("OPENAI_API_KEY"))
    transcribe = WhisperTranscriber(WHISPER_MODEL_PATH, processor_name=WHISPER_PROCESSOR)
    app = create_app(transcribe, make_reply(client, SessionStore()))
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))


if __name__ == "__main__":
    main()
