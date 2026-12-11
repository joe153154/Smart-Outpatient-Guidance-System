"""LINE bot: Taiwanese voice message -> fine-tuned Whisper -> self-hosted LLM triage reply.

Runs entirely on a local GPU. The thesis fine-tuned LLaMA 3-8B and Qwen 2 7B with LoRA;
any Hugging Face chat model that ships a chat template can be placed in TEXT_MODEL_PATH.
"""

import logging
import os

from common import SessionStore, WhisperTranscriber, cancel_turn, create_app, end_turn, start_turn

WHISPER_MODEL_PATH = os.getenv("WHISPER_MODEL_PATH", "audio_model_mix")
WHISPER_PROCESSOR = os.getenv("WHISPER_PROCESSOR", "openai/whisper-large-v3")
TEXT_MODEL_PATH = os.getenv("TEXT_MODEL_PATH", "text_model")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))


def make_reply(model, tokenizer, sessions: SessionStore, max_new_tokens: int = MAX_NEW_TOKENS):
    """Return a reply(user_id, text) function that keeps one conversation per user."""
    import torch

    def reply(user_id: str, text: str) -> str:
        session = sessions.get(user_id)
        messages = start_turn(session, text)
        try:
            input_ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)
            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
        except Exception:
            cancel_turn(session)
            raise
        answer = tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True).strip()
        return end_turn(session, answer)

    return reply


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logging.basicConfig(level=logging.INFO)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        TEXT_MODEL_PATH, torch_dtype="auto", device_map="auto", trust_remote_code=True
    )
    model.eval()
    transcribe = WhisperTranscriber(WHISPER_MODEL_PATH, processor_name=WHISPER_PROCESSOR)
    app = create_app(transcribe, make_reply(model, tokenizer, SessionStore()))
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))


if __name__ == "__main__":
    main()
