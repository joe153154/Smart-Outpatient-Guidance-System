"""Shared pieces for the two LINE bot entry points.

Both bots follow the same flow:
LINE voice message -> download audio -> Whisper transcription -> LLM reply -> LINE reply.
Only the LLM step differs, so each entry point passes its own ``reply`` function to ``create_app``.
"""

import logging
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List

from dotenv import load_dotenv
from flask import Flask, abort, request
from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    ApiClient,
    Configuration,
    MessagingApi,
    MessagingApiBlob,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhooks import AudioMessageContent, MessageEvent

load_dotenv()

logger = logging.getLogger(__name__)

# A user's conversation starts over after this many seconds without a message.
SESSION_TIMEOUT_SECONDS = 90

# Whisper expects 16 kHz mono audio.
SAMPLE_RATE = 16000

NOT_HEARD_REPLY = "抱歉，沒有聽清楚，請再說一次。"
ERROR_REPLY = "系統暫時無法回覆，請稍後再試。"

# Prompt rules that steer the triage conversation (used by both bots).
TRIAGE_RULES = "\n".join([
    "<規則1> 現在你是一名醫療人員，請你根據我的敘述判斷我的情況",
    "<規則2> 當你問完3句話之後，如果你知道病患的狀況，你需要告知病患該選擇哪個門診與可能的病名",
    "<規則3> 輸入的文字可能會有同音但不同字的情況，請你自行修正文字後再進行推理",
    "<規則4> 在回覆的時候只能夠使用一個問句",
    "<規則5> 你不能回答醫療以外的所有問題",
    "<規則6> 你每次的回覆不能超過10個字",
    "<規則7> 接下來的回答都需要用繁體中文（zh-tw）回答",
    "<規則8> 你需要記住我的狀況",
    "<規則9> 不要問同樣的問題",
    "<規則10> 請依照先詢問持續時間，再問具體是哪裡不舒服，然後問有沒有其他症狀，最後再跟病患說該前往哪個門診就醫",
    "<規則11> 請務必遵守以上規則",
])


def require_env(name: str) -> str:
    """Return an environment variable, or stop with a clear message if it is missing."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable {name}. Copy .env.example to .env and fill it in.")
    return value


# ---------------------------------------------------------------------------
# Conversation state
# ---------------------------------------------------------------------------

@dataclass
class Session:
    """One user's conversation, in chat-completion message format."""
    messages: List[Dict[str, str]] = field(default_factory=list)
    last_active: float = field(default_factory=time.time)


class SessionStore:
    """Keeps a separate conversation per LINE user and resets it after a period of inactivity."""

    def __init__(self, timeout: float = SESSION_TIMEOUT_SECONDS):
        self.timeout = timeout
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()

    def get(self, user_id: str) -> Session:
        now = time.time()
        with self._lock:
            session = self._sessions.get(user_id)
            if session is None or now - session.last_active > self.timeout:
                session = Session()
                self._sessions[user_id] = session
            session.last_active = now
            return session


def start_turn(session: Session, user_text: str) -> List[Dict[str, str]]:
    """Add the triage rules on a new conversation, then the user's message; return the full history."""
    if not session.messages:
        session.messages.append({"role": "system", "content": TRIAGE_RULES})
    session.messages.append({"role": "user", "content": user_text})
    return session.messages


def end_turn(session: Session, answer: str) -> str:
    session.messages.append({"role": "assistant", "content": answer})
    return answer


def cancel_turn(session: Session) -> None:
    """Drop the user's message when the model failed, so the history stays consistent."""
    if session.messages and session.messages[-1]["role"] == "user":
        session.messages.pop()


# ---------------------------------------------------------------------------
# Speech recognition
# ---------------------------------------------------------------------------

def convert_to_wav(audio_bytes: bytes) -> str:
    """Write LINE audio (m4a) to a temporary 16 kHz mono WAV file and return its path. Requires ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as src:
        src.write(audio_bytes)
    dst_fd, dst = tempfile.mkstemp(suffix=".wav")
    os.close(dst_fd)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src.name, "-ar", str(SAMPLE_RATE), "-ac", "1", dst],
            check=True,
        )
    except Exception:
        os.remove(dst)
        raise
    finally:
        os.remove(src.name)
    return dst


class WhisperTranscriber:
    """Loads a (fine-tuned) Whisper model once and transcribes Taiwanese speech into Chinese text."""

    def __init__(self, model_path: str, processor_name: str = None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = WhisperProcessor.from_pretrained(processor_name or model_path, language="zh", task="transcribe")
        self.model = WhisperForConditionalGeneration.from_pretrained(model_path).to(self.device)
        self.model.eval()
        logger.info("Whisper model loaded from %s on %s", model_path, self.device)

    def __call__(self, wav_path: str) -> str:
        import librosa
        import torch

        audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE)
        features = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(self.device)
        with torch.no_grad():
            ids = self.model.generate(features, language="zh", task="transcribe", max_new_tokens=225)
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
        return text.replace(" ", "").strip()


# ---------------------------------------------------------------------------
# LINE webhook
# ---------------------------------------------------------------------------

class LineMessenger:
    """Thin wrapper around the LINE Messaging API calls this bot needs."""

    def __init__(self, access_token: str):
        self.configuration = Configuration(access_token=access_token)

    def get_audio(self, message_id: str) -> bytes:
        with ApiClient(self.configuration) as api_client:
            return bytes(MessagingApiBlob(api_client).get_message_content(message_id=message_id))

    def reply_text(self, reply_token: str, text: str) -> None:
        with ApiClient(self.configuration) as api_client:
            MessagingApi(api_client).reply_message(
                ReplyMessageRequest(reply_token=reply_token, messages=[TextMessage(text=text)])
            )


def create_app(
    transcribe: Callable[[str], str],
    reply: Callable[[str, str], str],
    messenger: LineMessenger = None,
    channel_secret: str = None,
) -> Flask:
    """Build the Flask app that receives LINE webhooks and answers voice messages."""
    messenger = messenger or LineMessenger(require_env("LINE_CHANNEL_ACCESS_TOKEN"))
    handler = WebhookHandler(channel_secret or require_env("LINE_CHANNEL_SECRET"))
    app = Flask(__name__)

    @app.route("/", methods=["POST"])
    def callback():
        signature = request.headers.get("X-Line-Signature", "")
        body = request.get_data(as_text=True)
        try:
            handler.handle(body, signature)
        except InvalidSignatureError:
            abort(400)
        return "OK"

    @handler.add(MessageEvent, message=AudioMessageContent)
    def handle_audio(event):
        user_id = event.source.user_id
        try:
            wav_path = convert_to_wav(messenger.get_audio(event.message.id))
            try:
                text = transcribe(wav_path)
            finally:
                os.remove(wav_path)
            # Transcripts contain health information, so they are only logged at debug level.
            logger.debug("Transcript from %s: %s", user_id, text)
            answer = reply(user_id, text) if text else NOT_HEARD_REPLY
        except Exception:
            logger.exception("Failed to handle audio message from %s", user_id)
            answer = ERROR_REPLY
        messenger.reply_text(event.reply_token, answer)

    return app
