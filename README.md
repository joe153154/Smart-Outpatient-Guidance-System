[# Smart-Outpatient-Guidance-SystemSmart Outpatient Guidance System

中文摘要：一個 LINE 語音門診導引機器人。病患用 LINE 傳語音描述症狀，系統以微調過的 Whisper 將國語語音轉成文字，再由大型語言模型（GPT-4o 或本地部署的 LLM）逐步詢問病況，最後建議應該掛哪一科門診。本專案為國立高雄科技大學電機工程系碩士論文的實作。

A LINE chatbot that lets patients describe their symptoms by voice and tells them which outpatient department to visit. Speech is transcribed by a fine-tuned Whisper model, and a large language model runs a short triage conversation before recommending a department.

Built as the implementation of my M.S. thesis at National Kaohsiung University of Science and Technology (NKUST), 2024.

<!-- ## Demo Add a screenshot or GIF of a LINE conversation here, e.g.: ![LINE demo](docs/demo.gif) -->
How it works
webhook
transcript
reply text
Patient (LINE voice message)
LINE Messaging API
Flask server
Whisper (fine-tuned, Mandarin)
LLM (GPT-4o or local model)
The patient sends a voice message to the LINE bot.
LINE calls the Flask webhook, which downloads the audio.
A fine-tuned Whisper model transcribes the Mandarin speech.
The LLM continues the triage conversation and replies through LINE.
Two versions
Script	Speech recognition	Language model	Notes
line_bot_whisper_gpt4.py	Fine-tuned Whisper (whisper-large-v3 processor)	GPT-4o via OpenAI API	Triage rules in the prompt; a user's session resets after 90 s of inactivity
line_bot_whisper_LLM.py	Fine-tuned Whisper	Self-hosted LLM loaded with Hugging Face Transformers	Runs entirely on a local GPU, no external LLM API
Triage design

The GPT-4o version steers the conversation with a set of prompt rules:

Ask about duration first, then where it hurts, then other symptoms.
After about three questions, recommend an outpatient department and possible conditions.
Ask only one short question per reply, never repeat a question, and remember earlier answers.
Correct homophone errors that speech recognition may introduce before reasoning.
Answer in Traditional Chinese and decline non-medical topics.
<!-- ## Results Add your thesis numbers here, for example: - Whisper character error rate (CER) before vs. after fine-tuning - Department recommendation accuracy on test cases -->
Tech stack

Python · PyTorch · Hugging Face Transformers · OpenAI Whisper · GPT-4o (OpenAI API) · Flask · LINE Messaging API · librosa

Getting started
Requirements
Python 3.10
NVIDIA GPU (recommended for Whisper and required for the local-LLM version)
A LINE Messaging API channel (channel access token and channel secret)
An OpenAI API key (GPT-4o version only)
Setup
bash
git clone https://github.com/joe153154/Smart-Outpatient-Guidance-System.git
cd Smart-Outpatient-Guidance-System
pip install torch transformers librosa flask line-bot-sdk "openai<1.0"
mkdir static

The scripts also import a few packages used during experiments (for example pydub and seaborn); install any that Python reports as missing.

Model weights are not included in this repository:

Put the fine-tuned Whisper model in audio_model_mix/.
For the local-LLM version, put the language model in text_model/.

Fill in your LINE channel access token, LINE channel secret and, for the GPT-4o version, your OpenAI API key at the top of the script.

Run
bash
python line_bot_whisper_gpt4.py   # GPT-4o version
python line_bot_whisper_LLM.py    # local-LLM version

The server listens on port 5000. Expose it with a tunnel such as ngrok, then set the public URL as the webhook URL in the LINE Developers console.

Disclaimer

This project is for research and demonstration only. It is not a medical device and does not replace diagnosis by a medical professional.
](https://drive.google.com/file/d/1m0UP8mtt8QOh9UHC9V9oiXl2gqTWxwle/view?usp=drive_link)
