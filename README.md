# Smart Outpatient Guidance System

> **中文摘要**：一個台語語音門診引導 LINE 機器人。許多只會說台語的長輩在醫院櫃檯常因語言不通而延誤掛號。本系統讓使用者用 LINE 以台語語音描述症狀，由微調後的 Whisper large-v3 將台語轉錄成中文（CER 18.58%），再由 GPT-4o 逐步詢問病況，最後建議應前往的門診科別。本專案為國立高雄科技大學電機工程系碩士論文的實作（2024）。

A LINE chatbot that lets **Taiwanese (Hokkien) speakers** describe their symptoms **by voice** and tells them **which outpatient department to visit**. A fine-tuned Whisper model transcribes Taiwanese speech into Chinese text, and GPT-4o runs a short triage conversation before recommending a department.

Many older patients in Taiwan speak only Taiwanese, while front-desk staff are increasingly Mandarin-only. This system helps patients know where to register before they reach the hospital.

**▶ [Watch the demo video](https://drive.google.com/file/d/1m0UP8mtt8QOh9UHC9V9oiXl2gqTWxwle/view?usp=drive_link)** · **📄 [Read the thesis (PDF, Chinese)](https://drive.google.com/file/d/1duvXCme0FFZE9MJpOG-FHjMpgN25LLtF/view?usp=drive_link)**

## Highlights

- Fine-tuned **Whisper large-v3** for Taiwanese-to-Chinese transcription: **CER 18.58%** (81.4% character accuracy).
- Compared five LLMs for medical Q&A; **GPT-4o with RAG** scored best (**ROUGE-L 37.8, BLEU 0.427**).
- Deployed as a **LINE bot** and validated on three simulated cases (neurology, cardiology, gynecology); the system guided the user to the right department in all three.

## How it works

```mermaid
flowchart LR
    A["Patient<br/>(Taiwanese voice message in LINE)"] --> B["LINE Messaging API"]
    B -->|webhook| C["Flask server"]
    C --> D["Whisper large-v3<br/>(fine-tuned, Taiwanese → Chinese)"]
    D -->|transcript| E["GPT-4o<br/>(triage prompt)"]
    E -->|reply text| B
```

1. The patient sends a voice message to the LINE bot.
2. LINE calls the Flask webhook, which downloads the audio.
3. The fine-tuned Whisper model transcribes Taiwanese speech into Chinese text.
4. GPT-4o continues the triage conversation and replies through LINE.

## Triage design

The GPT-4o version steers the conversation with a set of prompt rules:

- Ask about **duration** first, then **where** it hurts, then **other symptoms**.
- After about three questions, recommend an **outpatient department** and possible conditions.
- Ask only **one short question** per reply, never repeat a question, and remember earlier answers.
- Correct homophone errors that speech recognition may introduce before reasoning.
- Answer in Traditional Chinese and decline non-medical topics.

## Results

### Speech recognition (Taiwanese → Chinese)

Whisper models fine-tuned on both datasets combined:

| Model | CER (%) ↓ | Accuracy (%) |
| --- | --- | --- |
| whisper-medium | 24.14 | 75.86 |
| whisper-large-v2 | 20.65 | 79.35 |
| **whisper-large-v3** | **18.58** | **81.42** |

Combining the two datasets lowered large-v3's CER from 21.69% (soap-opera data only) and 30.37% (medical data only) to 18.58%.

### Medical Q&A

| Model | Method | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU |
| --- | --- | --- | --- | --- | --- |
| LLaMA 3-8B | LoRA fine-tuning | 14.01 | 1.58 | 10.99 | 0.221 |
| Qwen 2 7B | LoRA fine-tuning | 18.77 | 3.78 | 16.25 | 0.267 |
| GPT-3.5 | RAG | 20.8 | 8.4 | 25.3 | 0.227 |
| GPT-4 | RAG | 32.4 | 12.1 | 36.2 | 0.333 |
| **GPT-4o** | **RAG** | **34.4** | **13.7** | **37.8** | **0.427** |

## Data and training

| Part | Data | Training |
| --- | --- | --- |
| Speech | [Taiwanese soap-opera speech](https://huggingface.co/datasets/thomas0104/nan_tw_soap_opera) (3,435 train / 1,119 val / 1,063 test clips) + 542 medical-related speech clips collected from the Ministry of Education's [Taiwanese Hokkien dictionary](https://sutian.moe.edu.tw/) | AdamW, learning rate 2e-5, 5 epochs, batch size 16 |
| Text | [Chinese medical dialogue dataset](https://huggingface.co/datasets/erhwenkuo/medical_dialogue-chinese-zhtw) (792,099 Q&A pairs across 6 departments) | LoRA via [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), learning rate 5e-5, 5 epochs |

Experiments ran on an NVIDIA RTX 3090 with PyTorch 2.3.1 and Transformers 4.41.2.

## Two versions

| Script | Speech recognition | Language model | Notes |
| --- | --- | --- | --- |
| `line_bot_whisper_gpt4.py` | Fine-tuned Whisper large-v3 | GPT-4o via OpenAI API | Final system used in the thesis |
| `line_bot_whisper_LLM.py` | Fine-tuned Whisper large-v3 | Self-hosted chat LLM (e.g. LoRA-tuned LLaMA 3-8B or Qwen 2 7B) | Runs entirely on a local GPU, no external LLM API |

Both versions keep a separate conversation for each LINE user and start over after 90 seconds of inactivity.

## Project structure

```text
.
├── common.py                  # Shared code: LINE webhook, Whisper transcriber, per-user sessions, triage rules
├── line_bot_whisper_gpt4.py   # Entry point: Whisper + GPT-4o
├── line_bot_whisper_LLM.py    # Entry point: Whisper + self-hosted LLM
├── requirements.txt
└── .env.example               # Template for API keys and settings
```

## Tech stack

Python · PyTorch · Hugging Face Transformers · OpenAI Whisper · GPT-4o (OpenAI API) · LoRA / LLaMA-Factory · RAG · Flask · LINE Messaging API · librosa · ffmpeg

## Getting started

### Requirements

- Python 3.11
- [ffmpeg](https://ffmpeg.org/) on your PATH (LINE sends voice messages as m4a)
- NVIDIA GPU (recommended for Whisper and required for the local-LLM version)
- A LINE Messaging API channel (channel access token and channel secret)
- An OpenAI API key (GPT-4o version only)

### Setup

```bash
git clone https://github.com/joe153154/Smart-Outpatient-Guidance-System.git
cd Smart-Outpatient-Guidance-System
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install`.

Model weights are not included in this repository:

- Put the fine-tuned Whisper model in `audio_model_mix/`.
- For the local-LLM version, put the language model in `text_model/`.

Both paths, the OpenAI model name and the port can be changed in `.env`.

### Run

```bash
python line_bot_whisper_gpt4.py   # GPT-4o version
python line_bot_whisper_LLM.py    # local-LLM version
```

The server listens on port 5000. Expose it with a tunnel such as ngrok, then set the public URL as the webhook URL in the LINE Developers console.

## Thesis

Chien-Chih Chou, *A Study on the Application of a Smart Outpatient Guidance System Integrating Taiwanese Speech Recognition Technology and Large Language Models* (一個結合台語語音轉錄技術與大型語言模型於醫療智慧門診引導系統的應用研究), M.S. thesis, Department of Electrical Engineering, National Kaohsiung University of Science and Technology, July 2024. Advisor: Dr. Chung-Hong Lee. [PDF](https://drive.google.com/file/d/1duvXCme0FFZE9MJpOG-FHjMpgN25LLtF/view?usp=drive_link)

## Disclaimer

This project is for research and demonstration only. It was validated on simulated cases, is not a medical device, and does not replace diagnosis by a medical professional.
