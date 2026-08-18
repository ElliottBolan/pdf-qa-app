# PDF Q&A (fully local)

Upload a PDF, an open-weight LLM running entirely on your own machine learns it, then you can ask
questions about the content. Nothing is sent to Claude, ChatGPT, Gemini, or any other hosted AI
service — every model call goes to [Ollama](https://ollama.com) on `localhost`.

## How it works

- **Chat model**: `llama3.1` (8B), served locally via Ollama.
- **Embedding model**: `nomic-embed-text`, also served locally via Ollama.
- On upload, the PDF's text is extracted, split into overlapping chunks, and each chunk is
  embedded into a vector locally — this is the "learning" step. Ollama also generates a short
  summary of the document so you know it loaded correctly.
- When you ask a question, it's embedded the same way, compared against every chunk's vector
  (cosine similarity) to find the most relevant passages, and those passages are fed to the model
  as grounding context — so answers come from the document, not the model's general training.
- Conversation history is kept per session so follow-up questions stay in context.
- Everything (chunks, embeddings, history) lives in server memory — it resets if the server
  restarts.

### Why retrieval instead of fine-tuning?

"Learning" a document could also mean literally updating the model's weights (fine-tuning) on it.
For a small model on a single consumer GPU that's technically possible with LoRA/QLoRA, but it's a
much heavier, slower, and more fragile pipeline (a separate Python/PyTorch training job, real
wall-clock training time, risk of degrading the model's general ability) for a benefit that
retrieval already delivers reliably: accurate, grounded answers from the specific document. This
app uses retrieval. If you want true fine-tuning as a follow-up project, that's a reasonable
next step — just a bigger one.

## Prerequisites

1. **[Ollama](https://ollama.com/download)** installed and running (`ollama serve`, or just launch
   the Ollama app — it runs as a background service).
2. Pull the two models this app uses:

   ```bash
   ollama pull llama3.1
   ollama pull nomic-embed-text
   ```

   (~5GB total download, one-time.)

## Setup

```bash
npm install
npm start
```

Then open http://localhost:3000.

## Notes

- No API keys, no accounts, no cloud calls — it works fully offline once the models are pulled.
- PDFs up to ~28MB are accepted. Scanned/image-only PDFs won't work since there's no OCR step.
- Response speed depends entirely on your GPU/CPU. On an 8GB-class GPU, `llama3.1:8b` typically
  runs at tens of tokens/sec — a few seconds per answer.
- Want a bigger, more capable local model? Change `CHAT_MODEL` in `server.js` to any chat model
  you've pulled with Ollama (e.g. a larger Llama, Qwen, or Mistral variant) — just make sure it
  fits your VRAM.
