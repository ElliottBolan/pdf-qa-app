const path = require("path");
const crypto = require("crypto");
const { pathToFileURL } = require("url");
const express = require("express");
const multer = require("multer");
const { Ollama } = require("ollama");

// Everything below runs entirely on this machine via Ollama — no calls to
// Claude, ChatGPT, Gemini, or any other hosted AI service.
const CHAT_MODEL = "llama3.1";
const EMBED_MODEL = "nomic-embed-text";
const CHUNK_SIZE = 900; // characters
const CHUNK_OVERLAP = 150;
const TOP_K = 5;

const SYSTEM_PROMPT =
  "You are a local, offline study assistant. Answer the user's questions using ONLY the " +
  "reference excerpts from their document provided below each question. If the excerpts don't " +
  "contain the answer, say plainly that the document doesn't seem to cover it — do not use " +
  "outside knowledge or guess. Be concise and direct.";

const ollama = new Ollama();
const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 28 * 1024 * 1024 },
});

// sessionId -> { filename, chunks: [{ text, embedding }], history: [{role, content}] }
const sessions = new Map();

app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

// ---------- PDF text extraction (pdfjs-dist, ESM-only, loaded dynamically) ----------

let pdfjsLibPromise;
function loadPdfjs() {
  if (!pdfjsLibPromise) pdfjsLibPromise = import("pdfjs-dist/legacy/build/pdf.mjs");
  return pdfjsLibPromise;
}

const STANDARD_FONT_DATA_URL =
  pathToFileURL(path.join(__dirname, "node_modules", "pdfjs-dist", "standard_fonts") + path.sep)
    .href;

async function extractPdfText(buffer) {
  const pdfjsLib = await loadPdfjs();
  const doc = await pdfjsLib.getDocument({
    data: new Uint8Array(buffer),
    standardFontDataUrl: STANDARD_FONT_DATA_URL,
  }).promise;

  let text = "";
  for (let i = 1; i <= doc.numPages; i++) {
    const page = await doc.getPage(i);
    const content = await page.getTextContent();
    text += content.items.map((item) => item.str).join(" ") + "\n";
  }
  return { text: text.trim(), numpages: doc.numPages };
}

// ---------- text chunking ----------

function chunkText(text, size = CHUNK_SIZE, overlap = CHUNK_OVERLAP) {
  const cleaned = text.replace(/\s+/g, " ").trim();
  const chunks = [];
  let start = 0;
  while (start < cleaned.length) {
    let end = Math.min(start + size, cleaned.length);
    if (end < cleaned.length) {
      const lastSpace = cleaned.lastIndexOf(" ", end);
      if (lastSpace > start + size * 0.5) end = lastSpace;
    }
    const piece = cleaned.slice(start, end).trim();
    if (piece) chunks.push(piece);
    if (end >= cleaned.length) break;
    start = end - overlap;
  }
  return chunks;
}

// ---------- embeddings & retrieval ----------

async function embedTexts(texts) {
  // nomic-embed-text expects a task prefix for best retrieval quality
  const prefixed = texts.map((t) => `search_document: ${t}`);
  const embeddings = [];
  const BATCH = 16;
  for (let i = 0; i < prefixed.length; i += BATCH) {
    const batch = prefixed.slice(i, i + BATCH);
    const res = await ollama.embed({ model: EMBED_MODEL, input: batch });
    embeddings.push(...res.embeddings);
  }
  return embeddings;
}

async function embedQuery(text) {
  const res = await ollama.embed({ model: EMBED_MODEL, input: `search_query: ${text}` });
  return res.embeddings[0];
}

function cosineSimilarity(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

function retrieveTopChunks(queryEmbedding, chunks, k = TOP_K) {
  return chunks
    .map((c) => ({ ...c, score: cosineSimilarity(queryEmbedding, c.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

function buildQuestionMessage(question, contextChunks, filename) {
  const excerpts = contextChunks
    .map((c, i) => `[Excerpt ${i + 1}]\n${c.text}`)
    .join("\n\n---\n\n");
  return (
    `Reference excerpts from "${filename}":\n\n${excerpts}\n\n---\n\n` +
    `Question: ${question}`
  );
}

// ---------- routes ----------

app.post("/api/upload", upload.single("pdf"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "No PDF file was uploaded." });
  }
  if (req.file.mimetype !== "application/pdf") {
    return res.status(400).json({ error: "Only PDF files are supported." });
  }

  try {
    const parsed = await extractPdfText(req.file.buffer);
    const text = parsed.text;
    if (!text) {
      return res.status(422).json({
        error: "Couldn't extract any text from that PDF (it may be a scanned image without OCR).",
      });
    }

    const rawChunks = chunkText(text);
    if (rawChunks.length === 0) {
      return res.status(422).json({ error: "That PDF didn't contain any usable text." });
    }

    const embeddings = await embedTexts(rawChunks);
    const chunks = rawChunks.map((t, i) => ({ text: t, embedding: embeddings[i] }));

    const introResponse = await ollama.chat({
      model: CHAT_MODEL,
      messages: [
        {
          role: "system",
          content:
            "You are a local study assistant. You'll be shown the opening of a document. " +
            "In 2-3 sentences, say what subject or textbook it appears to be, then briefly note " +
            "you're ready to answer questions about it. Keep it under 80 words.",
        },
        { role: "user", content: text.slice(0, 6000) },
      ],
    });

    const sessionId = crypto.randomUUID();
    const summary = introResponse.message.content.trim();

    sessions.set(sessionId, {
      filename: req.file.originalname,
      chunks,
      history: [],
    });

    res.json({
      sessionId,
      filename: req.file.originalname,
      summary,
      pages: parsed.numpages,
      chunkCount: chunks.length,
    });
  } catch (err) {
    console.error("Upload/learn failed:", err);
    res.status(502).json({ error: describeOllamaError(err) });
  }
});

app.post("/api/ask", async (req, res) => {
  const { sessionId, question } = req.body || {};
  if (!sessionId || !sessions.has(sessionId)) {
    return res.status(404).json({ error: "Session not found. Please upload a PDF first." });
  }
  if (!question || !question.trim()) {
    return res.status(400).json({ error: "Question is empty." });
  }

  const session = sessions.get(sessionId);
  const trimmedQuestion = question.trim();

  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  });
  const send = (payload) => res.write(`data: ${JSON.stringify(payload)}\n\n`);

  try {
    const queryEmbedding = await embedQuery(trimmedQuestion);
    const topChunks = retrieveTopChunks(queryEmbedding, session.chunks);
    const userMessage = buildQuestionMessage(trimmedQuestion, topChunks, session.filename);

    const messages = [
      { role: "system", content: SYSTEM_PROMPT },
      ...session.history,
      { role: "user", content: userMessage },
    ];

    const stream = await ollama.chat({ model: CHAT_MODEL, messages, stream: true });

    let fullAnswer = "";
    for await (const part of stream) {
      const delta = part.message?.content || "";
      if (delta) {
        fullAnswer += delta;
        send({ type: "delta", text: delta });
      }
    }

    session.history.push({ role: "user", content: userMessage });
    session.history.push({ role: "assistant", content: fullAnswer });

    send({ type: "done" });
    res.end();
  } catch (err) {
    console.error("Ask failed:", err);
    send({ type: "error", error: describeOllamaError(err) });
    res.end();
  }
});

function describeOllamaError(err) {
  const msg = err?.message || String(err);
  if (/ECONNREFUSED|fetch failed/i.test(msg)) {
    return "Can't reach Ollama. Make sure it's running (`ollama serve`) on this machine.";
  }
  if (/not found.*try.*pull|no such model/i.test(msg)) {
    return `A required model isn't downloaded yet. Run: ollama pull ${CHAT_MODEL}  and  ollama pull ${EMBED_MODEL}`;
  }
  return msg || "Something went wrong talking to the local model.";
}

async function checkOllamaSetup() {
  try {
    const { models } = await ollama.list();
    const names = models.map((m) => m.name);
    const haveChat = names.some((n) => n === CHAT_MODEL || n.startsWith(`${CHAT_MODEL}:`));
    const haveEmbed = names.some((n) => n === EMBED_MODEL || n.startsWith(`${EMBED_MODEL}:`));
    if (!haveChat) console.warn(`\n[warning] Model "${CHAT_MODEL}" not found. Run: ollama pull ${CHAT_MODEL}`);
    if (!haveEmbed) console.warn(`[warning] Model "${EMBED_MODEL}" not found. Run: ollama pull ${EMBED_MODEL}\n`);
    if (haveChat && haveEmbed) console.log(`Ollama ready with ${CHAT_MODEL} and ${EMBED_MODEL}.`);
  } catch (err) {
    console.warn(
      "\n[warning] Couldn't reach Ollama at http://localhost:11434. Start it with `ollama serve` " +
        "before uploading a PDF.\n"
    );
  }
}

const PORT = process.env.PORT || 3000;
app.listen(PORT, async () => {
  console.log(`PDF Q&A app running at http://localhost:${PORT}`);
  await checkOllamaSetup();
});
