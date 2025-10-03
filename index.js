import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import morgan from 'morgan';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import crypto from 'crypto';
import fetch from 'node-fetch';
import { v4 as uuidv4 } from 'uuid';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(cors());
app.use(express.json({ limit: '15mb' }));
app.use(morgan('dev'));

const PORT = process.env.PORT || 8080;
const API_TOKEN = process.env.API_TOKEN || 'dev-token';

// Storage config
const STORAGE_MODE = process.env.STORAGE_MODE || 'local'; // local | s3
const LOCAL_STORAGE_DIR = path.resolve(process.env.LOCAL_STORAGE_DIR || path.join(__dirname, 'uploads'));

// Vector store: simple JSON on disk for quick start
const DB_DIR = path.resolve(process.env.DB_DIR || path.join(__dirname, 'db'));
const VECTOR_DB_FILE = path.join(DB_DIR, 'vectors.json');

function ensureDir(p) { if (!fs.existsSync(p)) fs.mkdirSync(p, { recursive: true }); }
ensureDir(LOCAL_STORAGE_DIR);
ensureDir(DB_DIR);
if (!fs.existsSync(VECTOR_DB_FILE)) fs.writeFileSync(VECTOR_DB_FILE, JSON.stringify({ items: [] }, null, 2));

function auth(req, res, next) {
  const hdr = req.headers['authorization'] || '';
  const token = hdr.startsWith('Bearer ') ? hdr.slice(7) : '';
  if (!token || token !== API_TOKEN) return res.status(401).json({ error: 'Unauthorized' });
  next();
}

// --- Presigned upload (local mode uses fake presign and writes file via commit) ---
app.post('/upload/init', auth, (req, res) => {
  const { contentType, kind } = req.body || {};
  const key = `${kind || 'actor-image'}/${Date.now()}-${uuidv4()}`;
  if (STORAGE_MODE === 'local') {
    // For local, we "presign" by just returning a key; client will call /upload/commit with dataUrl or we accept raw PUT? We'll keep commit.
    return res.json({ uploadUrl: `${req.protocol}://${req.get('host')}/upload/commit`, key });
  }
  // TODO: add real S3 presign here if desired
  return res.status(501).json({ error: 'S3 presign not implemented in quickstart' });
});

app.post('/upload/commit', auth, async (req, res) => {
  const { key, dataUrl } = req.body || {};
  if (!key) return res.status(400).json({ error: 'Missing key' });
  if (STORAGE_MODE === 'local') {
    if (!dataUrl) return res.status(400).json({ error: 'Missing dataUrl for local commit' });
    const [meta, b64] = (dataUrl || '').split(',');
    const ext = (meta.match(/data\/(.*?);base64/) || [])[1] || 'bin';
    const filePath = path.join(LOCAL_STORAGE_DIR, `${key.replace(/\//g, '_')}.${ext}`);
    const buf = Buffer.from(b64, 'base64');
    ensureDir(path.dirname(filePath));
    fs.writeFileSync(filePath, buf);
    const cdnUrl = `/static/${path.basename(filePath)}`;
    return res.json({ cdnUrl });
  }
  return res.status(501).json({ error: 'S3 commit not implemented in quickstart' });
});

app.use('/static', express.static(LOCAL_STORAGE_DIR));

// --- Embeddings using OpenAI ---
const OPENAI_API_KEY = process.env.OPENAI_API_KEY || '';
const OPENAI_BASE_URL = process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1';
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL || 'text-embedding-3-large';

async function embedText(text) {
  const resp = await fetch(`${OPENAI_BASE_URL}/embeddings`, {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${OPENAI_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: EMBEDDING_MODEL, input: text })
  });
  if (!resp.ok) throw new Error(`Embedding error ${resp.status}`);
  const data = await resp.json();
  return data.data[0].embedding;
}

// Simple approach: use CLIP-style text projection by describing image; for real image embeddings use a vision embedding model.
async function embedImageDataUrl(dataUrl) {
  // Here we prompt a VLM to produce a concise textual description and embed that text; swap with a proper image embedding backend in production
  const chat = await fetch(`${OPENAI_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${OPENAI_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'gpt-4o-mini',
      messages: [
        { role: 'user', content: [
          { type: 'text', text: 'Describe this face or person in a compact way to enable identity matching. Focus on distinguishing features.' },
          { type: 'image_url', image_url: { url: dataUrl } }
        ]}
      ]
    })
  });
  if (!chat.ok) throw new Error(`VLM describe error ${chat.status}`);
  const desc = (await chat.json()).choices?.[0]?.message?.content?.trim() || '';
  return await embedText(desc);
}

function loadVectorDB() { return JSON.parse(fs.readFileSync(VECTOR_DB_FILE, 'utf8')); }
function saveVectorDB(db) { fs.writeFileSync(VECTOR_DB_FILE, JSON.stringify(db, null, 2)); }
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// Upsert actor image embedding
app.post('/actors/upsert', auth, async (req, res) => {
  try {
    const { brand, actorName, image } = req.body || {};
    if (!brand || !actorName || !image) return res.status(400).json({ error: 'brand, actorName, image required' });
    const embedding = await embedImageDataUrl(image);
    const item = { id: uuidv4(), brand, actorName, embedding };
    const db = loadVectorDB();
    db.items.push(item);
    saveVectorDB(db);
    return res.json({ ok: true, id: item.id });
  } catch (e) {
    return res.status(500).json({ error: e.message });
  }
});

// Identify actor by image
app.post('/identify', auth, async (req, res) => {
  try {
    const { brand, image, topK = 5 } = req.body || {};
    if (!brand || !image) return res.status(400).json({ error: 'brand and image required' });
    const query = await embedImageDataUrl(image);
    const db = loadVectorDB();
    const candidates = db.items.filter(it => it.brand === brand);
    if (candidates.length === 0) return res.json({ actorName: 'Unknown', score: 0 });
    const scored = candidates.map(it => ({ ...it, score: cosine(query, it.embedding) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
    const best = scored[0];
    const threshold = 0.35; // tune with your data
    return res.json({ actorName: best && best.score >= threshold ? best.actorName : 'Unknown', score: best?.score || 0 });
  } catch (e) {
    return res.status(500).json({ error: e.message });
  }
});

app.listen(PORT, () => {
  console.log(`Vector backend listening on :${PORT}`);
});


