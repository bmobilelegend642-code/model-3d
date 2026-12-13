import 'dotenv/config';
import express from 'express';

const { WORKER_URL, API_TOKEN, PORT = 3000 } = process.env;
const app = express();
app.use(express.json({ limit: '15mb' }));
app.use(express.static('public'));

// Teruskan request ke worker Modal; token tetap di server
async function forward(res, path, body) {
  try {
    const r = await fetch(`${WORKER_URL.replace(/\/$/, '')}${path}`, {
      method: body ? 'POST' : 'GET',
      headers: { Authorization: `Bearer ${API_TOKEN}`, 'Content-Type': 'application/json' },
      body: body && JSON.stringify(body),
    });
    const data = Buffer.from(await r.arrayBuffer());
    res.status(r.status).type(r.headers.get('content-type') || 'application/json');
    if (!r.ok) return res.json({ error: `Worker error ${r.status}` });
    res.send(data);
  } catch {
    res.status(502).json({ error: 'Worker tidak bisa dihubungi. Cek file .env.' });
  }
}

app.post('/api/generate', (req, res) => {
  if (!req.body.prompt?.trim() && !/^data:image\/(png|jpeg);base64,/.test(req.body.image || ''))
    return res.status(400).json({ error: 'Isi prompt atau pakai gambar PNG/JPG.' });
  forward(res, '/generate', req.body);
});
app.get('/api/task/:id', (req, res) =>
  forward(res, `/task/${encodeURIComponent(req.params.id)}`));
app.get('/api/model/:id/:format', (req, res) => {
  const { id, format } = req.params;
  if (req.query.download) res.attachment(`model.${format}`);
  forward(res, `/model/${encodeURIComponent(id)}/${encodeURIComponent(format)}`);
});

app.listen(PORT, () => console.log(`Buka http://localhost:${PORT}`));
