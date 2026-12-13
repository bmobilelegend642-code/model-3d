import io, os, sys
import modal

app = modal.App("mesh-gen")

HTML = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mesh Generator</title>
<script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@4.0.0/dist/model-viewer.min.js"></script>
<style>
:root{color-scheme:light dark;--bg:#e8ecf2;--panel:#fff;--ink:#17223b;--line:#aab4c6;--go:#2454d6}
@media(prefers-color-scheme:dark){:root{--bg:#161b26;--panel:#202838;--ink:#e8ecf2;--line:#465372;--go:#4d78ee}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px system-ui,sans-serif}
main{max-width:560px;margin:auto;padding:16px;display:grid;gap:12px}
h1{margin:8px 0;font-size:1.5rem}
/* lantai grid seperti viewport editor 3D */
model-viewer{width:100%;height:360px;background-color:var(--panel);border:1px solid var(--line);
background-image:linear-gradient(var(--line) 1px,transparent 1px),linear-gradient(90deg,var(--line) 1px,transparent 1px);background-size:32px 32px}
input,select,button{font:inherit;padding:10px;width:100%;box-sizing:border-box}
button{background:var(--go);color:#fff;border:0;border-radius:6px}
button:disabled{opacity:.5}
a{color:var(--go);margin-right:16px}
</style>
</head>
<body>
<main>
  <h1>Prompt atau gambar jadi 3D</h1>
  <model-viewer id="view" camera-controls alt="Preview model 3D"></model-viewer>
  <label>Token <input type="password" id="token"></label>
  <label>Prompt (bahasa Inggris) <input id="prompt" maxlength="300" placeholder="wooden treasure chest, low poly"></label>
  <label>Atau gambar (PNG/JPG) <input type="file" id="file" accept="image/png,image/jpeg"></label>
  <label>Maksimal triangle
    <select id="poly"><option>5000</option><option selected>10000</option><option>20000</option></select>
  </label>
  <button id="go">Buat model</button>
  <div id="status" role="status">Tulis satu objek, atau pilih gambarnya.</div>
  <div id="links"></div>
</main>
<script>
const $ = (id) => document.getElementById(id);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const read = (f) => new Promise((ok, no) => {
  const r = new FileReader();
  r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(f);
});
const auth = () => ({ Authorization: `Bearer ${$('token').value.trim()}` });
async function api(url, options = {}) {
  const res = await fetch(url, { ...options, headers: { ...options.headers, ...auth() } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || 'Server gagal merespons.');
  return data;
}
$('go').onclick = async () => {
  const file = $('file').files[0];
  const prompt = $('prompt').value.trim();
  if (!prompt && !file) return ($('status').textContent = 'Isi prompt atau pilih gambar.');
  if (!prompt && file.size > 10e6) return ($('status').textContent = 'Gambar maksimal 10 MB.');
  $('go').disabled = true; $('links').innerHTML = ''; $('view').removeAttribute('src');
  try {
    $('status').textContent = 'Mengunggah…';
    const { id } = await api('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, image: prompt ? '' : await read(file), polycount: $('poly').value }),
    });
    let task;
    do {
      await wait(5000);
      task = await api(`/api/task/${id}`);
      $('status').textContent = `Membuat model… (request pertama bisa beberapa menit)`;
    } while (['PENDING', 'IN_PROGRESS'].includes(task.status));
    if (task.status !== 'SUCCEEDED') throw new Error(task.error || 'Pembuatan gagal. Coba gambar lain.');
    for (const f of task.formats) {
      const r = await fetch(`/api/model/${id}/${f}`, { headers: auth() });
      if (!r.ok) throw new Error('Gagal mengambil model.');
      const url = URL.createObjectURL(await r.blob());
      if (f === 'glb') $('view').src = url;
      const link = document.createElement('a');
      link.href = url; link.download = `model.${f}`; link.textContent = `Unduh ${f.toUpperCase()}`;
      $('links').append(link);
    }
    $('status').textContent = 'Model jadi.';
  } catch (e) {
    $('status').textContent = e.message;
  }
  $('go').disabled = false;
};
</script>
</body>
</html>
"""

SDXL = "stabilityai/stable-diffusion-xl-base-1.0"

def download_weights():
    from huggingface_hub import snapshot_download
    import rembg
    snapshot_download("stabilityai/TripoSR", allow_patterns=["config.yaml", "model.ckpt"])
    snapshot_download(SDXL, allow_patterns=["*.json", "*.txt", "*.fp16.safetensors"])
    rembg.new_session()

image = (
    modal.Image.from_registry("pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("scikit-build-core", "pybind11", "cmake", "ninja")
    .pip_install(
        "git+https://github.com/tatsy/TorchMCubes.git",
        "omegaconf==2.3.0", "einops==0.7.0", "transformers==4.35.0",
        "trimesh==4.0.5", "rembg", "onnxruntime", "huggingface-hub<0.26",
        "diffusers==0.27.2", "accelerate==0.27.2",
        "numpy<2", "Pillow", "scipy", "fast-simplification", "imageio",
        "xatlas", "moderngl",
    )
    .run_commands("git clone https://github.com/VAST-AI-Research/TripoSR /opt/TripoSR")
    .run_function(download_weights)
)

@app.cls(image=image, gpu="T4", timeout=600, scaledown_window=60, max_containers=1)
class Generator:
    @modal.enter()
    def load(self):
        sys.path.append("/opt/TripoSR")
        import rembg
        from tsr.system import TSR
        self.model = TSR.from_pretrained(
            "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
        self.model.renderer.set_chunk_size(8192)
        self.model.to("cuda")
        self.rembg = rembg.new_session()
        import torch
        from diffusers import StableDiffusionXLPipeline
        self.t2i = StableDiffusionXLPipeline.from_pretrained(
            SDXL, torch_dtype=torch.float16, variant="fp16").to("cuda")

    @modal.method()
    def run(self, data: bytes, triangles: int, prompt: str = ""):
        import numpy as np, torch, trimesh, fast_simplification
        from PIL import Image
        from scipy.spatial import cKDTree
        from tsr.utils import remove_background, resize_foreground

        if prompt:
            source = self.t2i(
                f"{prompt}, single object, full view, three-quarter angle, 3d render, plain white background",
                negative_prompt="multiple objects, cropped, scenery, text, watermark",
                num_inference_steps=25).images[0]
        else:
            source = Image.open(io.BytesIO(data)).convert("RGB")
        img = remove_background(source, self.rembg)
        img = np.array(resize_foreground(img, 0.85)).astype(np.float32) / 255
        img = img[:, :, :3] * img[:, :, 3:] + (1 - img[:, :, 3:]) * 0.5
        img = Image.fromarray((img * 255).astype(np.uint8))
        with torch.no_grad():
            codes = self.model([img], device="cuda")
            mesh = self.model.extract_mesh(codes, True, resolution=256)[0]

        # decimate, lalu ambil warna dari vertex asli terdekat
        if len(mesh.faces) > triangles:
            v, f = fast_simplification.simplify(
                np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces),
                target_reduction=1 - triangles / len(mesh.faces))
            _, near = cKDTree(mesh.vertices).query(v)
            mesh = trimesh.Trimesh(v, f, vertex_colors=mesh.visual.vertex_colors[near])
        # ubah dari Z-up ke Y-up
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        obj = mesh.export(file_type="obj")
        return {"glb": mesh.export(file_type="glb"),
                "obj": obj.encode() if isinstance(obj, str) else obj}

web_image = modal.Image.debian_slim().pip_install("fastapi[standard]")

@app.function(image=web_image, secrets=[modal.Secret.from_name("mesh-gen-token")])
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def api():
    import base64
    from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Response
    from fastapi.responses import HTMLResponse

    def auth(authorization: str = Header("")):
        if authorization != f"Bearer {os.environ['API_TOKEN']}":
            raise HTTPException(401, "Token salah.")

    web = FastAPI()
    router = APIRouter(prefix="/api", dependencies=[Depends(auth)])

    @web.get("/", response_class=HTMLResponse)
    def home():
        return HTML

    def result(call_id):
        return modal.FunctionCall.from_id(call_id).get(timeout=0)

    @router.post("/generate")
    def generate(body: dict):
        prompt = str(body.get("prompt", "")).strip()[:300]
        data = b"" if prompt else base64.b64decode(body["image"].split(",", 1)[1])
        triangles = min(max(int(body.get("polycount", 10000)), 1000), 20000)
        return {"id": Generator().run.spawn(data, triangles, prompt).object_id}

    @router.get("/task/{call_id}")
    def task(call_id: str):
        try:
            out = result(call_id)
        except TimeoutError:
            return {"status": "IN_PROGRESS"}
        except Exception as e:
            return {"status": "FAILED", "error": str(e)}
        return {"status": "SUCCEEDED", "formats": list(out)}

    @router.get("/model/{call_id}/{fmt}")
    def model(call_id: str, fmt: str):
        out = result(call_id)
        if fmt not in out:
            raise HTTPException(404, "Format tidak tersedia.")
        return Response(out[fmt], media_type="application/octet-stream")

    web.include_router(router)
    return web
