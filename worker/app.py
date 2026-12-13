import io, os, sys
import modal

app = modal.App("mesh-gen")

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
    from fastapi import Depends, FastAPI, Header, HTTPException, Response

    def auth(authorization: str = Header("")):
        if authorization != f"Bearer {os.environ['API_TOKEN']}":
            raise HTTPException(401, "Token salah.")

    web = FastAPI(dependencies=[Depends(auth)])

    def result(call_id):
        return modal.FunctionCall.from_id(call_id).get(timeout=0)

    @web.post("/generate")
    def generate(body: dict):
        prompt = str(body.get("prompt", "")).strip()[:300]
        data = b"" if prompt else base64.b64decode(body["image"].split(",", 1)[1])
        triangles = min(max(int(body.get("polycount", 10000)), 1000), 20000)
        return {"id": Generator().run.spawn(data, triangles, prompt).object_id}

    @web.get("/task/{call_id}")
    def task(call_id: str):
        try:
            out = result(call_id)
        except TimeoutError:
            return {"status": "IN_PROGRESS"}
        except Exception as e:
            return {"status": "FAILED", "error": str(e)}
        return {"status": "SUCCEEDED", "formats": list(out)}

    @web.get("/model/{call_id}/{fmt}")
    def model(call_id: str, fmt: str):
        out = result(call_id)
        if fmt not in out:
            raise HTTPException(404, "Format tidak tersedia.")
        return Response(out[fmt], media_type="application/octet-stream")

    return web
