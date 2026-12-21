"""Builds the Kaggle notebook the dashboard pushes.

It is derived from YOUR LTX-2.5 notebook (ltx_base.ipynb) + the FLUX.3 Klein workflow from
jalo1234/flux-3-klein-unlimited:
  Cell 1  payload + helpers, then the FLUX.3 Klein start-frame stage (same ComfyUI engine, weights and
          workflow as jalo1234/flux-3-klein-unlimited, run inside this notebook): draws the character
          style-sheet reference and one reference starting frame per scene (reusing any pre-generated
          frames/weights found under /kaggle/input), then stops ComfyUI to free the GPU. Then your Step 1
          (install + weights; attached Kaggle dataset files under /kaggle/input are copied to
          /kaggle/tmp/ltx25_models before any HF download)
  Cell 2  your Step 2 engine with the Gradio UI cut out and a batch driver added: renders every scene
          (LTX makes video AND audio) starting from its FLUX.3 frame, verifies, chains last frames as fallback
  Cell 3  post: trim to the action, push-in on key shots, big speaker-coloured captions + premise/reveal/next-episode text,
          generated music bed + impact hits, final encode, thumbnail, storyboard
Results land in /kaggle/working so the dashboard can download them with `kaggle kernels output`.
"""
import base64
import json
from functools import lru_cache
from pathlib import Path

BASE_NOTEBOOK = Path(__file__).parent / "ltx_base.ipynb"

# --------------------------------------------------------------------------------------
# CELL 1  (helpers + Step 1)
# --------------------------------------------------------------------------------------
CELL1 = r"""
# ===== AutoDrama | CELL 1: payload, helpers, then LTX-2.5 setup (your Step 1, unchanged) =====
import base64, gc, json, os, pathlib, shutil, subprocess, sys, time, traceback

# Logs must reach Kaggle's log viewer immediately, even in a background commit (Save & Run All).
os.environ["PYTHONUNBUFFERED"] = "1"
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except Exception:
        pass

PAYLOAD = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
RUN_ID, SCENES, CFG = PAYLOAD["run_id"], PAYLOAD["scenes"], PAYLOAD["config"]
WORK, TMP = pathlib.Path("/kaggle/working"), pathlib.Path("/kaggle/tmp")
for _d in (WORK, TMP):
    _d.mkdir(parents=True, exist_ok=True)

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)

def write_result(status, **extra):
    (WORK / "result.json").write_text(json.dumps({"run_id": RUN_ID, "status": status, **extra}, indent=2))

class guard:
    # Records any failure in result.json (the dashboard shows it), then re-raises so Kaggle ends the run
    # as ERROR and GPU billing stops.
    def __init__(self, name): self.name = name
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if et is not None:
            write_result("error", cell=self.name, error=f"{et.__name__}: {ev}",
                         trace="".join(traceback.format_exception(et, ev, tb))[-4000:])
            if issubclass(et, SystemExit):
                raise RuntimeError(str(ev)) from None
        return False

def run_step(name, b64):
    exec(compile(base64.b64decode(b64).decode("utf-8"), f"<{name}>", "exec"), globals())

def _probe(path, args):
    r = subprocess.run(["ffprobe", "-v", "error", *args, str(path)], capture_output=True, text=True)
    return r.stdout.strip()

def probe_duration(path):
    try:
        return float(_probe(path, ["-show_entries", "format=duration", "-of", "default=nw=1:nk=1"]))
    except ValueError:
        return 0.0

def has_stream(path, kind):          # kind: "v" or "a"
    return bool(_probe(path, ["-select_streams", kind, "-show_entries", "stream=codec_type", "-of", "csv=p=0"]))

def video_size(path):
    w, h = _probe(path, ["-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0"]).split("x")[:2]
    return int(w), int(h)

_IN = pathlib.Path("/kaggle/input")
_mounted = sorted(p.name for p in _IN.iterdir() if p.is_dir()) if _IN.exists() else []
_inp = [p for p in _IN.rglob("*") if p.is_file() and ".cache" not in p.parts] if _IN.exists() else []
print(f"📂 /kaggle/input mounted datasets: {_mounted} | files (excluding .cache): {len(_inp)}", flush=True)
for _p in _inp[:20]:
    print(f"   • {_p} ({_p.stat().st_size / 1e9:.2f} GB)", flush=True)
# NEW: Fail fast if CUDA is not available (prevents the model load hang)
try:
    import torch
    if not torch.cuda.is_available():
        write_result("error", error="CUDA not available - cannot run LTX-2.5 on GPU. "
                                     "This notebook requires Kaggle GPU T4 with accessible CUDA drivers.")
        import sys
        sys.exit(0)
except ImportError:
    pass  # torch may not be installed yet
# Stage 1: FLUX.3 Klein draws the character style sheet + one reference starting frame per scene
write_result("running", progress="FLUX.3 Klein: generating reference start frames")
with guard("flux"):
    run_step("flux_stage", "__FLUX__")
# Gate: without FLUX start frames every shot would be pure text-to-video (faces + location change between shots). Stop BEFORE the 40 GB weight
# copy and the LTX render so no GPU time is wasted.
with guard("flux_gate"):
    _fmp = pathlib.Path("/kaggle/tmp/flux3_frames/frames.json")
    _fmj = json.loads(_fmp.read_text()) if _fmp.exists() else {}
    _have = sum(1 for _v in (_fmj.get("frames") or {}).values() if os.path.exists(_v))
    if CFG.get("require_start_frames", True) and (CFG.get("flux") or {}).get("enabled", True) and _have < len(SCENES):
        raise RuntimeError(f"Only {_have}/{len(SCENES)} FLUX start frames exist, so shots would not match each other. Stopping before the LTX render "
                           f"to save GPU hours. FLUX errors: {json.dumps(_fmj.get('errors') or {})[:900]}")
# Stage 2: LTX-2.5 setup (dependencies pinned AFTER ComfyUI was installed, so LTX gets its exact versions)
write_result("running", progress="setup: installing dependencies and preparing model weights (local dataset copy first)")
with guard("setup"):
    run_step("ltx_step1_setup", "__STEP1__")
"""

# --------------------------------------------------------------------------------------
# FLUX.3 Klein start-frame stage (runs inside CELL 1, before LTX-2.5 setup)
# --------------------------------------------------------------------------------------
# Same ComfyUI engine, weights and workflow as jalo1234/flux-3-klein-unlimited, but headless:
#   1. reuse any pre-generated start frames / FLUX weights attached under /kaggle/input
#   2. otherwise draw the character style-sheet reference and one starting frame per scene
#   3. stop ComfyUI and free the GPU so LTX-2.5 can load on both T4s
FLUX_STAGE = r"""
# ===== AutoDrama | FLUX.3 Klein start-frame stage (workflow from jalo1234/flux-3-klein-unlimited) =====
import re as _re
import random as _random
import socket as _socket
import uuid as _uuid
import urllib.request as _urlreq
import urllib.error as _urlerr
from PIL import Image as _FluxImage, ImageDraw as _FluxDraw

_FC = dict(CFG.get("flux") or {})
_STYLE = PAYLOAD.get("style_sheet") or {}
FRAMES_DIR = pathlib.Path("/kaggle/tmp/flux3_frames")
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_MANIFEST = FRAMES_DIR / "frames.json"
_ASPECT_SIZES = {"16:9": (1344, 768), "9:16": (768, 1344), "1:1": (1024, 1024), "4:3": (1152, 896), "3:4": (896, 1152)}
_FW, _FH = _ASPECT_SIZES.get(str(CFG.get("aspect", "16:9")).split()[0].strip(), (1344, 768))
_MANIFEST = {"enabled": bool(_FC.get("enabled", True)) and bool(SCENES),
             "engine": "FLUX.3 Klein INT8 (ComfyUI workflow from jalo1234/flux-3-klein-unlimited)",
             "frames": {}, "sources": {}, "errors": {}, "character_sheet": None, "width": _FW, "height": _FH}


def _save_manifest():
    FRAMES_MANIFEST.write_text(json.dumps(_MANIFEST, indent=2), encoding="utf-8")


def _flux_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name) or ""
    except Exception:
        return os.environ.get(name, "")


def _with_style(_p):
    _p = (_p or "").strip()
    _vs = (_STYLE.get("visual_style") or "").strip()
    if _vs and _vs.lower()[:40] not in _p.lower():
        _p = (_p.rstrip(" .") + ". " + _vs).strip()
    return _p


def _char_text(_ch):
    if not _ch:
        return ""
    return (f"{_ch.get('name', '')}: {_ch.get('appearance', '')} Wardrobe: {_ch.get('wardrobe', '')}.").strip()


def _scan_input():
    # Look under /kaggle/input (attached datasets + mounted kernel outputs) for ready-made start frames.
    found = {}
    _inp = pathlib.Path("/kaggle/input")
    if not _inp.exists():
        return found
    imgs = sorted(p for p in _inp.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
                  and ".cache" not in p.parts)
    n = len(SCENES)
    for p in imgs:
        _m = _re.search(r"(?:scene|shot|start|frame|img)[_\- ]?0*(\d+)", p.stem.lower())
        if _m:
            idx = int(_m.group(1))
            if 1 <= idx <= n and str(idx) not in found:
                found[str(idx)] = str(p)
    if len(found) < n:
        for d in sorted({p.parent for p in imgs}):
            if any(t in d.name.lower() for t in ("start_frame", "scene_frame", "flux_frame", "storyboard", "scenes")):
                cand = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
                for k, p in enumerate(cand[:n], 1):
                    found.setdefault(str(k), str(p))
    if found:
        print(f"🎨 [flux] reusing {len(found)}/{n} pre-generated frame(s) from /kaggle/input: "
              + ", ".join(f"{k}<-{os.path.basename(v)}" for k, v in sorted(found.items(), key=lambda kv: int(kv[0]))), flush=True)
    return found


def _flux_export():
    # Deliverables for the dashboard: per-scene JPEG start frames, a storyboard sheet and style_sheet.json
    try:
        out_dir = WORK / "start_frames"
        out_dir.mkdir(exist_ok=True)
        thumbs = []
        for key in sorted(_MANIFEST["frames"], key=int):
            try:
                im = _FluxImage.open(_MANIFEST["frames"][key]).convert("RGB")
                im.thumbnail((1280, 1280))
                im.save(out_dir / f"scene_{int(key):02d}.jpg", quality=90)
                thumbs.append((key, im.copy()))
            except Exception:
                pass
        for _rp in sorted(FRAMES_DIR.glob("char_*.png")) + sorted(FRAMES_DIR.glob("loc_*.png")):
            try:
                shutil.copyfile(_rp, out_dir / _rp.name)          # reference sheets + location plates, so you can inspect what FLUX locked
            except Exception:
                pass
        if thumbs:
            _portrait = _FH > _FW
            cols = (min(4, len(thumbs)) if _portrait else (2 if len(thumbs) > 1 else 1))
            cw, ch = (270, 480) if _portrait else (640, 360)
            rows = (len(thumbs) + cols - 1) // cols
            sheet = _FluxImage.new("RGB", (cols * cw, rows * ch), (16, 16, 20))
            draw = _FluxDraw.Draw(sheet)
            for n, (key, im) in enumerate(thumbs):
                im2 = im.copy()
                im2.thumbnail((cw, ch))
                x = (n % cols) * cw + (cw - im2.width) // 2
                y = (n // cols) * ch + (ch - im2.height) // 2
                sheet.paste(im2, (x, y))
                draw.text(((n % cols) * cw + 8, (n // cols) * ch + 6), f"Scene {key}", fill=(255, 255, 255))
            sheet.save(WORK / "storyboard.jpg", quality=88)
        (WORK / "style_sheet.json").write_text(json.dumps({
            "episode_title": _STYLE.get("episode_title", ""),
            "style_sheet": _STYLE,
            "character_sheet": _MANIFEST.get("character_sheet"),
            "frame_prompts": {str(i + 1): (sc.get("image_prompt") or "") for i, sc in enumerate(SCENES)},
            "frames": _MANIFEST["frames"], "sources": _MANIFEST["sources"], "errors": _MANIFEST["errors"],
            "char_refs": _MANIFEST.get("char_refs"), "loc_refs": _MANIFEST.get("loc_refs"), "frame_refs": _MANIFEST.get("frame_refs"),
        }, indent=2), encoding="utf-8")
    except Exception as _e:
        print(f"[flux] could not export storyboard/style_sheet.json: {_e}", flush=True)


def _flux_main():
    if not _MANIFEST["enabled"]:
        print("[flux] FLUX.3 start frames are disabled in config; skipping", flush=True)
        return
    _n = len(SCENES)
    print("=" * 70)
    print(f"🎨 FLUX.3 Klein start-frame stage | {_n} scene(s) | {_FW}x{_FH} | steps {_FC.get('steps', 16)}", flush=True)
    print("   engine: FLUX.3 Klein ComfyUI workflow from jalo1234/flux-3-klein-unlimited, run inside this notebook", flush=True)
    print("=" * 70, flush=True)
    write_result("running", progress="FLUX.3: preparing start frames")

    # 1) frames already attached under /kaggle/input?
    for _k, _src in _scan_input().items():
        _dst = FRAMES_DIR / f"scene_{int(_k):02d}.png"
        try:
            shutil.copyfile(_src, _dst)
            _MANIFEST["frames"][_k] = str(_dst)
            _MANIFEST["sources"][_k] = f"attached: {_src}"
        except Exception as _e:
            _MANIFEST["errors"][_k] = f"copy failed: {_e}"
    _missing = [i for i in range(1, _n + 1) if str(i) not in _MANIFEST["frames"]]
    if not _missing:
        print("✅ [flux] every scene already has a start frame under /kaggle/input; FLUX.3 engine not needed", flush=True)
        return

    # 2) ComfyUI + FLUX.3 Klein weights (same files as the flux-3-klein-unlimited notebook)
    _engine_dir = os.environ.get("FLUX3_ENGINE_DIR") or ("/kaggle/tmp/flux3/ComfyUI" if os.path.isdir("/kaggle") else "/tmp/ComfyUI")
    _models_dir = os.path.join(_engine_dir, "models")
    _input_dir = os.path.join(_engine_dir, "input")
    _out_dir = "/kaggle/tmp/flux3_outputs"
    _engine_log = "/kaggle/tmp/flux3_engine.log"
    os.makedirs(_out_dir, exist_ok=True)
    _t = time.time()
    if not os.path.exists(os.path.join(_engine_dir, "main.py")):
        # Remove a stale/partial engine dir first (git clone refuses to clone into an existing non-empty dir)
        if os.path.isdir(_engine_dir):
            shutil.rmtree(_engine_dir, ignore_errors=True)
        os.makedirs(os.path.dirname(_engine_dir), exist_ok=True)
        print("[flux] cloning ComfyUI...", flush=True)
        _cloned, _last_err = False, ""
        for _attempt in range(1, 4):                      # git clone exited 128 in a previous run (network hiccup): retry, then use the zip
            shutil.rmtree(_engine_dir, ignore_errors=True)
            _r = subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI", _engine_dir], capture_output=True, text=True)
            if _r.returncode == 0 and os.path.exists(os.path.join(_engine_dir, "main.py")):
                _cloned = True
                break
            _last_err = (_r.stderr or "")[-300:]
            print(f"[flux] git clone attempt {_attempt}/3 failed: {_last_err}", flush=True)
            time.sleep(4 * _attempt)
        if not _cloned:
            import zipfile as _zipfile
            for _url in ("https://codeload.github.com/comfyanonymous/ComfyUI/zip/refs/heads/master",
                         "https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.zip"):
                try:
                    print(f"[flux] downloading ComfyUI zip: {_url}", flush=True)
                    _zp = "/kaggle/tmp/ComfyUI-master.zip"
                    _urlreq.urlretrieve(_url, _zp)
                    shutil.rmtree(_engine_dir, ignore_errors=True)
                    with _zipfile.ZipFile(_zp) as _z:
                        _z.extractall(os.path.dirname(_engine_dir))
                    os.rename(os.path.join(os.path.dirname(_engine_dir), "ComfyUI-master"), _engine_dir)
                    _cloned = os.path.exists(os.path.join(_engine_dir, "main.py"))
                    if _cloned:
                        break
                except Exception as _e:
                    _last_err = str(_e)
                    print(f"[flux] zip download failed: {_e}", flush=True)
        if not _cloned:
            raise RuntimeError("Could not fetch ComfyUI (git clone and zip download both failed): " + _last_err)
    for _d in (_models_dir, _input_dir, _out_dir):
        os.makedirs(_d, exist_ok=True)
    print("[flux] installing ComfyUI requirements...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{_engine_dir}/requirements.txt"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "websocket-client", "huggingface_hub", "hf_xet", "pillow"], check=True)
    print(f"[flux] ComfyUI requirements installed ({time.time() - _t:.0f}s)", flush=True)

    import torch as _flux_torch
    if not _flux_torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for FLUX.3")
    print(f"[flux] GPU for FLUX.3: {_flux_torch.cuda.get_device_name(0)}", flush=True)

    from huggingface_hub import hf_hub_download
    _hf_token = _flux_secret("HF_TOKEN")
    _weights_repo = "black-forest-labs/flux-3-image-klein-comfy" if _hf_token else "ml-resources/flux-3-image-klein-comfy"
    _weight_files = [("diffusion_models/flux3-image-klein-int8-convrot.safetensors", 5000),
                     ("text_encoders/qwen3vl_4b_int8_convrot.safetensors", 4000),
                     ("vae/flux2-vae.safetensors", 300)]
    _attached_flux = {}
    _root_in = pathlib.Path("/kaggle/input")
    if _root_in.exists():
        for _p in _root_in.rglob("*"):
            if _p.is_file() and ".cache" not in _p.parts and _p.name in {os.path.basename(rel) for rel, _ in _weight_files}:
                _attached_flux.setdefault(_p.name, str(_p))
    _wsrc = {"reused": 0, "copied": 0, "downloaded": 0}
    for _rel, _min_mb in _weight_files:
        _dest = os.path.join(_models_dir, _rel)
        if os.path.exists(_dest) and os.path.getsize(_dest) / 1024 ** 2 >= _min_mb:
            _wsrc["reused"] += 1
            print(f"[flux] [cached] {_rel}", flush=True)
            continue
        _att = _attached_flux.get(os.path.basename(_rel))
        if _att and os.path.getsize(_att) / 1024 ** 2 >= _min_mb:
            _t = time.time()
            print(f"[flux] copying {_rel} from attached input {_att}...", flush=True)
            _part = _dest + ".part"
            shutil.copyfile(_att, _part)
            if os.path.getsize(_part) != os.path.getsize(_att):
                raise IOError(f"incomplete copy of {_rel}")
            os.replace(_part, _dest)
            _wsrc["copied"] += 1
            print(f"[flux]   copied in {time.time() - _t:.0f}s ({os.path.getsize(_dest) / 1024 ** 2:.0f} MB)", flush=True)
            continue
        print(f"[flux] downloading {_rel} from {_weights_repo}...", flush=True)
        _t = time.time()
        for _attempt in range(1, 4):
            try:
                hf_hub_download(repo_id=_weights_repo, filename=_rel, local_dir=_models_dir, token=_hf_token or None)
                break
            except Exception as _e:
                if _attempt == 3:
                    raise RuntimeError(f"Could not download {_rel} from {_weights_repo}: {_e}")
                print(f"[flux]   retry {_attempt}/3: {str(_e)[:160]}", flush=True)
                time.sleep(5 * _attempt)
        _size_mb = os.path.getsize(_dest) / 1024 ** 2
        if _size_mb < _min_mb:
            os.remove(_dest)
            raise RuntimeError(f"{_rel} is incomplete ({_size_mb:.0f} MB < {_min_mb} MB)")
        _wsrc["downloaded"] += 1
        print(f"[flux]   OK {_size_mb:.0f} MB in {time.time() - _t:.0f}s", flush=True)
    print(f"[flux] FLUX.3 weights ready in {_models_dir} (reused {_wsrc['reused']}, copied {_wsrc['copied']}, downloaded {_wsrc['downloaded']})", flush=True)

    # 3) start ComfyUI on GPU 0 (same flags as the flux-3-klein-unlimited studio)
    import websocket as _websocket
    _UNET = "flux3-image-klein-int8-convrot.safetensors"
    _CLIP = "qwen3vl_4b_int8_convrot.safetensors"
    _VAE = "flux2-vae.safetensors"
    _NODE_TITLES = {"2": "Loading the text encoder", "3": "Loading the VAE", "4": "Encoding the prompt",
                    "7": "Sampling", "8": "Decoding the image", "9": "Saving the image",
                    "17": "Encoding the reference images", "44": "Preparing the canvas",
                    "58": "Encoding the negative prompt", "59": "Loading the FLUX.3 Klein model"}

    def _port_open(port):
        with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as _s:
            return _s.connect_ex(("127.0.0.1", port)) == 0

    _proc = None
    if not _port_open(8188):
        _flog = open(_engine_log, "w")
        _cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--fp16-vae",
                "--preview-method", "auto", "--disable-xformers", "--cuda-device", "0", "--output-directory", _out_dir]
        _env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CUDA_MODULE_LOADING="LAZY")
        _proc = subprocess.Popen(_cmd, cwd=_engine_dir, stdout=_flog, stderr=subprocess.STDOUT, env=_env)
        _t = time.time()
        while time.time() - _t < 300:
            if _proc.poll() is not None:
                break
            try:
                with _urlreq.urlopen("http://127.0.0.1:8188/system_stats", timeout=2) as _r:
                    if _r.status == 200:
                        break
            except Exception:
                time.sleep(1.5)
        if not _port_open(8188):
            _tail = ""
            try:
                _tail = "".join(open(_engine_log, errors="replace").readlines()[-60:])
            except Exception:
                pass
            try:
                _proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"ComfyUI did not start (exit {_proc.poll()}). Log tail:\n{_tail}")
        print(f"[flux] ComfyUI engine ready in {time.time() - _t:.0f}s", flush=True)
    else:
        print("[flux] ComfyUI engine already running on :8188", flush=True)

    try:
        def _build_workflow(mode, prompt, neg, steps, cfg, sampler, scheduler, denoise, seed, width, height, batch, ref_names, megapixels):
            wf = {
                "2": {"inputs": {"clip_name": _CLIP, "type": "flux3", "device": "default"}, "class_type": "CLIPLoader"},
                "3": {"inputs": {"vae_name": _VAE}, "class_type": "VAELoader"},
                "58": {"inputs": {"text": neg or "", "clip": ["2", 0]}, "class_type": "CLIPTextEncode"},
                "59": {"inputs": {"unet_name": _UNET, "weight_dtype": "default"}, "class_type": "UNETLoader"},
                "4": {"inputs": {"text": prompt, "clip": ["2", 0]}, "class_type": "CLIPTextEncode"},
                "8": {"inputs": {"samples": ["7", 0], "vae": ["3", 0]}, "class_type": "VAEDecode"},
                "9": {"inputs": {"filename_prefix": f"flux3_{mode}", "images": ["8", 0]}, "class_type": "SaveImage"},
            }
            sampler_inputs = {"seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler,
                              "denoise": denoise, "model": ["59", 0]}
            if mode == "t2i":
                wf["44"] = {"inputs": {"width": width, "height": height, "batch_size": batch}, "class_type": "EmptyFlux2LatentImage"}
                wf["7"] = {"inputs": {**sampler_inputs, "positive": ["4", 0], "negative": ["58", 0], "latent_image": ["44", 0]},
                           "class_type": "KSampler"}
            else:
                ref_inputs = {"resolution": "resize", "resolution.megapixels": megapixels,
                              "positive": ["4", 0], "negative": ["58", 0], "vae": ["3", 0]}
                for idx, name in enumerate(ref_names):
                    wf[f"54_{idx}"] = {"inputs": {"image": name}, "class_type": "LoadImage"}
                    ref_inputs[f"images.image{idx}"] = [f"54_{idx}", 0]
                wf["17"] = {"inputs": ref_inputs, "class_type": "ReferenceMultiLatent"}
                wf["7"] = {"inputs": {**sampler_inputs, "positive": ["17", 0], "negative": ["17", 1], "latent_image": ["17", 2]},
                           "class_type": "KSampler"}
            return wf

        def _run_workflow(wf, steps):
            client_id = str(_uuid.uuid4())
            ws = _websocket.WebSocket()
            ws.settimeout(900)
            ws.connect(f"ws://127.0.0.1:8188/ws?clientId={client_id}")
            req = _urlreq.Request("http://127.0.0.1:8188/prompt",
                                  data=json.dumps({"prompt": wf, "client_id": client_id}).encode("utf-8"),
                                  headers={"Content-Type": "application/json"})
            try:
                with _urlreq.urlopen(req, timeout=30) as resp:
                    prompt_id = json.loads(resp.read().decode("utf-8"))["prompt_id"]
            except _urlerr.HTTPError as e:
                ws.close()
                raise RuntimeError("ComfyUI rejected the request: " + e.read().decode("utf-8", "replace")[:800])
            found = []
            last_node = None
            try:
                while True:
                    msg = ws.recv()
                    if not isinstance(msg, str):
                        continue
                    ev = json.loads(msg)
                    kind, data = ev.get("type"), ev.get("data", {})
                    if data.get("prompt_id") not in (None, prompt_id):
                        continue
                    if kind == "executing":
                        if data.get("node") is None:
                            break
                        node = str(data["node"])
                        if node != last_node:
                            last_node = node
                            title = _NODE_TITLES.get(node)
                            if title:
                                print(f"[flux]   · {title}", flush=True)
                    elif kind == "progress":
                        value, total = data.get("value", 0), max(1, data.get("max", steps))
                        if value in (1, total) or value % 4 == 0:
                            print(f"[flux]   sampling {value}/{total}", flush=True)
                    elif kind == "executed":
                        found += data.get("output", {}).get("images", []) or []
                    elif kind == "execution_error":
                        raise RuntimeError(data.get("exception_message") or str(data))
            finally:
                ws.close()
            if not found:
                for _ in range(10):
                    try:
                        with _urlreq.urlopen(f"http://127.0.0.1:8188/history/{prompt_id}", timeout=3) as resp:
                            hist = json.loads(resp.read().decode("utf-8"))
                        for out in hist.get(prompt_id, {}).get("outputs", {}).values():
                            found += out.get("images", []) or []
                        if found:
                            break
                    except Exception:
                        pass
                    time.sleep(0.3)
            paths = [os.path.join(_out_dir, f.get("subfolder", ""), f["filename"]) for f in found if f.get("type", "output") == "output"]
            if not paths:
                raise RuntimeError("ComfyUI finished but produced no image")
            return paths

        def _flux_image(mode, label, prompt, ref_paths, seed, steps, cfg, neg, sampler, scheduler, megapixels, size=None):
            ref_names = []
            for rp in ref_paths or []:
                name = f"autodrama_{_uuid.uuid4().hex[:8]}.png"
                _FluxImage.open(rp).convert("RGB").save(os.path.join(_input_dir, name))
                ref_names.append(name)
            wf = _build_workflow(mode, prompt, neg, int(steps), float(cfg), sampler, scheduler, 1.0, int(seed),
                                 (size or (_FW, _FH))[0], (size or (_FW, _FH))[1], 1, ref_names, float(megapixels))
            t0 = time.time()
            print(f"[flux] {label}: {mode}, {steps} steps, seed {seed} ...", flush=True)
            paths = _run_workflow(wf, int(steps))
            print(f"[flux] {label}: done in {time.time() - t0:.1f}s", flush=True)
            return paths[0]

        _steps = int(_FC.get("steps", 16))
        _cfg = float(_FC.get("cfg", 1.0))
        _sampler = str(_FC.get("sampler", "euler"))
        _scheduler = str(_FC.get("scheduler", "simple"))
        _megapixels = float(_FC.get("megapixels", 1.0))
        _neg = str(_FC.get("negative_prompt") or _STYLE.get("negative_prompt") or "").strip()
        _base_seed = int(_FC.get("seed", CFG.get("seed", -1)))

        def _seed_for(i):
            return _random.randint(1, 2147483647) if _base_seed < 0 else _base_seed + i * 101

        _chars = _STYLE.get("characters") or []
        _locs = _STYLE.get("locations") or []
        _char_by = {c.get("name"): c for c in _chars if c.get("name")}
        _loc_by = {l.get("name"): l for l in _locs if l.get("name")}
        _main_char = _chars[0] if _chars else None
        _MANIFEST["char_refs"], _MANIFEST["loc_refs"], _MANIFEST["frame_refs"] = {}, {}, {}
        _uploaded_ref = None
        if PAYLOAD.get("character_image_b64"):
            _up = pathlib.Path("/kaggle/tmp/character_ref.jpg")
            _up.write_bytes(base64.b64decode(PAYLOAD["character_image_b64"]))
            _uploaded_ref = str(_up)

        def _slug(x):
            return _re.sub(r"[^a-z0-9]+", "_", str(x).lower()).strip("_") or "x"

        _SHEET_SIZE = _ASPECT_SIZES["16:9"]          # reference sheets are always landscape: full body left, face portrait right

        # 4a) one reference sheet per NAMED character that appears in a shot (+ a cropped face for the face-match gate)
        _used_names = []
        for _sc in SCENES:
            for _nm in (_sc.get("characters_in_frame") or []):
                if _nm in _char_by and _nm not in _used_names:
                    _used_names.append(_nm)
        if not _used_names:
            _used_names = [c.get("name") for c in _chars if c.get("name")][:2]
        if _FC.get("use_reference", True):
            for _ci, _name in enumerate(_used_names[:4]):
                _ch = _char_by.get(_name) or {}
                write_result("running", progress=f"FLUX.3: character sheet {_ci + 1}/{len(_used_names)} ({_name})")
                _dest = FRAMES_DIR / f"char_{_slug(_name)}.png"
                try:
                    if _uploaded_ref and _ci == 0:
                        shutil.copyfile(_uploaded_ref, _dest)
                        print(f"[flux] using the uploaded reference image for {_name}", flush=True)
                    else:
                        _sp = (_ch.get("sheet_prompt") or "").strip() or (
                            "Cinematic character reference sheet of " + _char_text(_ch) + ". Clean neutral studio backdrop, full-body view on the left "
                            "and a large close-up face portrait on the right, consistent face, hair and wardrobe, no text, no labels, no watermark.")
                        _sp = _sp + " Face portrait on the right half, large, sharp, front-facing, even light. Same person in both views."
                        _out = _flux_image("t2i", f"character sheet: {_name}", _with_style(_sp), None, _seed_for(900 + _ci),
                                           _steps, _cfg, _neg, _sampler, _scheduler, _megapixels, size=_SHEET_SIZE)
                        shutil.copyfile(_out, _dest)
                    _im = _FluxImage.open(_dest).convert("RGB")
                    _w, _h = _im.size
                    _face = FRAMES_DIR / f"char_{_slug(_name)}_face.png"
                    _im.crop((int(_w * 0.52), 0, _w, _h)).save(_face)
                    _MANIFEST["char_refs"][_name] = {"sheet": str(_dest), "face": str(_face)}
                    if _ci == 0:
                        _MANIFEST["character_sheet"] = str(_dest)
                except Exception as _e:
                    print(f"[flux] character sheet for {_name} failed ({_e}); that character will have no reference image", flush=True)
                    _MANIFEST["errors"][f"character_sheet:{_name}"] = f"{type(_e).__name__}: {_e}"
                _save_manifest()

        # 4b) one EMPTY plate per location: every shot in that place is built from it, so the room never changes between shots
        _used_locs = []
        for _sc in SCENES:
            if _sc.get("location") and _sc["location"] not in _used_locs:
                _used_locs.append(_sc["location"])
        if _FC.get("use_reference", True):
            for _li, _lname in enumerate(_used_locs[:3]):
                _lo = _loc_by.get(_lname) or {}
                _desc = (_lo.get("description") or "").strip()
                _pp = (_lo.get("plate_prompt") or "").strip() or ("Empty cinematic establishing shot with nobody in it: " + (_desc or _lname))
                _pp = _pp + (" " + _desc if _desc and _desc[:40].lower() not in _pp.lower() else "") + " Nobody in the frame, no people, no text."
                write_result("running", progress=f"FLUX.3: location plate {_li + 1}/{len(_used_locs)} ({_lname})")
                try:
                    _out = _flux_image("t2i", f"location plate: {_lname}", _with_style(_pp), None, _seed_for(800 + _li),
                                       _steps, _cfg, _neg, _sampler, _scheduler, _megapixels)
                    _dest = FRAMES_DIR / f"loc_{_slug(_lname)}.png"
                    shutil.copyfile(_out, _dest)
                    _MANIFEST["loc_refs"][_lname] = str(_dest)
                except Exception as _e:
                    print(f"[flux] location plate for {_lname} failed ({_e})", flush=True)
                    _MANIFEST["errors"][f"location:{_lname}"] = f"{type(_e).__name__}: {_e}"
                _save_manifest()

        # 5) one start frame per shot, edited from [character sheets in frame] + [location plate]
        for _i, _sc in enumerate(SCENES):
            _key = str(_i + 1)
            if int(_key) not in _missing:
                continue
            write_result("running", progress=f"FLUX.3: drawing start frame {_i + 1}/{_n}")
            _in_frame = [n for n in (_sc.get("characters_in_frame") or []) if n in _char_by]
            _prompt = (_sc.get("image_prompt") or "").strip()
            if not _prompt:
                _prompt = "Cinematic film still, opening frame of the shot: " + (_sc.get("visual_prompt") or "").strip()
            for _nm in _in_frame:
                _prompt += " " + _char_text(_char_by[_nm])
            _extras = (_sc.get("background_extras") or "").strip()
            _prompt += (" Also in the frame: " + _extras + ".") if _extras else " Nobody else is in the frame."
            _prompt += " Single cinematic film still, no text, no captions, no watermark, no split panels."
            _ref_list, _legend = [], []
            for _nm in _in_frame[:2]:
                _cr = _MANIFEST["char_refs"].get(_nm)
                if _cr:
                    _legend.append(f"<ref_image_{len(_ref_list)}> is the character reference sheet of {_nm}: keep {_nm}'s face, hair, age and clothes exactly as shown there.")
                    _ref_list.append(_cr["sheet"])
            _lp = _MANIFEST["loc_refs"].get(_sc.get("location"))
            if _lp:
                _legend.append(f"<ref_image_{len(_ref_list)}> is the empty location plate: keep this exact place, materials, colours, light and time of day.")
                _ref_list.append(_lp)
            _dest = FRAMES_DIR / f"scene_{int(_key):02d}.png"
            _seed = _seed_for(_i)
            _ok = False
            for _cut in range(len(_ref_list), 0, -1):          # full references first; fewer if the GPU runs out of memory
                _use = _ref_list[:_cut]
                _leg = " ".join(_legend[:_cut])
                try:
                    _mp = _megapixels if len(_use) <= 2 else min(_megapixels, 0.7)
                    _out = _flux_image("edit", f"scene {_key}/{_n} start frame ({len(_use)} refs)", _with_style(
                        "Create a cinematic film still that is the exact opening frame of this movie shot. " + _leg + " " + _prompt),
                        _use, _seed, _steps, _cfg, _neg, _sampler, _scheduler, _mp)
                    shutil.copyfile(_out, _dest)
                    _MANIFEST["frames"][_key] = str(_dest)
                    _MANIFEST["sources"][_key] = f"FLUX.3 Klein reference edit ({len(_use)} refs)"
                    _MANIFEST["frame_refs"][_key] = _use
                    _ok = True
                    break
                except Exception as _e:
                    print(f"[flux] scene {_key}: {len(_use)}-reference edit failed ({_e}); trying fewer references", flush=True)
                    _MANIFEST["errors"][_key] = f"edit({len(_use)} refs): {type(_e).__name__}: {str(_e)[:200]}"
            if not _ok:
                try:
                    _out = _flux_image("t2i", f"scene {_key}/{_n} start frame (t2i)", _with_style(_prompt), None, _seed,
                                       _steps, _cfg, _neg, _sampler, _scheduler, _megapixels)
                    shutil.copyfile(_out, _dest)
                    _MANIFEST["frames"][_key] = str(_dest)
                    _MANIFEST["sources"][_key] = "FLUX.3 Klein text-to-image (no references)"
                    _ok = True
                except Exception as _e:
                    _MANIFEST["errors"][_key] = f"{_MANIFEST['errors'].get(_key, '')} | t2i: {type(_e).__name__}: {_e}".strip(" |")
                    print(f"[flux] scene {_key}: FAILED: {_e}", flush=True)
            _save_manifest()
            if _ok:
                print(f"✅ [flux] scene {_key}/{_n} start frame: {_dest}", flush=True)
    finally:
        if _proc is not None:
            try:
                _proc.terminate()
                _proc.wait(timeout=30)
            except Exception:
                try:
                    _proc.kill()
                except Exception:
                    pass
            print("[flux] ComfyUI engine stopped; GPU memory is free for LTX-2.5", flush=True)
        gc.collect()
        try:
            _flux_torch.cuda.empty_cache()
        except Exception:
            pass


try:
    _flux_main()
except Exception as _flux_exc:
    traceback.print_exc()
    _MANIFEST["errors"]["stage"] = f"{type(_flux_exc).__name__}: {_flux_exc}"
    print(f"⚠️ [flux] stage failed: {_flux_exc} (LTX-2.5 will continue without FLUX start frames)", flush=True)
finally:
    _save_manifest()
    _flux_export()
    _n_frames = len(_MANIFEST.get("frames") or {})
    print(f"🎨 FLUX.3 stage finished: {_n_frames}/{len(SCENES)} start frame(s)"
          + (f" | errors: {list(_MANIFEST['errors'].keys())}" if _MANIFEST.get("errors") else ""), flush=True)
"""

# --------------------------------------------------------------------------------------
# CELL 2  (Step 2 engine, batch mode)
# --------------------------------------------------------------------------------------
CELL2 = r"""
# ===== AutoDrama | CELL 2: LTX-2.5 engine in batch mode (your Step 2, Gradio UI replaced by a scene loop) =====
import os, sys
os.environ["PYTHONUNBUFFERED"] = "1"
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except Exception:
        pass

with guard("generate"):
    write_result("running", progress="generating scenes with LTX-2.5 (video + audio)")
    (TMP / "batch_input.json").write_text(json.dumps({"scenes": SCENES, "config": CFG, "style_sheet": PAYLOAD.get("style_sheet") or {}}))

    # Quality gates (best-of-N ranking): each runs in its OWN process with its own --target site dir so the LTX environment is never touched.
    (TMP / "gate.py").write_bytes(base64.b64decode("__GATE__"))
    _gate_ok = {"speech": False, "face": False}

    def _setup_gate(kind, target, pip_args):
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(target)] + pip_args,
                               capture_output=True, text=True, timeout=1200)
            if r.returncode != 0:
                print(f"[gate:{kind}] install failed: {(r.stderr or '')[-300:]}", flush=True)
                return False
            env = dict(os.environ, PYTHONPATH=str(target) + os.pathsep + os.environ.get("PYTHONPATH", ""), CUDA_VISIBLE_DEVICES="")
            extra = [CFG.get("whisper_model", "small")] if kind == "speech" else []
            t = subprocess.run([sys.executable, str(TMP / "gate.py"), "selftest", kind] + extra, capture_output=True, text=True, env=env, timeout=1500)
            ok = 'GATE_JSON:{"ok": true}' in (t.stdout or "")
            if not ok:
                print(f"[gate:{kind}] self-test failed: {((t.stdout or '') + (t.stderr or ''))[-400:]}", flush=True)
            return ok
        except Exception as e:
            print(f"[gate:{kind}] setup error: {e}", flush=True)
            return False

    if int(CFG.get("candidates", 1)) >= 1:
        if CFG.get("speech_gate", True) and any(sc.get("dialogue") for sc in SCENES):
            _gate_ok["speech"] = _setup_gate("speech", TMP / "gate_fw", ["faster-whisper"])
        if CFG.get("face_gate", True):
            _gate_ok["face"] = _setup_gate("face", TMP / "gate_fn", ["--no-deps", "facenet-pytorch"])
    (TMP / "gate_ok.json").write_text(json.dumps(_gate_ok))
    print(f"Quality gates ready: {_gate_ok}", flush=True)
    if PAYLOAD.get("character_image_b64"):
        (TMP / "character_ref.jpg").write_bytes(base64.b64decode(PAYLOAD["character_image_b64"]))
    (WORK / "batch_result.json").unlink(missing_ok=True)

    run_step("ltx_step2_engine", "__STEP2__")

    if "rc" not in globals() or rc != 0:
        raise RuntimeError("The LTX engine stopped before finishing all scenes (see the log above).")
    if not (WORK / "batch_result.json").exists():
        raise RuntimeError("The LTX engine exited without writing batch_result.json.")
    print("\nAll scenes rendered:", [c["path"] for c in json.loads((WORK / "batch_result.json").read_text())["clips"]], flush=True)
"""

# Replaces the Gradio UI section inside the engine script (runs after the model is loaded).
BATCH_DRIVER = r"""# ==== AutoDrama batch driver: replaces the Gradio UI. Renders every scene (video + audio), chaining last frames ====
import json as _json

# NEW: Verify CUDA is available before any scene generation (prevents model load hang)
try:
    import torch
    if not torch.cuda.is_available():
        write_result("error", error="CUDA not available during batch render. "
                                     "The GPU drivers may not be accessible in this Kaggle container. "
                                     "Stopping to prevent GPU billing.")
        import sys
        sys.exit(0)
except ImportError:
    pass

BATCH = _json.load(open("/kaggle/tmp/batch_input.json"))
SCENES, CFG = BATCH["scenes"], BATCH["config"]
# Finished clips and the batch manifest live in /kaggle/working (not /kaggle/tmp): Kaggle saves /kaggle/working even when
# a commit times out or is cancelled, so completed scenes are never lost. /kaggle/tmp is wiped when the container ends.
OUTPUT_DIR = "/kaggle/working/clips"
os.makedirs(OUTPUT_DIR, exist_ok=True)
REF_PATH, LAST_FRAME = "/kaggle/tmp/character_ref.jpg", "/kaggle/tmp/last_frame.png"
BATCH_RESULT = "/kaggle/working/batch_result.json"
DUR_LABELS = {2: "2 s (49 frames)", 3: "3 s (73 frames)", 5: "5 s (121 frames)", 8: "8 s (193 frames)", 10: "10 s (241 frames)"}


def dur_label(sec):
    return DUR_LABELS[min(DUR_LABELS, key=lambda k: abs(k - float(sec or 5)))]


def _ffprobe(path, args):
    r = subprocess.run(["ffprobe", "-v", "error", *args, str(path)], capture_output=True, text=True)
    return r.stdout.strip()


def probe_duration(path):
    try:
        return float(_ffprobe(path, ["-show_entries", "format=duration", "-of", "default=nw=1:nk=1"]))
    except ValueError:
        return 0.0


def has_stream(path, kind):
    return bool(_ffprobe(path, ["-select_streams", kind, "-show_entries", "stream=codec_type", "-of", "csv=p=0"]))


def verify_clip(path):
    # exists, > 100 KB, duration > 0, and it really has BOTH a video and an audio stream
    ok = bool(path) and os.path.exists(path) and os.path.getsize(path) > 100 * 1024 and probe_duration(path) > 0
    return ok and has_stream(path, "v") and has_stream(path, "a")


BATCH_STYLE = BATCH.get("style_sheet") or {}
CHARS = {c.get("name"): c for c in (BATCH_STYLE.get("characters") or []) if c.get("name")}
LOCS = {l.get("name"): l for l in (BATCH_STYLE.get("locations") or []) if l.get("name")}
SHOT_WORDS = {"close": "close-up", "medium": "medium shot", "two-shot": "two-shot", "reaction": "reaction close-up",
              "ots": "over-the-shoulder shot", "insert": "insert detail shot", "wide": "wide shot"}
FACE_SHOTS = ("close", "medium", "two-shot", "reaction", "ots")


def _tag(name):
    c = CHARS.get(name) or {}
    return (c.get("short_visual_tag") or "").strip() or name


def build_prompt(sc):
    # LTX-2.5 makes the soundtrack from the prompt. It does NOT know names, so every person is introduced by how they LOOK and the
    # speaker is always described visually ("the silver-haired man in the grey suit speaks"), never only by name.
    parts = []
    lo = LOCS.get(sc.get("location")) or {}
    if (lo.get("description") or "").strip():
        parts.append(lo["description"].strip().rstrip(".") + ".")
    st = SHOT_WORDS.get(sc.get("shot_type"), "")
    cam = (sc.get("camera") or "").strip().rstrip(".")
    if st or cam:
        parts.append("Shot: " + "; camera: ".join(x for x in (st, cam) if x) + ".")
    names = [n for n in (sc.get("characters_in_frame") or []) if n in CHARS]
    if names:
        who = []
        for n in names:
            c = CHARS[n]
            sig = (c.get("signature_features") or "").strip().rstrip(".")
            who.append(_tag(n)[:1].upper() + _tag(n)[1:] + " (" + n + "): " + (c.get("appearance") or "").strip().rstrip(".") + ", wearing "
                       + (c.get("wardrobe") or "").strip().rstrip(".") + "." + ((" Distinctive: " + sig + ".") if sig else ""))
        parts.append("On screen: " + " ".join(who))
    elif CFG.get("character_description"):
        parts.append(CFG["character_description"])
    extras = (sc.get("background_extras") or "").strip()
    parts.append(("Also visible: " + extras + ".") if extras else "No other people appear in the frame.")
    parts.append((sc.get("visual_prompt") or "").strip())
    dl = sc.get("dialogue") or []
    for d in dl:
        c = CHARS.get(d["speaker"]) or {}
        voice = (c.get("voice") or "a clear voice").strip().rstrip(".")
        who = _tag(d["speaker"])
        parts.append("The " + who + " speaks on camera in " + voice + ", lips moving in sync with the words, and says: \"" + d["line"].strip() + "\"")
    if dl:
        parts.append("Only the person speaking talks; everyone else stays silent.")
    cues = ", ".join(sc.get("sound_cues") or [])
    if cues:
        parts.append("Sound: " + cues + ".")
    parts.append("No on-screen text, no subtitles, no logos.")
    if CFG.get("style"):
        parts.append(CFG["style"])
    return " ".join(p.strip() for p in parts if p and p.strip())


def free_vram():
    gc.collect()
    for dev in range(torch.cuda.device_count()):
        with torch.cuda.device(dev):
            torch.cuda.empty_cache()


def generate_in_thread(*args):
    # same pattern as the UI's job worker: CUDA device and grad mode are per thread
    box = {}

    def work():
        try:
            torch.cuda.set_device(MAIN_DEV)
            box["r"] = generate_video(*args)
        except BaseException as e:
            box["r"] = (None, "Error: " + str(e))

    t = threading.Thread(target=work)
    t.start()
    t.join()
    return box["r"]


def extract_last_frame(clip):
    if os.path.exists(LAST_FRAME):
        os.remove(LAST_FRAME)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.05", "-i", clip, "-update", "1", "-q:v", "2", LAST_FRAME])
    return os.path.exists(LAST_FRAME) and os.path.getsize(LAST_FRAME) > 0


def save_batch_result(ok, clips):
    tmp = BATCH_RESULT + ".tmp"
    with open(tmp, "w") as f:
        _json.dump({"ok": ok, "clips": clips}, f)
    os.replace(tmp, BATCH_RESULT)

# Reference starting frames drawn by the FLUX.3 Klein stage (cell 1). Each scene starts from its own frame;
# scenes without one fall back to last-frame chaining / character reference / text-to-video.
START_FRAMES = {}
_frames_manifest = "/kaggle/tmp/flux3_frames/frames.json"
try:
    if os.path.exists(_frames_manifest):
        _fm = _json.load(open(_frames_manifest))
        START_FRAMES = {int(k): v for k, v in (_fm.get("frames") or {}).items() if os.path.exists(v)}
except Exception as _e:
    print("[warn] could not read the FLUX.3 frames manifest:", _e, flush=True)
print(f"🎨 FLUX.3 start frames available for {len(START_FRAMES)}/{len(SCENES)} scene(s)", flush=True)

# ---- quality gates (run in separate processes; see /kaggle/tmp/gate.py) ----
import subprocess as _sp, tempfile as _tf
GATE_OK = {}
try:
    GATE_OK = _json.load(open("/kaggle/tmp/gate_ok.json"))
except Exception:
    pass
FACE_REFS = {}
try:
    for _n, _r in ((_fm.get("char_refs") or {}) if "_fm" in globals() else {}).items():
        if os.path.exists(_r.get("face", "")):
            FACE_REFS[_n] = [_r["face"]]
except Exception:
    pass


def run_gate(kind, args, site, timeout=600):
    env = dict(os.environ, PYTHONPATH=site + os.pathsep + os.environ.get("PYTHONPATH", ""), CUDA_VISIBLE_DEVICES="")
    try:
        r = _sp.run([sys.executable, "/kaggle/tmp/gate.py", kind] + [str(a) for a in args], capture_output=True, text=True, env=env, timeout=timeout)
    except Exception as e:
        return {"error": str(e)}
    for line in reversed((r.stdout or "").splitlines()):
        if line.startswith("GATE_JSON:"):
            return _json.loads(line[len("GATE_JSON:"):])
    return {"error": (r.stderr or "no output")[-300:]}


def score_clip(path, sc, i):
    res = {"face": None, "speech": None, "speech_end": None, "heard": "", "extra_faces": False, "passed": True, "notes": []}
    lines = [d["line"] for d in (sc.get("dialogue") or []) if d.get("line")]
    if lines and GATE_OK.get("speech") and CFG.get("speech_gate", True):
        r = run_gate("speech", [path, _json.dumps(lines), CFG.get("whisper_model", "small")], "/kaggle/tmp/gate_fw")
        if "error" in r:
            res["notes"].append("speech gate error: " + r["error"][:120])
        else:
            res["speech"], res["speech_end"], res["heard"] = bool(r.get("ok")), r.get("speech_end"), r.get("heard", "")
            if not res["speech"]:
                res["passed"] = False
                res["notes"].append("scripted line not heard (heard: " + repr(res["heard"][:60]) + ")")
    names = [n for n in (sc.get("characters_in_frame") or []) if n in FACE_REFS]
    if names and sc.get("shot_type") in FACE_SHOTS and GATE_OK.get("face") and CFG.get("face_gate", True):
        payload = {"expected": names, "refs": {n: FACE_REFS[n] for n in names}, "start_frame": START_FRAMES.get(i + 1, ""),
                   "upto": float(sc.get("use_sec") or 4), "allowed_faces": len(names) + (1 if (sc.get("background_extras") or "").strip() else 0)}
        pj = _tf.mktemp(suffix=".json")
        _json.dump(payload, open(pj, "w"))
        r = run_gate("face", [path, pj], "/kaggle/tmp/gate_fn")
        if "error" in r:
            res["notes"].append("face gate error: " + r["error"][:120])
        else:
            res["face"], res["extra_faces"] = r.get("mean"), bool(r.get("extra_faces"))
            if res["face"] is not None and res["face"] < float(CFG.get("face_threshold", 0.45)):
                res["passed"] = False
                res["notes"].append("face match %.2f < %.2f %s" % (res["face"], float(CFG.get("face_threshold", 0.45)), r.get("scores")))
            if res["extra_faces"]:
                res["passed"] = False
                res["notes"].append("an unexpected extra face appears")
    res["rank"] = (res["face"] if res["face"] is not None else 0.4) + (0.6 if res["speech"] else 0.0 if res["speech"] is False else 0.3) - (0.2 if res["extra_faces"] else 0.0)
    return res


def run_batch():
    ref_img = Image.open(REF_PATH).convert("RGB") if os.path.exists(REF_PATH) else None
    have_last, clips = False, []
    n = len(SCENES)
    n_cand = max(1, int(CFG.get("candidates", 1)))
    print("Quality gates: speech=%s face=%s | best of %d per shot" % (GATE_OK.get("speech"), GATE_OK.get("face"), n_cand), flush=True)
    for i, sc in enumerate(SCENES):
        continues = i > 0 and sc.get("continues_from_previous", True) and have_last
        flux_frame = START_FRAMES.get(i + 1)
        if flux_frame:
            start, start_name = Image.open(flux_frame).convert("RGB"), "FLUX.3 start frame"
        elif continues:
            start, start_name = Image.open(LAST_FRAME).convert("RGB"), "last frame of the previous scene"
        elif ref_img is not None and (i == 0 or CFG.get("hard_cut_start") == "reference"):
            start, start_name = ref_img, "character reference"
        else:
            start, start_name = None, "text only"
        prompt = build_prompt(sc)
        print("\n" + "#" * 70 + "\n# Scene " + str(i + 1) + "/" + str(n) + " | " + str(sc.get("story_function")) + " | start: " + start_name + "\n" + "#" * 70, flush=True)
        print("PROMPT:", prompt[:700], flush=True)

        best, good, status = None, 0, ""
        for attempt in range(1, n_cand + 2):               # n_cand verified candidates, one spare attempt for a failed render
            seed = -1 if int(CFG["seed"]) < 0 else int(CFG["seed"]) + i * 101 + (attempt - 1) * 17
            path, status = generate_in_thread(prompt, start, None, dur_label(sc.get("duration_sec", 5)),
                                              CFG["resolution"], CFG["aspect"], int(CFG["steps"]), seed)
            if not verify_clip(path):
                print("[verify] scene " + str(i + 1) + " attempt " + str(attempt) + " failed: " + str(status), flush=True)
                free_vram()
                continue
            good += 1
            keep = os.path.join(OUTPUT_DIR, "cand_%02d_%d.mp4" % (i + 1, attempt))
            os.replace(path, keep)
            res = score_clip(keep, sc, i)
            print("[gate] scene %d candidate %d: face=%s speech=%s extra_faces=%s rank=%.2f passed=%s %s" % (
                i + 1, attempt, res["face"], res["speech"], res["extra_faces"], res["rank"], res["passed"], "; ".join(res["notes"])), flush=True)
            if best is None or res["rank"] > best[0]:
                if best is not None:
                    try:
                        os.remove(best[1])
                    except OSError:
                        pass
                best = (res["rank"], keep, res)
            else:
                try:
                    os.remove(keep)
                except OSError:
                    pass
            free_vram()
            if res["passed"] or good >= n_cand:
                break
        if best is None:
            raise RuntimeError("Scene " + str(i + 1) + " failed verification after retries: " + str(status))
        res = best[2]
        target = os.path.join(OUTPUT_DIR, "scene_%02d.mp4" % (i + 1))
        os.replace(best[1], target)
        have_last = extract_last_frame(target)
        dur = probe_duration(target)
        use = float(sc.get("use_sec") or dur)
        if CFG.get("trim_to_speech", True):
            if res.get("speech_end"):
                use = max(2.5, float(res["speech_end"]) + 0.9)
        else:
            use = dur
        use = round(min(use, dur), 2)
        clips.append({"scene": i + 1, "path": target, "duration": dur, "use_sec": use, "face": res["face"], "speech_ok": res["speech"],
                      "passed": res["passed"], "heard": res.get("heard", ""), "speech_end": res.get("speech_end"), "notes": res["notes"]})
        save_batch_result(False, clips)
        print("[ok] scene " + str(i + 1) + ": " + target + " (" + str(round(dur, 1)) + " s, keep " + str(use) + " s, video + audio)", flush=True)

    save_batch_result(True, clips)


_models_dir = os.environ.get("LTX25_MODELS_DIR", "/kaggle/tmp/ltx25_models")
print(f"📦 Weights loaded locally from {_models_dir} (real files, not symlinks): "
      f"transformer {os.path.getsize(TRANSFORMER_FILE) / 1e9:.2f} GB, Gemma-4 {os.path.getsize(GEMMA_FILE) / 1e9:.2f} GB", flush=True)

try:
    run_batch()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)      # release both GPUs immediately; the notebook continues with the stitching cell
"""

# --------------------------------------------------------------------------------------
# CELL 3  (stitching and post-processing)
# --------------------------------------------------------------------------------------
CELL3 = r"""
# ===== AutoDrama | CELL 3: trim, punch-in, stitch, viral captions + overlays, music bed, final encode, thumbnail =====
import os, sys
os.environ["PYTHONUNBUFFERED"] = "1"
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except Exception:
        pass

with guard("stitch"):
    write_result("running", progress="stitching the episode")
    import difflib, re

    batch = json.loads((WORK / "batch_result.json").read_text())
    clips = sorted(batch["clips"], key=lambda c: c["scene"])
    if not clips:
        raise RuntimeError("No clips to stitch")
    FINAL, ASS, SRT = WORK / "final_episode.mp4", TMP / "captions.ass", WORK / "captions.srt"

    # 1) verify every clip (video AND audio) ---------------------------------------------------
    for c in clips:
        p = pathlib.Path(c["path"])
        if not (p.exists() and p.stat().st_size > 100 * 1024 and probe_duration(p) > 0 and has_stream(p, "v") and has_stream(p, "a")):
            raise RuntimeError(f"Clip {p.name} is missing or has no video/audio stream")

    # 2) normalise: same size, 24 fps, 48 kHz stereo, loudness-matched; trim each clip to the action; slow push-in on key shots
    W, H = video_size(clips[0]["path"])
    W, H = W - W % 2, H - H % 2
    PORTRAIT = H > W
    NORM = TMP / "norm"
    NORM.mkdir(exist_ok=True)
    norm = []
    for c in clips:
        src = pathlib.Path(c["path"])
        sc = SCENES[c["scene"] - 1]
        out = NORM / src.name
        full = probe_duration(src)
        use = min(float(c.get("use_sec") or full), full) if CFG.get("trim_to_speech", True) else full
        use = max(use, min(1.5, full))
        vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24"
        if CFG.get("punch_zoom", True) and sc.get("story_function") in ("hook", "reversal", "payoff"):
            step_z = 0.09 / max(1.0, use * 24)
            vf += (f",scale={2 * W}:{2 * H},zoompan=z='min(1+{step_z:.6f}*on,1.09)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                   f":d=1:s={W}x{H}:fps=24")
        vf += ",format=yuv420p"
        af = ("loudnorm=I=-16:TP=-1.5:LRA=11," if CFG["loudnorm"] else "") + "aresample=48000" + f",afade=t=out:st={max(use - 0.12, 0):.2f}:d=0.12"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-t", f"{use:.2f}", "-vf", vf, "-af", af, "-ac", "2",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-c:a", "aac", "-b:a", "192k", str(out)], check=True)
        norm.append({"scene": c["scene"], "path": out, "dur": probe_duration(out), "full": full})
    print(f"Normalised {len(norm)} clips to {W}x{H} ({'portrait' if PORTRAIT else 'landscape'}); kept {sum(n['dur'] for n in norm):.1f}s of {sum(n['full'] for n in norm):.1f}s", flush=True)

    # 3) timeline (crossfades overlap neighbouring clips) --------------------------------------
    xf = float(CFG["crossfade"]) if len(norm) > 1 else 0.0
    if xf > 0:
        xf = min(xf, min(n["dur"] for n in norm) / 2)
    starts, t = [], 0.0
    for k, n in enumerate(norm):
        starts.append(t)
        t += n["dur"] - (xf if k < len(norm) - 1 else 0.0)
    TOTAL = t

    # 4) captions: whisper on each clip's generated speech (falls back to the script's timing) ----------------
    events = []          # (start, end, speaker, text)
    whisper_ok = False
    if CFG["captions"]:
        try:
            # faster-whisper (1.2.1) calls av.open(..., metadata_errors="ignore"): too-old PyAV rejects the kwarg AND
            # PyAV 19 removed it, so pin PyAV to the 14-18 range that supports it while upgrading faster-whisper.
            sh(f'{sys.executable} -m pip install -q --upgrade faster-whisper "av>=14,<19"')
            import av as _av
            import faster_whisper as _fw
            _av_major = int(str(getattr(_av, "__version__", "0")).split(".")[0] or 0)
            print(f"[captions] faster-whisper {getattr(_fw, '__version__', '?')} | av {getattr(_av, '__version__', '?')}", flush=True)
            if _av_major < 14 or _av_major >= 19:
                raise RuntimeError(f"incompatible PyAV {getattr(_av, '__version__', '?')}: faster-whisper needs PyAV >=14,<19")
            from faster_whisper import WhisperModel
            whisper_ok = True
        except Exception as _e:
            print(f"[warn] whisper unavailable ({_e}); captions will use the script's timing", flush=True)
        _wm = {}

        def transcribe(path):
            if not whisper_ok:
                return []
            for dev in ("cuda", "cpu"):
                try:
                    if dev not in _wm:
                        _wm[dev] = WhisperModel(CFG["whisper_model"], device=dev, compute_type="float16" if dev == "cuda" else "int8")
                    segs, _ = _wm[dev].transcribe(str(path), vad_filter=True)
                    return [(s.start, s.end, s.text.strip()) for s in segs if s.text.strip() and s.no_speech_prob < 0.7]
                except Exception as e:
                    print(f"[whisper:{dev}] failed: {e}", flush=True)
            return []

        def clean(s):
            return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

        def match_script(text, dl):
            # align with the script: if whisper heard (roughly) a scripted line, caption the scripted spelling + known speaker
            best = max(dl, key=lambda d: difflib.SequenceMatcher(None, clean(text), clean(d["line"])).ratio())
            return (best["speaker"], best["line"]) if difflib.SequenceMatcher(None, clean(text), clean(best["line"])).ratio() >= 0.55 else (best["speaker"] if len(dl) == 1 else "", text)

        for k, n in enumerate(norm):
            dl = [d for d in (SCENES[n["scene"] - 1].get("dialogue") or []) if d.get("line")]
            if not dl:
                continue
            wav = TMP / f"cap_{k}.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(n["path"]), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
            segs = transcribe(wav)
            if segs:
                for s, e, text in segs:
                    spk, line = match_script(text, dl)
                    events.append((starts[k] + s, min(starts[k] + e + 0.15, starts[k] + n["dur"]), spk, line))
            else:
                print(f"[warn] no speech detected in scene {n['scene']}: captioning the scripted line with scripted timing", flush=True)
                cur = starts[k] + 0.4
                for d in dl:
                    span = max(1.2, len(d["line"].split()) / 2.6 + 0.4)
                    events.append((cur, min(cur + span, starts[k] + n["dur"]), d["speaker"], d["line"]))
                    cur += span

    # on-screen text: premise (shot 1), per-shot reveal text, next-episode hook (last shot)
    overlays = []        # (start, end, kind, text)
    if CFG.get("show_overlays", True):
        if (CFG.get("premise_overlay") or "").strip():
            overlays.append((0.15, min(3.6, norm[0]["dur"]), "prem", CFG["premise_overlay"].strip()))
        for k, n in enumerate(norm):
            txt = (SCENES[n["scene"] - 1].get("text_overlay") or "").strip()
            if txt:
                overlays.append((starts[k] + 0.5, starts[k] + n["dur"] - 0.05, "ovl", txt))
        if (CFG.get("next_episode_hook") or "").strip():
            overlays.append((max(TOTAL - min(2.6, norm[-1]["dur"] - 0.2), 0), TOTAL, "hook", CFG["next_episode_hook"].strip()))

    def ass_ts(x):
        cs = int(round(max(x, 0) * 100)); h, cs = divmod(cs, 360000); m, cs = divmod(cs, 6000); s, cs = divmod(cs, 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    def srt_ts(x):
        ms = int(round(max(x, 0) * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    def esc(s):
        return str(s).replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")

    def T(tags):
        return "{" + tags + "}"

    HAS_ASS = bool(events or overlays)
    if HAS_ASS:
        viral = str(CFG.get("caption_style", "")).startswith("Big")
        base = W if PORTRAIT else H
        fs_cap = int(base * (0.082 if viral else 0.058)) if PORTRAIT else int(base * (0.075 if viral else 0.055))
        mv_cap = int(H * (0.24 if viral else 0.07)) if PORTRAIT else int(H * (0.12 if viral else 0.06))
        fs_ovl = int(base * (0.095 if PORTRAIT else 0.09))
        fs_prem = int(base * (0.072 if PORTRAIT else 0.062))
        mv_top = int(H * (0.10 if PORTRAIT else 0.08))
        ml = int(W * 0.06)
        STYLE_FMT = ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
                     "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
        styles = (
            f"Style: Cap,DejaVu Sans,{fs_cap},&H00FFFFFF,&H000000FF,&H00000000,&H78000000,-1,0,0,0,100,100,0,0,1,{max(3, fs_cap // 11)},1,2,{ml},{ml},{mv_cap},1\n"
            f"Style: Prem,DejaVu Sans,{fs_prem},&H00FFFFFF,&H000000FF,&H00000000,&HB4000000,-1,0,0,0,100,100,0,0,3,{max(8, fs_prem // 4)},0,8,{ml},{ml},{mv_top},1\n"
            f"Style: Ovl,DejaVu Sans,{fs_ovl},&H0000E6FF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,{max(4, fs_ovl // 10)},2,5,{ml},{ml},0,1\n"
            f"Style: Hook,DejaVu Sans,{fs_prem},&H003CF0FF,&H000000FF,&H00000000,&HB4000000,-1,0,0,0,100,100,0,0,3,{max(8, fs_prem // 4)},0,8,{ml},{ml},{int(H * 0.16)},1\n")
        PAL = ["&H0000E6FF&", "&H00FFE600&", "&H00A0A0FF&", "&H0080FF80&"]       # yellow, cyan, salmon, green (BGR)
        spk_colour, ev = {}, []
        for s, e, spk, tx in events:
            if viral and spk:
                col = spk_colour.setdefault(spk, PAL[len(spk_colour) % len(PAL)])
                txt = T(f"\\fs{int(fs_cap * 0.55)}\\c{col}") + esc(spk.upper()) + T("\\r") + "\\N" + esc(tx)
            else:
                txt = esc(tx)
            ev.append((s, e, "Cap", txt))
        for s, e, kind, tx in overlays:
            if kind == "ovl":
                ev.append((s, e, "Ovl", T("\\fad(80,150)\\fscx135\\fscy135\\t(0,160,\\fscx100\\fscy100)") + esc(tx.upper())))
            elif kind == "hook":
                ev.append((s, e, "Hook", T("\\fad(150,0)") + esc(tx.upper())))
            else:
                ev.append((s, e, "Prem", T("\\fad(120,200)") + esc(tx.upper())))
        ev.sort(key=lambda x: x[0])
        ASS.write_text(
            f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 0\n\n"
            "[V4+ Styles]\n" + STYLE_FMT + styles + "\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            + "".join(f"Dialogue: 0,{ass_ts(s)},{ass_ts(e)},{sty},,0,0,0,,{tx}\n" for s, e, sty, tx in ev), encoding="utf-8")
    if events:
        SRT.write_text("".join(f"{i}\n{srt_ts(s)} --> {srt_ts(e)}\n{(spk + ': ') if spk else ''}{tx}\n\n" for i, (s, e, spk, tx) in enumerate(events, 1)), encoding="utf-8")

    # 5) final: join + crossfade + fades + burned captions/overlays in ONE encode ----------------------------
    fade = float(CFG["fade"])
    PRE = TMP / "pre_music.mp4"

    def verify_out(path):
        return (path.exists() and path.stat().st_size > 100 * 1024 and has_stream(path, "v") and has_stream(path, "a")
                and abs(probe_duration(path) - TOTAL) < 1.5)

    def assemble(with_ass, out_path):
        pv, pa = [], []
        if with_ass:
            pv.append(f"ass={ASS}")
        if fade > 0:
            fo = max(TOTAL - fade, 0)
            pv += [f"fade=t=out:st={fo:.3f}:d={fade}"]
            pa += [f"afade=t=out:st={fo:.3f}:d={fade}"]
        if xf > 0:
            inputs = [x for n in norm for x in ("-i", str(n["path"]))]
            fc, v, a, L = [], "[0:v]", "[0:a]", norm[0]["dur"]
            for k in range(1, len(norm)):
                fc.append(f"{v}[{k}:v]xfade=transition=fade:duration={xf:.3f}:offset={L - xf:.3f}[v{k}]")
                fc.append(f"{a}[{k}:a]acrossfade=d={xf:.3f}[a{k}]")
                v, a, L = f"[v{k}]", f"[a{k}]", L + norm[k]["dur"] - xf
            fc.append(f"{v}{','.join(pv) if pv else 'null'}[vout]")
            fc.append(f"{a}{','.join(pa) if pa else 'anull'}[aout]")
            src_args = inputs + ["-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "[aout]"]
        else:
            lst = TMP / "concat.txt"
            lst.write_text("".join(f"file '{n['path']}'\n" for n in norm))
            src_args = ["-f", "concat", "-safe", "0", "-i", str(lst)] + (["-vf", ",".join(pv)] if pv else []) + (["-af", ",".join(pa)] if pa else [])
        cmd = ["ffmpeg", "-y", "-loglevel", "error", *src_args, "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path)]
        return subprocess.run(cmd).returncode == 0 and verify_out(out_path)

    captions_burned = bool(HAS_ASS) and assemble(True, PRE)
    if not captions_burned:
        if HAS_ASS:
            print("[warn] caption burn failed (libass missing?). Rendering without burned text; captions.srt is still provided.", flush=True)
        if not assemble(False, PRE):
            raise RuntimeError("final_episode.mp4 failed verification")

    # 6) music bed + impact hits, generated locally with ffmpeg (no licensing issues) ---------------------------
    music_added = False
    if CFG.get("music", True):
        try:
            hits = [starts[k] + 0.05 for k, n in enumerate(norm) if SCENES[n["scene"] - 1].get("story_function") in ("reversal", "payoff", "cliffhanger")]
            bed, hit, mus = TMP / "bed.wav", TMP / "hit.wav", TMP / "music.wav"
            dur_m = f"{TOTAL + 1.0:.2f}"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                            "-f", "lavfi", "-t", dur_m, "-i", "sine=f=55:sample_rate=48000",
                            "-f", "lavfi", "-t", dur_m, "-i", "sine=f=82.41:sample_rate=48000",
                            "-f", "lavfi", "-t", dur_m, "-i", "sine=f=110:sample_rate=48000",
                            "-f", "lavfi", "-t", dur_m, "-i", "aevalsrc='0.9*sin(2*PI*48*t)*exp(-9*mod(t,0.9))':s=48000",
                            "-filter_complex", "[0]volume=0.5[a];[1]volume=0.35[b];[2]volume=0.15[c];[3]volume=0.55[k];"
                            "[a][b][c][k]amix=inputs=4:duration=longest:dropout_transition=0,volume=4,lowpass=f=320,tremolo=f=0.2:d=0.5,"
                            f"afade=t=in:st=0:d=0.6,afade=t=out:st={max(TOTAL - 0.8, 0):.2f}:d=0.8,aformat=channel_layouts=stereo",
                            str(bed)], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                            "-f", "lavfi", "-t", "1.6", "-i", "aevalsrc='1.0*sin(2*PI*(95*t-45*t*t))*exp(-3.2*t)':s=48000",
                            "-f", "lavfi", "-t", "1.0", "-i", "anoisesrc=color=brown:amplitude=0.6:sample_rate=48000",
                            "-filter_complex", "[1]afade=t=out:st=0.05:d=0.9,lowpass=f=900[n];[0][n]amix=inputs=2:duration=longest:dropout_transition=0,volume=2,"
                            "aformat=channel_layouts=stereo", str(hit)], check=True)
            ins = ["-i", str(bed)] + [x for _ in hits for x in ("-i", str(hit))]
            fc = ["[0:a]volume=0.08[b0]"]
            for j, ht in enumerate(hits, 1):
                ms = int(ht * 1000)
                fc.append(f"[{j}:a]adelay={ms}|{ms},volume=0.55[h{j}]")
            mix_in = "".join(["[b0]"] + [f"[h{j}]" for j in range(1, len(hits) + 1)])
            fc.append(f"{mix_in}amix=inputs={len(hits) + 1}:duration=first:dropout_transition=0,volume={len(hits) + 1}[m]")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *ins, "-filter_complex", ";".join(fc), "-map", "[m]", "-ac", "2", str(mus)], check=True)
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(PRE), "-i", str(mus), "-filter_complex",
                                "[0:a]volume=1.0[a0];[1:a]volume=1.0[a1];[a0][a1]amix=inputs=2:duration=first:dropout_transition=0,volume=2[aout]",
                                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(FINAL)])
            music_added = r.returncode == 0 and verify_out(FINAL)
            print(f"🎵 music bed + {len(hits)} impact hit(s): {'added' if music_added else 'FAILED (keeping the version without music)'}", flush=True)
        except Exception as _me:
            print(f"[warn] music step failed: {_me}", flush=True)
    if not music_added:
        shutil.copyfile(PRE, FINAL)

    # 7) extras + tidy the Kaggle output (only the deliverables stay in /kaggle/working) ----------------------
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{min(1.2, TOTAL / 2):.2f}", "-i", str(FINAL), "-frames:v", "1", "-q:v", "2", str(WORK / "thumbnail.jpg")])
    (WORK / "scenes.json").write_text(json.dumps(SCENES, indent=2, ensure_ascii=False))
    gates = [{"scene": c["scene"], "face": c.get("face"), "speech_ok": c.get("speech_ok"), "passed": c.get("passed"),
              "kept_sec": c.get("use_sec"), "notes": c.get("notes")} for c in clips]
    (WORK / "gates_report.json").write_text(json.dumps(gates, indent=2, ensure_ascii=False))
    for junk in ("Wan2GP", "outputs", "clips", "batch_result.json", "__pycache__", "run_ltx25.py", "ltx25_settings.json"):
        p = WORK / junk
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

    _fm_path, _start_frames, _flux_errors = TMP / "flux3_frames" / "frames.json", 0, {}
    if _fm_path.exists():
        try:
            _fm = json.loads(_fm_path.read_text())
            _start_frames = sum(1 for k, v in (_fm.get("frames") or {}).items()
                                if pathlib.Path(v).exists() and any(int(k) == c["scene"] for c in clips))
            _flux_errors = _fm.get("errors") or {}
        except Exception:
            pass
    write_result("complete", duration_sec=round(probe_duration(FINAL), 1), scenes=len(norm), size_mb=round(FINAL.stat().st_size / 1e6, 1),
                 resolution=f"{W}x{H}", captions_burned=captions_burned, crossfade=xf, music=music_added,
                 start_frames=_start_frames, start_frame_engine="FLUX.3 Klein", flux_errors=_flux_errors,
                 gates=[{k: g[k] for k in ("scene", "face", "speech_ok", "passed")} for g in gates],
                 files=sorted(p.name for p in WORK.iterdir()))
    print(f"🎨 FLUX.3 start frames used: {_start_frames}/{len(SCENES)}", flush=True)
    print(f"Done: {FINAL} | {FINAL.stat().st_size / 1e6:.1f} MB | {probe_duration(FINAL):.1f}s | captions burned: {captions_burned} | music: {music_added}", flush=True)
    print("Notebook finished: the session ends here, so GPU billing stops.", flush=True)
"""


# --------------------------------------------------------------------------------------
# Quality-gate script (written to /kaggle/tmp/gate.py; runs in separate processes)
# --------------------------------------------------------------------------------------
GATE_SCRIPT = r'''# AutoDrama quality gates. Runs in its OWN process so its dependencies never touch the LTX environment.
#   python gate.py selftest speech|face
#   python gate.py speech <clip.mp4> <expected_lines_json> <whisper_size>
#   python gate.py face   <clip.mp4> <payload.json>
# Always prints one line:  GATE_JSON:{...}
import difflib, json, os, re, subprocess, sys, tempfile


def emit(obj):
    print("GATE_JSON:" + json.dumps(obj), flush=True)


def clean(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower()).strip()


def duration(clip):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", clip],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def speech(clip, expected, size):
    import wave
    import numpy as np
    from faster_whisper import WhisperModel
    wav = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", wav], check=True)
    with wave.open(wav) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    os.remove(wav)
    model = WhisperModel(size, device="cpu", compute_type="int8")
    segs, _ = model.transcribe(audio, vad_filter=True)
    segments = [[round(s.start, 2), round(s.end, 2), s.text.strip()] for s in segs if s.text.strip() and s.no_speech_prob < 0.7]
    heard = " ".join(t for _, _, t in segments)
    want = " ".join(expected)
    ratio = difflib.SequenceMatcher(None, clean(heard), clean(want)).ratio() if heard else 0.0
    want_words, heard_words = set(clean(want).split()), set(clean(heard).split())
    overlap = len(want_words & heard_words) / max(1, len(want_words))
    score = max(ratio, overlap)
    emit({"ok": bool(segments) and score >= 0.5, "score": round(score, 2), "heard": heard, "segments": segments,
          "speech_end": max([e for _, e, _ in segments], default=None)})


def face(clip, payload_path):
    import numpy as np
    import torch
    from PIL import Image
    from facenet_pytorch import MTCNN, InceptionResnetV1
    P = json.load(open(payload_path))
    torch.set_grad_enabled(False)
    mt = MTCNN(keep_all=True, device="cpu", min_face_size=40, thresholds=[0.6, 0.7, 0.8])
    net = InceptionResnetV1(pretrained="vggface2").eval()

    def faces_of(img):
        # -> list of (embedding, probability); embeddings are L2-normalised
        crops, probs = mt(img, return_prob=True)
        if crops is None:
            return []
        if crops.ndim == 3:
            crops = crops.unsqueeze(0)
            probs = [probs] if not isinstance(probs, (list, np.ndarray)) else probs
        emb = net(crops)
        emb = emb / emb.norm(dim=1, keepdim=True)
        return [(emb[i].numpy(), float(probs[i])) for i in range(emb.shape[0])]

    expected = P["expected"]
    refs = {}
    for name in expected:
        refs[name] = []
        for rp in P["refs"].get(name, []):
            try:
                fs = faces_of(Image.open(rp).convert("RGB"))
                if fs:
                    refs[name].append(max(fs, key=lambda f: f[1])[0])
            except Exception:
                pass
    # add the identity as it looks in THIS shot's start frame (assign each detected face to the closest character)
    if P.get("start_frame") and os.path.exists(P["start_frame"]):
        try:
            sf = faces_of(Image.open(P["start_frame"]).convert("RGB"))
            taken = set()
            pairs = sorted(((float(np.dot(e, r)), ni, fi) for ni, n in enumerate(expected) for r in refs[n] for fi, (e, _) in enumerate(sf)), reverse=True)
            done = set()
            for sim, ni, fi in pairs:
                if sim >= 0.25 and ni not in done and fi not in taken:
                    refs[expected[ni]].append(sf[fi][0])
                    done.add(ni)
                    taken.add(fi)
        except Exception:
            pass
    dur = duration(clip)
    upto = min(dur, float(P.get("upto") or dur))
    times = [max(0.2, upto * f) for f in (0.12, 0.3, 0.5, 0.7, 0.9)]
    per = {n: [] for n in expected}
    max_faces = 0
    for k, t in enumerate(times):
        jpg = tempfile.mktemp(suffix=".jpg")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", clip, "-frames:v", "1", "-q:v", "2", jpg])
        if not os.path.exists(jpg):
            continue
        fs = faces_of(Image.open(jpg).convert("RGB"))
        os.remove(jpg)
        strong = [f for f in fs if f[1] >= 0.97]
        max_faces = max(max_faces, len(strong))
        for n in expected:
            if refs[n] and fs:
                per[n].append(max(float(np.dot(e, r)) for e, _ in fs for r in refs[n]))
    scores = {n: (float(np.median(v)) if v else None) for n, v in per.items()}
    known = [v for v in scores.values() if v is not None]
    emit({"scores": {k: (round(v, 3) if v is not None else None) for k, v in scores.items()},
          "mean": round(sum(known) / len(known), 3) if known else None,
          "max_faces": max_faces, "extra_faces": max_faces > int(P.get("allowed_faces") or len(expected))})


if __name__ == "__main__":
    try:
        mode = sys.argv[1]
        if mode == "selftest":
            if sys.argv[2] == "speech":
                from faster_whisper import WhisperModel
                WhisperModel(sys.argv[3] if len(sys.argv) > 3 else "small", device="cpu", compute_type="int8")
            else:
                from facenet_pytorch import MTCNN, InceptionResnetV1
                MTCNN(device="cpu")
                InceptionResnetV1(pretrained="vggface2").eval()
            emit({"ok": True})
        elif mode == "speech":
            speech(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "small")
        elif mode == "face":
            face(sys.argv[2], sys.argv[3])
    except Exception as e:
        import traceback
        traceback.print_exc()
        emit({"error": f"{type(e).__name__}: {e}"})
'''


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------
def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


@lru_cache(maxsize=1)
def _base_steps():
    nb = json.loads(BASE_NOTEBOOK.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    step1 = next((c for c in code if "Step 1: Setup" in c.splitlines()[0]), None)
    step2 = next((c for c in code if "Step 2: Launch" in c.splitlines()[0]), None)
    if not step1 or not step2:
        raise ValueError("ltx_base.ipynb: could not find the 'Step 1: Setup' and 'Step 2: Launch' code cells.")
    return step1, step2


def make_headless_step2(step2: str) -> str:
    """Cut the Gradio UI + tunnel section out of the engine script and put the batch driver in its place."""
    start_marker = "# ==== Gradio UI (AIQUEST Academy branding) ===="
    end_marker = "\n'''\n\nwith open(\"run_ltx25.py\""
    if start_marker not in step2 or end_marker not in step2:
        raise ValueError("ltx_base.ipynb Step 2 has changed: the Gradio section markers were not found, so the "
                         "batch driver can't be spliced in. Update make_headless_step2() for this notebook version.")
    i, j = step2.index(start_marker), step2.index(end_marker)
    return step2[:i] + BATCH_DRIVER + step2[j:]


def build_notebook(payload: dict) -> dict:
    step1, step2 = _base_steps()
    payload_b64 = _b64(json.dumps(payload))
    sources = [
        CELL1.replace("__PAYLOAD__", payload_b64).replace("__FLUX__", _b64(FLUX_STAGE)).replace("__STEP1__", _b64(step1)),
        CELL2.replace("__STEP2__", _b64(make_headless_step2(step2))).replace("__GATE__", _b64(GATE_SCRIPT)),
        CELL3,
    ]
    return {
        "cells": [
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
             "source": s.strip("\n").splitlines(keepends=True)}
            for s in sources
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            # same accelerator block as the LTX notebook (GPU T4 x2, internet on)
            "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isGpuEnabled": True,
                       "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
