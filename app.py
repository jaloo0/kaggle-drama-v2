"""AutoDrama Studio - Streamlit control panel for FLUX.3 Klein + LTX-2.5 (video + audio in one pass).

Gemini (story + character style sheet + shot list + FLUX frame prompts)
  ->  Kaggle GPU notebook: FLUX.3 Klein start frames (engine from jalo1234/flux-3-klein-unlimited)
      ->  LTX-2.5 image-to-video scenes with audio -> stitch + captions  ->  video back in this dashboard.
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st
from PIL import Image
from pydantic import BaseModel

from notebook_template import build_notebook

st.set_page_config(page_title="AutoDrama Studio", page_icon="🎬", layout="wide")

POLL_SECONDS = 30
STALE_GRACE_SECONDS = 90   # ignore terminal statuses right after a push (they may belong to the previous version)
# These labels must match the engine's own tables in your LTX notebook.
RESOLUTIONS = ["384p (fastest)", "480p (recommended)", "704p (high quality, slow)", "1088p (very slow)"]
ASPECTS = ["16:9 Landscape", "9:16 Portrait", "1:1 Square", "4:3 Standard", "3:4 Portrait"]
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
FLUX_KERNEL_SOURCE = "jalo1234/flux-3-klein-unlimited"   # studio notebook whose FLUX.3 Klein engine is embedded in the LTX notebook
OUTPUT_FILE_NAMES = ("final_episode.mp4", "captions.srt", "thumbnail.jpg", "scenes.json",
                     "style_sheet.json", "storyboard.jpg")


# ---------------------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------------------
def secret(name: str, default: str = "") -> str:
    override = st.session_state.get("_secrets", {}).get(name)
    if override:
        return str(override).strip()
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return str(v).strip() if v else os.environ.get(name, default).strip()


# ---------------------------------------------------------------------------------------
# Gemini: story idea -> structured shot list
# ---------------------------------------------------------------------------------------
class DialogueLine(BaseModel):
    speaker: str
    line: str


class CharacterSheet(BaseModel):
    name: str
    role: str
    appearance: str            # age (describe YOUTH/AGE with face words, not just a number), face, hair, build
    wardrobe: str
    signature_features: str    # 2-3 unmistakable visual anchors (hair colour, glasses, scar, watch, jacket colour...)
    short_visual_tag: str      # <= 8 words that identify this person to a video model, e.g. "silver-haired man in the grey suit"
    voice: str
    sheet_prompt: str          # FLUX.3 prompt for the character's reference sheet


class LocationSheet(BaseModel):
    name: str
    description: str           # LOCKED look: layout, materials, time of day, weather, light direction, colours
    plate_prompt: str          # FLUX.3 prompt for an EMPTY establishing plate of this location (no people)


class StyleSheet(BaseModel):
    visual_style: str        # art direction, colour palette, lighting, lens, film look
    palette_lighting: str
    camera_lens: str
    negative_prompt: str     # what FLUX.3 should avoid in still images
    characters: list[CharacterSheet]
    locations: list[LocationSheet]


class Scene(BaseModel):
    title: str
    story_function: str      # hook | setup | escalation | reversal | payoff | cliffhanger
    viewer_learns: str       # ONE sentence: what a first-time viewer understands after this shot
    shot_type: str           # close | medium | two-shot | reaction | ots | insert | wide
    location: str            # must match a style_sheet.locations[].name
    characters_in_frame: list[str]   # names of every NAMED character visible in this shot
    background_extras: str   # unnamed people visible (e.g. "a nervous receptionist"), or "" for nobody else
    visual_prompt: str       # LTX-2.5 motion/action prompt
    image_prompt: str        # FLUX.3 prompt for this scene's starting frame (opening still)
    camera: str
    duration_sec: int
    use_sec: float           # seconds of the generated clip that survive the edit (2.5-4.5)
    text_overlay: str        # big on-screen text added in post (e.g. "WELCOME, CHAIRMAN"), or ""
    continues_from_previous: bool
    dialogue: list[DialogueLine]
    sound_cues: list[str]


class ShotList(BaseModel):
    episode_title: str
    logline: str
    story_for_a_stranger: str   # 2-3 sentences: who, what they want, what happens, how it ends (what a stranger should get)
    premise_overlay: str        # <= 9 words shown on screen at second 0 so a stranger instantly gets the setup
    next_episode_hook: str      # <= 8 words shown on screen over the final shot
    character_description: str
    style_sheet: StyleSheet
    scenes: list[Scene]


# --- pass 1: story ---------------------------------------------------------------------------
STORY_PROMPT = """You write VIRAL VERTICAL MICRO-DRAMAS (ReelShort / DramaBox / TikTok / YouTube Shorts style): one 25-40 second episode
that a stranger watching with the sound off must still understand and want to share.
Write a numbered BEAT SHEET (plain text, no JSON) with exactly the requested number of beats. Hard rules:
1. BEAT 1 IS THE HOOK: the conflict is already exploding in the first 2 seconds (an insult, a slap, a threat, a betrayal). No slow openings.
2. A stranger must understand four things: WHO the protagonist really is, WHAT the antagonist wrongly believes, WHY it matters (stakes), HOW it turns.
   Plant the secret early with a visual (not exposition): a rare watch, guards who glance at him, a black card, a ringing phone.
3. One status reversal at about 70% of the episode (the humiliated person turns out to hold the power), then a satisfying payoff reaction.
4. The LAST beat is a cliffhanger that makes people want episode 2 (a new threat, a twist, a mystery question).
5. Maximum 3 named characters plus at most 2 unnamed extras. Extras are important: a gasping bystander or frightened guard tells the audience how to feel.
6. ONE location and ONE time of day for the whole episode (two locations at most). Name the location, its time of day and its weather.
7. Each beat = ONE simple action that fits in 5 seconds and ONE spoken line of at most 8 words (or no line). The speaker must be on camera while speaking.
   Alternate: speaker shot, reaction shot, insert (hands / prop), wide shot.
8. Never rely on readable text in the image (video models garble text). Show reveals through faces, reactions, objects and actions; on-screen words are added later in editing.
9. Every beat has a clear emotion for the viewer (anger, dread, curiosity, satisfaction, shock).
For each beat write: BEAT n | function (hook/setup/escalation/reversal/payoff/cliffhanger) | location | who is in frame | what we SEE | spoken line (speaker: line) | what the viewer learns.
Before the beats, write: TITLE, LOGLINE, STORY FOR A STRANGER (2-3 sentences), PREMISE OVERLAY (<= 9 words), NEXT-EPISODE HOOK (<= 8 words)."""

# --- pass 2: script doctor ---------------------------------------------------------------------
DOCTOR_PROMPT = """You are a ruthless short-drama SCRIPT DOCTOR. You get a beat sheet. Audit it against this checklist and then output the FIXED beat sheet in the
same format (same number of beats, same header block). Output only the fixed beat sheet.
Checklist - fix every failure:
- Hook: does beat 1 contain visible conflict AND a line in the first 2 seconds? If not, rewrite it.
- Stranger test: could someone who joined at beat 1 and has the sound off explain who the hero is, what the villain believes, what is at stake, and what changed? If not, add a visual plant or a premise overlay.
- Only ONE person speaks per beat, they are visible while speaking, lines are <= 8 words, punchy, quotable, no exposition ("As you know...").
- Reversal at ~70% and a reaction beat right after it. Cliffhanger on the last beat.
- No beat depends on readable text, tiny props, crowds, or more than 2 named characters visible at once.
- Same location, same time of day, same weather in every beat (or a clearly named second location).
- Each beat is one action that can be filmed in 5 seconds."""

# --- pass 3: shot list (structured) ------------------------------------------------------------
SYSTEM_PROMPT = """You are a showrunner, character designer and storyboard artist for a two-stage AI film pipeline producing a VERTICAL viral micro-drama:
  Stage 1 - FLUX.3 Klein draws a reference sheet per character, an empty plate per location, and ONE start frame per shot built from those references.
  Stage 2 - LTX-2.5 animates each start frame into a 5-second clip with synchronized speech, sound effects and ambience. Shots are cut together in editing.
You receive a fixed beat sheet. Turn it faithfully into the shot list. Rules:
- episode_title, logline, story_for_a_stranger, premise_overlay (<= 9 words, shown on screen in shot 1), next_episode_hook (<= 8 words, shown over the last shot): copy/improve from the beat sheet.
- style_sheet:
  * visual_style / palette_lighting / camera_lens: the locked look shared by every still and clip. Vertical 9:16 framing.
  * negative_prompt: "text, captions, subtitles, watermark, logo, split panels, collage, extra fingers, deformed hands, blurry, low resolution, cartoon, extra people".
  * characters: every NAMED recurring character. appearance = age, face, hair, build. IMPORTANT: video models age people up - for a young character write "youthful, smooth skin, early twenties"
    rather than only a number. signature_features = 2-3 unmistakable anchors that survive every angle (e.g. "silver-streaked slicked hair, thin wire glasses, navy tie"). Make the characters VISUALLY DISTINCT from each other
    (different hair colour/length, different clothing colour, different age). short_visual_tag = <= 8 words identifying the person by looks (never by name), used to say who is speaking.
    voice = e.g. "a low, calm, slightly hoarse male baritone". sheet_prompt = complete FLUX.3 prompt for a widescreen reference sheet: full-body on the left, large close-up face portrait on the RIGHT, neutral backdrop, no text.
  * locations: each location with a LOCKED description (layout, materials, time of day, weather, light direction, colours - say explicitly e.g. "night, no daylight") and a plate_prompt for an EMPTY establishing image with nobody in it.
- scenes (exactly one per beat, every scene = ONE continuous shot, duration_sec = 5 unless a beat clearly needs 3):
  * story_function and viewer_learns from the beat sheet.
  * shot_type: close | medium | two-shot | reaction | ots | insert | wide. Prefer close/medium so faces are large and identity stays stable. Use insert for hands/props (no face needed).
  * location: EXACT name from style_sheet.locations. characters_in_frame: every named character who is visible (the speaker MUST be in it). background_extras: unnamed people visible, or "" - nobody else will appear.
  * visual_prompt: concrete, present tense, purely visual: ONE simple action, expression, light. Describe characters by their short_visual_tag, not only by name. No quoted dialogue. No readable text anywhere.
    Do not describe the camera here.
  * image_prompt: complete standalone FLUX.3 prompt for the FIRST FRAME (what the camera sees at frame 0): vertical cinematic still, who is in it and where (use the locked location look), composition, lens, light. No text, no captions, no watermark, single frame.
  * camera: one short phrase (e.g. "slow push-in, eye level").
  * dialogue: at most ONE line per shot (two only if both are tiny), <= 8 words each, spoken by someone listed in characters_in_frame. Empty for insert/reaction shots unless a muttered line adds punch.
  * use_sec: how many seconds of the 5 s clip to keep in the final cut (2.5-4.5). Dialogue shots: about 1.2 + words/2.6. Silent reaction/insert shots: 2.5-3.
  * text_overlay: short on-screen text added in editing for reveal moments (e.g. "WELCOME, CHAIRMAN"), else "".
  * continues_from_previous: true only if the shot continues the exact previous moment; first scene false.
  * sound_cues: 1-3 short ambience/SFX notes that serve the drama (impact, chime, silence).
- character_description: ONE sentence with the main character's fixed look and voice."""


_TEXT_IN_IMAGE = re.compile(r"\b(reads?|reading|lettering|embossed|engraved|printed|written|sign saying|caption|logo|label(?:led)?|inscri\w+|displays? the (?:words?|text))\b", re.I)
_SHOT_TYPES = ("close", "medium", "two-shot", "reaction", "ots", "insert", "wide")
_FUNCTIONS = ("hook", "setup", "escalation", "reversal", "payoff", "cliffhanger")


def _words(s: str) -> int:
    return len((s or "").split())


def _normalize_shot_list(data: dict) -> dict:
    """Defensive fill + hard guarantees the video pipeline relies on (speaker on camera, known locations, clip trim)."""
    data.setdefault("logline", "")
    for k in ("episode_title", "story_for_a_stranger", "premise_overlay", "next_episode_hook"):
        data[k] = (data.get(k) or "").strip()
    ss = data.setdefault("style_sheet", {})
    for k in ("visual_style", "palette_lighting", "camera_lens", "negative_prompt"):
        ss[k] = ss.get(k) or ""
    if "extra people" not in ss["negative_prompt"]:
        ss["negative_prompt"] = (ss["negative_prompt"].rstrip(", ") + ", extra people, text, watermark").strip(", ")
    ss["characters"] = ss.get("characters") or []
    ss["locations"] = ss.get("locations") or []
    for ch in ss["characters"]:
        for k in ("name", "role", "appearance", "wardrobe", "signature_features", "short_visual_tag", "voice", "sheet_prompt"):
            ch[k] = (ch.get(k) or "").strip()
        if not ch["short_visual_tag"]:
            ch["short_visual_tag"] = " ".join((ch["signature_features"] or ch["appearance"]).split()[:8])
    for lo in ss["locations"]:
        for k in ("name", "description", "plate_prompt"):
            lo[k] = (lo.get(k) or "").strip()
        if not lo["plate_prompt"]:
            lo["plate_prompt"] = ("Empty cinematic establishing shot with nobody in it, vertical framing: " + lo["description"]).strip()
    names = [c["name"] for c in ss["characters"]]
    low = {n.lower(): n for n in names}
    loc_names = {lo["name"] for lo in ss["locations"]}
    main = ss["characters"][0] if ss["characters"] else None
    if not data.get("character_description"):
        if main:
            data["character_description"] = (f"{main['name']}, {main['appearance'].rstrip('.')}, wearing {main['wardrobe'].rstrip('.')}. "
                                             f"Voice: {main['voice']}.").replace("..", ".")
        else:
            data["character_description"] = ""
    scenes = data.get("scenes") or []
    default_loc = ss["locations"][0]["name"] if ss["locations"] else ""
    for i, sc in enumerate(scenes):
        sc["title"] = (sc.get("title") or f"Shot {i + 1}").strip()
        fn = (sc.get("story_function") or "").strip().lower()
        sc["story_function"] = fn if fn in _FUNCTIONS else ("hook" if i == 0 else "cliffhanger" if i == len(scenes) - 1 else "escalation")
        sc["viewer_learns"] = (sc.get("viewer_learns") or "").strip()
        st_ = (sc.get("shot_type") or "").strip().lower()
        sc["shot_type"] = st_ if st_ in _SHOT_TYPES else "medium"
        loc = (sc.get("location") or "").strip()
        if loc not in loc_names:
            match = next((n for n in loc_names if n.lower() == loc.lower()), "")
            loc = match or default_loc or loc
            if loc and loc not in loc_names:
                ss["locations"].append({"name": loc, "description": "", "plate_prompt": ""})
                loc_names.add(loc)
        sc["location"] = loc
        sc["background_extras"] = (sc.get("background_extras") or "").strip()
        sc["image_prompt"] = (sc.get("image_prompt") or "").strip() or (
            "Cinematic vertical film still, opening frame: " + (sc.get("visual_prompt") or "").strip())
        sc["duration_sec"] = min((2, 3, 5, 8, 10), key=lambda k: abs(k - int(sc.get("duration_sec") or 5)))
        dlg = [d for d in (sc.get("dialogue") or []) if (d.get("line") or "").strip()][:2]
        for d in dlg:
            d["speaker"] = low.get((d.get("speaker") or "").strip().lower(), (d.get("speaker") or "").strip())
            d["line"] = d["line"].strip()
        sc["dialogue"] = dlg
        inframe = []
        for n in (sc.get("characters_in_frame") or []):
            n = low.get(str(n).strip().lower())
            if n and n not in inframe:
                inframe.append(n)
        for d in dlg:                      # a speaker who is not on camera gets the line attributed to someone else -> force them in
            if d["speaker"] in names and d["speaker"] not in inframe:
                inframe.append(d["speaker"])
        sc["characters_in_frame"] = inframe
        words = sum(_words(d["line"]) for d in dlg)
        try:
            use = float(sc.get("use_sec") or 0)
        except (TypeError, ValueError):
            use = 0.0
        if use <= 0:
            use = 1.2 + words / 2.6 if words else 2.8
        sc["use_sec"] = round(max(2.5, min(use, float(sc["duration_sec"]))), 1)
        sc["text_overlay"] = (sc.get("text_overlay") or "").strip()
        sc["sound_cues"] = [c for c in (sc.get("sound_cues") or []) if str(c).strip()]
        sc["continues_from_previous"] = bool(sc.get("continues_from_previous")) and i > 0
    if scenes:
        scenes[0]["story_function"] = "hook"
        if not data["premise_overlay"]:
            data["premise_overlay"] = (data.get("logline") or "").strip()[:60]
    data["scenes"] = scenes
    return data


def lint_shot_list(data: dict) -> list[str]:
    """Human-readable warnings for the things that broke the last episode."""
    out = []
    ss = data.get("style_sheet") or {}
    chars = ss.get("characters") or []
    if not data.get("premise_overlay"):
        out.append("No premise overlay: a first-time viewer will not know who the hero really is.")
    if not data.get("next_episode_hook"):
        out.append("No next-episode hook for the final shot.")
    if not ss.get("locations"):
        out.append("No locations in the style sheet: FLUX cannot lock the setting between shots.")
    if len(chars) > 3:
        out.append(f"{len(chars)} named characters: more than 3 makes face consistency much harder.")
    tags = [c.get("short_visual_tag", "").lower() for c in chars]
    if len(set(tags)) < len(tags):
        out.append("Two characters share the same visual tag: they will be confused by the video model.")
    scenes = data.get("scenes") or []
    if scenes and (not scenes[0].get("dialogue") and scenes[0].get("shot_type") == "insert"):
        out.append("Shot 1 is a silent insert: weak hook. Open on conflict + a line.")
    if scenes and scenes[-1].get("story_function") != "cliffhanger":
        out.append("Last shot is not a cliffhanger.")
    if not any(s.get("story_function") == "reversal" for s in scenes):
        out.append("No reversal shot: there is no payoff moment.")
    for i, sc in enumerate(scenes, 1):
        words = [(_words(d["line"]), d["speaker"]) for d in sc.get("dialogue") or []]
        if any(w > 9 for w, _ in words):
            out.append(f"Shot {i}: a line is longer than 9 words; 5 s clips speak ~2.6 words/s.")
        if sum(w for w, _ in words) > 12:
            out.append(f"Shot {i}: {sum(w for w, _ in words)} words of dialogue will not fit one clip.")
        if _TEXT_IN_IMAGE.search((sc.get("visual_prompt") or "") + " " + (sc.get("image_prompt") or "")):
            out.append(f"Shot {i}: the prompt asks for readable text in the picture; video models garble it. Use text_overlay instead.")
        if not sc.get("characters_in_frame") and sc.get("shot_type") not in ("insert", "wide"):
            out.append(f"Shot {i}: no character in frame for a '{sc.get('shot_type')}' shot.")
        if len(sc.get("characters_in_frame") or []) > 2:
            out.append(f"Shot {i}: {len(sc['characters_in_frame'])} named characters in one frame hurts identity; keep it to 2.")
    return out


def _gemini_text(client, types, model: str, system: str, contents: str, temperature: float) -> str:
    resp = client.models.generate_content(
        model=model, contents=contents,
        config=types.GenerateContentConfig(system_instruction=system, temperature=temperature))
    return (resp.text or "").strip()


def generate_shot_list(idea: str, n_scenes: int, genre: str, model: str, progress=None) -> dict:
    """3 passes: (1) viral beat sheet, (2) script doctor, (3) structured shot list. Passes 1-2 fall back gracefully."""
    from google import genai
    from google.genai import types

    def say(msg: str):
        if progress:
            progress(msg)

    client = genai.Client(api_key=secret("GEMINI_API_KEY"))
    brief = f"Genre/tone: {genre}\nNumber of beats/shots: {n_scenes}\nVertical 9:16 short drama, ~{n_scenes * 4}s final cut.\n\nStory idea / episode outline:\n{idea}"
    beats = ""
    try:
        say("Pass 1/3 - writing the viral beat sheet…")
        beats = _gemini_text(client, types, model, STORY_PROMPT, brief, 0.9)
        say("Pass 2/3 - script doctor is fixing hook, clarity and pacing…")
        fixed = _gemini_text(client, types, model, DOCTOR_PROMPT, f"Requested beats: {n_scenes}\n\n{beats}", 0.5)
        beats = fixed or beats
    except Exception as e:  # keep going with whatever we have
        say(f"Beat-sheet passes failed ({e}); using the raw idea.")
    say("Pass 3/3 - building the shot list, style sheet and locations…")
    contents = brief if not beats else f"{brief}\n\n=== FIXED BEAT SHEET (follow it, one scene per beat) ===\n{beats}"
    resp = client.models.generate_content(
        model=model, contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, response_mime_type="application/json",
                                           response_schema=ShotList, temperature=0.5))
    if getattr(resp, "parsed", None) is not None:
        data = resp.parsed.model_dump()
    else:
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", resp.text.strip(), flags=re.M).strip())
    data = _normalize_shot_list(data)
    data["_beat_sheet"] = beats
    return data


# ---------------------------------------------------------------------------------------
# Kaggle CLI wrappers
# ---------------------------------------------------------------------------------------
def kaggle_cmd() -> list[str]:
    exe_dir = Path(sys.executable).parent
    for name in ("kaggle", "kaggle.exe"):
        local = exe_dir / name
        if local.exists():
            return [str(local)]
    found = shutil.which("kaggle")
    if found:
        return [found]
    return [sys.executable, "-c", "from kaggle.cli import main; main()"]


def run_kaggle(args: list[str], timeout: int = 300) -> tuple[bool, str]:
    env = os.environ.copy()
    user = secret("KAGGLE_USERNAME")
    key = secret("KAGGLE_KEY")
    token = secret("KAGGLE_API_TOKEN")
    if not token and key.startswith("KGAT_"):
        token = key

    cfg_dir = Path(tempfile.mkdtemp(prefix="autodrama_kcfg_"))
    try:
        env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)
        if token:
            env["KAGGLE_API_TOKEN"] = token
            at = cfg_dir / "access_token"
            at.write_text(token, encoding="utf-8")
            try:
                os.chmod(at, 0o600)
            except OSError:
                pass
        if user and key:
            env["KAGGLE_USERNAME"] = user
            env["KAGGLE_KEY"] = key
            kj = cfg_dir / "kaggle.json"
            kj.write_text(json.dumps({"username": user, "key": key}), encoding="utf-8")
            try:
                os.chmod(kj, 0o600)
            except OSError:
                pass
        p = subprocess.run(kaggle_cmd() + args, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return False, str(e)
    finally:
        shutil.rmtree(cfg_dir, ignore_errors=True)


def parse_status(text: str) -> str:
    t = text.lower()
    m = re.search(r'status\s+["\']?(?:kernelworkerstatus\.)?([a-z_]+)', t)
    token = m.group(1) if m else t
    for key, name in (("complete", "COMPLETE"), ("error", "ERROR"), ("cancel", "CANCELED"),
                      ("running", "RUNNING"), ("queued", "QUEUED")):
        if key in token:
            return name
    return "UNKNOWN"


def push_kernel(notebook: dict, slug: str, enable_gpu: bool = True, dataset_sources: list[str] | None = None,
                kernel_sources: list[str] | None = None) -> tuple[bool, str]:
    d = Path(tempfile.mkdtemp(prefix="autodrama_"))
    try:
        meta = {
            "id": f"{secret('KAGGLE_USERNAME')}/{slug}",
            "title": slug,
            "code_file": "notebook.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": enable_gpu,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": dataset_sources or [],
            "competition_sources": [], "kernel_sources": kernel_sources or [], "model_sources": [],
        }
        if enable_gpu:
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "notebook.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        ok, out = run_kaggle(["kernels", "push", "-p", str(d)])
        return ok and ("successfully pushed" in out.lower() or "kernel version" in out.lower()), out.strip()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def build_smoke_notebook(run_id: str) -> dict:
    code = (
        "import json, pathlib, platform, sys\n"
        f"run_id = {run_id!r}\n"
        "work = pathlib.Path('/kaggle/working')\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "info = {'run_id': run_id, 'status': 'complete', 'duration_sec': 0, 'scenes': 0, "
        "'size_mb': 0, 'resolution': 'smoke-test', 'captions_burned': False, "
        "'python': platform.python_version(), 'exe': sys.executable}\n"
        "(work / 'result.json').write_text(json.dumps(info, indent=2))\n"
        "print('Smoke test OK:', info)\n"
    )
    return {
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": code.splitlines(keepends=True)}],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 4,
    }


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def prep_reference(file) -> str:
    img = Image.open(file).convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_dialogue(text: str) -> list[dict]:
    out = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        sp, ln = (raw.split(":", 1) + [""])[:2] if ":" in raw else ("Narrator", raw)
        out.append({"speaker": sp.strip() or "Narrator", "line": ln.strip()})
    return out


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "episode"


def fmt_elapsed(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60}m" if sec >= 3600 else f"{sec // 60}m {sec % 60}s"


# ---------------------------------------------------------------------------------------
# Cross-device run state persistence
# ---------------------------------------------------------------------------------------
import json as _json
from pathlib import Path as _Path

_RUN_STATE_DIR = _Path(".autodrama_runs")
_RUN_STATE_DIR.mkdir(exist_ok=True)

def _run_state_path(ref: str) -> _Path:
    # Sanitize ref for filename
    safe = ref.replace("/", "_").replace(":", "_")
    return _RUN_STATE_DIR / f"{safe}.json"


def save_run_state(run: dict):
    """Persist run state to disk for cross-device sync."""
    if not run.get("ref"):
        return
    path = _run_state_path(run["ref"])
    # Only save serializable fields
    serializable = {
        "run_id": run.get("run_id"),
        "ref": run.get("ref"),
        "started": run.get("started"),
        "last_checked": run.get("last_checked", 0),
        "status": run.get("status", "…"),
        "done": run.get("done", False),
        "status_msg": run.get("status_msg"),
        "result": run.get("result"),
        "log": run.get("log"),
        "fetch_attempts": run.get("fetch_attempts", 0),
    }
    try:
        path.write_text(_json.dumps(serializable, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_run_state(ref: str) -> dict | None:
    """Load run state from disk."""
    path = _run_state_path(ref)
    if not path.exists():
        return None
    try:
        data = _json.loads(path.read_text(encoding="utf-8"))
        # Convert bytes back if needed (files are not persisted)
        return data
    except Exception:
        return None


def delete_run_state(ref: str):
    """Delete persisted run state."""
    path = _run_state_path(ref)
    if path.exists():
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------
# Polling
# ---------------------------------------------------------------------------------------
def set_active_run(run: dict):
    st.session_state["run"] = run
    st.query_params["ref"] = run["ref"]
    st.query_params["started"] = str(int(run["started"]))
    if run.get("run_id"):
        st.query_params["run_id"] = run["run_id"]
    elif "run_id" in st.query_params:
        del st.query_params["run_id"]
    save_run_state(run)


def clear_active_run():
    run = st.session_state.get("run")
    if run and run.get("ref"):
        delete_run_state(run["ref"])
    st.session_state.pop("run", None)
    for k in ("ref", "run_id", "started"):
        if k in st.query_params:
            del st.query_params[k]


def poll_once(run: dict):
    ok, out = run_kaggle(["kernels", "status", run["ref"]], timeout=60)
    run["last_checked"] = time.time()
    run["status"] = parse_status(out) if ok else "UNKNOWN"
    if not ok and out.strip():
        run["status_msg"] = out.strip()
    elapsed = time.time() - run["started"]
    if run["status"] not in ("COMPLETE", "ERROR", "CANCELED") or elapsed < STALE_GRACE_SECONDS:
        save_run_state(run)
        return

    d = Path(tempfile.mkdtemp(prefix="autodrama_out_"))
    try:
        ok_out, out_msg = run_kaggle(["kernels", "output", run["ref"], "-p", str(d)], timeout=900)
        result = None
        if (d / "result.json").exists():
            try:
                result = json.loads((d / "result.json").read_text(encoding="utf-8"))
            except Exception:
                pass
        logs = list(d.glob("*.log"))
        if logs:
            run["log"] = logs[0].read_text(errors="ignore")[-8000:]
        elif not ok_out and out_msg.strip():
            run["log"] = out_msg.strip()[-8000:]

        fresh = result and (run.get("run_id") is None or result.get("run_id") == run["run_id"])
        if fresh:
            run["result"], run["done"] = result, True
            if result.get("status") == "complete":
                run["files"] = {n: (d / n).read_bytes() for n in OUTPUT_FILE_NAMES
                                if (d / n).exists()}
            save_run_state(run)
            return
        run["fetch_attempts"] = run.get("fetch_attempts", 0) + 1
        if run["status"] != "COMPLETE" or run["fetch_attempts"] >= 3:
            run["done"] = True
            run["result"] = {"status": "error", "error": f"Kernel ended with status {run['status']} and no matching result.json."}
            save_run_state(run)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def render_monitor(run: dict):
    st.subheader("🚀 Run monitor")
    c1, c2, c3 = st.columns(3)
    c1.metric("Kaggle status", run.get("status", "…"))
    c2.metric("Elapsed", fmt_elapsed(time.time() - run["started"]))
    c3.metric("Kernel", run["ref"])
    kaggle_url = f"https://www.kaggle.com/code/{run['ref']}"
    st.caption(f"Run ID `{run.get('run_id')}` · checked every {POLL_SECONDS}s · [Open kernel on Kaggle]({kaggle_url})")
    if run.get("status_msg") and run.get("status") == "UNKNOWN":
        st.warning(f"Status check note: {run['status_msg']}")

    res = run.get("result")
    if run.get("done") and res:
        if res.get("status") == "complete":
            if res.get("resolution") == "smoke-test":
                st.success(f"Kaggle smoke test passed (Python {res.get('python', '?')}). Push, execution, polling, and output download all work.")
            else:
                frames_note = f" · {res.get('start_frames', 0)} FLUX.3 start frames" if "start_frames" in res else ""
                st.success(f"Episode ready · {res.get('duration_sec')}s · {res.get('scenes')} scenes · "
                           f"{res.get('resolution')} · {res.get('size_mb')} MB{frames_note}")
            files = run.get("files", {})
            if "final_episode.mp4" in files:
                st.video(files["final_episode.mp4"])
                cols = st.columns(4)
                cols[0].download_button("⬇ final_episode.mp4", files["final_episode.mp4"], "final_episode.mp4", "video/mp4")
                if "captions.srt" in files:
                    cols[1].download_button("⬇ captions.srt", files["captions.srt"], "captions.srt")
                if "thumbnail.jpg" in files:
                    cols[2].download_button("⬇ thumbnail.jpg", files["thumbnail.jpg"], "thumbnail.jpg", "image/jpeg")
                if "scenes.json" in files:
                    cols[3].download_button("⬇ scenes.json", files["scenes.json"], "scenes.json")
                if "storyboard.jpg" in files:
                    st.image(files["storyboard.jpg"], caption="FLUX.3 Klein reference starting frames", use_container_width=True)
                if "style_sheet.json" in files:
                    with st.expander("🎨 Story & characters style sheet (used for the FLUX.3 frames)"):
                        try:
                            st.json(json.loads(files["style_sheet.json"]))
                        except Exception:
                            st.code(files["style_sheet.json"].decode("utf-8", "ignore"))
                        st.download_button("⬇ style_sheet.json", files["style_sheet.json"], "style_sheet.json")
                if "storyboard.jpg" in files:
                    st.download_button("⬇ storyboard.jpg", files["storyboard.jpg"], "storyboard.jpg", "image/jpeg")
                if res.get("flux_errors"):
                    st.warning(f"FLUX.3 stage notes: {json.dumps(res['flux_errors'])[:500]}")
            elif res.get("resolution") != "smoke-test":
                st.warning("The run finished but the video file could not be downloaded. Open the notebook's Output tab on Kaggle.")
            if res.get("resolution") != "smoke-test" and not res.get("captions_burned"):
                st.caption("Captions were not burned into this video (none detected, or captions are off).")
        else:
            st.error(f"Run failed: {res.get('error', 'unknown error')}")
            if res.get("trace"):
                with st.expander("Traceback"):
                    st.code(res["trace"])
        if run.get("log"):
            with st.expander("Kaggle log (tail)"):
                st.code(run["log"])
        if st.button("Clear run"):
            clear_active_run()
            st.rerun()
    else:
        b1, b2 = st.columns(2)
        if b1.button("Check now"):
            run["last_checked"] = 0
            st.rerun(scope="fragment")
        if b2.button("Stop watching"):
            clear_active_run()
            st.rerun()
        st.info("Rendering on Kaggle. This monitor refreshes automatically every 30s without blocking the UI. "
                "(Stopping the watch does not stop the Kaggle run.)")


# =======================================================================================
# UI
# =======================================================================================
st.title("🎬 AutoDrama Studio")
st.caption("Story idea → Gemini shot list → LTX-2.5 on Kaggle (video + audio) → stitched episode back here")

monitor = st.container()
ss = st.session_state
ss.setdefault("ver", 0)
ss.setdefault("_secrets", {})

if "run" not in ss and "ref" in st.query_params:
    # NEW: Try to restore persisted run state from disk (cross-device sync)
    persisted = load_run_state(st.query_params["ref"])
    if persisted:
        ss["run"] = persisted
    else:
        try:
            started_val = float(st.query_params.get("started", time.time() - STALE_GRACE_SECONDS - 1))
        except Exception:
            started_val = time.time() - STALE_GRACE_SECONDS - 1
        ss["run"] = {
            "run_id": st.query_params.get("run_id") or None,
            "ref": st.query_params["ref"],
            "started": started_val,
            "last_checked": 0,
            "status": "…",
            "done": False,
    }

with st.sidebar:
    st.header("Settings")
    def _missing_secrets():
        m = []
        if not secret("GEMINI_API_KEY"):
            m.append("GEMINI_API_KEY")
        if not secret("KAGGLE_USERNAME"):
            m.append("KAGGLE_USERNAME")
        if not (secret("KAGGLE_KEY") or secret("KAGGLE_API_TOKEN")):
            m.append("KAGGLE_KEY")
        return m

    missing_init = _missing_secrets()
    with st.expander("API credentials (optional override)", expanded=bool(missing_init)):
        st.caption("Configured via Streamlit Secrets by default; enter values here to override for this session.")
        for key_name, is_pw in (("GEMINI_API_KEY", True), ("KAGGLE_USERNAME", False), ("KAGGLE_KEY", True)):
            val = st.text_input(key_name, value=ss["_secrets"].get(key_name, ""),
                                type="password" if is_pw else "default", key=f"ov_{key_name}")
            if val.strip():
                ss["_secrets"][key_name] = val.strip()
            else:
                ss["_secrets"].pop(key_name, None)
    missing = _missing_secrets()
    if missing:
        st.error("Missing secrets: " + ", ".join(missing))
    gemini_model = st.selectbox("Gemini model", GEMINI_MODELS, index=len(GEMINI_MODELS) - 1,
                                help="Gemini model used for the story, characters style sheet, shot list and FLUX start-frame prompts.")

    st.subheader("FLUX.3 Klein start frames")
    flux_enabled = st.checkbox("Generate reference starting frames with FLUX.3 Klein", True,
                               help="Runs the FLUX.3 Klein engine from jalo1234/flux-3-klein-unlimited inside the Kaggle notebook "
                                    "(before LTX-2.5 loads) to draw a character style-sheet reference and one starting frame per scene.")
    flux_steps = st.slider("FLUX steps", 4, 30, 16, help="16 is what the step-distilled FLUX.3 Klein model is tuned for.")

    st.subheader("LTX-2.5 render")
    resolution = st.selectbox("Resolution", RESOLUTIONS, index=1, help="480p + 5 s is the sweet spot on a T4.")
    aspect = st.selectbox("Aspect ratio", ASPECTS, index=1,
                          help="9:16 Portrait is the format of viral short dramas (Shorts / Reels / TikTok / ReelShort). "
                               "FLUX frames are drawn at this ratio; image-to-video clips follow the start frame's ratio.")
    steps = st.slider("Denoising steps", 4, 8, 8)
    seed = st.number_input("Seed (-1 = random)", -1, 2**31 - 1, -1)
    style = st.text_input("Style suffix (added to every prompt)", "Cinematic, moody low-key lighting, film grain, vertical 9:16 framing.")
    hard_cut_start = st.radio("On a hard cut, start from", ["reference", "text"], format_func=lambda x: {
        "reference": "the character reference image", "text": "text only (new location)"}[x],
        help="Only used for scenes that have no FLUX.3 starting frame.")

    st.subheader("Consistency & quality gates")
    require_frames = st.checkbox("Abort before rendering if any FLUX start frame is missing", True,
                                 help="Without start frames every shot is pure text-to-video and the faces/location change between shots. "
                                      "This stops the run early (before the 40 GB weight copy and the LTX render) so no GPU hours are wasted.")
    candidates = st.slider("Candidates per shot (best-of-N)", 1, 3, 2,
                           help="Each shot is rendered up to N times with different seeds and the best one is kept "
                                "(face match to the character sheet + the scripted line really spoken). Stops early once a candidate passes.")
    face_gate = st.checkbox("Face-match gate (facenet)", True, help="Scores every candidate against the character reference faces; best-effort (skipped if the model can't be installed).")
    speech_gate = st.checkbox("Speech gate (faster-whisper)", True, help="Checks that the scripted line is actually spoken in the clip and measures when it ends.")
    face_threshold = st.slider("Face-match threshold", 0.20, 0.80, 0.45, 0.01,
                               help="Cosine similarity (VGGFace2). Candidates below it are retried while attempts remain; the best one is always kept.")

    st.subheader("Viral finishing")
    trim_to_speech = st.checkbox("Trim every clip to the action (cut dead air)", True,
                                 help="Keeps each 5 s generation only as long as the line + reaction needs (~2.5-4.5 s) for a faster cut rhythm.")
    punch_zoom = st.checkbox("Slow push-in on hook / reversal / payoff shots", True)
    caption_style = st.selectbox("Captions", ["Big centre + speaker name (viral)", "Classic bottom"], index=0)
    show_overlays = st.checkbox("On-screen premise / reveal / next-episode text", True,
                                help="Adds the premise line in shot 1, each shot's text_overlay, and the next-episode hook on the last shot.")
    music = st.checkbox("Synth tension bed + impact hits", True,
                        help="Generated locally with ffmpeg (no copyright issues): low drone, pulse, and a bass hit on reversal/payoff shots.")

    st.subheader("Stitching")
    crossfade = st.slider("Crossfade between scenes (s)", 0.0, 1.0, 0.0, 0.1,
                          help="0 = hard cuts (viral dramas cut, they don't dissolve).")
    fade = st.slider("Fade out of the episode (s)", 0.0, 2.0, 0.2, 0.1)
    loudnorm = st.checkbox("Match loudness across scenes", True)
    captions = st.checkbox("Burn captions (faster-whisper)", True)
    whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=2)

    st.subheader("Kaggle")
    slug = st.text_input("Kernel slug", "autodrama-ltx-runner")
    ds_raw = st.text_input(
        "Cached model datasets (required for GPU runs)",
        "jalo1234/ltx25-weights",
        placeholder="user/ltx25-weights-1, user/ltx25-weights-2",
        help="Comma-separated Kaggle dataset slugs (or URLs) attached to /kaggle/input so Step 1 copies the 40 GB weights to local scratch. Without them the GPU run stops at Step 1 in about a second instead of downloading ~40 GB.",
    )
    flux_ds_raw = st.text_input(
        "Cached FLUX.3 weights dataset (optional)", "",
        placeholder="username/flux3-weights",
        help="Optional Kaggle dataset holding flux3-image-klein-int8-convrot.safetensors, qwen3vl_4b_int8_convrot.safetensors and flux2-vae.safetensors; "
             "if attached, the FLUX stage copies them instead of downloading ~11 GB from Hugging Face.",
    )
    kernel_src_raw = st.text_input(
        "Mounted kernel sources (optional)", FLUX_KERNEL_SOURCE,
        help="Kernel outputs attached to /kaggle/input (pre-generated start frames or FLUX weights are reused first). "
             "Kaggle only accepts kernel sources that have completed a run; otherwise the same FLUX.3 Klein engine is run inside the LTX notebook.",
    )

    def _parse_slugs(raw: str, url_marker: str = "kaggle.com/datasets/") -> list[str]:
        out = []
        for s in raw.split(","):
            s = s.strip().rstrip("/")
            if url_marker in s:
                s = s.split(url_marker, 1)[1]
            parts = [p for p in s.split("/") if p]
            if len(parts) >= 2:
                out.append(f"{parts[0]}/{parts[1]}")
        return out

    dataset_sources = _parse_slugs(ds_raw)
    for s in _parse_slugs(flux_ds_raw, "kaggle.com/datasets/"):
        if s not in dataset_sources:
            dataset_sources.append(s)
    kernel_sources = _parse_slugs(kernel_src_raw, "kaggle.com/code/")
    if st.button("Test Kaggle connection", disabled=not (secret("KAGGLE_USERNAME") and (secret("KAGGLE_KEY") or secret("KAGGLE_API_TOKEN")))):
        ok_k, out_k = run_kaggle(["kernels", "list", "--mine", "--page-size", "1"], timeout=30)
        if ok_k:
            st.success("Kaggle API connected.")
        else:
            st.error(f"Kaggle connection failed: {out_k.strip()}")
    with st.expander("Reattach to a run"):
        default_user = secret("KAGGLE_USERNAME") or "username"
        ref_in = st.text_input("user/kernel-slug", f"{default_user}/{slugify(slug)}")
        if st.button("Watch this kernel"):
            set_active_run({"run_id": None, "ref": ref_in.strip(), "started": time.time() - STALE_GRACE_SECONDS - 1,
                            "last_checked": 0, "status": "…", "done": False})
            st.rerun()

# ---- 0 · Pre-flight Checks (step-by-step verification) ----
with st.expander("0 · Pre-flight verification (test Secrets, Gemini, Kaggle & CPU smoke test)", expanded=False):
    c_s, c_g, c_k, c_m = st.columns(4)
    has_gem = bool(secret("GEMINI_API_KEY"))
    has_ku = bool(secret("KAGGLE_USERNAME"))
    has_kk = bool(secret("KAGGLE_KEY") or secret("KAGGLE_API_TOKEN"))
    tok_kind = "KGAT token" if (secret("KAGGLE_API_TOKEN") or secret("KAGGLE_KEY").startswith("KGAT_")) else "legacy key"
    c_s.metric("1. Secrets", "Ready" if (has_gem and has_ku and has_kk) else "Missing")
    c_s.caption(f"Gemini: {'ok' if has_gem else 'missing'} · Kaggle: {'ok (' + tok_kind + ')' if (has_ku and has_kk) else 'missing'}")

    if c_g.button("2. Test Gemini API", disabled=not has_gem):
        try:
            from google import genai
            client = genai.Client(api_key=secret("GEMINI_API_KEY"))
            r = client.models.generate_content(model=gemini_model, contents="Reply with OK")
            ss["pf_gemini"] = (True, f"Gemini OK ({gemini_model}): {(r.text or '').strip()[:40]}")
        except Exception as e:
            ss["pf_gemini"] = (False, f"Gemini failed: {e}")
    if "pf_gemini" in ss:
        (c_g.success if ss["pf_gemini"][0] else c_g.error)(ss["pf_gemini"][1])

    if c_k.button("3. Test Kaggle Auth", disabled=not (has_ku and has_kk)):
        ok_k, out_k = run_kaggle(["kernels", "list", "--mine", "--page-size", "1"], timeout=30)
        ss["pf_kaggle"] = (ok_k, "Kaggle auth OK" if ok_k else out_k.strip())
    if "pf_kaggle" in ss:
        (c_k.success if ss["pf_kaggle"][0] else c_k.error)(ss["pf_kaggle"][1])

    # NEW: Test CUDA availability
    if c_k.button("3b. Test CUDA Availability", disabled=not (has_ku and has_kk)):
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            gpu_count = torch.cuda.device_count() if cuda_ok else 0
            if cuda_ok:
                gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
                ss["pf_cuda"] = (True, f"CUDA available • {gpu_count} GPU(s): {', '.join(gpu_names)}")
            else:
                ss["pf_cuda"] = (False, "CUDA not available - GPU drivers not accessible in this environment")
        except ImportError:
            ss["pf_cuda"] = (False, "PyTorch not installed")
    if "pf_cuda" in ss:
        (c_k.success if ss["pf_cuda"][0] else c_k.error)(ss["pf_cuda"][1])

    smoke_disabled = not (has_ku and has_kk) or bool(ss.get("run") and not ss["run"].get("done"))
    if c_m.button("4. Run CPU Smoke Test", disabled=smoke_disabled,
                   help="Pushes a tiny CPU-only notebook to Kaggle to verify push, polling, and output download before GPU."):
        smoke_id = uuid.uuid4().hex[:10]
        smoke_slug = f"{slugify(slug)}-smoke-test"
        with st.spinner("Pushing CPU smoke-test notebook to Kaggle…"):
            ok_sm, out_sm = push_kernel(build_smoke_notebook(smoke_id), smoke_slug, enable_gpu=False)
        if ok_sm:
            set_active_run({"run_id": smoke_id, "ref": f"{secret('KAGGLE_USERNAME')}/{smoke_slug}",
                            "started": time.time(), "last_checked": 0, "status": "QUEUED", "done": False})
            st.rerun()
        else:
            c_m.error(f"Smoke test push failed: {out_sm}")

# ---- 1 · Story ----
st.header("1 · Story")
col_a, col_b = st.columns([3, 1])
idea = col_a.text_area("Story idea or episode outline", height=150,
                       placeholder="A lighthouse keeper discovers the light has been signalling someone for years…")
with col_b:
    n_scenes = st.slider("Scenes", 2, 12, 7)
    genre = st.text_input("Genre / tone", "Viral short drama: hidden identity, humiliation then power reversal")

if st.button("✨ Generate story, style sheet & shot list with Gemini", type="primary",
             disabled=not idea.strip() or not secret("GEMINI_API_KEY")):
    _prog = st.empty()
    with st.spinner(f"Gemini ({gemini_model}) is writing the story (3 passes)…"):
        try:
            ss.shot = generate_shot_list(idea.strip(), n_scenes, genre, gemini_model, progress=lambda m: _prog.caption(m))
            ss.ver += 1
        except Exception as e:
            st.error(f"Gemini request failed: {e}")
    _prog.empty()

# ---- 2 · Story & characters style sheet ----
ref_file = None
shot = ss.get("shot")
if shot:
    v = ss.ver
    st.header("2 · Story & characters style sheet")
    st.caption("Written by Gemini, editable here. FLUX.3 Klein uses it to draw the character reference sheet and each scene's "
               "starting frame; LTX-2.5 then animates every starting frame into video with audio.")
    shot["episode_title"] = st.text_input("Episode title", shot.get("episode_title", ""), key=f"{v}_title")
    shot["logline"] = st.text_input("Logline", shot.get("logline", ""), key=f"{v}_logline")
    shot["story_for_a_stranger"] = st.text_area("Story in 2-3 sentences (what a first-time viewer should understand)",
                                                shot.get("story_for_a_stranger", ""), key=f"{v}_stranger", height=80)
    pc1, pc2 = st.columns(2)
    shot["premise_overlay"] = pc1.text_input("Premise overlay (on screen at second 0, ≤ 9 words)", shot.get("premise_overlay", ""), key=f"{v}_premise")
    shot["next_episode_hook"] = pc2.text_input("Next-episode hook (on screen over the last shot, ≤ 8 words)", shot.get("next_episode_hook", ""), key=f"{v}_hook")
    if shot.get("_beat_sheet"):
        with st.expander("Beat sheet (after script-doctor pass)"):
            st.text(shot["_beat_sheet"])
    sheet = shot.setdefault("style_sheet", {})
    sheet.setdefault("characters", [])
    a, b = st.columns(2)
    sheet["visual_style"] = a.text_area("Visual style (art direction, palette, lighting, lens, film look)",
                                        sheet.get("visual_style", ""), key=f"{v}_vstyle", height=100)
    sheet["palette_lighting"] = b.text_area("Palette & lighting", sheet.get("palette_lighting", ""),
                                            key=f"{v}_palette", height=100)
    c, d = st.columns(2)
    sheet["camera_lens"] = c.text_input("Camera & lens", sheet.get("camera_lens", ""), key=f"{v}_lens")
    sheet["negative_prompt"] = d.text_input("FLUX negative prompt", sheet.get("negative_prompt", ""), key=f"{v}_neg")
    st.markdown("**Characters**")
    for ci, ch in enumerate(sheet["characters"]):
        with st.expander(f"Character {ci + 1}: {ch.get('name') or 'Unnamed'} — {ch.get('role', '')}", expanded=(ci == 0)):
            p, q = st.columns([1, 2])
            ch["name"] = p.text_input("Name", ch.get("name", ""), key=f"{v}_cname{ci}")
            ch["role"] = p.text_input("Role", ch.get("role", ""), key=f"{v}_crole{ci}")
            ch["voice"] = q.text_input("Voice (spoken by LTX)", ch.get("voice", ""), key=f"{v}_cvoice{ci}")
            ch["appearance"] = st.text_area("Appearance (age, face, hair, build)", ch.get("appearance", ""),
                                            key=f"{v}_capp{ci}", height=70)
            ch["wardrobe"] = st.text_area("Wardrobe", ch.get("wardrobe", ""), key=f"{v}_cwar{ci}", height=70)
            ch["signature_features"] = st.text_input("Signature features (survive every angle)", ch.get("signature_features", ""), key=f"{v}_csig{ci}")
            ch["short_visual_tag"] = st.text_input("Short visual tag (how the video model tells who is speaking)", ch.get("short_visual_tag", ""), key=f"{v}_ctag{ci}")
            ch["sheet_prompt"] = st.text_area("FLUX character reference-sheet prompt", ch.get("sheet_prompt", ""),
                                              key=f"{v}_csheet{ci}", height=110)
    st.markdown("**Locations (locked look, drawn once as an empty plate and reused as a reference for every shot)**")
    sheet.setdefault("locations", [])
    for li, lo in enumerate(sheet["locations"]):
        with st.expander(f"Location {li + 1}: {lo.get('name') or 'Unnamed'}", expanded=(li == 0)):
            lo["name"] = st.text_input("Name", lo.get("name", ""), key=f"{v}_lname{li}")
            lo["description"] = st.text_area("Locked description (time of day, weather, materials, light direction)", lo.get("description", ""),
                                             key=f"{v}_ldesc{li}", height=80)
            lo["plate_prompt"] = st.text_area("FLUX empty-plate prompt", lo.get("plate_prompt", ""), key=f"{v}_lplate{li}", height=80)
    shot["character_description"] = st.text_area("Main character look + voice (prepended to every LTX scene prompt)",
                                                 shot.get("character_description", ""), key=f"{v}_char", height=70)
    st.markdown("**Reference image (optional)**")
    ref_file = st.file_uploader("Upload a character reference image to use as <ref_image_0> instead of the FLUX-generated "
                                "character sheet. Leave empty and FLUX.3 draws the character sheet from the style sheet above.",
                                type=["png", "jpg", "jpeg", "webp"], key=f"{v}_ref")
    if ref_file:
        st.image(ref_file, width=220)

    # ---- 3 · Shot list ----
    st.header("3 · Shot list (editable)")
    for i, sc in enumerate(shot["scenes"]):
        with st.expander(f"Scene {i + 1}: {sc['title']} · {sc['duration_sec']}s", expanded=(i == 0)):
            l, r = st.columns(2)
            sc["visual_prompt"] = l.text_area("LTX motion / action prompt (visual_prompt)", sc["visual_prompt"],
                                              key=f"{v}_vp{i}", height=110)
            sc["camera"] = r.text_input("Camera", sc["camera"], key=f"{v}_cam{i}")
            sc["duration_sec"] = r.select_slider("Duration (s)", [2, 3, 5, 8, 10], sc["duration_sec"], key=f"{v}_dur{i}")
            sc["continues_from_previous"] = r.checkbox("Continue from previous scene's last frame (only if no FLUX frame)",
                                                       sc["continues_from_previous"] and i > 0,
                                                       key=f"{v}_cont{i}", disabled=(i == 0))
            if sc.get("viewer_learns"):
                st.caption(f"Viewer learns: {sc['viewer_learns']}")
            _names = [c.get("name", "") for c in sheet["characters"] if c.get("name")]
            _locs = [x.get("name", "") for x in sheet["locations"] if x.get("name")] or [sc.get("location", "")]
            e1, e2, e3 = st.columns(3)
            sc["story_function"] = e1.selectbox("Story function", list(_FUNCTIONS), index=list(_FUNCTIONS).index(sc.get("story_function", "escalation"))
                                                if sc.get("story_function") in _FUNCTIONS else 2, key=f"{v}_fn{i}")
            sc["shot_type"] = e2.selectbox("Shot type", list(_SHOT_TYPES), index=list(_SHOT_TYPES).index(sc.get("shot_type", "medium"))
                                           if sc.get("shot_type") in _SHOT_TYPES else 1, key=f"{v}_st{i}",
                                           help="The face gates only run on close / medium / two-shot / reaction / ots.")
            sc["location"] = e3.selectbox("Location", _locs, index=_locs.index(sc["location"]) if sc.get("location") in _locs else 0, key=f"{v}_loc{i}")
            sc["characters_in_frame"] = st.multiselect("Named characters in frame (the speaker must be one of them)", _names,
                                                       default=[n for n in sc.get("characters_in_frame", []) if n in _names], key=f"{v}_cif{i}")
            f1, f2, f3 = st.columns(3)
            sc["background_extras"] = f1.text_input("Unnamed people visible (empty = nobody else)", sc.get("background_extras", ""), key=f"{v}_ext{i}")
            sc["text_overlay"] = f2.text_input("On-screen text added in editing", sc.get("text_overlay", ""), key=f"{v}_ovl{i}")
            sc["use_sec"] = f3.slider("Seconds kept in the cut", 2.0, float(sc["duration_sec"]), min(float(sc.get("use_sec", 3.5)), float(sc["duration_sec"])), 0.1, key=f"{v}_use{i}")
            sc["image_prompt"] = st.text_area("🎨 FLUX.3 start-frame prompt (opening still for this scene)",
                                              sc.get("image_prompt", ""), key=f"{v}_ip{i}", height=100)
            dtxt = "\n".join(f"{d['speaker']}: {d['line']}" for d in sc["dialogue"])
            sc["dialogue"] = parse_dialogue(l.text_area("Dialogue (one `Speaker: line` per row, spoken by LTX; the speaker must be in frame)", dtxt, key=f"{v}_dlg{i}"))
            cues = r.text_area("Sound cues (one per row)", "\n".join(sc["sound_cues"]), key=f"{v}_snd{i}")
            sc["sound_cues"] = [c.strip() for c in cues.splitlines() if c.strip()]
        words = sum(len(d["line"].split()) for d in sc["dialogue"])
        if words > 2.8 * sc["duration_sec"]:
            st.caption(f"⚠ Scene {i + 1}: {words} words may not fit in {sc['duration_sec']}s of speech.")

    _warns = lint_shot_list(shot)
    if _warns:
        with st.expander(f"⚠ {len(_warns)} script check(s) - fix these before rendering", expanded=True):
            for w_ in _warns:
                st.warning(w_)
    else:
        st.success("Script checks passed: hook, clarity, speaker-on-camera, no readable text, cliffhanger.")

    with st.expander("Raw JSON (scenes.json)"):
        st.json(shot)

    # ---- 4 · Render ----
    st.header("4 · Render")
    problems = []
    if missing:
        problems.append("Add the missing secrets.")
    if not dataset_sources:
        problems.append("Attach the LTX-2.5 weights dataset under Kaggle → Cached model datasets. GPU runs stop at Step 1 without it instead of downloading ~40 GB.")
    if require_frames and not flux_enabled:
        problems.append("'Abort if a FLUX start frame is missing' needs FLUX start frames enabled (otherwise every shot is text-to-video and faces will not match).")
    if ss.get("run") and not ss["run"].get("done"):
        problems.append("A run is already in progress.")
    for p in problems:
        st.warning(p)
    st.caption(f"Pipeline: Gemini ({gemini_model}) → FLUX.3 Klein start frames ({'on' if flux_enabled else 'off'}) → "
               f"LTX-2.5 image-to-video, best of {candidates} ({resolution}, {steps} steps) → gates → trim, captions, music & stitch.")

    def make_payload(run_id: str, with_image: bool) -> dict:
        return {
            "run_id": run_id,
            "character_image_b64": prep_reference(ref_file) if (ref_file and with_image) else "",
            "style_sheet": shot.get("style_sheet") or {},
            "scenes": shot["scenes"],
            "config": {
                "resolution": resolution, "aspect": aspect, "steps": int(steps), "seed": int(seed),
                "character_description": shot["character_description"], "style": style,
                "hard_cut_start": hard_cut_start, "captions": captions, "whisper_model": whisper_model,
                "crossfade": float(crossfade), "fade": float(fade), "loudnorm": loudnorm,
                "require_start_frames": bool(require_frames), "candidates": int(candidates),
                "face_gate": bool(face_gate), "speech_gate": bool(speech_gate), "face_threshold": float(face_threshold),
                "trim_to_speech": bool(trim_to_speech), "punch_zoom": bool(punch_zoom), "caption_style": caption_style,
                "show_overlays": bool(show_overlays), "music": bool(music),
                "premise_overlay": shot.get("premise_overlay", ""), "next_episode_hook": shot.get("next_episode_hook", ""),
                "flux": {
                    "enabled": bool(flux_enabled), "steps": int(flux_steps), "cfg": 1.0, "sampler": "euler",
                    "scheduler": "simple", "megapixels": 1.0, "use_reference": True, "seed": int(seed),
                    "negative_prompt": (shot.get("style_sheet") or {}).get("negative_prompt", ""),
                },
            },
        }

    if st.button("🚀 Push to Kaggle and render", type="primary", disabled=bool(problems)):
        # NEW: Block GPU push if CUDA is not available locally
        try:
            import torch
            if not torch.cuda.is_available():
                st.error("⚠ CUDA not available - GPU drivers not accessible in this environment. "
                         "The model load will hang on Kaggle. Use the CPU smoke test first, "
                         "or ensure your local environment has CUDA drivers installed.")
                st.stop()
        except ImportError:
            pass  # torch not installed yet
        run_id = uuid.uuid4().hex[:10]
        try:
            nb = build_notebook(make_payload(run_id, True))
        except Exception as e:
            st.error(f"Could not build the notebook: {e}")
            st.stop()
        with st.spinner("Pushing notebook to Kaggle…"):
            ok, out = push_kernel(nb, slugify(slug), enable_gpu=True, dataset_sources=dataset_sources,
                                  kernel_sources=kernel_sources)
        if ok:
            set_active_run({"run_id": run_id, "ref": f"{secret('KAGGLE_USERNAME')}/{slugify(slug)}",
                            "started": time.time(), "last_checked": 0, "status": "QUEUED", "done": False})
            st.rerun()
        else:
            st.error("Kaggle push failed:")
            st.code(out)

    with st.expander("Download the generated notebook (debug)"):
        if st.checkbox("Prepare debug notebook for download"):
            st.download_button("notebook.ipynb", json.dumps(build_notebook(make_payload("debug", False))), file_name="notebook.ipynb")


# ---- Monitor (rendered into the container at the top) ----
@st.fragment(run_every=POLL_SECONDS)
def watch_run():
    r = st.session_state.get("run")
    if not r or r.get("done"):
        return
    if time.time() - r.get("last_checked", 0) >= POLL_SECONDS:
        with st.spinner("Checking Kaggle…"):
            poll_once(r)
    render_monitor(r)
    if r.get("done"):
        st.rerun()


run = ss.get("run")
if run:
    with monitor:
        if run.get("done"):
            render_monitor(run)
        else:
            watch_run()
        st.divider()
