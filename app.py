import csv
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
from pathlib import Path
from typing import Optional

from adaption import Adaption
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from engine import CanopyEngine

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

ART_DIR = BASE_DIR / "artifacts"
RESULTS_FILE = ART_DIR / "results.json"
CONFIG_FILE = ART_DIR / "config.json"
KNOWN_SPECIES_FILE = ART_DIR / "known_species.json"
VERIFIED_CSV = ART_DIR / "verified_discoveries.csv"
ADAPTION_STATE_FILE = ART_DIR / "adaption_state.json"
DEMO_AUDIO_FILE = ART_DIR / "demo_overlap.wav"
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
(ART_DIR / "spectrograms").mkdir(parents=True, exist_ok=True)

AI_MODEL = os.getenv("ADAPTION_MODEL", "qwen3.5-4b").strip() or "qwen3.5-4b"
AI_TIMEOUT_SECONDS = 4.0
AI_MAX_TOKENS = 150

api_key = os.getenv("ADAPTION_API_KEY", "").strip()
ai_client = None
if api_key:
    try:
        ai_client = Adaption(api_key=api_key, timeout=AI_TIMEOUT_SECONDS, max_retries=0)
    except Exception:
        ai_client = None

adaption_meta = {}
if ADAPTION_STATE_FILE.exists():
    try:
        adaption_meta = json.loads(ADAPTION_STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        adaption_meta = {}

app = FastAPI(title="Beyond the Canopy API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.mount("/static/spectrograms", StaticFiles(directory=str(ART_DIR / "spectrograms")), name="spectrograms")
app.mount("/static/charts", StaticFiles(directory=str(ART_DIR)), name="charts")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

STATE = {
    "metrics": {},
    "eval_metrics": {},
    "known_species_count": 0,
    "observations": [],
    "umap_points": [],
    "clusters": [],
}
_engine: Optional[CanopyEngine] = None


def _count_known_species() -> int:
    if KNOWN_SPECIES_FILE.exists():
        try:
            data = json.loads(KNOWN_SPECIES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return len(data)
        except Exception:
            pass
    return 0


def load_state():
    if RESULTS_FILE.exists():
        data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        for k in STATE:
            if k in data:
                STATE[k] = data[k]
    if not STATE.get("known_species_count"):
        STATE["known_species_count"] = _count_known_species()


def save_state():
    RESULTS_FILE.write_text(json.dumps(STATE, indent=2), encoding="utf-8")


def get_engine() -> CanopyEngine:
    global _engine
    if _engine is None:
        _engine = CanopyEngine(ART_DIR)
    return _engine


def _load_known_species_names() -> list[str]:
    if KNOWN_SPECIES_FILE.exists():
        try:
            data = json.loads(KNOWN_SPECIES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(item.get("name", "")) for item in data if item.get("name")]
        except Exception:
            pass
    return []


def _call_adaption_once(instructions: str, prompt: str, previous_response_id: Optional[str], store: bool):
    kwargs = {
        "model": AI_MODEL,
        "instructions": instructions,
        "input": prompt,
        "max_output_tokens": AI_MAX_TOKENS,
        "temperature": 0.2,
        "store": store,
        "timeout": AI_TIMEOUT_SECONDS,
    }
    if previous_response_id:
        kwargs["previous_response_id"] = previous_response_id
    resp = ai_client.responses.create(**kwargs)
    return resp.output_text, getattr(resp, "id", None)


def ask_adaption(instructions: str, prompt: str, previous_response_id: Optional[str] = None, store: bool = False):
    if ai_client is None:
        return "ADAPTION_API_KEY missing in .env", None
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(_call_adaption_once, instructions, prompt, previous_response_id, store)
    try:
        return future.result(timeout=AI_TIMEOUT_SECONDS)
    except FuturesTimeoutError:
        future.cancel()
        return f"Adaption AI error: timeout after {AI_TIMEOUT_SECONDS:.0f}s", None
    except Exception as e:
        return f"Adaption AI error: {e}", None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _local_observation_fallback(obs: dict) -> str:
    bucket = obs.get("bucket", "unknown")
    hab = str(obs.get("habitat", "unknown habitat")).replace("_", " ")
    elev = obs.get("elevation_m", "unknown")
    dets = obs.get("detections") or []
    if bucket == "known":
        sp = obs.get("predicted_species") or obs.get("closest_known") or "known species"
        extra = " This location is outside its normal habitat or elevation range." if obs.get("habitat_anomaly") else ""
        return f"Matched known species {sp} in {hab} at {elev}m.{extra}"
    if bucket == "noise":
        return f"Filtered out as background noise (wind/rain) in {hab} at {elev}m with no clear animal call."
    if bucket == "ambiguous":
        return f"Detected mixed or overlapping signals ({len(dets)} active band(s)) in {hab} at {elev}m. Flagged for quick review."
    closest = obs.get("closest_known") or "none"
    return f"Potential unknown species detected in {hab} at {elev}m (closest known reference: {closest}). Added for follow-up grouping and review."


def _local_copilot_fallback(question: str) -> str:
    q = (question or "").lower()
    m = STATE.get("metrics", {})
    total = m.get("total", len(STATE.get("observations", [])))
    known = m.get("known", 0)
    unknown = m.get("unknown", 0)
    noise = m.get("noise", 0)
    ambig = m.get("ambiguous", 0)
    clusters = STATE.get("clusters", [])
    species = _load_known_species_names()

    if any(k in q for k in ("noise", "wind", "rain", "filter")):
        auc = STATE.get("eval_metrics", {}).get("noise_gate_roc_auc")
        auc_txt = f" (noise-gate ROC-AUC {auc})" if auc is not None else ""
        return f"{noise} out of {total} recordings were filtered out as background wind or rain{auc_txt}. The remaining {total - noise} clips passed through for species identification."

    if any(k in q for k in ("unusual", "anomaly", "location", "habitat", "ambiguous", "overlap", "mixed")):
        anomalies = [o for o in STATE.get("observations", []) if o.get("habitat_anomaly")]
        ambigs = [o for o in STATE.get("observations", []) if o.get("bucket") == "ambiguous"]
        parts = []
        if anomalies:
            top = anomalies[0]
            parts.append(f"{len(anomalies)} unusual location alert: {top.get('obs_id')} ({top.get('predicted_species')}) at {top.get('habitat')} {top.get('elevation_m')}m.")
        else:
            parts.append("No unusual location alerts found.")
        if ambigs:
            top_a = ambigs[0]
            parts.append(f"{len(ambigs)} mixed/overlapping recording: {top_a.get('obs_id')} ({top_a.get('mode')}).")
        return " ".join(parts)

    if any(k in q for k in ("first", "priority", "mystery", "cluster", "check", "inspect")):
        if clusters:
            top_c = clusters[0]
            mod = "audio" if top_c.get("modality") == "audio" else "image"
            return (
                f"Scientists should inspect Cluster {top_c.get('cluster_id')} ({mod}) first — "
                f"it has {top_c.get('sightings')} sightings and the highest priority score ({top_c.get('priority_score')}). "
                f"There are {len(clusters)} mystery groups total across {unknown} unknown recordings."
            )

    sp_list = ", ".join(species) if species else "none listed"
    return (
        f"Across {total} recordings: {known} matched known species ({sp_list}), "
        f"{unknown} were flagged as unknown across {len(clusters)} mystery groups, "
        f"{noise} wind/rain clips were ignored, and {ambig} need review."
    )


load_state()


class ActionReq(BaseModel):
    cluster_id: int
    action: str
    label: str = ""


class CopilotReq(BaseModel):
    question: str
    previous_response_id: Optional[str] = None


class ConfigPatch(BaseModel):
    thresholds: Optional[dict] = None
    clustering: Optional[dict] = None


def _is_adaption_error(text: str) -> bool:
    return (
        not text
        or text == "ADAPTION_API_KEY missing in .env"
        or text.startswith("Adaption AI error:")
    )


def _record_observation(obs: dict, generate_brief: bool) -> str:
    ai_brief = ""
    if generate_brief:
        t0 = time.perf_counter()
        compact = {
            "id": obs.get("obs_id"),
            "bucket": obs.get("bucket"),
            "species": obs.get("predicted_species") or obs.get("closest_known"),
            "habitat": obs.get("habitat"),
            "elev_m": obs.get("elevation_m"),
            "anomaly": obs.get("habitat_anomaly"),
            "p_bio": obs.get("p_biophony"),
            "bands": [d.get("band") for d in (obs.get("detections") or [])[:2]],
        }
        ai_brief, _ = ask_adaption(
            "You are a wildlife assistant. Summarize this single recording in 2 concise plain-English sentences using ONLY this JSON. Do not invent species names.",
            json.dumps(compact, separators=(",", ":")),
        )
        source = "adaption"
        if _is_adaption_error(ai_brief):
            ai_brief = _local_observation_fallback(obs)
            source = "local_fallback"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[AI] endpoint=identify model={AI_MODEL} source={source} elapsed_ms={elapsed_ms:.1f}", flush=True)
    else:
        ai_brief = _local_observation_fallback(obs)
    obs["ai_brief"] = ai_brief
    STATE["observations"].insert(0, obs)

    counts = {b: sum(1 for o in STATE["observations"] if o["bucket"] == b) for b in ("known", "unknown", "noise", "ambiguous")}
    STATE["metrics"].update({"total": len(STATE["observations"]), **counts})
    save_state()
    return ai_brief


@app.get("/")
def root():
    idx = STATIC_DIR / "index.html"
    return FileResponse(idx) if idx.exists() else {"status": "ok", "docs": "/docs"}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "observations": len(STATE["observations"]),
        "clusters": len(STATE["clusters"]),
        "known_species_count": STATE["known_species_count"],
        "metrics": STATE["metrics"],
        "adaption_ready": ai_client is not None,
        "adaption_dataset_id": adaption_meta.get("dataset_id"),
        "adaption_model": AI_MODEL,
        "engine_loaded": _engine is not None,
    }


@app.get("/api/dashboard")
def get_dashboard():
    return {
        "metrics": STATE["metrics"],
        "eval_metrics": STATE["eval_metrics"],
        "known_species_count": STATE["known_species_count"],
        "observations": STATE["observations"],
        "umap_points": STATE["umap_points"],
    }


@app.get("/api/clusters")
def get_clusters():
    return STATE["clusters"]


@app.get("/api/config")
def get_config():
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


@app.put("/api/config")
def update_config(patch: ConfigPatch):
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    if patch.thresholds:
        for k, v in patch.thresholds.items():
            try:
                cfg["thresholds"][k] = float(v)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"Invalid numeric value for threshold '{k}'.")
    if patch.clustering:
        for k, v in patch.clustering.items():
            try:
                if k in ("min_cluster_size", "umap_n_neighbors"):
                    iv = int(v)
                    if iv < 2:
                        raise HTTPException(status_code=400, detail=f"'{k}' must be >= 2.")
                    cfg["clustering"][k] = iv
                else:
                    cfg["clustering"][k] = float(v)
            except HTTPException:
                raise
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"Invalid numeric value for clustering '{k}'.")
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if _engine is not None:
        _engine.reload_config()
    return {"ok": True, "config": cfg}


@app.post("/api/analyze")
async def analyze_upload(
    audio: Optional[UploadFile] = File(None),
    image: Optional[UploadFile] = File(None),
    habitat: str = Form("shola_forest"),
    elevation_m: int = Form(1500),
    generate_brief: bool = Form(True),
    recluster_after: bool = Form(False),
):
    t0 = time.perf_counter()
    obs_id = f"LIVE_{uuid.uuid4().hex[:6].upper()}"
    img_path, aud_path = None, None

    if image and image.filename:
        raw_img = await image.read()
        if raw_img:
            safe_name = Path(image.filename).name.replace(" ", "_") or "live_scan.jpg"
            dest = UPLOAD_DIR / f"{obs_id}_{safe_name}"
            dest.write_bytes(raw_img)
            img_path = str(dest)

    if audio and audio.filename:
        raw_aud = await audio.read()
        if raw_aud:
            safe_name = Path(audio.filename).name.replace(" ", "_") or "live_capture.wav"
            dest = UPLOAD_DIR / f"{obs_id}_{safe_name}"
            dest.write_bytes(raw_aud)
            aud_path = str(dest)

    if not img_path and not aud_path:
        raise HTTPException(
            status_code=400,
            detail="No usable image or audio data received. Capture a camera frame, record audio, or choose a file.",
        )

    try:
        obs = await run_in_threadpool(get_engine().analyze, obs_id, img_path, aud_path, habitat, elevation_m)
    except Exception as exc:
        print(f"[ANALYZE] obs_id={obs_id} error={exc}", flush=True)
        raise HTTPException(status_code=400, detail=f"Could not analyze media: {exc}") from exc

    ai_brief = await run_in_threadpool(_record_observation, obs, generate_brief)

    if recluster_after and obs["bucket"] == "unknown":
        await run_in_threadpool(recluster_unknowns)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[ANALYZE] obs_id={obs_id} img={bool(img_path)} aud={bool(aud_path)} bucket={obs['bucket']} elapsed_ms={elapsed_ms:.1f}",
        flush=True,
    )
    return {"observation": obs, "ai_brief": ai_brief, "metrics": STATE["metrics"], "elapsed_ms": round(elapsed_ms, 1)}


@app.post("/api/analyze-demo")
async def analyze_demo(
    request: Request,
    generate_brief: Optional[bool] = Query(default=None),
):
    if not DEMO_AUDIO_FILE.exists():
        raise HTTPException(status_code=404, detail="Demo audio artifacts/demo_overlap.wav not found.")

    gen_brief = False if generate_brief is None else bool(generate_brief)
    if generate_brief is None:
        ctype = (request.headers.get("content-type") or "").lower()
        if "form" in ctype:
            form = await request.form()
            raw = form.get("generate_brief")
            if raw is not None:
                gen_brief = str(raw).strip().lower() in ("1", "true", "yes", "on")
        elif "json" in ctype:
            try:
                body = await request.json()
                if isinstance(body, dict) and "generate_brief" in body:
                    raw = body.get("generate_brief")
                    gen_brief = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("1", "true", "yes", "on")
            except Exception:
                pass

    obs_id = f"DEMO_OVERLAP_{uuid.uuid4().hex[:6].upper()}"
    obs = await run_in_threadpool(
        get_engine().analyze,
        obs_id,
        None,
        str(DEMO_AUDIO_FILE),
        "shola_forest",
        1900,
    )
    ai_brief = await run_in_threadpool(_record_observation, obs, gen_brief)
    return {"observation": obs, "ai_brief": ai_brief, "metrics": STATE["metrics"]}


@app.post("/api/recluster")
def recluster_unknowns():
    res = get_engine().recluster(STATE["observations"], STATE["clusters"])
    STATE["metrics"].update(res["metrics"])
    STATE["umap_points"] = res["umap_points"]
    STATE["clusters"] = res["clusters"]
    save_state()
    return {"ok": True, "metrics": STATE["metrics"], "clusters": len(STATE["clusters"])}


@app.post("/api/cluster-brief/{cluster_id}")
def generate_cluster_brief(cluster_id: int):
    target = next((c for c in STATE["clusters"] if c["cluster_id"] == cluster_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Cluster not found")
    samples = [o for o in STATE["observations"] if o["obs_id"] in target["sample_obs_ids"][:5]]
    clean_c = {k: target[k] for k in ("cluster_id", "modality", "sightings", "avg_novelty", "priority_score", "sample_obs_ids")}
    clean_s = [{k: s.get(k) for k in ("obs_id", "closest_known", "similarity", "margin", "habitat", "elevation_m", "p_biophony")} for s in samples]
    brief, _ = ask_adaption(
        "You are a wildlife biodiversity analyst. Write a 3-bullet field investigation brief using ONLY these metrics. Cite exact obs_ids and numbers. Never invent a species name.",
        json.dumps({"cluster": clean_c, "samples": clean_s}, indent=2),
    )
    if _is_adaption_error(brief):
        return {"ok": False, "cluster_id": cluster_id, "ai_brief": target.get("ai_brief", ""), "error": brief}
    target["ai_brief"] = brief
    save_state()
    return {"ok": True, "cluster_id": cluster_id, "ai_brief": brief}


@app.post("/api/scientist-action")
def scientist_action(req: ActionReq):
    target = next((c for c in STATE["clusters"] if c["cluster_id"] == req.cluster_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Cluster not found")
    if req.action == "relabel" and not req.label.strip():
        raise HTTPException(status_code=400, detail="Provide a species label before relabeling.")
    status_map = {"confirm_new": "confirmed_new", "relabel": "relabeled", "dismiss_noise": "dismissed_noise"}
    target["status"] = status_map.get(req.action, req.action)
    if req.label.strip():
        target["confirmed_label"] = req.label.strip()
    save_state()

    exists = VERIFIED_CSV.exists()
    with VERIFIED_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp", "cluster_id", "action", "scientist_label", "sightings", "avg_novelty", "obs_ids"])
        w.writerow([
            datetime.now().isoformat(timespec="seconds"),
            req.cluster_id, target["status"], req.label.strip(),
            target["sightings"], target["avg_novelty"], "|".join(target["sample_obs_ids"][:5]),
        ])
    return {"ok": True, "cluster": target}


@app.post("/api/copilot")
def copilot(req: CopilotReq):
    t0 = time.perf_counter()
    m = STATE.get("metrics", {})
    q_low = (req.question or "").lower()

    # Compact summary (< 400 tokens): counts + ONLY the single most relevant result.
    top_result = {}
    if any(k in q_low for k in ("unusual", "anomaly", "location", "habitat")):
        hit = next((o for o in STATE["observations"] if o.get("habitat_anomaly")), None)
        if hit:
            top_result = {
                "type": "habitat_anomaly",
                "obs_id": hit.get("obs_id"),
                "species": hit.get("predicted_species"),
                "habitat": hit.get("habitat"),
                "elev_m": hit.get("elevation_m"),
            }
    elif any(k in q_low for k in ("overlap", "mixed", "ambiguous", "conflict")):
        hit = next((o for o in STATE["observations"] if o.get("bucket") == "ambiguous"), None)
        if hit:
            top_result = {
                "type": "ambiguous",
                "obs_id": hit.get("obs_id"),
                "mode": hit.get("mode"),
                "closest": hit.get("closest_known"),
            }
    elif STATE["clusters"]:
        c0 = STATE["clusters"][0]
        top_result = {
            "type": "top_cluster",
            "cluster_id": c0.get("cluster_id"),
            "modality": c0.get("modality"),
            "sightings": c0.get("sightings"),
            "priority": c0.get("priority_score"),
        }

    compact = {
        "counts": {
            "total": m.get("total", 0),
            "known": m.get("known", 0),
            "unknown": m.get("unknown", 0),
            "noise": m.get("noise", 0),
            "ambiguous": m.get("ambiguous", 0),
            "clusters": m.get("unknown_clusters", len(STATE["clusters"])),
        },
        "species": _load_known_species_names(),
        "top": top_result,
    }
    prompt = req.question if req.previous_response_id else f"Stats:{json.dumps(compact, separators=(',', ':'))}\nQ:{req.question}"
    answer, resp_id = ask_adaption(
        "Answer in 2-3 concise sentences using ONLY these stats. Never invent species names.",
        prompt,
        previous_response_id=req.previous_response_id,
        store=True,
    )
    source = "adaption"
    if _is_adaption_error(answer):
        answer = _local_copilot_fallback(req.question)
        resp_id = None
        source = "local_fallback"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[AI] endpoint=copilot model={AI_MODEL} source={source} elapsed_ms={elapsed_ms:.1f}", flush=True)
    return {"answer": answer, "response_id": resp_id, "ok": True, "source": source, "elapsed_ms": round(elapsed_ms, 1)}
