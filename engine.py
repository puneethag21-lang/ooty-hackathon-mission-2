import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import butter, sosfiltfilt
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score

try:
    import umap
    HAS_UMAP = True
except ImportError:
    from sklearn.manifold import TSNE
    HAS_UMAP = False

ART_DIR = Path("artifacts")


class CanopyEngine:
    def __init__(self, art_dir: Path = ART_DIR):
        self.art_dir = art_dir
        self.spec_dir = art_dir / "spectrograms"
        self.emb_dir = art_dir / "obs_embs"
        self.spec_dir.mkdir(parents=True, exist_ok=True)
        self.emb_dir.mkdir(parents=True, exist_ok=True)

        self.cfg = json.loads((art_dir / "config.json").read_text(encoding="utf-8"))
        self.sr = int(self.cfg.get("sample_rate", 48000))
        self.noise_clf = joblib.load(art_dir / "noise_clf.joblib")
        protos = joblib.load(art_dir / "prototypes.joblib")
        self.aud_centroids: Dict[str, np.ndarray] = protos.get("audio", {})
        self.img_centroids: Dict[str, np.ndarray] = protos.get("vision", {})

        known_path = art_dir / "known_species.json"
        known_list = json.loads(known_path.read_text(encoding="utf-8")) if known_path.exists() else []
        self.habitat_rules = {
            item["name"]: {
                "habitats": set(h.lower() for h in item.get("habitats", [])),
                "elev": tuple(item.get("elev_range", [0, 4000])),
            }
            for item in known_list
        }

        self._device = None
        self._vision_model = None
        self._vision_preprocess = None
        self._clap_model = None
        self._clap_proc = None

    def reload_config(self):
        self.cfg = json.loads((self.art_dir / "config.json").read_text(encoding="utf-8"))

    def _ensure_vision(self):
        if self._vision_model is None:
            import open_clip
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(self.cfg["vision_model_id"])
            self._vision_model = model.to(self._device).eval()
            self._vision_preprocess = preprocess

    def _ensure_audio(self):
        if self._clap_model is None:
            import torch
            from transformers import ClapModel, ClapProcessor
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._clap_model = ClapModel.from_pretrained(self.cfg["audio_model_id"]).to(self._device).eval()
            self._clap_proc = ClapProcessor.from_pretrained(self.cfg["audio_model_id"])

    def embed_image(self, image_path: str) -> np.ndarray:
        import torch
        self._ensure_vision()
        img = Image.open(image_path).convert("RGB")
        x = self._vision_preprocess(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            emb = self._vision_model.encode_image(x)
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return emb.squeeze(0).cpu().numpy().astype(np.float32)

    def embed_audio_array(self, y: np.ndarray) -> np.ndarray:
        import torch
        self._ensure_audio()
        if len(y) < 512:
            y = np.pad(y, (0, 512 - len(y)))
        inputs = self._clap_proc(audio=y.astype(np.float32), sampling_rate=self.sr, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._clap_model.get_audio_features(**inputs)
            emb = out if torch.is_tensor(out) else out.pooler_output
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return emb.squeeze(0).cpu().numpy().astype(np.float32)

    def _extract_features(self, y: np.ndarray) -> np.ndarray:
        if len(y) < 512 or float(np.max(np.abs(y))) < 1e-6:
            return np.zeros(36, dtype=np.float32)
        rms = librosa.feature.rms(y=y)[0]
        flat = librosa.feature.spectral_flatness(y=y)[0]
        cent = librosa.feature.spectral_centroid(y=y, sr=self.sr)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        roll = librosa.feature.spectral_rolloff(y=y, sr=self.sr)[0]
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=13)
        active = rms >= np.percentile(rms, 75)
        if not np.any(active):
            active = np.ones_like(rms, dtype=bool)
        stats = [
            float(np.mean(flat[active])), float(np.std(flat[active])),
            float(np.mean(cent[active])), float(np.std(cent[active])),
            float(np.mean(zcr[active])),  float(np.std(zcr[active])),
            float(np.mean(roll[active])), float(np.std(roll[active])),
            float(np.mean(rms)),          float(np.std(rms)),
        ]
        vec = np.array(
            stats + np.mean(mfcc[:, active], axis=1).tolist() + np.std(mfcc[:, active], axis=1).tolist(),
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def _active_flatness(self, y: np.ndarray) -> float:
        min_rms = float(self.cfg["thresholds"].get("min_signal_rms", 0.001))
        if len(y) < 512:
            return 1.0
        rms = librosa.feature.rms(y=y)[0]
        if len(rms) == 0 or float(np.max(rms)) < min_rms:
            return 1.0
        flat = librosa.feature.spectral_flatness(y=y)[0]
        active = rms >= np.percentile(rms, 75)
        return float(np.mean(flat[active])) if np.any(active) else 1.0

    def _bandpass(self, y: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
        nyq = self.sr / 2.0
        sos = butter(4, [max(10.0, f_lo) / nyq, min(nyq - 50.0, f_hi) / nyq], btype="band", output="sos")
        return sosfiltfilt(sos, y).astype(np.float32)

    def _best_match(self, emb: np.ndarray, centroids: Dict[str, np.ndarray], sim_th: float, margin_th: float):
        if not centroids:
            return None
        scores = sorted([(sp, float(np.dot(emb, c))) for sp, c in centroids.items()], key=lambda x: x[1], reverse=True)
        best_sp, best_sc = scores[0]
        second_sc = scores[1][1] if len(scores) > 1 else 0.0
        margin = best_sc - second_sc
        return {
            "species": best_sp,
            "score": round(best_sc, 4),
            "margin": round(margin, 4),
            "is_known": (best_sc >= sim_th) and (margin >= margin_th),
            "top_k": [{"species": s, "score": round(v, 4)} for s, v in scores[:3]],
        }

    def _save_spectrogram(self, y: np.ndarray, detections: list, obs_id: str, suffix: str = "") -> str:
        out_path = self.spec_dir / f"spec_{obs_id}.png"
        fig, ax = plt.subplots(figsize=(9, 3.6))
        S = librosa.feature.melspectrogram(y=y, sr=self.sr, fmax=12000)
        S_dB = librosa.power_to_db(S, ref=np.max)
        librosa.display.specshow(S_dB, sr=self.sr, x_axis="time", y_axis="mel", fmax=12000, ax=ax)
        dur = max(0.5, len(y) / self.sr)
        for d in detections:
            rect = patches.Rectangle(
                (dur * 0.04, d["f_min"]), dur * 0.92, d["f_max"] - d["f_min"],
                linewidth=2, edgecolor=d["color"], facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                dur * 0.06, d["f_max"] - (d["f_max"] - d["f_min"]) * 0.25, d["label"],
                color=d["color"], fontsize=8.5, fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.72, edgecolor="none"),
            )
        ax.set_title(f"{obs_id} Mel-Spectrogram {suffix}".strip())
        plt.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return f"/static/spectrograms/{out_path.name}"

    def analyze(
        self,
        obs_id: str,
        image_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        habitat: str = "montane_forest",
        elevation_m: int = 1200,
    ) -> dict:
        th = self.cfg["thresholds"]
        v_sim_th = float(th.get("vision_sim", 0.65))
        v_mar_th = float(th.get("vision_margin", th.get("margin", 0.03)))
        a_sim_th = float(th.get("audio_sim", 0.60))
        a_mar_th = float(th.get("audio_margin", th.get("margin", 0.03)))
        noise_th = float(th.get("noise_prob_th", 0.50))
        band_rms_ratio = float(th.get("band_rms_ratio", 0.22))
        wind_flat = float(th.get("wind_flatness", 0.12))
        min_rms = float(th.get("min_signal_rms", 0.001))

        v_res, v_emb = None, None
        a_res, a_emb = None, None
        detections, p_bio, aud_flat, spec_url = [], None, None, None
        audio_is_noise = False

        if image_path and Path(image_path).exists():
            v_emb = self.embed_image(image_path)
            np.save(self.emb_dir / f"{obs_id}_img.npy", v_emb)
            v_res = self._best_match(v_emb, self.img_centroids, v_sim_th, v_mar_th)

        if audio_path and Path(audio_path).exists():
            y, _ = librosa.load(audio_path, sr=self.sr, mono=True)
            total_rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
            aud_flat = self._active_flatness(y)
            feats = self._extract_features(y).reshape(1, -1)
            p_bio = float(self.noise_clf.predict_proba(feats)[0, 1])

            if total_rms < min_rms or p_bio < noise_th:
                audio_is_noise = True
                spec_url = self._save_spectrogram(y, [], obs_id, f"(NOISE P_bio={p_bio:.2f})")
            else:
                band_matches = []
                for b in self.cfg.get("frequency_bands", []):
                    y_b = self._bandpass(y, b["f_min"], b["f_max"])
                    if float(np.sqrt(np.mean(y_b ** 2))) < band_rms_ratio * total_rms:
                        continue
                    if self._active_flatness(y_b) >= wind_flat:
                        continue
                    b_emb = self.embed_audio_array(y_b)
                    bm = self._best_match(b_emb, self.aud_centroids, a_sim_th, a_mar_th)
                    if bm is None:
                        continue
                    lbl = f"KNOWN: {bm['species']} ({bm['score']:.2f})" if bm["is_known"] else f"UNKNOWN ({bm['species']}? {bm['score']:.2f})"
                    detections.append({
                        "band": f"{b['name']} {b['f_min']}-{b['f_max']}Hz",
                        "label": lbl, "f_min": b["f_min"], "f_max": b["f_max"],
                        "color": b["color"], "is_known": bm["is_known"], "score": bm["score"],
                    })
                    band_matches.append((bm, b_emb))

                if band_matches:
                    unk_b = [x for x in band_matches if not x[0]["is_known"]]
                    a_res, a_emb = unk_b[0] if unk_b else max(band_matches, key=lambda x: x[0]["score"])
                else:
                    a_emb = self.embed_audio_array(y)
                    a_res = self._best_match(a_emb, self.aud_centroids, a_sim_th, a_mar_th)

                np.save(self.emb_dir / f"{obs_id}_aud.npy", a_emb)
                spec_url = self._save_spectrogram(y, detections, obs_id, f"(P_bio={p_bio:.2f})")

        bucket, pred_sp, closest, sim, margin, hab_anomaly = "unknown", None, None, None, None, False
        mode, reason = "Missing Data", ""

        if v_res is None and a_res is None:
            if audio_is_noise:
                bucket, mode = "noise", "Filtered Noise"
                reason = f"Trained noise gate blocked clip (P_bio={p_bio:.3f} < {noise_th})."
            else:
                bucket = "ambiguous"
                reason = "No usable image or audio modality provided."
        elif v_res and a_res and v_res["is_known"] and a_res["is_known"] and v_res["species"] != a_res["species"]:
            bucket, mode = "ambiguous", "Multimodal Conflict"
            closest, sim, margin = v_res["species"], v_res["score"], v_res["margin"]
            reason = f"Camera sees {v_res['species']} ({v_res['score']:.2f}), mic hears {a_res['species']} ({a_res['score']:.2f})."
        else:
            known_votes = [r for r in (v_res, a_res) if r and r["is_known"]]
            band_known = [d for d in detections if d["is_known"]]
            band_unknown = [d for d in detections if not d["is_known"]]
            if band_unknown and (band_known or (v_res and v_res["is_known"])):
                bucket, mode = "ambiguous", "Overlap (Known + Unknown)"
                ref = v_res if (v_res and v_res["is_known"]) else a_res
                closest, sim, margin = ref["species"], ref["score"], ref["margin"]
                reason = f"Known call/sighting detected alongside uncatalogued band ({len(detections)} active bands)."
            elif known_votes:
                winner = max(known_votes, key=lambda r: r["score"])
                bucket, pred_sp, closest = "known", winner["species"], winner["species"]
                sim, margin = winner["score"], winner["margin"]
                mode = "Multimodal" if (v_res and a_res) else ("Image-Only Fallback" if v_res else "Audio-Only Fallback")
                rule = self.habitat_rules.get(pred_sp)
                if rule:
                    hab_ok = habitat.lower() in rule["habitats"]
                    elev_ok = rule["elev"][0] <= elevation_m <= rule["elev"][1]
                    hab_anomaly = not (hab_ok and elev_ok)
                reason = (
                    f"Habitat anomaly: {habitat} @ {elevation_m}m outside range for {pred_sp}."
                    if hab_anomaly else f"Confirmed {pred_sp} via {mode}."
                )
            else:
                ref = a_res if a_res is not None else v_res
                bucket = "unknown"
                closest, sim, margin = ref["species"], ref["score"], ref["margin"]
                mode = "Multimodal" if (v_res and a_res) else ("Image-Only" if v_res else "Audio-Only")
                reason = f"Rejected by open-set gate (closest: {closest}, sim={sim:.3f}, margin={margin:.3f})."

        return {
            "obs_id": obs_id,
            "bucket": bucket,
            "predicted_species": pred_sp,
            "closest_known": closest,
            "similarity": sim,
            "margin": margin,
            "habitat": habitat,
            "elevation_m": elevation_m,
            "habitat_anomaly": hab_anomaly,
            "mode": mode,
            "reason": reason,
            "p_biophony": round(p_bio, 4) if p_bio is not None else None,
            "audio_flatness": round(aud_flat, 4) if aud_flat is not None else None,
            "cluster_id": None,
            "spectrogram_url": spec_url,
            "image_url": f"/static/uploads/{Path(image_path).name}" if image_path else None,
            "detections": detections,
        }

    def recluster(self, observations: List[dict], prev_clusters: List[dict]) -> dict:
        prev_meta = {c["cluster_id"]: c for c in prev_clusters}
        aud_unk, img_unk = [], []
        embs = {}
        for o in observations:
            o["cluster_id"] = None
            if o["bucket"] != "unknown":
                continue
            oid = o["obs_id"]
            ap, ip = self.emb_dir / f"{oid}_aud.npy", self.emb_dir / f"{oid}_img.npy"
            if ap.exists():
                embs[oid] = np.load(ap)
                aud_unk.append(o)
            elif ip.exists():
                embs[oid] = np.load(ip)
                img_unk.append(o)

        c_cfg = self.cfg.get("clustering", {})
        rec_cap = float(c_cfg.get("recurrence_cap", 10.0))
        nov_w = float(c_cfg.get("novelty_weight", 0.5))
        rec_w = float(c_cfg.get("recurrence_weight", 0.5))
        base_min_cs = int(c_cfg.get("min_cluster_size", 3))

        umap_points, clusters, sil_scores = [], [], []
        next_cid = 0

        for mod, group in [("audio", aud_unk), ("image", img_unk)]:
            if not group:
                continue
            X = np.vstack([embs[o["obs_id"]] for o in group]).astype(np.float32)
            n = len(group)
            min_cs = base_min_cs if n >= 8 else 2

            if n >= 4:
                n_nb = max(2, min(int(c_cfg.get("umap_n_neighbors", 8)), n - 1))
                if HAS_UMAP:
                    coords = umap.UMAP(
                        n_neighbors=n_nb, min_dist=0.1, metric="cosine",
                        init="random" if n < 10 else "spectral", random_state=42,
                    ).fit_transform(X)
                else:
                    coords = TSNE(n_components=2, perplexity=min(5, n - 1), random_state=42).fit_transform(X)
            else:
                coords = np.column_stack([np.arange(n, dtype=float), np.zeros(n, dtype=float)])

            raw = HDBSCAN(min_cluster_size=min_cs).fit_predict(coords) if n >= min_cs else np.full(n, -1, dtype=int)
            lmap = {}
            for lbl in sorted(set(int(x) for x in raw)):
                if lbl == -1:
                    lmap[lbl] = -1
                else:
                    lmap[lbl] = next_cid
                    next_cid += 1
            mapped = np.array([lmap[int(x)] for x in raw], dtype=int)

            valid = mapped != -1
            if len(set(mapped[valid])) >= 2:
                sil_scores.append(float(silhouette_score(coords[valid], mapped[valid])))

            for o, pt, cid in zip(group, coords, mapped):
                o["cluster_id"] = int(cid)
                umap_points.append({
                    "obs_id": o["obs_id"], "x": round(float(pt[0]), 4), "y": round(float(pt[1]), 4),
                    "cluster_id": int(cid), "bucket": "unknown", "modality": mod,
                })

            for cid in sorted(set(int(c) for c in mapped)):
                if cid == -1:
                    continue
                members = [o for o, c in zip(group, mapped) if c == cid]
                cnt = len(members)
                avg_nov = float(np.mean([1.0 - (m["similarity"] or 0.0) for m in members]))
                prio = nov_w * avg_nov + rec_w * min(cnt / rec_cap, 1.0)
                old = prev_meta.get(cid, {})
                clusters.append({
                    "cluster_id": cid,
                    "modality": mod,
                    "sightings": cnt,
                    "avg_novelty": round(avg_nov, 3),
                    "priority_score": round(prio, 3),
                    "status": old.get("status", "pending"),
                    "confirmed_label": old.get("confirmed_label", ""),
                    "ai_brief": old.get("ai_brief", ""),
                    "sample_obs_ids": [m["obs_id"] for m in members],
                })

        clusters.sort(key=lambda c: c["priority_score"], reverse=True)
        counts = {b: sum(1 for o in observations if o["bucket"] == b) for b in ("known", "unknown", "noise", "ambiguous")}
        return {
            "metrics": {
                "total": len(observations),
                **counts,
                "unknown_clusters": len(clusters),
                "silhouette_score": round(float(np.mean(sil_scores)), 3) if sil_scores else None,
            },
            "umap_points": umap_points,
            "clusters": clusters,
        }
