# -*- coding: utf-8 -*-
"""
SENTINEL 3D — Single-File Intelligent Surveillance Engine
=======================================================
Features:
  1. Human & animal detection + human instance segmentation using YOLO26s-seg
     (Ultralytics PyTorch or exported OpenVINO format).
  2. Face detection, 512-d embeddings & known/unknown classification using
     InsightFace `buffalo_l` (ONNX Runtime).
  3. Age & gender estimation for ALL detected humans using Intel OpenVINO
     `age-gender-recognition-retail-0013` (auto-downloaded on first run, with
     automatic fallback to `buffalo_l` genderage if OpenVINO is unavailable).
  4. Persistent Known-Person enrollment (`image`, `name`, `batch_no`).
  5. Click ONLY one detected human (in Web UI or optional OpenCV window) to
     freeze & crop ONLY that human's bounding-box crop, segmented RGBA PNG,
     and face crop; press the assigned key (default `s`) to save manually.
  6. Voice alert via `pyttsx3` (with Windows SAPI fallback) when an unknown
     person is detected.
  7. Automatic CSV event logging (`sentinel_events.csv`) recording date_and_time,
     known person name + batch_no, unknown person alerts, detected animal
     species, Arduino returned value, and manual saved image paths in the SAME CSV.
  8. Arduino USB Serial controller (`pyserial`):
       - Known person detected   -> sends `1\n` -> Arduino turns Green LED ON
                                    and returns `VAL:1:KNOWN_GREEN_ON`
       - Unknown person detected -> sends `2\n` -> Arduino turns Buzzer ON for 5s
                                    and returns `VAL:2:UNKNOWN_BUZZER_5S`
       - Both detected           -> sends `3\n` -> Green LED ON + Buzzer 5s
       - Clear / idle            -> sends `0\n` -> Green LED OFF
  9. Built-in Starlette/Uvicorn HTTP + MJPEG API server (`http://0.0.0.0:8000`)
     with CORS enabled so your Vercel-deployed SENTINEL 3D web dashboard
     connects seamlessly (plus optional `--vercel-url` cloud event sync).

Install:
  pip install ultralytics insightface onnxruntime opencv-python pillow numpy
  pip install openvino pyttsx3 pyserial starlette uvicorn python-multipart requests

Run:
  python SENTINEL_3D_Engine.py
  python SENTINEL_3D_Engine.py --show-window --save-key s --arduino-port COM3
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import hashlib
import hmac
import secrets
import queue
import subprocess
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

# -----------------------------------------------------------------------------
# Paths & Constants
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("SENTINEL_DATA_DIR", str(APP_DIR / "sentinel_3d_data"))).resolve()
PEOPLE_DIR = DATA_DIR / "known_people"
PEOPLE_IMAGES_DIR = PEOPLE_DIR / "images"
SAVED_DIR = DATA_DIR / "manually_saved"
MODELS_DIR = DATA_DIR / "models" / "openvino"
LOG_FILE = DATA_DIR / "sentinel_events.csv"
PEOPLE_FILE = PEOPLE_DIR / "people.json"

for _d in (DATA_DIR, PEOPLE_DIR, PEOPLE_IMAGES_DIR, SAVED_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ANIMAL_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}
CAMERA_KEYS = ["rgb", "ir_r", "ir_l", "thermal"]
CAMERA_LABELS = {
    "rgb": "RGB CAMERA",
    "ir_r": "IR (R) CAMERA",
    "ir_l": "IR (L) CAMERA",
    "thermal": "THERMAL CAMERA",
}
EVENT_HEADER = [
    "Date and Time",
    "Date",
    "Time",
    "Event",
    "Camera",
    "Person Name",
    "Batch No.",
    "Track ID",
    "Species",
    "Age Estimate",
    "Gender Estimate",
    "Confidence",
    "Arduino Value",
    "Saved File Path",
]

OPENVINO_AGE_GENDER_URLS = {
    "xml": (
        "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/"
        "models_bin/2/age-gender-recognition-retail-0013/FP16/"
        "age-gender-recognition-retail-0013.xml"
    ),
    "bin": (
        "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/"
        "models_bin/2/age-gender-recognition-retail-0013/FP16/"
        "age-gender-recognition-retail-0013.bin"
    ),
}


# -----------------------------------------------------------------------------
# Geometry & Image Helpers
# -----------------------------------------------------------------------------
def safe_name(value: Any) -> str:
    out = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))
    return out.strip("_") or "unknown"


def decode_source(value: str) -> int | str:
    value = str(value).strip()
    if value.isdigit():
        return int(value)
    return value


def normalise_camera_frame(frame: np.ndarray, thermal: bool = False) -> np.ndarray:
    if frame is None:
        return frame
    img = frame.copy()
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] == 1:
        gray = img[:, :, 0]
    else:
        return img
    try:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    except Exception:
        pass
    if thermal:
        return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def point_inside_track(track: dict, x: float, y: float) -> bool:
    x1, y1, x2, y2 = track["box"]
    if not (x1 <= x <= x2 and y1 <= y <= y2):
        return False
    poly = track.get("poly")
    if poly is not None and len(poly) >= 3:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0
    return True


def render_person_crops(frame: np.ndarray, track: dict):
    """Return (body_crop_bgr, segmented_bgra, face_crop_bgr) for ONE selected person."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in track["box"]]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None, None, None

    mask = np.zeros((h, w), dtype=np.uint8)
    poly = track.get("poly")
    if poly is not None and len(poly) >= 3:
        cv2.fillPoly(mask, [np.asarray(poly, dtype=np.int32)], 255)
    else:
        mask[y1:y2, x1:x2] = 255

    local_mask = mask[y1:y2, x1:x2]
    crop = frame[y1:y2, x1:x2].copy()
    transparent = np.dstack([crop, local_mask])

    face_crop = None
    face_box = track.get("face_box")
    if face_box is not None:
        fx1, fy1, fx2, fy2 = [int(v) for v in face_box]
        padx = max(4, int((fx2 - fx1) * 0.25))
        pady = max(4, int((fy2 - fy1) * 0.25))
        fx1, fy1 = max(0, fx1 - padx), max(0, fy1 - pady)
        fx2, fy2 = min(w, fx2 + padx), min(h, fy2 + pady)
        if fx2 > fx1 and fy2 > fy1:
            face_crop = frame[fy1:fy2, fx1:fx2].copy()
    return crop, transparent, face_crop


def encode_image_b64(img: Optional[np.ndarray], ext: str = ".png") -> Optional[str]:
    if img is None or img.size == 0:
        return None
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return None
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


# -----------------------------------------------------------------------------
# Persistent People Database & CSV Event Logger
# -----------------------------------------------------------------------------
class PeopleDatabase:
    def __init__(self, folder: Path = PEOPLE_DIR):
        self.folder = Path(folder)
        self.images_dir = self.folder / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.file = self.folder / "people.json"
        self.items: list[dict] = []
        self.lock = threading.RLock()
        if self.file.exists():
            try:
                raw = json.loads(self.file.read_text(encoding="utf-8"))
                self.items = [x for x in raw if isinstance(x, dict) and x.get("embedding")]
            except Exception:
                self.items = []
        self._rebuild()

    def _rebuild(self):
        with self.lock:
            self.metadata = [(x.get("name", "Unknown"), x.get("batch", "")) for x in self.items]
            if self.items:
                try:
                    self.matrix = np.asarray([x["embedding"] for x in self.items], dtype=np.float32)
                    norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
                    self.matrix = self.matrix / np.maximum(norms, 1e-12)
                except Exception:
                    self.matrix = np.zeros((0, 512), dtype=np.float32)
            else:
                self.matrix = np.zeros((0, 512), dtype=np.float32)

    def _save(self):
        self.file.write_text(json.dumps(self.items, indent=2), encoding="utf-8")
        self._rebuild()

    def add_reference(self, name: str, batch: str, image_bgr: np.ndarray, embedding: np.ndarray):
        name, batch = name.strip(), batch.strip()
        if not name or not batch:
            raise ValueError("Enter both the person's name and batch number.")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = self.images_dir / f"{safe_name(batch)}_{stamp}.jpg"
        ok, data = cv2.imencode(".jpg", image_bgr)
        if not ok:
            raise RuntimeError("Could not encode uploaded reference image.")
        data.tofile(str(image_path))
        with self.lock:
            self.items.append({
                "name": name,
                "batch": batch,
                "image": str(image_path.resolve()),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "embedding": np.asarray(embedding, dtype=np.float32).tolist(),
            })
            self._save()

    def delete_person(self, name: str, batch: str) -> int:
        with self.lock:
            before = len(self.items)
            self.items = [
                x for x in self.items
                if not (x.get("name") == name and x.get("batch") == batch)
            ]
            removed = before - len(self.items)
            if removed:
                self._save()
            return removed

    def match(self, embedding: np.ndarray, threshold: float = 0.42):
        with self.lock:
            if self.matrix.shape[0] == 0:
                return None
            emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
            emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
            if emb.shape[0] != self.matrix.shape[1]:
                return None
            sims = self.matrix @ emb
            idx = int(np.argmax(sims))
            score = float(sims[idx])
            if score >= threshold:
                name, batch = self.metadata[idx]
                return {"name": name, "batch": batch, "similarity": score}
        return None

    def records(self):
        with self.lock:
            grouped: dict[tuple[str, str], dict[str, Any]] = {}
            for item in self.items:
                key = (item.get("name", ""), item.get("batch", ""))
                if key not in grouped:
                    grouped[key] = {
                        "name": key[0],
                        "batch": key[1],
                        "reference_images": 0,
                        "image": item.get("image", ""),
                    }
                grouped[key]["reference_images"] += 1
            return list(grouped.values())


class EventLogger:
    def __init__(self, path: Path = LOG_FILE, vercel_webhook: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.vercel_webhook = vercel_webhook.strip().rstrip("/")
        self.lock = threading.Lock()
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(EVENT_HEADER)
        else:
            try:
                with open(self.path, "r", newline="", encoding="utf-8") as f:
                    old_rows = list(csv.DictReader(f))
                    old_fields = list(old_rows[0].keys()) if old_rows else []
                if old_fields and old_fields != EVENT_HEADER:
                    with open(self.path, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=EVENT_HEADER)
                        writer.writeheader()
                        for old in old_rows:
                            row_data = {key: old.get(key, "") for key in EVENT_HEADER}
                            if not row_data["Date and Time"]:
                                row_data["Date and Time"] = f"{old.get('Date', '')} {old.get('Time', '')}".strip()
                            writer.writerow(row_data)
            except Exception:
                pass

    def log(
        self,
        event: str,
        camera: str = "",
        name: str = "",
        batch: str = "",
        track_id: Any = "",
        species: str = "",
        age: Any = "",
        gender: str = "",
        confidence: Any = "",
        arduino_value: str = "",
        saved_path: str = "",
    ):
        now = datetime.now()
        dt_str = now.strftime("%Y-%m-%d %H:%M:%S")
        row = [
            dt_str,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            event,
            camera,
            name,
            batch,
            track_id,
            species,
            age,
            gender,
            confidence,
            arduino_value,
            saved_path,
        ]
        with self.lock, open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

        if self.vercel_webhook:
            payload = dict(zip(EVENT_HEADER, [str(v) for v in row]))
            threading.Thread(
                target=self._push_cloud_event, args=(payload,), daemon=True
            ).start()

    def _push_cloud_event(self, payload: dict):
        try:
            import requests
            requests.post(f"{self.vercel_webhook}/api/events", json=payload, timeout=3.0)
        except Exception:
            pass

    def read_recent(self, limit: int = 50):
        if not self.path.exists():
            return []
        try:
            with self.lock, open(self.path, "r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            return rows[-limit:][::-1]
        except Exception:
            return []


# -----------------------------------------------------------------------------
# Voice Alert Worker (pyttsx3 + Windows SAPI fallback)
# -----------------------------------------------------------------------------
class VoiceAlert:
    def __init__(self, enabled: bool = True, rate: int = 170, volume: float = 1.0):
        self.enabled = enabled
        self.rate = int(rate)
        self.volume = max(0.0, min(1.0, float(volume)))
        self.queue: queue.Queue = queue.Queue(maxsize=4)
        self.backend = "none"
        self.error = ""
        self.thread = None
        if enabled:
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()

    def _worker(self):
        engine = None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            self.backend = "pyttsx3"
        except Exception as exc:
            self.error = str(exc)
            if os.name == "nt":
                self.backend = "windows-sapi"

        while True:
            message = self.queue.get()
            if message is None:
                break
            if engine is not None:
                try:
                    engine.say(message)
                    engine.runAndWait()
                    continue
                except Exception as exc:
                    self.error = str(exc)
            if os.name == "nt":
                try:
                    safe_msg = str(message).replace("'", " ")
                    ps = (
                        "Add-Type -AssemblyName System.Speech; "
                        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$s.Speak('{safe_msg}')"
                    )
                    subprocess.run(
                        ["powershell", "-NoProfile", "-Command", ps],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                    )
                except Exception:
                    pass

    def say(self, message: str):
        if not self.enabled:
            return
        try:
            self.queue.put_nowait(message)
        except queue.Full:
            pass

    def stop(self):
        if self.thread is not None:
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass


# -----------------------------------------------------------------------------
# Arduino USB Serial Controller (with return-value reader + 5s buzzer support)
# -----------------------------------------------------------------------------
class ArduinoOutput:
    """
    Protocol (9600 baud, newline terminated):
      1\n -> Known person only   -> Green LED ON, returns VAL:1:KNOWN_GREEN_ON
      2\n -> Unknown person only -> Buzzer ON 5s,  returns VAL:2:UNKNOWN_BUZZER_5S
      3\n -> Both detected       -> Green LED ON + Buzzer 5s, returns VAL:3:BOTH_GREEN_BUZZER_5S
      0\n -> Clear               -> Green LED OFF, returns VAL:0:CLEAR
    """
    VALID_STATES = {"0", "1", "2", "3"}

    def __init__(self, port: str, baud_rate: int = 9600):
        self.connection = None
        self.error = ""
        self.port = str(port or "").strip()
        self.baud_rate = int(baud_rate)
        self.last_payload = "0"
        self.last_returned_value = "SIMULATED:0:CLEAR"
        self.last_sent = 0.0
        self.lock = threading.Lock()
        self.reader_running = False
        self.remote_connected = False

        if not self.port:
            self.error = "Arduino port not configured (running in simulated hardware mode)."
            return

        try:
            import serial
            self.connection = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=0.2,
                write_timeout=1.0,
            )
            time.sleep(2.0)
            self.connection.reset_input_buffer()
            self.connection.reset_output_buffer()
            self.reader_running = True
            threading.Thread(target=self._read_loop, daemon=True).start()
            self.send_status("0", force=True)
        except Exception as exc:
            self.error = (
                f"Arduino connection failed on {self.port}: {exc}. "
                "Check COM port and close Arduino Serial Monitor."
            )
            if self.connection is not None:
                try:
                    self.connection.close()
                except Exception:
                    pass
            self.connection = None

    @property
    def connected(self) -> bool:
        return self.connection is not None and bool(getattr(self.connection, "is_open", True))

    def _read_loop(self):
        while self.reader_running and self.connection is not None:
            try:
                if self.connection.in_waiting > 0:
                    line = self.connection.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        self.last_returned_value = line
                else:
                    time.sleep(0.05)
            except Exception:
                break

    def send_status(self, status: str, force: bool = False):
        status = str(status if status is not None else "0").strip()
        if status not in self.VALID_STATES:
            return
        now = time.monotonic()
        if not force and status == self.last_payload and (now - self.last_sent) < 0.5:
            return

        if self.connection is None:
            if self.remote_connected:
                # A browser connected to the user's local USB board will perform the write.
                self.last_payload = status
                self.last_sent = now
                return
            sim_map = {
                "0": "SIM:0:CLEAR",
                "1": "SIM:1:KNOWN_GREEN_ON",
                "2": "SIM:2:UNKNOWN_BUZZER_5S",
                "3": "SIM:3:BOTH_GREEN_BUZZER_5S",
            }
            self.last_payload = status
            self.last_returned_value = sim_map[status]
            self.last_sent = now
            return

        with self.lock:
            try:
                self.connection.write((status + "\n").encode("ascii"))
                self.connection.flush()
                self.last_payload = status
                self.last_sent = time.monotonic()
            except Exception as exc:
                self.error = f"Arduino serial write failed on {self.port}: {exc}"
                try:
                    self.connection.close()
                except Exception:
                    pass
                self.connection = None

    def close(self):
        self.reader_running = False
        with self.lock:
            if self.connection is not None:
                try:
                    self.connection.write(b"0\n")
                    self.connection.flush()
                    self.connection.close()
                except Exception:
                    pass
                self.connection = None


# -----------------------------------------------------------------------------
# OpenVINO Age & Gender Estimator (age-gender-recognition-retail-0013)
# -----------------------------------------------------------------------------
class OpenVINOAgeGender:
    def __init__(self, enabled: bool = True, models_dir: Path = MODELS_DIR):
        self.available = False
        self.compiled = None
        self.input_layer = None
        self.error = ""
        if not enabled:
            return
        try:
            from openvino.runtime import Core
        except Exception:
            try:
                from openvino import Core
            except Exception as exc:
                self.error = f"OpenVINO package not installed ({exc}); falling back to InsightFace genderage."
                return

        xml_path = models_dir / "age-gender-recognition-retail-0013.xml"
        bin_path = models_dir / "age-gender-recognition-retail-0013.bin"
        try:
            if not xml_path.exists() or not bin_path.exists():
                urllib.request.urlretrieve(OPENVINO_AGE_GENDER_URLS["xml"], str(xml_path))
                urllib.request.urlretrieve(OPENVINO_AGE_GENDER_URLS["bin"], str(bin_path))
            core = Core()
            model = core.read_model(model=str(xml_path))
            self.compiled = core.compile_model(model=model, device_name="CPU")
            self.input_layer = self.compiled.input(0)
            self.available = True
        except Exception as exc:
            self.error = f"OpenVINO age-gender init fallback: {exc}"
            self.available = False

    def estimate(self, face_bgr: np.ndarray) -> tuple[Optional[int], Optional[str]]:
        if not self.available or face_bgr is None or face_bgr.size == 0:
            return None, None
        try:
            resized = cv2.resize(face_bgr, (62, 62), interpolation=cv2.INTER_AREA)
            blob = np.transpose(resized, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            result = self.compiled([blob])
            age_val = None
            gender_val = None
            for out_node, arr in result.items():
                name = out_node.get_any_name()
                flat = np.asarray(arr).reshape(-1)
                if "age" in name or flat.size == 1:
                    age_val = max(1, min(99, int(round(float(flat[0]) * 100.0))))
                elif "prob" in name or flat.size == 2:
                    # Index 0 = female, Index 1 = male per Open Model Zoo specification
                    gender_val = "Female" if int(np.argmax(flat)) == 0 else "Male"
            return age_val, gender_val
        except Exception:
            return None, None


# -----------------------------------------------------------------------------
# AI Engine (YOLO26s-seg + InsightFace buffalo_l + OpenVINO Age/Gender)
# -----------------------------------------------------------------------------
class AIEngine:
    def __init__(
        self,
        model_name: str = "yolo26s-seg.pt",
        yolo_backend: str = "PyTorch",
        yolo_device: str = "",
        face_provider: str = "CPUExecutionProvider",
        face_threshold: float = 0.42,
        face_det_size: int = 640,
        use_openvino_age_gender: bool = True,
    ):
        from ultralytics import YOLO
        from insightface.app import FaceAnalysis

        self.model_name = model_name
        self.face_threshold = float(face_threshold)
        self.yolo_device = str(yolo_device).strip()

        # Keep downloaded weights and OpenVINO exports on the persistent data disk.
        try:
            import torch
            torch.set_num_threads(max(1, int(os.getenv("SENTINEL_CPU_THREADS", "2"))))
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        persistent_weight = MODELS_DIR / Path(model_name).name
        model_arg = str(persistent_weight) if persistent_weight.exists() else model_name
        base_model = YOLO(model_arg)
        if not persistent_weight.exists():
            try:
                downloaded = Path(str(getattr(base_model, "ckpt_path", "")))
                if downloaded.is_file():
                    shutil.copy2(downloaded, persistent_weight)
                    base_model = YOLO(str(persistent_weight))
            except Exception:
                pass

        self.actual_yolo_backend = "PyTorch"
        if yolo_backend == "OpenVINO":
            export_dir = MODELS_DIR / (Path(model_name).stem + "_openvino_model")
            try:
                if not export_dir.exists():
                    exported = base_model.export(
                        format="openvino", imgsz=640, half=False,
                        project=str(MODELS_DIR), name=export_dir.name, exist_ok=True,
                    )
                    export_dir = Path(str(exported))
                self.yolo = YOLO(str(export_dir), task="segment")
                self.actual_yolo_backend = "OpenVINO CPU"
            except Exception as exc:
                # OpenVINO export compatibility varies by model release; keep the same model
                # and fall back to PyTorch CPU instead of preventing the service from starting.
                self.openvino_fallback_error = str(exc)
                self.yolo = base_model
        else:
            self.yolo = base_model
            self.openvino_fallback_error = ""

        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
        except Exception:
            providers = ["CPUExecutionProvider"]

        selected_provider = face_provider if face_provider in providers else "CPUExecutionProvider"
        provider_list = (
            [selected_provider, "CPUExecutionProvider"]
            if selected_provider != "CPUExecutionProvider"
            else ["CPUExecutionProvider"]
        )
        self.face_app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition", "genderage"],
            providers=provider_list,
        )
        self.face_app.prepare(
            ctx_id=-1 if selected_provider == "CPUExecutionProvider" else 0,
            det_size=(int(face_det_size), int(face_det_size)),
        )
        self.actual_face_provider = selected_provider
        self.ov_age_gender = OpenVINOAgeGender(enabled=use_openvino_age_gender)

    def detect(
        self,
        frame: np.ndarray,
        confidence: float = 0.40,
        image_size: int = 640,
        detect_animals: bool = True,
    ):
        kwargs: dict[str, Any] = {
            "conf": float(confidence),
            "imgsz": int(image_size),
            "verbose": False,
        }
        if self.yolo_device:
            kwargs["device"] = self.yolo_device

        result = self.yolo.predict(frame, **kwargs)[0]
        detections = []
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy()
        polygons = result.masks.xy if result.masks is not None else [None] * len(boxes)
        names = result.names

        for box, class_id, score, polygon in zip(boxes, classes, scores, polygons):
            label = str(names[int(class_id)]).lower()
            if label != "person" and not (detect_animals and label in ANIMAL_CLASSES):
                continue
            poly = None
            if polygon is not None and len(polygon) >= 3:
                poly = np.asarray(polygon, dtype=np.float32)
            detections.append({
                "kind": "person" if label == "person" else "animal",
                "label": label,
                "box": [float(v) for v in box],
                "poly": poly,
                "confidence": float(score),
            })
        return detections

    def faces(self, frame: np.ndarray):
        return self.face_app.get(frame)

    def estimate_age_gender(self, frame: np.ndarray, face_box: np.ndarray, face_obj: Any = None):
        h, w = frame.shape[:2]
        fx1, fy1, fx2, fy2 = [int(v) for v in face_box]
        fx1, fy1 = max(0, fx1), max(0, fy1)
        fx2, fy2 = min(w, fx2), min(h, fy2)
        if self.ov_age_gender.available and fx2 > fx1 and fy2 > fy1:
            ov_age, ov_gender = self.ov_age_gender.estimate(frame[fy1:fy2, fx1:fx2])
            if ov_age is not None and ov_gender is not None:
                return ov_age, ov_gender, "OpenVINO"

        if face_obj is not None:
            age_val = face_obj.get("age")
            gender_val = face_obj.get("gender")
            age_int = int(round(float(age_val))) if age_val is not None and np.isfinite(float(age_val)) else None
            gender_str = ("Male" if int(gender_val) == 1 else "Female") if gender_val is not None else None
            return age_int, gender_str, "InsightFace"
        return None, None, "None"

    def embed_reference_image(self, image_bgr: np.ndarray):
        faces = self.faces(image_bgr)
        if not faces:
            h, w = image_bgr.shape[:2]
            pad = max(h, w) // 3
            padded = cv2.copyMakeBorder(
                image_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            faces = self.faces(padded)
        if not faces:
            return None
        face = max(
            faces,
            key=lambda f: max(0, f.bbox[2] - f.bbox[0]) * max(0, f.bbox[3] - f.bbox[1]),
        )
        emb = np.asarray(face.embedding, dtype=np.float32)
        return emb / max(float(np.linalg.norm(emb)), 1e-12)


# -----------------------------------------------------------------------------
# Multi-Camera Manager (with Demo synthetic frame support if requested)
# -----------------------------------------------------------------------------
class CameraManager:
    def __init__(self, sources: dict[str, str], width: int = 640, height: int = 480, fps: int = 30):
        self.captures: dict[str, cv2.VideoCapture] = {}
        self.demo_feeds: set[str] = set()
        self.browser_feeds: set[str] = set()
        self.browser_frames: dict[str, np.ndarray] = {}
        self.browser_lock = threading.Lock()
        self.errors: dict[str, str] = {}
        self.width, self.height, self.fps = int(width), int(height), int(fps)

        for key in CAMERA_KEYS:
            source_text = str(sources.get(key, "")).strip()
            if not source_text:
                continue
            if source_text.lower() == "demo":
                self.demo_feeds.add(key)
                continue
            if source_text.lower() == "browser":
                self.browser_feeds.add(key)
                continue
            try:
                src = decode_source(source_text)
                cap = cv2.VideoCapture(src)
                if isinstance(src, int):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_FPS, self.fps)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(f"Could not open camera source: {source_text}")
                self.captures[key] = cap
            except Exception as exc:
                self.errors[key] = str(exc)

        if "rgb" not in self.captures and "rgb" not in self.demo_feeds and "rgb" not in self.browser_feeds:
            detail = self.errors.get("rgb", "RGB camera source is required.")
            self.release()
            raise RuntimeError(f"RGB camera unavailable. {detail}")

    def submit_frame(self, camera: str, frame: np.ndarray) -> bool:
        if camera not in self.browser_feeds or frame is None or frame.size == 0:
            return False
        with self.browser_lock:
            # Keep only the newest frame; inference must not build up a latency queue.
            self.browser_frames[camera] = normalise_camera_frame(frame, thermal=(camera == "thermal"))
        return True

    def read_all(self):
        frames = {}
        for key, cap in list(self.captures.items()):
            ok, frame = cap.read()
            if not ok or frame is None:
                # Loop video files automatically
                if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
            if ok and frame is not None:
                frames[key] = normalise_camera_frame(frame, thermal=(key == "thermal"))

        with self.browser_lock:
            browser_frames = self.browser_frames
            self.browser_frames = {}
        frames.update(browser_frames)

        for key in self.demo_feeds:
            canvas = np.full((480, 640, 3), (20, 34, 48), dtype=np.uint8)
            cv2.putText(
                canvas,
                f"DEMO MODE - {CAMERA_LABELS[key]}",
                (40, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (53, 208, 193),
                2,
            )
            cv2.putText(
                canvas,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                (40, 260),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (200, 220, 235),
                1,
            )
            frames[key] = canvas
        return frames

    def release(self):
        for cap in self.captures.values():
            try:
                cap.release()
            except Exception:
                pass
        self.captures.clear()


# -----------------------------------------------------------------------------
# Surveillance Runtime
# -----------------------------------------------------------------------------
class SurveillanceRuntime:
    def __init__(
        self,
        engine: AIEngine,
        db: PeopleDatabase,
        logger: EventLogger,
        camera_manager: CameraManager,
        cfg: dict,
    ):
        self.engine = engine
        self.db = db
        self.logger = logger
        self.camera_manager = camera_manager
        self.cfg = cfg
        self.voice = VoiceAlert(
            enabled=cfg.get("voice_enabled", True),
            rate=cfg.get("voice_rate", 170),
            volume=cfg.get("voice_volume", 1.0),
        )
        self.arduino = ArduinoOutput(cfg.get("arduino_port", ""))
        self.running = True
        self.tracks: dict[str, dict[int, dict]] = {key: {} for key in CAMERA_KEYS}
        self.visible_tracks: dict[str, list[dict]] = {key: [] for key in CAMERA_KEYS}
        self.next_ids = {key: 1 for key in CAMERA_KEYS}
        self.latest_frames: dict[str, np.ndarray] = {}
        self.annotated_frames: dict[str, np.ndarray] = {}
        self.selected_snapshot: Optional[dict] = None
        self.last_alert = 0.0
        self.last_known_log: dict[str, float] = {}
        self.last_animal_log: dict[str, float] = {}
        self.status_messages: deque[str] = deque(maxlen=50)
        self.lock = threading.RLock()
        self.arduino_status_code = "0"
        self.age_gender_backend = "OpenVINO" if engine.ov_age_gender.available else "InsightFace"

        if self.arduino.connected:
            self.status_messages.append(f"Arduino connected on {self.arduino.port} (9600 baud).")
        elif self.arduino.error:
            self.status_messages.append(self.arduino.error)
        if engine.ov_age_gender.error:
            self.status_messages.append(engine.ov_age_gender.error)

    def stop(self):
        self.running = False
        self.camera_manager.release()
        self.voice.stop()
        self.arduino.close()

    def _associate(self, camera: str, detections: list[dict], now: float):
        current = self.tracks[camera]
        pairs = []
        for di, det in enumerate(detections):
            for tid, track in current.items():
                if track["kind"] == det["kind"]:
                    score = box_iou(track["box"], det["box"])
                    if score >= 0.20:
                        pairs.append((score, di, tid))
        pairs.sort(reverse=True)
        used_d, used_t = set(), set()
        active = []
        for _, di, tid in pairs:
            if di in used_d or tid in used_t:
                continue
            used_d.add(di)
            used_t.add(tid)
            track = current[tid]
            track.update(detections[di])
            track["last_seen"] = now
            active.append(track)

        for di, det in enumerate(detections):
            if di in used_d:
                continue
            tid = self.next_ids[camera]
            self.next_ids[camera] += 1
            track = {
                **det,
                "id": tid,
                "first_seen": now,
                "last_seen": now,
                "status": "pending" if det["kind"] == "person" else "animal",
                "name": "",
                "batch": "",
                "similarity": 0.0,
                "face_box": None,
                "face_seen": False,
                "ages": deque(maxlen=15),
                "genders": deque(maxlen=15),
                "logged_status": "",
                "event_logged": False,
            }
            current[tid] = track
            active.append(track)

        expired = [tid for tid, tr in current.items() if now - tr["last_seen"] > 1.8]
        for tid in expired:
            del current[tid]
        return active

    @staticmethod
    def _age_gender(track: dict):
        ages = list(track.get("ages", []))
        genders = list(track.get("genders", []))
        age = int(np.median(ages)) if ages else None
        gender = max(set(genders), key=genders.count) if genders else None
        return age, gender

    def _record_event(self, event: str, camera: str, track: dict, species: str = ""):
        age, gender = self._age_gender(track)
        self.logger.log(
            event=event,
            camera=camera.upper(),
            name=track.get("name", "") if track.get("status") == "known" else (
                "Unknown Person" if track.get("kind") == "person" else ""
            ),
            batch=track.get("batch", "") if track.get("status") == "known" else "",
            track_id=track.get("id", ""),
            species=species,
            age=age if age is not None else "",
            gender=gender or "",
            confidence=f"{track.get('confidence', 0.0):.3f}",
            arduino_value=self.arduino.last_returned_value,
        )

    def _events(self, camera: str, track: dict, now: float):
        if track["kind"] == "animal":
            species = track["label"]
            if not track["event_logged"] and now - self.last_animal_log.get(species, 0.0) >= 10.0:
                track["event_logged"] = True
                self.last_animal_log[species] = now
                self._record_event("Animal detected", camera, track, species=species)
                self.status_messages.append(f"{camera.upper()}: Animal detected ({species})")
            return

        status = track["status"]
        if status == "known" and track["logged_status"] != "known":
            track["logged_status"] = "known"
            batch = str(track.get("batch", ""))
            if now - self.last_known_log.get(batch, 0.0) >= self.cfg["known_log_cooldown"]:
                self.last_known_log[batch] = now
                self._record_event("Known person detected", camera, track)
                self.status_messages.append(
                    f"{camera.upper()}: Known person {track.get('name', '')} ({batch})"
                )
        elif status == "unknown" and track["logged_status"] != "unknown":
            track["logged_status"] = "unknown"
            self._record_event("Unknown person detected", camera, track)
            self.status_messages.append(f"{camera.upper()}: UNKNOWN PERSON detected")
            if self.cfg["voice_enabled"] and now - self.last_alert >= self.cfg["alert_cooldown"]:
                self.last_alert = now
                self.voice.say(self.cfg["voice_message"])

    def _process_one(self, camera: str, frame: np.ndarray):
        now = time.time()
        detections = self.engine.detect(
            frame,
            confidence=self.cfg["confidence"],
            image_size=self.cfg["image_size"],
            detect_animals=self.cfg["detect_animals"],
        )
        active = self._associate(camera, detections, now)
        people = [t for t in active if t["kind"] == "person"]
        faces = self.engine.faces(frame) if people else []

        best_face: dict[int, Any] = {}
        for face in faces:
            cx = float((face.bbox[0] + face.bbox[2]) / 2)
            cy = float((face.bbox[1] + face.bbox[3]) / 2)
            candidates = [
                t for t in people
                if t["box"][0] <= cx <= t["box"][2] and t["box"][1] <= cy <= t["box"][3]
            ]
            if not candidates:
                continue
            track = min(
                candidates,
                key=lambda t: (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]),
            )
            face_area = max(0, face.bbox[2] - face.bbox[0]) * max(0, face.bbox[3] - face.bbox[1])
            prev = best_face.get(track["id"])
            if prev is None or face_area > prev[0]:
                best_face[track["id"]] = (face_area, face)

        for track in active:
            if track["kind"] == "person":
                face_pair = best_face.get(track["id"])
                if face_pair is not None:
                    face = face_pair[1]
                    track["face_box"] = np.asarray(face.bbox, dtype=np.int32)
                    track["face_seen"] = True
                    age_val, gender_val, _ = self.engine.estimate_age_gender(frame, track["face_box"], face)
                    if age_val is not None:
                        track["ages"].append(age_val)
                    if gender_val is not None:
                        track["genders"].append(gender_val)

                    embedding = np.asarray(face.embedding, dtype=np.float32)
                    embedding /= max(float(np.linalg.norm(embedding)), 1e-12)
                    match = self.db.match(embedding, self.cfg["match_threshold"])
                    if match is not None:
                        track["name"] = match["name"]
                        track["batch"] = match["batch"]
                        track["similarity"] = match["similarity"]
                        track["status"] = "known"
                else:
                    track["face_box"] = None
                    # Estimate age/gender from upper head region if OpenVINO is available and no face age yet
                    if not track["ages"] and self.engine.ov_age_gender.available:
                        x1, y1, x2, y2 = [int(v) for v in track["box"]]
                        head_y2 = y1 + max(12, int((y2 - y1) * 0.28))
                        ov_age, ov_gender = self.engine.ov_age_gender.estimate(frame[max(0, y1):head_y2, max(0, x1):x2])
                        if ov_age is not None:
                            track["ages"].append(ov_age)
                        if ov_gender is not None:
                            track["genders"].append(ov_gender)

                if track["status"] != "known" and now - track["first_seen"] >= self.cfg["unknown_grace"]:
                    if track["face_seen"] or not self.cfg["unknown_requires_face"]:
                        track["status"] = "unknown"

            self._events(camera, track, now)

        self.visible_tracks[camera] = active
        return self.draw_frame(camera, frame, active)

    def draw_frame(self, camera: str, frame: np.ndarray, active: list[dict]):
        output = frame.copy()
        colors = {
            "known": (65, 200, 100),
            "unknown": (60, 70, 235),
            "pending": (0, 175, 225),
            "animal": (225, 140, 40),
        }
        selected_tid = None
        if self.selected_snapshot and self.selected_snapshot.get("camera") == camera:
            selected_tid = self.selected_snapshot["track"]["id"]

        if self.cfg["show_masks"]:
            overlay = output.copy()
            for track in active:
                poly = track.get("poly")
                if poly is not None and len(poly) >= 3:
                    color = colors.get(track["status"], (150, 150, 150))
                    cv2.fillPoly(overlay, [np.asarray(poly, dtype=np.int32)], color)
            output = cv2.addWeighted(overlay, 0.22, output, 0.78, 0)

        for track in active:
            color = colors.get(track["status"], (170, 170, 170))
            is_sel = selected_tid is not None and track["id"] == selected_tid
            x1, y1, x2, y2 = [int(v) for v in track["box"]]
            cv2.rectangle(output, (x1, y1), (x2, y2), (193, 208, 53) if is_sel else color, 3 if is_sel else 2)
            poly = track.get("poly")
            if poly is not None and len(poly) >= 3:
                cv2.polylines(output, [np.asarray(poly, dtype=np.int32)], True, color, 1)

            age, gender = self._age_gender(track)
            ag_str = ""
            if age is not None or gender:
                ag_str = f" [{gender or '?'}, {age if age is not None else '?'}y]"

            if track["kind"] == "animal":
                title = f"{track['label']} {track['confidence']:.0%}"
            elif track["status"] == "known":
                title = f"{track['name']} | {track['batch']}{ag_str}"
            elif track["status"] == "unknown":
                title = f"UNKNOWN PERSON{ag_str}"
            else:
                title = f"IDENTIFYING...{ag_str}"

            font_scale = 0.50
            (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            y_text = max(20, y1 - 7)
            cv2.rectangle(
                output,
                (x1, max(0, y_text - th - 8)),
                (min(output.shape[1] - 1, x1 + tw + 10), y_text + 3),
                color,
                -1,
            )
            cv2.putText(output, title, (x1 + 4, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), 1, cv2.LINE_AA)
            if track.get("face_box") is not None:
                fx1, fy1, fx2, fy2 = [int(v) for v in track["face_box"]]
                cv2.rectangle(output, (fx1, fy1), (fx2, fy2), (245, 245, 245), 1)

        cv2.putText(
            output,
            CAMERA_LABELS.get(camera, camera.upper()),
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return output

    def step(self):
        if not self.running:
            return
        frames = self.camera_manager.read_all()
        if not frames:
            # Browser sources only deliver new frames when the visitor's webcam is active.
            # Expire tracks when the browser pauses or closes so metrics do not remain stale.
            now = time.time()
            for camera in CAMERA_KEYS:
                expired = [tid for tid, track in self.tracks[camera].items()
                           if now - float(track.get("last_seen", 0.0)) > 1.8]
                for tid in expired:
                    self.tracks[camera].pop(tid, None)
                self.visible_tracks[camera] = [track for track in self.visible_tracks[camera]
                                               if now - float(track.get("last_seen", 0.0)) <= 1.8]
            if self.selected_snapshot:
                selected_track = self.selected_snapshot.get("track", {})
                if now - float(selected_track.get("last_seen", 0.0)) > 1.8:
                    self.selected_snapshot = None
        for camera, frame in frames.items():
            try:
                if self.cfg["analyse_all_feeds"] or camera == "rgb":
                    annotated = self._process_one(camera, frame)
                else:
                    annotated = frame.copy()
                    cv2.putText(annotated, "DISPLAY ONLY", (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 255), 2, cv2.LINE_AA)
                with self.lock:
                    self.latest_frames[camera] = frame.copy()
                    self.annotated_frames[camera] = annotated
            except Exception as exc:
                self.status_messages.append(f"{camera.upper()} error: {exc}")
                with self.lock:
                    self.latest_frames[camera] = frame.copy()
                    self.annotated_frames[camera] = frame.copy()

        now = time.time()
        all_active = [
            tr
            for cam_tracks in self.visible_tracks.values()
            for tr in cam_tracks
            if now - float(tr.get("last_seen", 0.0)) <= 1.8
        ]
        known_now = any(tr["kind"] == "person" and tr["status"] == "known" for tr in all_active)
        unknown_now = any(tr["kind"] == "person" and tr["status"] == "unknown" for tr in all_active)

        if known_now and unknown_now:
            status_code = "3"
        elif unknown_now:
            status_code = "2"
        elif known_now:
            status_code = "1"
        else:
            status_code = "0"

        self.arduino_status_code = status_code
        self.arduino.send_status(status_code)

    @staticmethod
    def _freeze_track(track: dict) -> dict:
        frozen = dict(track)
        frozen["box"] = list(track["box"])
        frozen["poly"] = None if track.get("poly") is None else np.asarray(track["poly"]).copy()
        frozen["face_box"] = None if track.get("face_box") is None else np.asarray(track["face_box"]).copy()
        frozen["ages"] = deque(track.get("ages", []), maxlen=15)
        frozen["genders"] = deque(track.get("genders", []), maxlen=15)
        return frozen

    def select_person_at(self, camera: str, x: float, y: float) -> bool:
        with self.lock:
            frame = self.latest_frames.get(camera)
            if frame is None:
                return False
            candidates = [
                t for t in self.visible_tracks.get(camera, [])
                if t["kind"] == "person" and point_inside_track(t, x, y)
            ]
            if not candidates:
                return False
            selected = min(
                candidates,
                key=lambda t: (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]),
            )
            self.selected_snapshot = {
                "camera": camera,
                "track": self._freeze_track(selected),
                "frame": frame.copy(),
            }
            return True

    def selection_payload(self) -> Optional[dict]:
        with self.lock:
            snap = self.selected_snapshot
            if snap is None:
                return None
            cam = snap["camera"]
            track = dict(snap["track"])
            frame = snap["frame"].copy()

        body, segmented, face = render_person_crops(frame, track)
        age, gender = self._age_gender(track)
        return {
            "camera": cam.upper(),
            "track_id": track["id"],
            "status": track["status"].upper(),
            "name": track.get("name") or ("Unknown Person" if track["status"] == "unknown" else "Identifying..."),
            "batch": track.get("batch", "") or "—",
            "age": age if age is not None else "—",
            "gender": gender or "—",
            "confidence": f"{track.get('confidence', 0.0):.1%}",
            "face_detected": face is not None,
            "match_score": f"{track.get('similarity', 0.0):.3f}" if track.get("status") == "known" else "—",
            "body_b64": encode_image_b64(body, ".jpg"),
            "segmented_b64": encode_image_b64(segmented, ".png"),
            "face_b64": encode_image_b64(face, ".png"),
        }

    def save_selected(self) -> tuple[bool, str, list[str]]:
        with self.lock:
            snap = self.selected_snapshot
            if snap is None:
                return False, "Click a detected person first.", []
            camera, track, frame = snap["camera"], snap["track"], snap["frame"].copy()

        body, segmented, face = render_person_crops(frame, track)
        if segmented is None:
            return False, "Could not crop selected person.", []

        now = datetime.now()
        folder = SAVED_DIR / now.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        known = track.get("status") == "known"
        label = safe_name(f"{track.get('name')}_{track.get('batch')}") if known else "Unknown_Person"
        base = f"{label}_{camera}_{now.strftime('%H%M%S_%f')[:-3]}"
        age, gender = self._age_gender(track)
        saved_paths = []

        if body is not None:
            p_body = folder / f"{base}_person_crop.jpg"
            if cv2.imwrite(str(p_body), body):
                saved_paths.append(str(p_body.resolve()))
        p_seg = folder / f"{base}_person_segment.png"
        if cv2.imwrite(str(p_seg), segmented):
            saved_paths.append(str(p_seg.resolve()))
        if face is not None:
            p_face = folder / f"{base}_face.png"
            if cv2.imwrite(str(p_face), face):
                saved_paths.append(str(p_face.resolve()))

        if not saved_paths:
            return False, "Failed to write image files.", []

        combined_paths = " | ".join(saved_paths)
        self.logger.log(
            event="Manual image save",
            camera=camera.upper(),
            name=track.get("name", "") if known else "Unknown Person",
            batch=track.get("batch", "") if known else "",
            track_id=track.get("id", ""),
            age=age if age is not None else "",
            gender=gender or "",
            confidence=f"{track.get('confidence', 0.0):.3f}",
            arduino_value=self.arduino.last_returned_value,
            saved_path=combined_paths,
        )
        self.status_messages.append(f"Manual save ({len(saved_paths)} files) recorded to CSV.")
        return True, f"Saved {len(saved_paths)} file(s) & logged to CSV.", saved_paths

    def metrics(self) -> dict:
        with self.lock:
            tracks = [t for cam in CAMERA_KEYS for t in self.visible_tracks[cam]]
            people_now = sum(1 for t in tracks if t["kind"] == "person")
            unknown_now = sum(1 for t in tracks if t["kind"] == "person" and t["status"] == "unknown")
            animals_now = sum(1 for t in tracks if t["kind"] == "animal")
            return {
                "humans_in_view": people_now,
                "unknown_persons": unknown_now,
                "animals_in_view": animals_now,
                "active_cameras": list(self.latest_frames.keys()),
                "arduino_connected": self.arduino.connected or self.arduino.remote_connected,
                "arduino_port": self.arduino.port,
                "arduino_sent": self.arduino_status_code,
                "arduino_returned": self.arduino.last_returned_value,
                "arduino_error": self.arduino.error,
                "age_gender_backend": self.age_gender_backend,
                "voice_backend": "Browser speech (web client)",
                "messages": list(self.status_messages)[-10:][::-1],
            }


# -----------------------------------------------------------------------------
# Global Controller & Background Loop
# -----------------------------------------------------------------------------
class SentinelController:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cloud_mode = bool(getattr(args, "cloud_mode", False))
        self.db = PeopleDatabase()
        self.logger = EventLogger(vercel_webhook=args.vercel_url)
        self.engine: Optional[AIEngine] = None
        self.engine_signature: Optional[tuple] = None
        self.runtime: Optional[SurveillanceRuntime] = None
        self.loop_thread: Optional[threading.Thread] = None
        self.starting = False
        self.start_error = ""
        self.lock = threading.Lock()
        self.config: dict[str, Any] = {
            "rgb_source": "browser" if self.cloud_mode else args.rgb,
            "ir_r_source": args.ir_r,
            "ir_l_source": args.ir_l,
            "thermal_source": args.thermal,
            "model_name": args.model,
            "yolo_backend": args.yolo_backend,
            "yolo_device": args.device,
            "confidence": args.conf,
            "image_size": 640,
            "face_provider": "CPUExecutionProvider",
            "face_size": 640,
            "match_threshold": args.threshold,
            "detect_animals": True,
            "show_masks": True,
            "analyse_all_feeds": False,
            "unknown_grace": 2.0,
            "unknown_requires_face": True,
            "voice_enabled": not args.no_voice,
            "voice_message": "Alert! Unknown person detected.",
            "known_log_cooldown": 30.0,
            "alert_cooldown": 8.0,
            "voice_rate": 170,
            "voice_volume": 1.0,
            "arduino_port": args.arduino_port,
            "save_key": args.save_key.lower(),
            "use_openvino_age_gender": True,
        }

    def ensure_engine(self) -> AIEngine:
        signature = (
            self.config["model_name"], self.config["yolo_backend"],
            self.config["yolo_device"], self.config["face_provider"],
            int(self.config["face_size"]), bool(self.config["use_openvino_age_gender"]),
        )
        if self.engine is None or self.engine_signature != signature:
            self.engine = AIEngine(
                model_name=self.config["model_name"],
                yolo_backend=self.config["yolo_backend"],
                yolo_device=self.config["yolo_device"],
                face_provider=self.config["face_provider"],
                face_threshold=float(self.config["match_threshold"]),
                face_det_size=int(self.config["face_size"]),
                use_openvino_age_gender=bool(self.config["use_openvino_age_gender"]),
            )
            self.engine_signature = signature
        return self.engine

    def start(self, overrides: Optional[dict] = None):
        with self.lock:
            if overrides:
                allowed = {
                    "model_name", "yolo_backend", "confidence", "match_threshold",
                    "detect_animals", "show_masks", "analyse_all_feeds",
                    "use_openvino_age_gender", "save_key", "voice_message",
                }
                self.config.update({k: v for k, v in overrides.items() if k in allowed})
            if self.cloud_mode:
                # Cloud cannot open a camera attached to the visitor's PC or its USB serial port.
                self.config.update({
                    "rgb_source": "browser", "ir_r_source": "", "ir_l_source": "",
                    "thermal_source": "", "arduino_port": "", "voice_enabled": False,
                    "yolo_device": "cpu", "face_provider": "CPUExecutionProvider",
                })
            self.stop()
            engine = self.ensure_engine()
            sources = {
                "rgb": self.config.get("rgb_source", "0"),
                "ir_r": self.config.get("ir_r_source", ""),
                "ir_l": self.config.get("ir_l_source", ""),
                "thermal": self.config.get("thermal_source", ""),
            }
            cam_mgr = CameraManager(sources)
            self.runtime = SurveillanceRuntime(engine, self.db, self.logger, cam_mgr, self.config)
            self.loop_thread = threading.Thread(target=self._run_loop, daemon=True)
            self.loop_thread.start()

    def stop(self):
        if self.runtime is not None:
            self.runtime.stop()
            self.runtime = None

    def _run_loop(self):
        rt = self.runtime
        if rt is None:
            return
        while rt.running:
            rt.step()
            time.sleep(0.01)


controller: Optional[SentinelController] = None


# -----------------------------------------------------------------------------
# Cloud browser authentication (shared passphrase; no secret is shipped in JS)
# -----------------------------------------------------------------------------
ACCESS_PASSWORD = os.getenv("SENTINEL_ACCESS_PASSWORD", "")
SESSION_SECRET = os.getenv("SENTINEL_SECRET_KEY", "") or secrets.token_urlsafe(48)
SESSION_TTL_SECONDS = 12 * 60 * 60


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def create_session_token() -> str:
    payload = json.dumps({"exp": int(time.time()) + SESSION_TTL_SECONDS}, separators=(",", ":")).encode()
    body = _b64url(payload)
    signature = hmac.new(SESSION_SECRET.encode(), body.encode(), hashlib.sha256).digest()
    return body + "." + _b64url(signature)


def valid_session_token(token: str) -> bool:
    try:
        body, signature = token.split(".", 1)
        expected = _b64url(hmac.new(SESSION_SECRET.encode(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return False
        padded = body + "=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()))
        return int(payload.get("exp", 0)) > int(time.time())
    except Exception:
        return False


class AccessMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if request.method == "OPTIONS" or path in {"/", "/api/health", "/api/auth/login"}:
            return await call_next(request)
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        # The <img> MJPEG endpoint cannot attach Authorization headers.
        if not token and path.startswith("/stream/"):
            token = request.query_params.get("token", "")
        if not valid_session_token(token):
            return JSONResponse({"ok": False, "error": "Sign in required or session expired."}, status_code=401)
        return await call_next(request)


async def api_auth_login(request: Request):
    if not ACCESS_PASSWORD:
        return JSONResponse({"ok": False, "error": "Server access password is not configured."}, status_code=503)
    try:
        data = await request.json()
    except Exception:
        data = {}
    supplied = str(data.get("password", ""))
    if not hmac.compare_digest(supplied.encode("utf-8"), ACCESS_PASSWORD.encode("utf-8")):
        return JSONResponse({"ok": False, "error": "Incorrect password."}, status_code=401)
    return JSONResponse({"ok": True, "token": create_session_token(), "expires_in": SESSION_TTL_SECONDS})


# -----------------------------------------------------------------------------
# Starlette HTTP + MJPEG API (serves Vercel Web Dashboard & Local Fallback)
# -----------------------------------------------------------------------------
async def api_health(request: Request):
    rt = controller.runtime
    return JSONResponse({
        "ok": True,
        "running": bool(rt and rt.running),
        "starting": controller.starting,
        "start_error": controller.start_error,
        "save_key": controller.config["save_key"],
        "csv_path": str(LOG_FILE.resolve()),
        "people_db_path": str(PEOPLE_FILE.resolve()),
    })


async def api_status(request: Request):
    rt = controller.runtime
    if rt is None or not rt.running:
        return JSONResponse({
            "running": False,
            "starting": controller.starting,
            "start_error": controller.start_error,
            "config": controller.config,
            "metrics": {
                "humans_in_view": 0,
                "unknown_persons": 0,
                "animals_in_view": 0,
                "active_cameras": [],
                "arduino_connected": False,
                "arduino_port": controller.config.get("arduino_port", ""),
                "arduino_sent": "0",
                "arduino_returned": "IDLE",
                "arduino_error": "",
                "age_gender_backend": "OpenVINO / InsightFace",
                "voice_backend": "Browser speech (web client)",
                "messages": [],
            },
        })
    return JSONResponse({
        "running": True,
        "config": controller.config,
        "metrics": rt.metrics(),
    })


async def api_browser_frame(request: Request):
    camera = request.path_params["camera"]
    if camera not in CAMERA_KEYS:
        return JSONResponse({"ok": False, "error": "Unknown camera."}, status_code=404)
    rt = controller.runtime
    if rt is None or not rt.running:
        return JSONResponse({"ok": False, "error": "Start surveillance before sending webcam frames."}, status_code=409)
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > 5 * 1024 * 1024:
        return JSONResponse({"ok": False, "error": "Frame is larger than 5 MB."}, status_code=413)
    raw = await request.body()
    if not raw or len(raw) > 5 * 1024 * 1024:
        return JSONResponse({"ok": False, "error": "Frame is empty or larger than 5 MB."}, status_code=413)
    encoded = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"ok": False, "error": "Could not decode JPEG frame."}, status_code=400)
    if frame.shape[1] > 1280 or frame.shape[0] > 960:
        scale = min(1280 / frame.shape[1], 960 / frame.shape[0])
        frame = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    accepted = rt.camera_manager.submit_frame(camera, frame)
    if not accepted:
        return JSONResponse({"ok": False, "error": "This camera is not configured for browser input."}, status_code=400)
    return JSONResponse({"ok": True})


async def api_start(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if controller.starting:
        return JSONResponse({"ok": True, "starting": True}, status_code=202)
    if controller.runtime is not None and controller.runtime.running:
        return JSONResponse({"ok": True, "running": True})

    controller.starting = True
    controller.start_error = ""

    def start_in_background():
        try:
            controller.start(body if isinstance(body, dict) else None)
        except Exception as exc:
            controller.start_error = str(exc)
        finally:
            controller.starting = False

    threading.Thread(target=start_in_background, name="sentinel-model-start", daemon=True).start()
    return JSONResponse({"ok": True, "starting": True}, status_code=202)


async def api_stop(request: Request):
    controller.stop()
    return JSONResponse({"ok": True, "running": False})


async def stream_camera(request: Request):
    camera = request.path_params["camera"]
    if camera not in CAMERA_KEYS:
        return Response("Unknown camera", status_code=404)

    async def frame_gen():
        import asyncio
        while True:
            rt = controller.runtime
            if rt is None or not rt.running:
                if controller.starting:
                    await asyncio.sleep(0.15)
                    continue
                break
            with rt.lock:
                frame = rt.annotated_frames.get(camera)
            if frame is not None:
                ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                    )
            await asyncio.sleep(0.06)

    return StreamingResponse(
        frame_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


async def api_snapshot(request: Request):
    camera = request.path_params["camera"]
    rt = controller.runtime
    if rt is None or not rt.running:
        return Response(status_code=204)
    with rt.lock:
        frame = rt.annotated_frames.get(camera)
    if frame is None:
        return Response(status_code=204)
    ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return Response(status_code=500)
    return Response(jpg.tobytes(), media_type="image/jpeg")


async def api_select(request: Request):
    rt = controller.runtime
    if rt is None or not rt.running:
        return JSONResponse({"ok": False, "error": "Surveillance is not running."}, status_code=400)
    data = await request.json()
    camera = str(data.get("camera", "rgb"))
    norm_x = float(data.get("norm_x", -1))
    norm_y = float(data.get("norm_y", -1))
    with rt.lock:
        frame = rt.latest_frames.get(camera)
    if frame is None:
        return JSONResponse({"ok": False, "error": f"No frame for {camera}."})
    h, w = frame.shape[:2]
    px = norm_x * w if 0.0 <= norm_x <= 1.0 else float(data.get("x", 0))
    py = norm_y * h if 0.0 <= norm_y <= 1.0 else float(data.get("y", 0))
    ok = rt.select_person_at(camera, px, py)
    return JSONResponse({"ok": ok, "selected": rt.selection_payload()})


async def api_selected(request: Request):
    rt = controller.runtime
    if rt is None:
        return JSONResponse({"selected": None})
    return JSONResponse({"selected": rt.selection_payload()})


async def api_clear_selection(request: Request):
    rt = controller.runtime
    if rt is not None:
        with rt.lock:
            rt.selected_snapshot = None
    return JSONResponse({"ok": True})


async def api_save_selected(request: Request):
    rt = controller.runtime
    if rt is None:
        return JSONResponse({"ok": False, "message": "Surveillance not running."}, status_code=400)
    ok, msg, paths = rt.save_selected()
    return JSONResponse({"ok": ok, "message": msg, "paths": paths}, status_code=200 if ok else 400)


async def api_people(request: Request):
    if request.method == "GET":
        return JSONResponse({"people": controller.db.records()})
    if request.method == "DELETE":
        data = await request.json()
        removed = controller.db.delete_person(data.get("name", ""), data.get("batch", ""))
        return JSONResponse({"ok": removed > 0, "removed": removed})

    form = await request.form()
    name = str(form.get("name", "")).strip()
    batch = str(form.get("batch", "")).strip()
    files = form.getlist("files")
    if not name or not batch or not files:
        return JSONResponse(
            {"ok": False, "error": "Name, batch number, and at least one image are required."},
            status_code=400,
        )
    engine = controller.ensure_engine()
    added, failures = 0, []
    for f in files:
        raw = await f.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            failures.append(f"{getattr(f, 'filename', 'file')}: invalid image")
            continue
        emb = engine.embed_reference_image(img)
        if emb is None:
            failures.append(f"{getattr(f, 'filename', 'file')}: no face detected")
            continue
        controller.db.add_reference(name, batch, img, emb)
        added += 1
    return JSONResponse({"ok": added > 0, "added": added, "failures": failures})


async def api_events(request: Request):
    limit = int(request.query_params.get("limit", "40"))
    return JSONResponse({"events": controller.logger.read_recent(limit)})


async def api_events_csv(request: Request):
    if not LOG_FILE.exists():
        return Response("", media_type="text/csv")
    return Response(
        LOG_FILE.read_bytes(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sentinel_events.csv"'},
    )


async def api_arduino_test(request: Request):
    rt = controller.runtime
    if rt is None:
        return JSONResponse({"ok": False, "error": "Start surveillance first."}, status_code=400)
    data = await request.json()
    code = str(data.get("code", "0"))
    rt.arduino.send_status(code, force=True)
    time.sleep(0.15)
    return JSONResponse({
        "ok": True,
        "sent": code,
        "returned": rt.arduino.last_returned_value,
    })


async def api_arduino_feedback(request: Request):
    rt = controller.runtime
    if rt is None:
        return JSONResponse({"ok": False, "error": "Surveillance is not running."}, status_code=409)
    try:
        data = await request.json()
        if "connected" in data:
            rt.arduino.remote_connected = bool(data.get("connected"))
        value = str(data.get("value", ""))[:160]
        if value:
            rt.arduino.last_returned_value = value
        return JSONResponse({"ok": True})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def home_page(request: Request):
    return HTMLResponse(
        """
        <html><body style="font-family:sans-serif;background:#08111f;color:#eaf2f9;padding:32px;">
        <h2>SENTINEL 3D — Cloud AI Engine Running</h2>
        <p>Connect your Vercel dashboard to this cloud API. The browser sends webcam frames securely for CPU inference.</p>
        <ul>
          <li>Health: <a style="color:#35d0c1" href="/api/health">/api/health</a></li>
          <li>Live Status: <a style="color:#35d0c1" href="/api/status">/api/status</a></li>
          <li>RGB MJPEG Stream: <a style="color:#35d0c1" href="/stream/rgb">/stream/rgb</a></li>
          <li>Events CSV: <a style="color:#35d0c1" href="/api/events/csv">/api/events/csv</a></li>
        </ul>
        </body></html>
        """
    )


def build_app() -> Starlette:
    routes = [
        Route("/", home_page),
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/auth/login", api_auth_login, methods=["POST"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/start", api_start, methods=["POST"]),
        Route("/api/frame/{camera}", api_browser_frame, methods=["POST"]),
        Route("/api/stop", api_stop, methods=["POST"]),
        Route("/stream/{camera}", stream_camera, methods=["GET"]),
        Route("/api/snapshot/{camera}", api_snapshot, methods=["GET"]),
        Route("/api/select", api_select, methods=["POST"]),
        Route("/api/selected", api_selected, methods=["GET"]),
        Route("/api/clear_selection", api_clear_selection, methods=["POST"]),
        Route("/api/save_selected", api_save_selected, methods=["POST"]),
        Route("/api/people", api_people, methods=["GET", "POST", "DELETE"]),
        Route("/api/events", api_events, methods=["GET"]),
        Route("/api/events/csv", api_events_csv, methods=["GET"]),
        Route("/api/arduino/test", api_arduino_test, methods=["POST"]),
        Route("/api/arduino/feedback", api_arduino_feedback, methods=["POST"]),
    ]
    app = Starlette(routes=routes)
    allowed_origins = [x.strip().rstrip("/") for x in os.getenv("FRONTEND_ORIGIN", "http://localhost:5500,http://127.0.0.1:5500").split(",") if x.strip()]
    app.add_middleware(AccessMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        allow_credentials=False,
    )
    return app


# -----------------------------------------------------------------------------
# Optional Local OpenCV Interactive Window (Click Human + Press Assigned Key)
# -----------------------------------------------------------------------------
def run_opencv_window_loop(ctrl: SentinelController):
    win = "SENTINEL 3D — Click Human | Save Key: " + ctrl.config["save_key"].upper()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and ctrl.runtime is not None:
            ctrl.runtime.select_person_at("rgb", float(x), float(y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    save_ord = ord(ctrl.config["save_key"][0].lower())

    while True:
        rt = ctrl.runtime
        if rt is not None and rt.running:
            with rt.lock:
                frame = rt.annotated_frames.get("rgb")
            if frame is not None:
                display = frame.copy()
                payload = rt.selection_payload()
                if payload and payload.get("face_b64"):
                    cv2.putText(
                        display,
                        f"SELECTED: {payload['name']} ({payload['batch']}) | Press '{ctrl.config['save_key']}' to save",
                        (12, display.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (193, 208, 53),
                        2,
                    )
                cv2.imshow(win, display)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            ctrl.stop()
            break
        elif key == save_ord and rt is not None:
            ok, msg, _ = rt.save_selected()
            print(f"[MANUAL SAVE] {msg}")
        elif key == ord("u"):
            enroll_via_tkinter(ctrl)
    cv2.destroyAllWindows()


def enroll_via_tkinter(ctrl: SentinelController):
    try:
        import tkinter as tk
        from tkinter import filedialog, simpledialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Select Reference Face Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not path:
            root.destroy()
            return
        name = simpledialog.askstring("Known Person", "Enter Person Name:", parent=root)
        batch = simpledialog.askstring("Known Person", "Enter Batch / ID No.:", parent=root)
        root.destroy()
        if name and batch:
            img = cv2.imread(path)
            if img is not None:
                emb = ctrl.ensure_engine().embed_reference_image(img)
                if emb is not None:
                    ctrl.db.add_reference(name, batch, img, emb)
                    print(f"[ENROLLED] {name} ({batch}) saved.")
    except Exception as exc:
        print(f"[ENROLL ERROR] {exc}")


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SENTINEL 3D Single-File Surveillance Engine")
    parser.add_argument("--host", default="0.0.0.0", help="API server bind host")
    parser.add_argument("--port", type=int, default=8000, help="API server port")
    parser.add_argument("--rgb", default="0", help="RGB camera index, video path, RTSP URL, or 'demo'")
    parser.add_argument("--ir-r", default="", help="IR (R) camera index or URL")
    parser.add_argument("--ir-l", default="", help="IR (L) camera index or URL")
    parser.add_argument("--thermal", default="", help="Thermal camera index or URL")
    parser.add_argument("--model", default="yolo26s-seg.pt", help="YOLO segmentation weights")
    parser.add_argument("--yolo-backend", default="PyTorch", choices=["PyTorch", "OpenVINO"])
    parser.add_argument("--device", default="", help="YOLO device (blank = auto)")
    parser.add_argument("--conf", type=float, default=0.40, help="YOLO confidence threshold")
    parser.add_argument("--threshold", type=float, default=0.42, help="Face match cosine threshold")
    parser.add_argument("--arduino-port", default="", help="Arduino serial port e.g. COM3")
    parser.add_argument("--save-key", default="s", help="Assigned key for manual image save")
    parser.add_argument("--no-voice", action="store_true", help="Disable pyttsx3 voice alerts")
    parser.add_argument("--auto-start", action="store_true", help="Start surveillance immediately on launch")
    parser.add_argument("--show-window", action="store_true", help="Also open local OpenCV window")
    parser.add_argument("--vercel-url", default="", help="Optional Vercel app URL to mirror events")
    return parser.parse_args()


def server_args_from_env() -> argparse.Namespace:
    """Arguments used when the module is imported by Uvicorn on a cloud host."""
    return argparse.Namespace(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        rgb="browser",
        ir_r="",
        ir_l="",
        thermal="",
        model=os.getenv("SENTINEL_MODEL", "yolo26n-seg.pt"),
        yolo_backend=os.getenv("SENTINEL_YOLO_BACKEND", "OpenVINO"),
        device="cpu",
        conf=0.40,
        threshold=0.42,
        arduino_port="",
        save_key="s",
        no_voice=True,
        auto_start=False,
        show_window=False,
        vercel_url="",
        cloud_mode=True,
    )


# Uvicorn imports `app` from this module; create the controller at import time.
controller: Optional[SentinelController] = SentinelController(server_args_from_env())
app = build_app()


if __name__ == "__main__":
    cli_args = parse_args()
    cli_args.cloud_mode = False
    controller = SentinelController(cli_args)
    if cli_args.auto_start or cli_args.show_window:
        try:
            controller.start()
        except Exception as exc:
            print(f"[STARTUP WARNING] Could not auto-start camera: {exc}")
            print("Server still running — configure camera from the web dashboard.")

    if cli_args.show_window:
        threading.Thread(
            target=lambda: uvicorn.run(app, host=cli_args.host, port=cli_args.port, log_level="warning"),
            daemon=True,
        ).start()
        run_opencv_window_loop(controller)
    else:
        print(f"SENTINEL 3D Engine listening on http://localhost:{cli_args.port}")
        uvicorn.run(app, host=cli_args.host, port=cli_args.port, log_level="info")
