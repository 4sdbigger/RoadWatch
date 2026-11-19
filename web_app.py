"""Local RoadWatch interface. Run with: python web_app.py"""

import cgi
import json
import mimetypes
import re
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
OUTPUTS = ROOT / "outputs"
UPLOADS = OUTPUTS / "web_uploads"
MODELS = ["yolov8s_seed0_best.pt", "yolo12s_seed0_best.pt", "yolo12m_seed0_best.pt"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
MAX_UPLOAD = 200 * 1024 * 1024
JOBS = {}
LOCK = threading.Lock()
WORKERS = ThreadPoolExecutor(max_workers=1)


def public_report(report, job_id):
    """Keep server paths private and expose only files belonging to this job."""
    if report.get("type") == "image":
        data = report["data"]
        return {
            "type": "image", "status": data.get("status"),
            "model": Path(data["model"]).stem,
            "processed_images": data.get("processed_images", 0),
            "counts": data.get("counts", {}),
            "results": [{
                "image": item["image"], "counts": item["counts"],
                "detections": item["detections"],
                "preview": f"/api/jobs/{job_id}/files/{Path(item['output']).name}",
            } for item in data.get("results", [])],
        }
    data = report["data"]
    return {
        "type": "video", "status": data.get("status"), "model": data.get("model"),
        "processed_frames": data.get("processed_frames", 0),
        "sampled_frames": data.get("sampled_frames", 0),
        "confirmed_tracks": data.get("confirmed_tracks", 0),
        "counts": data.get("confirmed_track_counts", {}),
        "events": [{
            "category": event["best"]["category"],
            "confidence": event["best"]["confidence"],
            "timestamp_seconds": event["best"]["timestamp_seconds"],
            "observations": event["observations"],
            "confirmed": event["confirmed"],
            "preview": f"/api/jobs/{job_id}/files/{event['screenshot']}",
        } for event in data.get("events", [])],
    }


def run_job(job_id, upload, model, kind, conf, imgsz, iou):
    try:
        with LOCK:
            JOBS[job_id]["status"] = "running"
        model_path = ROOT / model
        if kind == "image":
            from detect import detect_images
            data = detect_images(model_path=model_path, images_dir=upload.parent,
                                 output_dir=OUTPUTS / "web" / job_id,
                                 conf=conf, imgsz=imgsz, iou=iou)
        else:
            command = [sys.executable, str(ROOT / "detect_video.py"), str(upload),
                       "--model", str(model_path), "--conf", str(conf),
                       "--imgsz", str(imgsz), "--iou", str(iou), "--interval", "0.5"]
            process = subprocess.run(command, cwd=ROOT, capture_output=True,
                                     text=True, errors="replace", check=False)
            if process.returncode:
                raise RuntimeError((process.stderr or process.stdout)[-1200:])
            match = re.search(r"^Complete\. Results: (.+)$", process.stdout, re.MULTILINE)
            if not match:
                raise RuntimeError("Video detection finished without a result path")
            output_dir = Path(match.group(1).strip()).resolve()
            if not output_dir.is_relative_to(OUTPUTS.resolve()):
                raise RuntimeError("Unexpected video output path")
            data = json.loads((output_dir / "detections.json").read_text(encoding="utf-8"))
        output_dir = Path(data["output_dir"]) if kind == "image" else output_dir
        with LOCK:
            JOBS[job_id].update(status="completed", output_dir=output_dir,
                                report=public_report({"type": kind, "data": data}, job_id))
    except Exception as exc:
        with LOCK:
            JOBS[job_id].update(status="failed", error=str(exc))
    finally:
        upload.unlink(missing_ok=True)
        try:
            upload.parent.rmdir()
        except OSError:
            pass


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, path):
        if not path.is_file():
            return self.respond(HTTPStatus.NOT_FOUND, {"error": "File not found"})
        self.respond(HTTPStatus.OK, path.read_bytes(),
                     mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    def do_GET(self):
        route = unquote(urlsplit(self.path).path)
        if route == "/api/summary":
            source = ROOT / "evaluation" / "results.json"
            summary = json.loads(source.read_text(encoding="utf-8")) if source.exists() else None
            baseline = None
            if summary and summary.get("image_level", {}).get("models"):
                from evaluation_report import always_positive
                first = summary["image_level"]["models"][0]
                baseline = always_positive(first["damaged_images"], first["images"])
            return self.respond(HTTPStatus.OK, {
                "models": [{"name": name, "available": (ROOT / name).is_file()}
                           for name in MODELS], "evaluation": summary, "baseline": baseline,
                "samples": [f"/samples/{p.name}" for p in sorted((ROOT / "australia_test").glob("*.jpg"))],
            })
        match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})", route)
        if match:
            with LOCK:
                job = JOBS.get(match.group(1))
                payload = ({k: v for k, v in job.items() if k != "output_dir"}
                           if job else None)
            return self.respond(HTTPStatus.OK if payload else HTTPStatus.NOT_FOUND,
                                payload or {"error": "Job not found"})
        match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/files/(.+)", route)
        if match:
            with LOCK:
                job = JOBS.get(match.group(1))
            if not job or job["status"] != "completed":
                return self.respond(HTTPStatus.NOT_FOUND, {"error": "Result not found"})
            root = job["output_dir"].resolve()
            target = (root / match.group(2)).resolve()
            if not target.is_relative_to(root) or target.suffix.lower() not in IMAGE_EXTENSIONS:
                return self.respond(HTTPStatus.FORBIDDEN, {"error": "Invalid file"})
            return self.serve_file(target)
        if route.startswith("/samples/"):
            name = route.removeprefix("/samples/")
            if Path(name).name != name or not name.lower().endswith(".jpg"):
                return self.respond(HTTPStatus.BAD_REQUEST, {"error": "Invalid sample"})
            return self.serve_file(ROOT / "australia_test" / name)
        target = WEB / ("index.html" if route == "/" else route.removeprefix("/"))
        if not target.resolve().is_relative_to(WEB.resolve()):
            return self.respond(HTTPStatus.FORBIDDEN, {"error": "Invalid path"})
        return self.serve_file(target)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/jobs":
            return self.respond(HTTPStatus.NOT_FOUND, {"error": "Route not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_UPLOAD:
                raise ValueError("Choose a file smaller than 200 MB")
            if not self.headers.get("Content-Type", "").startswith("multipart/form-data"):
                raise ValueError("Expected a file upload")
            form = cgi.FieldStorage(fp=self.rfile, headers=self.headers,
                                    environ={"REQUEST_METHOD": "POST",
                                             "CONTENT_TYPE": self.headers["Content-Type"],
                                             "CONTENT_LENGTH": str(length)})
            file = form["file"] if "file" in form else None
            if file is None or not file.filename:
                raise ValueError("Choose an image or video")
            extension = Path(file.filename).suffix.lower()
            if extension in IMAGE_EXTENSIONS:
                kind = "image"
            elif extension in VIDEO_EXTENSIONS:
                kind = "video"
            else:
                raise ValueError("Supported formats: JPG, PNG, MP4, AVI, MOV")
            model = form.getfirst("model", "")
            if model not in MODELS:
                raise ValueError("Choose a supported model")
            if not (ROOT / model).is_file():
                raise ValueError(f"Missing model weight: {model}")
            conf, iou = float(form.getfirst("conf", "0.25")), float(form.getfirst("iou", "0.7"))
            imgsz = int(form.getfirst("imgsz", "640"))
            if not (0 < conf <= 1 and 0 < iou <= 1 and 32 <= imgsz <= 2048):
                raise ValueError("Check confidence, IoU and image size values")
            job_id = uuid.uuid4().hex
            folder = UPLOADS / job_id
            folder.mkdir(parents=True, exist_ok=False)
            upload = folder / f"upload{extension}"
            with upload.open("wb") as target:
                while chunk := file.file.read(1024 * 1024):
                    target.write(chunk)
            with LOCK:
                JOBS[job_id] = {"id": job_id, "status": "queued", "type": kind}
            WORKERS.submit(run_job, job_id, upload, model, kind, conf, imgsz, iou)
            return self.respond(HTTPStatus.ACCEPTED, {"id": job_id})
        except (ValueError, KeyError, TypeError) as exc:
            return self.respond(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"RoadWatch: http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
