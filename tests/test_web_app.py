"""Exercise the local web interface without loading model weights."""

import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer

from web_app import Handler, public_report


class WebAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        client = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        client.request(method, path, body=body, headers=headers or {})
        response = client.getresponse()
        content = response.read()
        client.close()
        return response.status, content

    def test_summary_uses_saved_three_model_evaluation(self):
        status, content = self.request("GET", "/api/summary")
        self.assertEqual(status, 200)
        data = json.loads(content)
        self.assertEqual(len(data["models"]), 3)
        self.assertEqual(len(data["evaluation"]["image_level"]["models"]), 3)
        self.assertEqual(len(data["samples"]), 12)
        self.assertEqual(data["baseline"]["TP"], 64)
        self.assertEqual(data["baseline"]["FP"], 36)
        self.assertEqual(data["baseline"]["FN"], 0)
        self.assertAlmostEqual(data["baseline"]["f1"], 128 / 164)

    def test_frontend_and_sample(self):
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"RoadWatch", html)
        style_status, styles = self.request("GET", "/styles.css")
        self.assertEqual(style_status, 200)
        self.assertIn(b".page.active", styles)
        self.assertIn(b".analysis-grid", styles)
        self.assertEqual(self.request("GET", "/samples/1.jpg")[0], 200)
        self.assertEqual(self.request("GET", "/api/jobs/" + "0" * 32)[0], 404)

    def test_rejects_invalid_upload(self):
        status, content = self.request("POST", "/api/jobs", b"not a form",
                                       {"Content-Type": "text/plain", "Content-Length": "10"})
        self.assertEqual(status, 400)
        self.assertIn(b"Expected a file upload", content)

    def test_public_report_omits_local_paths(self):
        report = public_report({"type": "image", "data": {
            "status": "completed", "model": "C:/secret/model.pt", "output_dir": "C:/secret/out",
            "processed_images": 1, "counts": {"pothole": 1}, "results": [{
                "image": "road.jpg", "output": "C:/secret/out/road.jpg_detected.jpg",
                "counts": {"pothole": 1}, "detections": [],
            }],
        }}, "a" * 32)
        self.assertNotIn("C:/secret", json.dumps(report))
        self.assertIn("/api/jobs/", report["results"][0]["preview"])


if __name__ == "__main__":
    unittest.main()
