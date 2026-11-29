from io import BytesIO
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.app import _confidence_for_backend, app
from train_plate_color import generate_synthetic_plate


class TestBackendConfidence(unittest.TestCase):
    def test_preserves_zero_ocr_confidence(self):
        self.assertEqual(_confidence_for_backend({"confidence": 0.0}), 0.0)

    def test_uses_default_only_when_confidence_is_missing_or_none(self):
        self.assertEqual(_confidence_for_backend({}), 1.0)
        self.assertEqual(_confidence_for_backend({"confidence": None}), 1.0)

    def test_color_endpoint_classifies_uploaded_plate(self):
        image = generate_synthetic_plate("Yellow", random.Random(42))
        encoded, buffer = cv2.imencode(".jpg", image)
        self.assertTrue(encoded)

        response = app.test_client().post(
            "/api/classify-plate-color",
            data={"image": (BytesIO(buffer.tobytes()), "plate.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["color_code"], "Yellow")
        self.assertEqual(
            payload["comparison"]["algorithm"], "KNeighborsClassifier"
        )

    def test_scan_persists_structured_color_and_zero_confidence(self):
        color = {
            "color_code": "Yellow",
            "color_label": "Biển Vàng",
            "confidence": 0.87,
        }
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("app.app.SCAN_DIR", Path(tmp)),
                patch("app.app.recognize_plate", return_value={
                    "plate": "51A12345",
                    "valid": True,
                    "confidence": 0.0,
                    "engine": "test",
                    "bbox": [0, 0, 10, 10],
                }),
                patch("app.app._classify_crop_b64", return_value=color),
                patch("app.app._read_algorithm_comparison", return_value={
                    "evaluation_source": "real",
                    "algorithms": {
                        "RandomForestClassifier": {"metrics": {"accuracy": 0.9}},
                        "KNeighborsClassifier": {"metrics": {"accuracy": 0.85}},
                    },
                }),
                patch("app.app._backend_request", return_value={}) as backend_request,
            ):
                response = app.test_client().post(
                    "/api/scan-plate",
                    data={"image": (BytesIO(b"image-bytes"), "plate.jpg")},
                    content_type="multipart/form-data",
                )

        self.assertEqual(response.status_code, 200)
        payload = backend_request.call_args.kwargs["payload"]
        self.assertEqual(payload["confidence"], 0.0)
        self.assertEqual(payload["plateColorCode"], "Yellow")
        self.assertEqual(payload["plateColorLabel"], "Biển Vàng")
        self.assertEqual(payload["plateColorConfidence"], 0.87)
        response_payload = response.get_json()
        self.assertIn("RandomForestClassifier", response_payload["algorithm_comparison"]["algorithms"])
        self.assertIn("KNeighborsClassifier", response_payload["algorithm_comparison"]["algorithms"])

    def test_preview_plate_returns_segmented_characters_and_line_count(self):
        plate_img = np.full((180, 260, 3), 245, dtype=np.uint8)
        cv2.rectangle(plate_img, (4, 4), (255, 175), (20, 20, 20), 4)
        for ch, x in [("5", 34), ("9", 76), ("B", 150), ("1", 198)]:
            cv2.putText(plate_img, ch, (x, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (15, 15, 15), 5, cv2.LINE_AA)
        for ch, x in [("1", 24), ("2", 68), ("3", 112), ("4", 164), ("5", 208)]:
            cv2.putText(plate_img, ch, (x, 152), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (15, 15, 15), 5, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", plate_img)
        self.assertTrue(ok)

        resp = app.test_client().post(
            "/api/preview-plate",
            data={"image": (BytesIO(buf.tobytes()), "two_line.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["line_count"], 2)
        self.assertEqual(len(body["characters"]), 9)
        self.assertEqual(body["plate"], "59B112345")
        self.assertTrue(body["valid"])
        self.assertTrue(body.get("char_annotated_jpeg_b64"))
        self.assertTrue(all(c.get("crop_jpeg_b64") for c in body["characters"]))


class TestPythonOpenApi(unittest.TestCase):
    def test_openapi_document_describes_all_python_api_routes(self):
        response = app.test_client().get("/openapi.json")

        self.assertEqual(response.status_code, 200)
        document = response.get_json()
        self.assertEqual(document["openapi"], "3.0.3")
        self.assertEqual(
            set(document["paths"]),
            {
                "/api/preview-plate",
                "/api/scan-plate",
                "/api/classify-plate-color",
                "/api/model-info",
                "/api/scans",
                "/scan-image/{filename}",
            },
        )
        upload_schema = document["components"]["requestBodies"]["ImageUpload"]
        self.assertEqual(
            upload_schema["content"]["multipart/form-data"]["schema"]["required"],
            ["image"],
        )

    def test_openapi_and_api_allow_swagger_ui_origin_only(self):
        client = app.test_client()

        allowed = client.get(
            "/openapi.json",
            headers={"Origin": "http://localhost:5049"},
        )
        denied = client.get(
            "/openapi.json",
            headers={"Origin": "https://untrusted.example"},
        )

        self.assertEqual(
            allowed.headers.get("Access-Control-Allow-Origin"),
            "http://localhost:5049",
        )
        self.assertIsNone(denied.headers.get("Access-Control-Allow-Origin"))

    def test_image_upload_preflight_allows_post_from_dotnet_swagger(self):
        response = app.test_client().options(
            "/api/scan-plate",
            headers={
                "Origin": "http://localhost:5049",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers.get("Access-Control-Allow-Origin"),
            "http://localhost:5049",
        )
        self.assertIn(
            "POST",
            response.headers.get("Access-Control-Allow-Methods", ""),
        )


if __name__ == "__main__":
    unittest.main()
