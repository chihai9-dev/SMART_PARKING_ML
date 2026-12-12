from io import BytesIO
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.app import _confidence_for_backend, app


class TestBackendConfidence(unittest.TestCase):
    def test_preserves_zero_ocr_confidence(self):
        self.assertEqual(_confidence_for_backend({"confidence": 0.0}), 0.0)

    def test_uses_default_only_when_confidence_is_missing_or_none(self):
        self.assertEqual(_confidence_for_backend({}), 1.0)
        self.assertEqual(_confidence_for_backend({"confidence": None}), 1.0)

    def test_scan_persists_character_recognition_and_zero_confidence(self):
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
        self.assertNotIn("plateColorCode", payload)
        self.assertNotIn("plate_color", response.get_json())

    def test_preview_plate_returns_segmented_characters_and_line_count(self):
        plate_path = ROOT / "data" / "external" / "plates" / "51A12345.png"
        resp = app.test_client().post(
            "/api/preview-plate",
            data={"image": (BytesIO(plate_path.read_bytes()), "51A12345.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["line_count"], 1)
        self.assertEqual(len(body["characters"]), 8)
        self.assertEqual(body["plate"], "51A12345")
        self.assertTrue(body["valid"])
        self.assertGreater(body["confidence"], 0.75)
        self.assertTrue(body.get("char_annotated_jpeg_b64"))
        self.assertTrue(all(c.get("crop_jpeg_b64") for c in body["characters"]))
        model_preds = body.get("model_predictions") or []
        self.assertEqual(
            [m["key"] for m in model_preds],
            ["SVM_RBF", "LogisticRegression", "LDA", "DecisionTree"],
        )
        self.assertEqual(model_preds[0]["plate"], "51A12345")
        self.assertTrue(model_preds[0]["is_winner"])
        for item in model_preds:
            self.assertEqual(len(item["characters"]), 8)
            self.assertIsNotNone(item["accuracy"])
            self.assertIsNotNone(item["f1_macro"])
            self.assertIsNotNone(item["ms_per_char"])
            self.assertGreaterEqual(item["live_ms_per_char"], 0.0)
        self.assertIsNotNone(body.get("char_algorithm_comparison"))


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
