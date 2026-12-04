"""OpenAPI document for the Flask ALPR service."""

OPENAPI_SPEC = {
    "openapi": "3.0.3",
    "info": {
        "title": "SmartParking Python AI Service",
        "version": "1.0.0",
        "description": (
            "API nhận diện biển số theo từng ký tự và phục vụ ảnh scan. "
            "Tải ảnh bằng multipart/form-data với trường `image`."
        ),
    },
    "servers": [{"url": "http://localhost:5000"}],
    "tags": [
        {"name": "Nhận diện", "description": "Nhận diện biển số từ ảnh"},
        {"name": "Mô hình", "description": "Thông tin mô hình nhận dạng ký tự"},
        {"name": "Lịch sử", "description": "Lịch sử scan tạm và ảnh kết quả"},
    ],
    "paths": {
        "/api/preview-plate": {
            "post": {
                "tags": ["Nhận diện"],
                "summary": "Nhận diện thử ảnh, không lưu lượt scan",
                "operationId": "previewPlate",
                "requestBody": {"$ref": "#/components/requestBodies/ImageUpload"},
                "responses": {
                    "200": {
                        "description": "Kết quả tách, nhận dạng và ghép ký tự",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/PlatePreview"}
                            }
                        },
                    },
                    "400": {"$ref": "#/components/responses/BadRequest"},
                    "500": {"$ref": "#/components/responses/ServerError"},
                },
            }
        },
        "/api/scan-plate": {
            "post": {
                "tags": ["Nhận diện"],
                "summary": "Nhận diện ảnh và lưu lượt scan",
                "description": (
                    "Phân tích ảnh, lưu ảnh scan trên Python service và thử gửi "
                    "bản ghi sang .NET API. Xem `database_saved` để biết trạng "
                    "thái lưu SQL Server."
                ),
                "operationId": "scanPlate",
                "requestBody": {"$ref": "#/components/requestBodies/ImageUpload"},
                "responses": {
                    "200": {
                        "description": "Kết quả nhận diện và trạng thái lưu",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/ScanResult"}
                            }
                        },
                    },
                    "400": {"$ref": "#/components/responses/BadRequest"},
                    "500": {"$ref": "#/components/responses/ServerError"},
                    "503": {
                        "description": "Không kết nối được Backend nghiệp vụ",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/ApiError"}
                            }
                        },
                    },
                },
            }
        },
        "/api/model-info": {
            "get": {
                "tags": ["Mô hình"],
                "summary": "Lấy metadata mô hình nhận dạng ký tự",
                "operationId": "getModelInfo",
                "responses": {
                    "200": {
                        "description": "Metadata mô hình",
                        "content": {"application/json": {"schema": {"type": "object"}}},
                    },
                    "404": {"$ref": "#/components/responses/NotFound"},
                    "500": {"$ref": "#/components/responses/ServerError"},
                },
            }
        },
        "/api/scans": {
            "get": {
                "tags": ["Lịch sử"],
                "summary": "Lấy lịch sử scan tạm trong bộ nhớ",
                "operationId": "getScans",
                "responses": {
                    "200": {
                        "description": "Danh sách tối đa 100 lượt scan gần nhất",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "status": {"type": "string", "example": "success"},
                                        "scans": {
                                            "type": "array",
                                            "items": {"type": "object"},
                                        },
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/scan-image/{filename}": {
            "get": {
                "tags": ["Lịch sử"],
                "summary": "Xem hoặc tải ảnh scan",
                "operationId": "getScanImage",
                "parameters": [
                    {
                        "name": "filename",
                        "in": "path",
                        "required": True,
                        "description": "Tên file ảnh đã được lưu bởi dịch vụ AI",
                        "schema": {"type": "string"},
                    }
                ],
                "responses": {
                    "200": {
                        "description": "Nội dung ảnh",
                        "content": {
                            "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                            "image/png": {"schema": {"type": "string", "format": "binary"}},
                            "image/webp": {"schema": {"type": "string", "format": "binary"}},
                        },
                    },
                    "404": {"$ref": "#/components/responses/NotFound"},
                },
            }
        },
    },
    "components": {
        "requestBodies": {
            "ImageUpload": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["image"],
                            "properties": {
                                "image": {
                                    "type": "string",
                                    "format": "binary",
                                    "description": "Ảnh đầu vào, tối đa 8 MB",
                                }
                            },
                        }
                    }
                },
            }
        },
        "schemas": {
            "ApiError": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "example": "error"},
                    "message": {"type": "string"},
                },
            },
            "SegmentedCharacter": {
                "type": "object",
                "properties": {
                    "position": {"type": "integer"},
                    "order": {"type": "integer"},
                    "row": {"type": "integer"},
                    "col_in_row": {"type": "integer"},
                    "char": {"type": "string"},
                    "confidence": {"type": "number", "format": "float"},
                    "raw_char": {"type": "string"},
                    "raw_confidence": {"type": "number", "format": "float"},
                    "constrained": {"type": "boolean"},
                    "bbox": {"type": "array", "items": {"type": "integer"}},
                    "crop_jpeg_b64": {"type": "string", "format": "byte"},
                },
            },
            "ModelCharPrediction": {
                "type": "object",
                "properties": {
                    "position": {"type": "integer"},
                    "order": {"type": "integer"},
                    "row": {"type": "integer"},
                    "char": {"type": "string"},
                    "confidence": {"type": "number", "format": "float"},
                    "raw_char": {"type": "string"},
                    "raw_confidence": {"type": "number", "format": "float"},
                    "constrained": {"type": "boolean"},
                },
            },
            "ParallelModelPrediction": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "label": {"type": "string"},
                    "is_winner": {"type": "boolean"},
                    "plate": {"type": "string"},
                    "valid": {"type": "boolean"},
                    "confidence": {"type": "number", "format": "float"},
                    "live_ms_per_char": {"type": "number", "format": "float"},
                    "total_ms": {"type": "number", "format": "float"},
                    "accuracy": {"type": "number", "format": "float", "nullable": True},
                    "f1_macro": {"type": "number", "format": "float", "nullable": True},
                    "ms_per_char": {"type": "number", "format": "float", "nullable": True},
                    "characters": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/ModelCharPrediction"},
                    },
                },
            },
            "PlatePreview": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "plate": {"type": "string", "nullable": True},
                    "valid": {"type": "boolean"},
                    "confidence": {"type": "number", "format": "float"},
                    "engine": {"type": "string"},
                    "message": {"type": "string"},
                    "line_count": {"type": "integer"},
                    "characters": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/SegmentedCharacter"},
                    },
                    "model_predictions": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/ParallelModelPrediction"},
                    },
                    "char_algorithm_comparison": {"type": "object", "nullable": True},
                    "char_annotated_jpeg_b64": {"type": "string", "format": "byte", "nullable": True},
                    "bbox": {"type": "array", "items": {"type": "number"}},
                    "crop_jpeg_b64": {"type": "string", "format": "byte"},
                    "annotated_jpeg_b64": {"type": "string", "format": "byte"},
                },
            },
            "ScanResult": {
                "allOf": [
                    {"$ref": "#/components/schemas/PlatePreview"},
                    {
                        "type": "object",
                        "properties": {
                            "database_saved": {"type": "boolean"},
                            "database_message": {"type": "string", "nullable": True},
                            "image_path": {"type": "string"},
                            "crop_path": {"type": "string"},
                            "char_algorithm_comparison": {"type": "object", "nullable": True},
                        },
                    },
                ]
            },
        },
        "responses": {
            "BadRequest": {
                "description": "Ảnh thiếu, rỗng hoặc không giải mã được",
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/ApiError"}
                    }
                },
            },
            "NotFound": {
                "description": "Không tìm thấy metadata hoặc ảnh yêu cầu",
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/ApiError"}
                    }
                },
            },
            "ServerError": {
                "description": "Lỗi xử lý tại Python AI service",
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/ApiError"}
                    }
                },
            },
        },
    },
}
