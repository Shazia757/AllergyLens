from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

client = TestClient(app)


def create_image(image_format="PNG"):
    buffer = BytesIO()

    image = Image.new("RGB", (100, 100), color="white")
    image.save(buffer, format=image_format)

    buffer.seek(0)

    return buffer.getvalue()


def test_upload_valid_png():
    response = client.post(
        "/upload",
        files={
            "file": (
                "label.png",
                create_image("PNG"),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "uploaded"
    assert data["format"] == "PNG"
    assert data["filename"] == "label.png"


def test_upload_valid_jpeg():
    response = client.post(
        "/upload",
        files={
            "file": (
                "label.jpg",
                create_image("JPEG"),
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["format"] == "JPEG"


def test_upload_valid_webp():
    response = client.post(
        "/upload",
        files={
            "file": (
                "label.webp",
                create_image("WEBP"),
                "image/webp"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["format"] == "WEBP"


def test_upload_empty_file():
    response = client.post(
        "/upload",
        files={
            "file": ("empty.png", b"", "image/png")
        }
    )

    assert response.status_code == 400


def test_upload_invalid_image():
    response = client.post(
        "/upload",
        files={
            "file": (
                "invalid.png",
                b"this is not an image",
                "image/png"
            )
        }
    )

    assert response.status_code == 400


def test_upload_unsupported_image_format():
    buffer = BytesIO()
    Image.new("RGB", (50, 50)).save(buffer, format="BMP")

    response = client.post(
        "/upload",
        files={
            "file": (
                "label.bmp",
                buffer.getvalue(),
                "image/bmp"
            )
        }
    )

    assert response.status_code == 415


def test_upload_file_too_large():
    large_file = b"x" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/upload",
        files={
            "file": (
                "large.png",
                large_file,
                "image/png"
            )
        }
    )

    assert response.status_code == 413