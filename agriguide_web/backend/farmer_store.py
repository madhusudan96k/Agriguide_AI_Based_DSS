"""MongoDB storage for farmer profiles and local supporting files."""
import io
import os
import uuid
from pathlib import Path

from fastapi import HTTPException
from PIL import Image
from pymongo import MongoClient

HERE = Path(__file__).resolve().parent
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "agriguide")
UPLOAD_DIR = Path(os.getenv("FARMER_UPLOAD_DIR", HERE / "data" / "farmer_uploads"))
MAX_FILE_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".webp"}

_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
_farmers = _client[MONGODB_DATABASE]["farmers"]


def initialize():
    _farmers.create_index("farmer_id", unique=True)


def validate_upload(filename, content_type, data):
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, "Upload a PDF, JPG, PNG or WEBP file.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "Each supporting file must be 10 MB or smaller.")
    if ext == ".pdf":
        valid = data.startswith(b"%PDF-")
    else:
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.width * image.height > 25_000_000:
                    raise HTTPException(413, "Image dimensions must be under 25 megapixels.")
                image.verify()
            valid = True
        except HTTPException:
            raise
        except Exception:
            valid = False
    if not valid:
        raise HTTPException(400, "The file content does not match a readable PDF or image.")
    return "application/pdf" if ext == ".pdf" else f"image/{'jpeg' if ext in ('.jpg', '.jpeg') else ext[1:]}"


async def save_profile(fields, files, profile_photo=None):
    name = fields["name"].strip()
    phone = fields["phone"].strip()
    village, district, state = (fields[k].strip() for k in ("village", "district", "state"))
    crops = [item.strip() for item in fields["crops"].split(",") if item.strip()]
    if not all((name, phone, village, district, state, crops)):
        raise HTTPException(422, "Name, phone, village, district, state and at least one crop are required.")
    if len(name) > 120 or len(phone) > 30 or len(crops) > 20:
        raise HTTPException(422, "One or more profile fields are too long.")
    if any(len(fields[k].strip()) > 120 for k in ("village", "district", "state")):
        raise HTTPException(422, "Village, district and state must each be 120 characters or fewer.")
    if len(files) > 8:
        raise HTTPException(422, "Upload no more than 8 supporting files at a time.")
    try:
        acres = float(fields["land_acres"])
    except (ValueError, TypeError):
        raise HTTPException(422, "Land area must be a number.")
    if not 0 < acres <= 1_000_000:
        raise HTTPException(422, "Land area must be greater than zero and at most 1,000,000 acres.")
    try:
        latitude = float(fields["latitude"]) if fields.get("latitude", "").strip() else None
        longitude = float(fields["longitude"]) if fields.get("longitude", "").strip() else None
    except ValueError:
        raise HTTPException(422, "Farm coordinates must be numbers.")
    if (latitude is None) != (longitude is None):
        raise HTTPException(422, "Enter both latitude and longitude, or leave both blank.")
    if latitude is not None and not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(422, "Farm coordinates are outside the valid latitude/longitude range.")
    try:
        soil = {key: float(fields[key]) if fields.get(key, "").strip() else None
                for key in ("soil_n", "soil_p", "soil_k", "soil_ph")}
    except ValueError:
        raise HTTPException(422, "Soil test values must be numbers.")
    if any(value is not None and value < 0 for key, value in soil.items() if key != "soil_ph") or any(
        value is not None and value > 1_000_000 for key, value in soil.items() if key != "soil_ph"
    ):
        raise HTTPException(422, "N, P and K values must be between 0 and 1,000,000.")
    if soil["soil_ph"] is not None and not 0 <= soil["soil_ph"] <= 14:
        raise HTTPException(422, "Soil pH must be between 0 and 14.")

    farmer_id = "AG-" + uuid.uuid4().hex[:20].upper()
    folder = UPLOAD_DIR / farmer_id
    folder.mkdir(parents=True, exist_ok=False)
    saved = []
    try:
        uploads = []
        if profile_photo and profile_photo.filename:
            uploads.append((profile_photo, True))
        uploads.extend((upload, False) for upload in files if upload.filename)
        for upload, is_photo in uploads:
            data = await upload.read(MAX_FILE_BYTES + 1)
            content_type = validate_upload(upload.filename, upload.content_type or "", data)
            if is_photo and content_type == "application/pdf":
                raise HTTPException(415, "The profile photo must be a JPG, PNG or WEBP image.")
            stored = f"{uuid.uuid4().hex}{Path(upload.filename).suffix.lower()}"
            (folder / stored).write_bytes(data)
            saved.append({"file_id": len(saved) + 1, "original_name": upload.filename[:255],
                          "stored_name": stored, "content_type": content_type,
                          "size_bytes": len(data), "is_profile_photo": is_photo})

        document = {
            "farmer_id": farmer_id, "name": name, "phone": phone,
            "email": fields.get("email", "").strip()[:254], "village": village[:120],
            "district": district[:120], "state": state[:120],
            "postal_code": fields.get("postal_code", "").strip()[:20], "land_acres": acres,
            "crops": crops, "soil_type": fields.get("soil_type", "").strip()[:120],
            **soil, "latitude": latitude, "longitude": longitude,
            "irrigation": fields.get("irrigation", "").strip()[:200],
            "soil_notes": fields.get("soil_notes", "").strip()[:2000],
            "files": saved, "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        }
        _farmers.insert_one(document)
    except Exception:
        for item in folder.iterdir():
            item.unlink(missing_ok=True)
        folder.rmdir()
        raise
    return get_profile(farmer_id)


def get_profile(farmer_id):
    result = _farmers.find_one({"farmer_id": farmer_id}, {"_id": 0})
    if result is None:
        raise HTTPException(404, "Farmer ID not found.")
    files = result.pop("files", [])
    photo = next((item for item in files if item.get("is_profile_photo")), None)
    result["profile_photo_url"] = f"/api/farmers/{farmer_id}/photo" if photo else None
    result["files"] = [{key: item[key] for key in ("file_id", "original_name", "content_type", "size_bytes")}
                       for item in files if not item.get("is_profile_photo")]
    return result


def get_file(farmer_id, file_id, profile_photo=False):
    farmer = _farmers.find_one({"farmer_id": farmer_id}, {"files": 1, "_id": 0})
    if farmer is None:
        return None
    return next((item for item in farmer.get("files", [])
                 if (item.get("is_profile_photo") if profile_photo else
                     item.get("file_id") == file_id and not item.get("is_profile_photo"))), None)


initialize()
