import ctypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
LIB_PATH = BASE_DIR / "libcnn.dylib"
MODEL_PATH = BASE_DIR / "mnist_cnn.bin"

# Load the compiled C shared library and bind the inference functions.
lib = ctypes.CDLL(str(LIB_PATH))

lib.network_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
lib.network_load.restype = ctypes.c_void_p

lib.network_predict_one.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
]
lib.network_predict_one.restype = ctypes.c_int

lib.free_network.argtypes = [ctypes.c_void_p]
lib.free_network.restype = None

_net_ptr = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _net_ptr
    _net_ptr = lib.network_load(str(MODEL_PATH).encode("utf-8"), 1)
    if not _net_ptr:
        raise RuntimeError(f"Failed to load model from {MODEL_PATH}")
    try:
        yield
    finally:
        if _net_ptr:
            lib.free_network(_net_ptr)
            _net_ptr = None


app = FastAPI(title="MNIST CNN C-Engine API", lifespan=lifespan)

@app.get("/")
def home():
    return {
        "title" : "MNIST CNN C-Engine API",
    }


class PixelPayload(BaseModel):
    pixels: List[float] = Field(..., min_length=784, max_length=784)


def _run_prediction(pixels_784: np.ndarray) -> dict:
    if not _net_ptr:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    arr = np.ascontiguousarray(pixels_784, dtype=np.float32)
    probs = (ctypes.c_float * 10)()
    pred = lib.network_predict_one(
        _net_ptr,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        probs,
    )
    if pred < 0:
        raise HTTPException(status_code=500, detail="Inference failed")

    prob_list = [round(float(probs[i]), 6) for i in range(10)]
    return {
        "predicted_digit": int(pred),
        "confidence": prob_list[pred],
        "probabilities": prob_list,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bool(_net_ptr)}


@app.post("/predict")
def predict_pixels(payload: PixelPayload):
    arr = np.array(payload.pixels, dtype=np.float32)
    return _run_prediction(arr)


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    try:
        img = Image.open(file.file).convert("L").resize((28, 28))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    arr = (np.asarray(img, dtype=np.float32).reshape(784) / 255.0) - 0.5
    return _run_prediction(arr)
