import sys

with open("app.py", "r") as f:
    lines = f.readlines()

new_imports = """
import cv2
import numpy as np
from ultralytics import YOLO
from fastapi import FastAPI, Request, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
"""

# Find imports (approx lines 11 to 15)
# Actually, let's just replace strings
with open("app.py", "r") as f:
    app_text = f.read()

app_text = app_text.replace(
    "from flask import Flask, render_template, request, jsonify, send_file",
    ""
)
app_text = app_text.replace(
    "from werkzeug.utils import secure_filename",
    new_imports
)

app_text = app_text.replace(
    "# Initialize Flask app\napp = Flask(__name__)\napp.config['MAX_CONTENT_LENGTH'] = config.MAX_FILE_SIZE",
    """# Initialize FastAPI app
app = FastAPI(title="Smart Traffic Flow Optimization")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)"""
)

idx = app_text.find('@app.route("/test_images")')
if idx != -1:
    top_part = app_text[:idx]
else:
    top_part = app_text # fallback

with open("new_routes.py", "r") as f:
    bottom_part = f.read()

with open("app.py", "w") as f:
    f.write(top_part + bottom_part)

print("Refactored app.py successfully.")
