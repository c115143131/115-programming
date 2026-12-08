"""使用 MediaPipe Tasks Pose Landmarker 偵測圖片中的人體骨架。"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import urllib.request
from pathlib import Path
from urllib.error import URLError

import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_PATH = Path.home() / ".cache" / "streamlit_body_pose" / "pose_landmarker_lite.task"
VISIBILITY_THRESHOLD = 0.5


def ensure_model_file() -> Path:
    """下載並快取新版 Pose Landmarker 所需的 .task 模型。"""
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "Streamlit-Body-Pose-App/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(
                dir=MODEL_PATH.parent,
                suffix=".download",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                shutil.copyfileobj(response, temporary_file)

        if not temporary_path or os.path.getsize(temporary_path) == 0:
            raise OSError("下載到的模型檔案是空的。")
        os.replace(temporary_path, MODEL_PATH)
        return MODEL_PATH
    except (OSError, URLError) as exc:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise RuntimeError(
            "無法下載人體骨架模型，請確認網路連線後重新載入頁面。"
        ) from exc


@st.cache_resource
def create_pose_landmarker() -> tuple[vision.PoseLandmarker, threading.RLock]:
    """建立並重用 Pose Landmarker，避免每次互動都重新載入模型。"""
    model_path = ensure_model_file()
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=3,
        min_pose_detection_confidence=VISIBILITY_THRESHOLD,
        min_pose_presence_confidence=VISIBILITY_THRESHOLD,
        min_tracking_confidence=VISIBILITY_THRESHOLD,
    )
    return vision.PoseLandmarker.create_from_options(options), threading.RLock()


def draw_pose_landmarks(
    image: Image.Image,
    poses: list,
) -> Image.Image:
    """將偵測到的骨架連線和關節畫在圖片副本上。"""
    result_image = image.copy()
    draw = ImageDraw.Draw(result_image)
    width, height = result_image.size
    line_width = max(3, min(width, height) // 180)
    point_radius = max(3, min(width, height) // 110)
    connections = vision.PoseLandmarksConnections.POSE_LANDMARKS

    for landmarks in poses:
        visible_points: dict[int, tuple[int, int]] = {}
        for index, landmark in enumerate(landmarks):
            visibility = getattr(landmark, "visibility", 1.0)
            if visibility < VISIBILITY_THRESHOLD:
                continue
            x = round(landmark.x * width)
            y = round(landmark.y * height)
            visible_points[index] = (
                min(max(x, 0), width - 1),
                min(max(y, 0), height - 1),
            )

        for connection in connections:
            start = visible_points.get(connection.start)
            end = visible_points.get(connection.end)
            if start is not None and end is not None:
                draw.line((start, end), fill=(40, 220, 120), width=line_width)

        for x, y in visible_points.values():
            draw.ellipse(
                (
                    x - point_radius,
                    y - point_radius,
                    x + point_radius,
                    y + point_radius,
                ),
                fill=(255, 80, 100),
                outline=(255, 255, 255),
                width=max(1, line_width // 2),
            )

    return result_image


def detect_pose(image: Image.Image) -> tuple[Image.Image, int]:
    """執行單張圖片推論，回傳疊圖及偵測到的人數。"""
    landmarker, lock = create_pose_landmarker()
    rgb_array = np.ascontiguousarray(np.asarray(image.convert("RGB")))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)

    # PoseLandmarker 共用資源可能同時被不同瀏覽器連線呼叫，故加鎖推論。
    with lock:
        detection_result = landmarker.detect(mp_image)

    poses = detection_result.pose_landmarks
    return draw_pose_landmarks(image, poses), len(poses)


st.set_page_config(page_title="人體骨架偵測", page_icon="🧍", layout="wide")
st.title("人體骨架偵測")
st.write("載入一張圖片，使用 MediaPipe Pose Landmarker 偵測並疊加人體骨架。")

uploaded_file = st.file_uploader(
    "載入圖片（請按上傳區中的「Browse files」選擇）",
    type=("jpg", "jpeg", "png", "webp"),
    accept_multiple_files=False,
    help="請點擊上傳區中的「Browse files」按鈕，再選擇 JPG、PNG 或 WebP 圖片。",
)

st.divider()
left_column, right_column = st.columns(2)

if uploaded_file is None:
    with left_column:
        st.subheader("原始圖片")
        st.info("請使用上方「載入圖片」按鈕選擇一張圖片。")
    with right_column:
        st.subheader("人體骨架")
        st.info("載入圖片後，偵測結果會顯示在這裡。")
else:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        with left_column:
            st.subheader("原始圖片")
            st.error("無法讀取這個圖片檔，請選擇有效的 JPG、PNG 或 WebP 圖片。")
        with right_column:
            st.subheader("人體骨架")
            st.info("目前沒有可供偵測的圖片。")
    else:
        with left_column:
            st.subheader("原始圖片")
            st.image(image, use_container_width=True)

        with right_column:
            st.subheader("人體骨架")
            try:
                with st.spinner("正在準備模型並偵測人體骨架，首次使用請稍候…"):
                    overlay, pose_count = detect_pose(image)
                st.image(overlay, use_container_width=True)
                if pose_count:
                    st.success(f"偵測到 {pose_count} 個人體姿勢。")
                else:
                    st.info("未偵測到人體骨架；右側目前顯示原始圖片。")
            except (RuntimeError, OSError, ValueError) as exc:
                st.image(image, use_container_width=True)
                st.error(str(exc))
            except Exception as exc:  # 顯示推論錯誤，讓原始圖片仍可正常查看。
                st.image(image, use_container_width=True)
                st.error(f"人體骨架偵測失敗：{exc}")
