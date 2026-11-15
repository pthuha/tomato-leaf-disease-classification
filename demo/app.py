"""
Demo Gradio - Tomato Leaf Disease Classification
(Khung sẵn, cần load model thật khi đã train xong)
"""

import gradio as gr
import numpy as np
from PIL import Image

# TODO: Load 3 model khi đã train xong
# from joblib import load
# knn_model = load("../models/hog_knn/knn_model.joblib")
# cnn_model = ...
# vgg_model = ...

CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def predict(image):
    """
    Hàm dự đoán tạm thời (placeholder).
    Thay bằng logic thật sau khi có model.
    """
    if image is None:
        return "Chưa có ảnh", "Chưa có ảnh", "Chưa có ảnh"

    # Placeholder results
    result_knn = "Chưa load model HOG+KNN"
    result_cnn = "Chưa load model Custom CNN"
    result_vgg = "Chưa load model VGG16"

    return result_knn, result_cnn, result_vgg


# Giao diện
with gr.Blocks(title="Tomato Leaf Disease Classification") as demo:
    gr.Markdown("# Phân loại bệnh trên lá cây cà chua")
    gr.Markdown("Upload ảnh lá cà chua để nhận dự đoán từ 3 phương pháp.")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Ảnh đầu vào")
            btn = gr.Button("Dự đoán", variant="primary")
        with gr.Column():
            out_knn = gr.Textbox(label="HOG + KNN")
            out_cnn = gr.Textbox(label="Custom CNN")
            out_vgg = gr.Textbox(label="VGG16 Transfer Learning")

    btn.click(fn=predict, inputs=input_image, outputs=[out_knn, out_cnn, out_vgg])

if __name__ == "__main__":
    demo.launch()
