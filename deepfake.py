# deepfake_gui_final.py
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

# ----------------------------
# Setup
# ----------------------------
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

MODEL_PATH = r"C:\Users\ASUS\OneDrive\Desktop\deepfake\deepfake_model.keras"  # your model path
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ----------------------------
# Functions
# ----------------------------
selected_image_path = None

def preprocess_image_for_model(image_path):
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr

def predict_and_display(image_path):
    try:
        inp = preprocess_image_for_model(image_path)
        pred = model.predict(inp)[0][0]

        confidence = float(pred)
        if confidence > 0.5:
            result_label.config(text="🚨 Fake Image Detected", fg="#FF5555")
            conf_label.config(text=f"Confidence (fake): {confidence:.2%}", fg="#FF8888")
        else:
            result_label.config(text="✅ Real Image Detected", fg="#88FF88")
            conf_label.config(text=f"Confidence (real): {(1-confidence):.2%}", fg="#88FF88")
    except Exception as e:
        messagebox.showerror("Prediction Error", f"Failed to predict:\n{e}")

def browse_image():
    global selected_image_path
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )
    if not file_path:
        return
    selected_image_path = file_path

    try:
        img = Image.open(file_path).convert("RGB")
        img.thumbnail((360, 360))
        tk_img = ImageTk.PhotoImage(img)
        image_label.config(image=tk_img)
        image_label.image = tk_img
    except Exception as e:
        messagebox.showerror("Image Error", f"Could not open image:\n{e}")
        return

    predict_and_display(file_path)

def exit_app():
    root.destroy()

# ----------------------------
# GUI
# ----------------------------
root = tk.Tk()
root.title("Deepfake Image Detector")
root.geometry("550x750")
root.configure(bg="#0d1117")

# Title
title_label = tk.Label(
    root,
    text="🔍 Deepfake Image Detector",
    font=("Segoe UI", 20, "bold"),
    fg="#00AEEF",
    bg="#0d1117"
)
title_label.pack(pady=(20, 6))

subtitle_label = tk.Label(
    root,
    text="Detect whether an image is Real or AI-generated.",
    font=("Segoe UI", 11),
    fg="#AAAAAA",
    bg="#0d1117"
)
subtitle_label.pack(pady=(0, 12))

# Frame for image preview
preview_frame = tk.Frame(root, bg="#161b22", bd=2, relief="groove")
preview_frame.pack(pady=10, padx=20, fill="both", expand=True)

image_label = tk.Label(preview_frame, bg="#161b22")
image_label.pack(padx=10, pady=10)

# Result section
result_label = tk.Label(
    root,
    text="",
    font=("Segoe UI", 16, "bold"),
    fg="white",
    bg="#0d1117"
)
result_label.pack(pady=10)

conf_label = tk.Label(
    root,
    text="",
    font=("Segoe UI", 12),
    fg="white",
    bg="#0d1117"
)
conf_label.pack(pady=2)

# Buttons
btn_frame = tk.Frame(root, bg="#0d1117")
btn_frame.pack(pady=20)

browse_btn = tk.Button(
    btn_frame,
    text="📁 Select Image",
    command=browse_image,
    font=("Segoe UI", 12, "bold"),
    bg="#238636",
    fg="white",
    activebackground="#2ea043",
    activeforeground="white",
    padx=14,
    pady=8,
    relief="flat",
    borderwidth=0,
    cursor="hand2"
)
browse_btn.grid(row=0, column=0, padx=10)

exit_btn = tk.Button(
    btn_frame,
    text="❌ Exit",
    command=exit_app,
    font=("Segoe UI", 12, "bold"),
    bg="#a40e26",
    fg="white",
    activebackground="#c5223a",
    activeforeground="white",
    padx=14,
    pady=8,
    relief="flat",
    borderwidth=0,
    cursor="hand2"
)
exit_btn.grid(row=0, column=1, padx=10)

# Bottom note
note_label = tk.Label(
    root,
    text="🛈 Replace the demo model path with your trained model for accurate results.",
    font=("Segoe UI", 9),
    fg="#777777",
    bg="#0d1117",
    wraplength=480,
    justify="center"
)
note_label.pack(side="bottom", pady=10)

root.mainloop()
