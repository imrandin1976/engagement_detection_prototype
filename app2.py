import os
import glob
import cv2
import threading
import datetime
import numpy as np
import onnxruntime as ort
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# ==========================================
# CONFIGURATION
# ==========================================
MODELS_DIR = "./models"
CLASS_NAMES = ["Disengaged", "Engaged"]
CAPTURE_DIR = "./captures"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def find_onnx_models(base_dir):
    """Recursively search for all .onnx files inside the nested model/seed directory structure."""
    pattern = os.path.join(base_dir, "**", "*.onnx")
    return sorted(glob.glob(pattern, recursive=True))


def get_available_cameras(max_tested=5):
    """Robustly detect available connected webcams across multiple backends."""
    available = []
    backends = [cv2.CAP_ANY]
    if os.name == 'nt':
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

    for i in range(max_tested):
        found = False
        for backend in backends:
            cap = cv2.VideoCapture(i, backend)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(f"Camera Index {i}")
                    found = True
                    cap.release()
                    break
                cap.release()
        if not found and i == 0:
            available.append("Camera Index 0")
            
    return sorted(list(set(available)))


def preprocess_frame(frame, target_size=(224, 224)):
    """Preprocess frame matching PyTorch/ONNX validation pipeline:
    Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize(MEAN, STD)
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    short_side = 256
    if h < w:
        new_h, new_w = short_side, int(w * (short_side / h))
    else:
        new_h, new_w = int(h * (short_side / w)), short_side
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    start_x = (new_w - target_size[0]) // 2
    start_y = (new_h - target_size[1]) // 2
    cropped = resized[start_y:start_y + target_size[1], start_x:start_x + target_size[0]]
    
    normalized = cropped.astype(np.float32) / 255.0
    normalized = (normalized - MEAN) / STD
    tensor = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(tensor, axis=0).astype(np.float32)


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)


class EngagementApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-Time Behavioral Engagement Classifier (ONNX)")
        self.root.geometry("950x780")
        self.root.configure(bg="#1e1e1e")

        self.cap = None
        self.ort_session = None
        self.input_name = None
        self.output_name = None
        self.is_running = False
        self.latest_annotated_frame = None  # Holds frame with overlays for screenshotting

        self.models_list = find_onnx_models(MODELS_DIR)
        self.cameras_list = get_available_cameras()

        self.create_widgets()

    def create_widgets(self):
        control_frame = tk.Frame(self.root, bg="#2d2d2d", padx=15, pady=15)
        control_frame.pack(fill=tk.X, padx=10, pady=10)

        # Camera Selection
        tk.Label(control_frame, text="Select Camera:", fg="white", bg="#2d2d2d", font=("Arial", 10, "bold")).grid(row=0, column=0, sticky="w", pady=5)
        self.cam_combo = ttk.Combobox(control_frame, values=self.cameras_list, width=22)
        self.cam_combo.grid(row=0, column=1, padx=10, pady=5, sticky="w")
        if self.cameras_list:
            self.cam_combo.current(0)

        # Model Selection
        tk.Label(control_frame, text="Select ONNX Model:", fg="white", bg="#2d2d2d", font=("Arial", 10, "bold")).grid(row=1, column=0, sticky="w", pady=5)
        
        display_model_names = []
        for m in self.models_list:
            try:
                rel = os.path.relpath(m, MODELS_DIR)
            except ValueError:
                rel = m
            display_model_names.append(rel)

        self.model_combo = ttk.Combobox(control_frame, values=display_model_names, width=55, state="readonly")
        self.model_combo.grid(row=1, column=1, columnspan=2, padx=10, pady=5, sticky="w")
        if self.models_list:
            self.model_combo.current(0)

        # Start / Stop Toggle Button
        self.btn_toggle = tk.Button(control_frame, text="Start Feed", bg="#4CAF50", fg="white", font=("Arial", 11, "bold"), width=15, command=self.toggle_feed)
        self.btn_toggle.grid(row=0, column=2, padx=15, pady=5)

        # Capture Screenshot Button (Initially disabled until feed starts)
        self.btn_snapshot = tk.Button(control_frame, text="Capture Screenshot", bg="#2196F3", fg="white", font=("Arial", 10, "bold"), width=18, command=self.take_snapshot, state="disabled")
        self.btn_snapshot.grid(row=0, column=3, padx=5, pady=5)

        # Video Display Panel
        self.video_frame = tk.Frame(self.root, bg="#111111", width=640, height=480)
        self.video_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        self.video_label = tk.Label(self.video_frame, bg="#111111")
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Status Footer
        self.status_bar = tk.Label(self.root, text="Status: Ready to start", fg="#aaaaaa", bg="#1e1e1e", font=("Arial", 10), anchor="w")
        self.status_bar.pack(fill=tk.X, padx=20, pady=5)

    def toggle_feed(self):
        if not self.is_running:
            self.start_feed()
        else:
            self.stop_feed()

    def start_feed(self):
        if not self.models_list:
            messagebox.showerror("Error", f"No .onnx models found under folder:\n'{MODELS_DIR}'")
            return

        selected_model_idx = self.model_combo.current()
        if selected_model_idx < 0 and self.model_combo.get():
            try:
                selected_model_idx = self.model_combo['values'].index(self.model_combo.get())
            except ValueError:
                selected_model_idx = 0
                
        model_path = self.models_list[selected_model_idx]
        
        try:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.ort_session = ort.InferenceSession(model_path, providers=providers)
            self.input_name = self.ort_session.get_inputs()[0].name
            self.output_name = self.ort_session.get_outputs()[0].name
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to load ONNX model:\n{str(e)}")
            return

        cam_str = self.cam_combo.get()
        try:
            cam_idx = int(cam_str.split(" ")[-1])
        except (ValueError, IndexError):
            cam_idx = 0

        backends = [cv2.CAP_ANY]
        if os.name == 'nt':
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

        for backend in backends:
            self.cap = cv2.VideoCapture(cam_idx, backend)
            if self.cap.isOpened():
                ret, _ = self.cap.read()
                if ret:
                    break
                self.cap.release()

        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Camera Error", f"Could not open Camera Index {cam_idx}.")
            return

        self.is_running = True
        self.btn_toggle.config(text="Stop Feed", bg="#F44336")
        self.btn_snapshot.config(state="normal")
        self.cam_combo.config(state="disabled")
        self.model_combo.config(state="disabled")
        
        model_display_name = os.path.relpath(model_path, MODELS_DIR)
        self.status_bar.config(text=f"Status: Running | Model: {model_display_name}")

        self.update_frame()

    def stop_feed(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.btn_toggle.config(text="Start Feed", bg="#4CAF50")
        self.btn_snapshot.config(state="disabled")
        self.cam_combo.config(state="normal")
        self.model_combo.config(state="readonly")
        self.status_bar.config(text="Status: Stopped")
        self.video_label.config(image='')
        self.latest_annotated_frame = None

    def take_snapshot(self):
        """Capture and save the current annotated frame as an image file."""
        if self.latest_annotated_frame is None:
            messagebox.showwarning("Warning", "No active frame available to capture.")
            return

        os.makedirs(CAPTURE_DIR, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = os.path.join(CAPTURE_DIR, f"engagement_capture_{timestamp}.png")
        
        # Save frame to disk
        cv2.imwrite(filename, self.latest_annotated_frame)
        self.status_bar.config(text=f"Status: Screenshot saved to {filename}")
        messagebox.showinfo("Screenshot Saved", f"Image successfully saved to:\n{os.path.abspath(filename)}")

    def update_frame(self):
        if not self.is_running:
            return

        ret, frame = self.cap.read()
        if ret and frame is not None:
            frame = cv2.flip(frame, 1)
            
            input_tensor = preprocess_frame(frame)
            raw_outputs = self.ort_session.run([self.output_name], {self.input_name: input_tensor})
            probs = softmax(raw_outputs[0])[0]
            
            pred_idx = np.argmax(probs)
            pred_label = CLASS_NAMES[pred_idx]
            confidence = probs[pred_idx] * 100.0

            status_color = (0, 220, 0) if pred_idx == 1 else (0, 0, 255)

            # Draw Overlay Box & Status
            cv2.rectangle(frame, (20, 20), (430, 115), (0, 0, 0), -1)
            cv2.rectangle(frame, (20, 20), (430, 115), status_color, 2)
            cv2.putText(frame, f"Status: {pred_label}", (35, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            cv2.putText(frame, f"Confidence: {confidence:.2f}% (Eng: {probs[1]*100:.1f}%, Dis: {probs[0]*100:.1f}%)", (35, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)

            # Keep a reference of the annotated frame for snapshot feature
            self.latest_annotated_frame = frame.copy()

            # Convert to ImageTk format for Tkinter UI display
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image)
            
            w = max(self.video_frame.winfo_width(), 640)
            h = max(self.video_frame.winfo_height(), 480)
            img = img.resize((w, h), Image.Resampling.BILINEAR)
            
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        if self.is_running:
            self.root.after(15, self.update_frame)

    def on_closing(self):
        self.stop_feed()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = EngagementApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()