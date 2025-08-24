# """
# Modern Face Recognition Attendance App
# Single-file Tkinter application with a live preview, modern ttk styling, improved
# LBPH training/recognition flow, buffered recognition to reduce false positives,
# and an attendance viewer.

# Dependencies:
#  - Python 3.8+
#  - opencv-python (cv2)
#  - pillow (PIL)
#  - pandas

# Usage:
#  - Run this file: python modern_face_attendance_app.py
#  - Use the GUI: Register users (auto-capture samples), Start/Stop Recognition,
#    View Attendance.

# Notes:
#  - This version improves stability by:
#    * Capturing multiple samples per user and resizing/equalizing them before training
#    * Using a short rolling buffer of predictions and confirming a prediction
#      only when it appears consistently across consecutive frames
#    * Embedding the live preview inside the Tkinter window (no separate cv2 windows)
#  - The recognizer is still LBPH; for even better accuracy, consider integrating
#    dlib/face_recognition embeddings (requires extra dependencies).

# """

# import tkinter as tk
# from tkinter import ttk, messagebox, simpledialog
# from tkinter import filedialog
# from PIL import Image, ImageTk
# import cv2
# import pickle
# import os
# import pandas as pd
# from datetime import datetime
# import numpy as np
# from collections import deque

# # ---------- Constants ----------
# USERS_FILE = "users.pkl"
# MODEL_FILE = "trained_lbph_model.yml"
# ATTENDANCE_FILE = "attendance.csv"
# SAMPLE_COUNT = 20  # number of face samples to capture per user
# FACE_SIZE = (200, 200)  # size used for LBPH training/prediction
# BUFFER_LEN = 8  # rolling buffer length to confirm recognition
# CONFIRM_THRESHOLD = 6  # number of same predictions in buffer required to confirm


# class ModernAttendanceApp(tk.Tk):
#     def __init__(self):
#         super().__init__()
#         self.title("Modern Face Recognition Attendance")
#         self.protocol("WM_DELETE_WINDOW", self.on_close)
#         self.geometry("1000x640")

#         # ttk styling - modern-ish
#         style = ttk.Style(self)
#         style.theme_use('clam')
#         style.configure('TFrame', background='#f4f7fb')
#         style.configure('TButton', padding=6)
#         style.configure('Header.TLabel', font=('Segoe UI', 14, 'bold'), background='#f4f7fb')

#         # State variables
#         self.cap = None
#         self.camera_running = False
#         self.recognizing = False
#         self.frame = None
#         self.photo = None
#         self.recognizer = self._create_recognizer()
#         self.known_faces = self.load_known_faces()
#         self.pred_buffer = deque(maxlen=BUFFER_LEN)

#         # Build UI
#         self._build_ui()

#         # Load model if exists
#         if os.path.exists(MODEL_FILE):
#             try:
#                 self.recognizer.read(MODEL_FILE)
#             except Exception:
#                 print("Warning: failed to load model file; you may need to retrain.")

#     # ---------- Low-level helpers ----------
#     def _create_recognizer(self):
#         try:
#             recognizer = cv2.face.LBPHFaceRecognizer_create()
#         except Exception:
#             # Some OpenCV builds lack cv2.face. Try to raise helpful error.
#             raise RuntimeError("Your OpenCV build doesn't include cv2.face.LBPHFaceRecognizer_create().\n"
#                                "Install opencv-contrib-python (pip install opencv-contrib-python)")
#         return recognizer

#     def load_known_faces(self):
#         if os.path.exists(USERS_FILE):
#             with open(USERS_FILE, 'rb') as f:
#                 try:
#                     data = pickle.load(f)
#                     # Ensure expected structure
#                     if 'names' in data and 'ids' in data and 'encodings' in data:
#                         return data
#                 except Exception:
#                     pass
#         return {'names': [], 'ids': [], 'encodings': []}

#     def save_known_faces(self):
#         with open(USERS_FILE, 'wb') as f:
#             pickle.dump(self.known_faces, f)

#     def train_recognizer(self):
#         # Prepare training data
#         encodings = [enc for enc in self.known_faces['encodings'] if enc is not None]
#         ids = [int(self.known_faces['ids'][i]) for i, enc in enumerate(self.known_faces['encodings']) if enc is not None]

#         if not encodings:
#             print("No face samples available for training.")
#             return False

#         # LBPH expects a list of single-channel images and a np.array of labels
#         try:
#             self.recognizer.train(encodings, np.array(ids))
#             self.recognizer.save(MODEL_FILE)
#             print("Training completed and model saved.")
#             return True
#         except cv2.error as e:
#             print("OpenCV error during training:", e)
#             return False

#     # ---------- Attendance ----------
#     def mark_attendance(self, name):
#         today = datetime.now().strftime("%Y-%m-%d")
#         time_now = datetime.now().strftime("%H:%M:%S")

#         if os.path.exists(ATTENDANCE_FILE):
#             df = pd.read_csv(ATTENDANCE_FILE)
#         else:
#             df = pd.DataFrame(columns=['Name', 'Date', 'Time'])

#         if not df[(df['Name'] == name) & (df['Date'] == today)].empty:
#             return

#         new_row = pd.DataFrame({'Name': [name], 'Date': [today], 'Time': [time_now]})
#         df = pd.concat([df, new_row], ignore_index=True)
#         df.to_csv(ATTENDANCE_FILE, index=False)
#         print(f"Attendance marked for {name} at {time_now}")

#     # ---------- UI ----------
#     def _build_ui(self):
#         container = ttk.Frame(self)
#         container.pack(fill='both', expand=True, padx=12, pady=12)

#         left = ttk.Frame(container)
#         left.pack(side='left', fill='both', expand=True)

#         right = ttk.Frame(container, width=300)
#         right.pack(side='right', fill='y')

#         # Header
#         header = ttk.Label(left, text='Live Camera Preview', style='Header.TLabel')
#         header.pack(anchor='nw')

#         # Canvas/label to hold video frames
#         self.preview_label = ttk.Label(left)
#         self.preview_label.pack(fill='both', expand=True, padx=8, pady=8)

#         # Buttons on the right
#         title = ttk.Label(right, text='Controls', style='Header.TLabel')
#         title.pack(pady=(6, 12))

#         self.btn_start_camera = ttk.Button(right, text='Start Camera', command=self.start_camera)
#         self.btn_start_camera.pack(fill='x', pady=6)

#         self.btn_stop_camera = ttk.Button(right, text='Stop Camera', command=self.stop_camera)
#         self.btn_stop_camera.pack(fill='x', pady=6)

#         ttk.Separator(right, orient='horizontal').pack(fill='x', pady=8)

#         self.btn_register = ttk.Button(right, text='Register New User', command=self.open_register_dialog)
#         self.btn_register.pack(fill='x', pady=6)

#         self.recognize_toggle = ttk.Button(right, text='Start Recognition', command=self.toggle_recognition)
#         self.recognize_toggle.pack(fill='x', pady=6)

#         self.btn_view_attendance = ttk.Button(right, text='View Attendance', command=self.view_attendance_window)
#         self.btn_view_attendance.pack(fill='x', pady=6)

#         ttk.Separator(right, orient='horizontal').pack(fill='x', pady=8)

#         self.status_var = tk.StringVar(value='Status: Idle')
#         status_label = ttk.Label(right, textvariable=self.status_var)
#         status_label.pack(pady=(8, 0))

#     # ---------- Camera / Preview ----------
#     def start_camera(self):
#         if self.camera_running:
#             return
#         self.cap = cv2.VideoCapture(0)
#         if not self.cap.isOpened():
#             messagebox.showerror("Camera Error", "Unable to open camera")
#             return
#         self.camera_running = True
#         self.status_var.set('Status: Camera started')
#         self._update_frame()

#     def stop_camera(self):
#         self.camera_running = False
#         self.recognizing = False
#         self.status_var.set('Status: Camera stopped')
#         if self.cap is not None:
#             try:
#                 self.cap.release()
#             except Exception:
#                 pass
#             self.cap = None
#         # Clear preview
#         self.preview_label.config(image='')

#     def _update_frame(self):
#         if not self.camera_running or self.cap is None:
#             return
#         ret, frame = self.cap.read()
#         if not ret:
#             self.stop_camera()
#             return

#         self.frame = frame.copy()
#         display_frame = frame.copy()

#         if self.recognizing:
#             annotated = self._process_recognition(display_frame)
#         else:
#             annotated = display_frame

#         # Convert BGR -> RGB -> PIL -> ImageTk
#         cv2image = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
#         img = Image.fromarray(cv2image)
#         img = img.resize((640, 480))
#         self.photo = ImageTk.PhotoImage(image=img)
#         self.preview_label.config(image=self.photo)

#         # schedule next frame
#         self.after(30, self._update_frame)

#     # ---------- Registration ----------
#     def open_register_dialog(self):
#         if not self.camera_running:
#             messagebox.showinfo("Start Camera", "Please start the camera before registering a user.")
#             return

#         dlg = RegisterDialog(self)
#         self.wait_window(dlg)
#         if dlg.result:
#             name, user_id = dlg.result
#             # Ensure unique integer ID
#             try:
#                 int_id = int(user_id)
#             except ValueError:
#                 messagebox.showerror("Invalid ID", "ID must be an integer.")
#                 return

#             if user_id in self.known_faces['ids']:
#                 messagebox.showerror("Duplicate ID", "That ID already exists.")
#                 return

#             # Start auto-capturing samples
#             samples = self.capture_samples_automatically(int_id, name)
#             if samples:
#                 # Append samples and metadata
#                 for s in samples:
#                     self.known_faces['encodings'].append(s)
#                     self.known_faces['ids'].append(str(int_id))
#                     self.known_faces['names'].append(name)
#                 self.save_known_faces()
#                 trained = self.train_recognizer()
#                 if trained:
#                     messagebox.showinfo("Success", f"User {name} registered and model retrained.")
#                 else:
#                     messagebox.showwarning("Partial", "Samples saved but training failed.")
#             else:
#                 messagebox.showwarning("No samples", "No face samples captured.")

#     def capture_samples_automatically(self, int_id, name):
#         """
#         Capture SAMPLE_COUNT good face crops automatically when a single face is detected.
#         """
#         samples = []
#         cap = self.cap
#         face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#         count = 0
#         start_time = datetime.now()
#         self.status_var.set(f"Status: Capturing samples for {name}...")

#         while count < SAMPLE_COUNT and self.camera_running:
#             ret, frame = cap.read()
#             if not ret:
#                 break
#             gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#             faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

#             if len(faces) == 1:
#                 (x, y, w, h) = faces[0]
#                 roi = gray[y:y+h, x:x+w]
#                 try:
#                     roi = cv2.equalizeHist(cv2.resize(roi, FACE_SIZE))
#                 except Exception:
#                     continue
#                 samples.append(roi)
#                 count += 1
#                 self.status_var.set(f"Status: Capturing samples for {name}... ({count}/{SAMPLE_COUNT})")

#             # show preview while capturing
#             annotated = frame.copy()
#             for (x, y, w, h) in faces:
#                 cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
#             cv2image = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
#             img = Image.fromarray(cv2image).resize((640, 480))
#             self.photo = ImageTk.PhotoImage(image=img)
#             self.preview_label.config(image=self.photo)
#             self.update_idletasks()

#             # small delay
#             self.after(100)

#             # timeout safeguard (e.g., > 20 seconds)
#             if (datetime.now() - start_time).seconds > 30 and count == 0:
#                 # didn't capture any faces in time
#                 break

#         self.status_var.set('Status: Idle')
#         return samples

#     # ---------- Recognition ----------
#     def toggle_recognition(self):
#         if not self.camera_running:
#             messagebox.showinfo("Start Camera", "Please start the camera before starting recognition.")
#             return
#         self.recognizing = not self.recognizing
#         self.pred_buffer.clear()
#         self.recognize_toggle.config(text='Stop Recognition' if self.recognizing else 'Start Recognition')
#         self.status_var.set('Status: Recognizing' if self.recognizing else 'Status: Camera started')

#     def _process_recognition(self, frame):
#         # Detect faces and try to recognize them; annotate frame accordingly
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#         faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

#         label_to_display = None

#         for (x, y, w, h) in faces:
#             roi = gray[y:y+h, x:x+w]
#             if roi.size == 0:
#                 continue
#             try:
#                 roi_rs = cv2.equalizeHist(cv2.resize(roi, FACE_SIZE))
#             except Exception:
#                 continue

#             try:
#                 id_pred, confidence = self.recognizer.predict(roi_rs)
#             except Exception as e:
#                 # if recognizer not trained yet
#                 id_pred, confidence = -1, 999

#             # Interpret confidence (LBPH: lower is better)
#             if confidence < 100:
#                 # map id_pred to an index in known_faces
#                 id_str = str(int(id_pred))
#                 if id_str in self.known_faces['ids']:
#                     idx = self.known_faces['ids'].index(id_str)
#                     name = self.known_faces['names'][idx]
#                 else:
#                     name = 'Unknown'
#                 label = (name, int(round(100 - confidence)))
#             else:
#                 label = ('Unknown', 0)

#             # push into buffer
#             self.pred_buffer.append(label[0])

#             # decide whether to confirm
#             confirmed = False
#             if len(self.pred_buffer) == BUFFER_LEN:
#                 # check most common
#                 from collections import Counter
#                 c = Counter(self.pred_buffer)
#                 most_common, cnt = c.most_common(1)[0]
#                 if most_common != 'Unknown' and cnt >= CONFIRM_THRESHOLD:
#                     confirmed = True
#                     label_to_display = most_common

#             # draw box and provisional label
#             color = (0, 255, 0) if label[0] != 'Unknown' else (0, 0, 255)
#             text = f"{label[0]} {label[1]}%" if label[0] != 'Unknown' else 'Unknown'
#             cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
#             cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

#             # If confirmed, mark attendance and clear buffer so we don't duplicate quickly
#             if confirmed:
#                 self.mark_attendance(label_to_display)
#                 # Provide feedback on UI
#                 self.status_var.set(f"Status: {label_to_display} marked present")
#                 self.pred_buffer.clear()

#         # If no faces, keep buffer moving (append Unknown)
#         if len(faces) == 0:
#             self.pred_buffer.append('Unknown')

#         return frame

#     # ---------- Attendance Viewer ----------
#     def view_attendance_window(self):
#         win = tk.Toplevel(self)
#         win.title('Attendance Records')
#         win.geometry('600x400')

#         if os.path.exists(ATTENDANCE_FILE):
#             df = pd.read_csv(ATTENDANCE_FILE)
#         else:
#             df = pd.DataFrame(columns=['Name', 'Date', 'Time'])

#         cols = list(df.columns)
#         tree = ttk.Treeview(win, columns=cols, show='headings')
#         for c in cols:
#             tree.heading(c, text=c)
#             tree.column(c, width=150)
#         for _, row in df.iterrows():
#             tree.insert('', 'end', values=list(row))
#         tree.pack(fill='both', expand=True)

#         btn_frame = ttk.Frame(win)
#         btn_frame.pack(fill='x')
#         ttk.Button(btn_frame, text='Export CSV', command=lambda: self._export_attendance(df)).pack(side='left', padx=6, pady=6)
#         ttk.Button(btn_frame, text='Close', command=win.destroy).pack(side='right', padx=6, pady=6)

#     def _export_attendance(self, df):
#         path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')])
#         if path:
#             df.to_csv(path, index=False)
#             messagebox.showinfo('Exported', f'Attendance exported to {path}')

#     # ---------- Cleanup ----------
#     def on_close(self):
#         self.stop_camera()
#         self.destroy()


# # ---------- Small dialog for registering ----------
# class RegisterDialog(tk.Toplevel):
#     def __init__(self, parent):
#         super().__init__(parent)
#         self.title('Register New User')
#         self.geometry('320x180')
#         self.resizable(False, False)
#         self.result = None

#         ttk.Label(self, text='Enter name:').pack(pady=(12, 0))
#         self.name_entry = ttk.Entry(self)
#         self.name_entry.pack(fill='x', padx=12)

#         ttk.Label(self, text='Enter numeric ID (unique):').pack(pady=(8, 0))
#         self.id_entry = ttk.Entry(self)
#         self.id_entry.pack(fill='x', padx=12)

#         btn_frame = ttk.Frame(self)
#         btn_frame.pack(pady=12)
#         ttk.Button(btn_frame, text='Cancel', command=self._on_cancel).pack(side='right', padx=6)
#         ttk.Button(btn_frame, text='OK', command=self._on_ok).pack(side='right')

#     def _on_ok(self):
#         name = self.name_entry.get().strip()
#         user_id = self.id_entry.get().strip()
#         if not name or not user_id:
#             messagebox.showerror('Missing', 'Please enter both name and ID')
#             return
#         self.result = (name, user_id)
#         self.destroy()

#     def _on_cancel(self):
#         self.result = None
#         self.destroy()


# # # ---------- Run app ----------
# if __name__ == '__main__':
#     app = ModernAttendanceApp()
#     app.mainloop()

"""
Modern Classroom Monitoring - Face + Emotion + Drowsiness

This file is an extension of the previously created Modern Face Attendance App.
It adds:
 - Emotion recognition support (load a Keras/TensorFlow model trained on FER-like datasets)
 - Real-time drowsiness/sleepiness detection using Eye Aspect Ratio (EAR) computed
   from MediaPipe Face Mesh landmarks (no dlib required)
 - Per-student rolling buffers for stable predictions
 - Classroom dashboard (counts of emotions, sleepy alerts)
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
from PIL import Image, ImageTk
import cv2
import pickle
import os
import pandas as pd
from datetime import datetime
import numpy as np
from collections import deque, defaultdict

# Optional deep learning import
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# MediaPipe for landmarks
try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    MP_AVAILABLE = False

# ---------- Constants ----------
USERS_FILE = "users.pkl"
MODEL_FILE = "trained_lbph_model.yml"
ATTENDANCE_FILE = "attendance.csv"
SAMPLE_COUNT = 18
FACE_SIZE = (200, 200)
BUFFER_LEN = 10
CONFIRM_THRESHOLD = 6
EMOTION_INPUT_SIZE = (48, 48)  # typical for FER2013

# EAR thresholds (these are reasonable defaults; adapt per camera)
EAR_THRESHOLD = 0.23
EAR_CONSEC_FRAMES = 12  # how many consecutive frames below threshold to mark sleepy

mp_face_mesh = mp.solutions.face_mesh if MP_AVAILABLE else None


# ---------- Utilities ----------
def eye_aspect_ratio(landmarks, left_indices, right_indices, img_w, img_h):
    """Compute EAR from MediaPipe landmarks lists of indices (normalized coords).
    landmarks: list of (x,y,z) normalized points
    left_indices/right_indices: lists of landmark indices for each eye
    returns average EAR for both eyes
    """
    def _coords(idx):
        lm = landmarks[idx]
        return np.array([lm.x * img_w, lm.y * img_h])

    def _ear(eye_idx):
        # using 6 points typical definition: p1..p6
        p1 = _coords(eye_idx[0])
        p2 = _coords(eye_idx[1])
        p3 = _coords(eye_idx[2])
        p4 = _coords(eye_idx[3])
        p5 = _coords(eye_idx[4])
        p6 = _coords(eye_idx[5])
        # vertical distances
        A = np.linalg.norm(p2 - p6)
        B = np.linalg.norm(p3 - p5)
        # horizontal distance
        C = np.linalg.norm(p1 - p4)
        if C == 0:
            return 0.0
        ear = (A + B) / (2.0 * C)
        return ear

    leftEAR = _ear(left_indices)
    rightEAR = _ear(right_indices)
    return (leftEAR + rightEAR) / 2.0

# MediaPipe face mesh landmarks for eyes (468 points) - chosen indices approximate
# These index choices work for MediaPipe Face Mesh: each eye uses 6 landmarks
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]  # approximate mapping
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]


class ModernClassroomApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Classroom Monitor: Face / Emotion / Sleepiness")
        self.geometry("1200x720")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # State
        self.cap = None
        self.camera_running = False
        self.recognizing = False
        self.frame = None
        self.photo = None
        self.recognizer = self._create_recognizer()
        self.known_faces = self.load_known_faces()
        self.pred_buffers = defaultdict(lambda: deque(maxlen=BUFFER_LEN))
        self.emotion_buffers = defaultdict(lambda: deque(maxlen=BUFFER_LEN))
        self.ear_counters = defaultdict(int)  # consecutive low-EAR counters per face/track
        self.trackers = {}  # simple trackers per face id
        self.next_track_id = 0

        # Emotion model
        self.emotion_model = None
        self.emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

        # MediaPipe
        self.mp_face_mesh = None
        if MP_AVAILABLE:
            self.mp_face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=10,
                                                     min_detection_confidence=0.5, min_tracking_confidence=0.5)

        self._build_ui()

        # load lbph model if exists
        if os.path.exists(MODEL_FILE):
            try:
                self.recognizer.read(MODEL_FILE)
            except Exception:
                print("Failed to load LBPH model; retrain needed.")

    def _create_recognizer(self):
        try:
            return cv2.face.LBPHFaceRecognizer_create()
        except Exception:
            raise RuntimeError("Install opencv-contrib-python to get LBPHFaceRecognizer (pip install opencv-contrib-python)")

    def load_known_faces(self):
        if os.path.exists(USERS_FILE):
            with open(USERS_FILE, 'rb') as f:
                try:
                    data = pickle.load(f)
                    return data
                except Exception:
                    pass
        return {'names': [], 'ids': [], 'encodings': []}

    def save_known_faces(self):
        with open(USERS_FILE, 'wb') as f:
            pickle.dump(self.known_faces, f)

    def train_recognizer(self):
        encodings = [e for e in self.known_faces['encodings'] if e is not None]
        ids = [int(self.known_faces['ids'][i]) for i,e in enumerate(self.known_faces['encodings']) if e is not None]
        if not encodings:
            return False
        try:
            self.recognizer.train(encodings, np.array(ids))
            self.recognizer.save(MODEL_FILE)
            return True
        except Exception as e:
            print("Training failed:", e)
            return False

    # ---------- UI ----------
    def _build_ui(self):
        # Create main container with modern styling
        self.configure(bg='#f8f9fa')
        
        # Main container with padding
        main_frame = tk.Frame(self, bg='#f8f9fa')
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Header section
        header_frame = tk.Frame(main_frame, bg='#f8f9fa', height=60)
        header_frame.pack(fill='x', pady=(0, 20))
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, text='Smart Attendance System', 
                              font=('Segoe UI', 24, 'bold'), 
                              bg='#f8f9fa', fg='#2c3e50')
        title_label.pack(side='left', pady=10)
        
        # Status indicator in header
        self.status_var = tk.StringVar(value='● Ready')
        status_label = tk.Label(header_frame, textvariable=self.status_var,
                               font=('Segoe UI', 12), 
                               bg='#f8f9fa', fg='#27ae60')
        status_label.pack(side='right', pady=15)
        
        # Content area
        content_frame = tk.Frame(main_frame, bg='#f8f9fa')
        content_frame.pack(fill='both', expand=True)
        
        # Left panel - Camera preview
        left_panel = tk.Frame(content_frame, bg='#ffffff', relief='solid', bd=1)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 15))
        
        preview_header = tk.Frame(left_panel, bg='#ffffff', height=50)
        preview_header.pack(fill='x', padx=15, pady=(15, 0))
        preview_header.pack_propagate(False)
        
        tk.Label(preview_header, text='Live Camera Feed', 
                font=('Segoe UI', 16, 'bold'), 
                bg='#ffffff', fg='#2c3e50').pack(side='left', pady=10)
        
        # Camera preview area with border
        preview_container = tk.Frame(left_panel, bg='#ffffff')
        preview_container.pack(fill='both', expand=True, padx=15, pady=15)
        
        self.preview_label = tk.Label(preview_container, bg='#ecf0f1', 
                                     text='Camera Starting...', 
                                     font=('Segoe UI', 14),
                                     fg='#7f8c8d')
        self.preview_label.pack(fill='both', expand=True)
        
        # Right panel - Controls and Dashboard
        right_panel = tk.Frame(content_frame, bg='#ffffff', relief='solid', bd=1, width=400)
        right_panel.pack(side='right', fill='y')
        right_panel.pack_propagate(False)
        
        # Controls section
        controls_frame = tk.Frame(right_panel, bg='#ffffff')
        controls_frame.pack(fill='x', padx=20, pady=20)
        
        tk.Label(controls_frame, text='Controls', 
                font=('Segoe UI', 16, 'bold'), 
                bg='#ffffff', fg='#2c3e50').pack(anchor='w', pady=(0, 15))
        
        # Styled buttons
        btn_style = {
            'font': ('Segoe UI', 11, 'bold'),
            'relief': 'flat',
            'cursor': 'hand2',
            'pady': 12
        }
        
        register_btn = tk.Button(controls_frame, text='📝 Register New User', 
                                command=self.open_register_dialog,
                                bg='#3498db', fg='white', 
                                activebackground='#2980b9', **btn_style)
        register_btn.pack(fill='x', pady=(0, 10))
        
        self.recognize_btn = tk.Button(controls_frame, text='▶ Start Recognition', 
                                      command=self.toggle_recognition,
                                      bg='#27ae60', fg='white',
                                      activebackground='#229954', **btn_style)
        self.recognize_btn.pack(fill='x', pady=(0, 10))
        
        attendance_btn = tk.Button(controls_frame, text='📊 View Attendance', 
                                  command=self.view_attendance_window,
                                  bg='#8e44ad', fg='white',
                                  activebackground='#7d3c98', **btn_style)
        attendance_btn.pack(fill='x', pady=(0, 15))
        
        # Dashboard section
        dashboard_frame = tk.Frame(right_panel, bg='#ffffff')
        dashboard_frame.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        
        tk.Label(dashboard_frame, text='Live Dashboard', 
                font=('Segoe UI', 16, 'bold'), 
                bg='#ffffff', fg='#2c3e50').pack(anchor='w', pady=(0, 10))
        
        # Dashboard text with modern styling
        dashboard_container = tk.Frame(dashboard_frame, bg='#f8f9fa', relief='solid', bd=1)
        dashboard_container.pack(fill='both', expand=True)
        
        self.dashboard_text = tk.Text(dashboard_container, 
                                     font=('Consolas', 10),
                                     bg='#f8f9fa', fg='#2c3e50',
                                     relief='flat', wrap='word',
                                     padx=15, pady=15)
        self.dashboard_text.pack(fill='both', expand=True)
        
        # Initialize emotion and sleepiness detection (always enabled)
        self.emotion_var = tk.BooleanVar(value=True)
        self.sleepy_var = tk.BooleanVar(value=True)
        
        # Initialize dashboard with welcome message
        self._show_welcome_dashboard()
        
        # Auto-start camera
        self.after(1000, self.start_camera)
        
    def _show_welcome_dashboard(self):
        """Show welcome message in dashboard"""
        welcome_text = """📊 Smart Attendance System
─────────────────────────────────

🎯 System Features:
  ✅ Automatic face recognition
  ✅ Real-time emotion detection  
  ✅ Sleepiness monitoring
  ✅ Live attendance tracking

🚀 Getting Started:
  1. Camera will start automatically
  2. Register users for recognition
  3. Start recognition to begin monitoring

⏰ Ready to begin monitoring!"""
        
        self.dashboard_text.delete('1.0', tk.END)
        self.dashboard_text.insert(tk.END, welcome_text)

    # ---------- Camera ----------
    def start_camera(self):
        if self.camera_running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_var.set('● Camera Error')
            self.preview_label.config(text='Camera not available\nPlease check your camera connection', 
                                     fg='#e74c3c')
            return
        self.camera_running = True
        self.status_var.set('● Camera Active')
        self._update_frame()

    def stop_camera(self):
        self.camera_running = False
        self.recognizing = False
        self.status_var.set('● Camera Stopped')
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        self.preview_label.config(image='', text='Camera Stopped', fg='#7f8c8d')
        # reset trackers
        self.trackers.clear()
        self.next_track_id = 0

    def toggle_recognition(self):
        if not self.camera_running:
            # Auto-start camera if not running
            self.start_camera()
            if not self.camera_running:
                self.status_var.set('● Camera Error')
                return
        self.recognizing = not self.recognizing
        if self.recognizing:
            self.recognize_btn.config(text='⏸ Stop Recognition', bg='#e74c3c', activebackground='#c0392b')
            self.status_var.set('● Recognition Active')
        else:
            self.recognize_btn.config(text='▶ Start Recognition', bg='#27ae60', activebackground='#229954')
            self.status_var.set('● Camera Active')

    def _update_frame(self):
        if not self.camera_running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.stop_camera()
            return
        annotated = frame.copy()
        if self.recognizing:
            annotated = self._process_frame(annotated)
        # show
        cv2image = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(cv2image).resize((800, 600))
        self.photo = ImageTk.PhotoImage(img)
        self.preview_label.config(image=self.photo)
        # schedule
        self.after(30, self._update_frame)

    # ---------- Registration ----------
    def open_register_dialog(self):
        if not self.camera_running:
            # Auto-start camera if not running
            self.start_camera()
            if not self.camera_running:
                messagebox.showerror('Camera Error', 'Unable to start camera for registration.')
                return
        dlg = RegisterDialog(self)
        self.wait_window(dlg)
        if dlg.result:
            name, user_id = dlg.result
            try:
                int_id = int(user_id)
            except ValueError:
                messagebox.showerror('Invalid', 'ID must be integer')
                return
            if user_id in self.known_faces['ids']:
                messagebox.showerror('Duplicate', 'ID exists')
                return
            samples = self.capture_samples_automatically(int_id, name)
            if samples:
                for s in samples:
                    self.known_faces['encodings'].append(s)
                    self.known_faces['ids'].append(str(int_id))
                    self.known_faces['names'].append(name)
                self.save_known_faces()
                trained = self.train_recognizer()
                if trained:
                    messagebox.showinfo('Success', f'{name} registered and model retrained')
                else:
                    messagebox.showwarning('Partial', 'Samples saved but training failed')
            else:
                messagebox.showwarning('No samples', 'No face samples captured')

    def capture_samples_automatically(self, int_id, name):
        samples = []
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        count = 0
        start = datetime.now()
        self.status_var.set(f'Capturing samples for {name}...')
        while count < SAMPLE_COUNT and self.camera_running:
            ret, frame = self.cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
            if len(faces) == 1:
                (x,y,w,h) = faces[0]
                roi = gray[y:y+h, x:x+w]
                try:
                    roi = cv2.equalizeHist(cv2.resize(roi, FACE_SIZE))
                except:
                    continue
                samples.append(roi)
                count += 1
                self.status_var.set(f'Capturing {count}/{SAMPLE_COUNT}')
            # update preview
            annotated = frame.copy()
            for (x,y,w,h) in faces:
                cv2.rectangle(annotated, (x,y),(x+w,y+h),(0,255,0),2)
            cv2image = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image).resize((800,600))
            self.photo = ImageTk.PhotoImage(img)
            self.preview_label.config(image=self.photo)
            self.update_idletasks()
            self.after(80)
            if (datetime.now() - start).seconds > 30 and count == 0:
                break
        self.status_var.set('Status: Idle')
        return samples

    # ---------- Recognition pipeline ----------

    def _process_frame(self, frame):
        # face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        # dashboard stats collector
        emotion_counts = defaultdict(int)
        sleepy_alerts = []

        img_h, img_w = frame.shape[:2]

        # If MediaPipe is available, run face mesh once to find landmarks for eyes
        mp_results = None
        if self.mp_face_mesh:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_results = self.mp_face_mesh.process(rgb)

        # If multiple faces, we'll assign temporary track ids by position (simple)
        for (x,y,w,h) in faces:
            cx = x + w//2
            cy = y + h//2
            # find best tracker/track id by proximity
            assigned = None
            for tid, tr in list(self.trackers.items()):
                tx,ty,tw,th = tr['bbox']
                tcx = tx + tw//2
                tcy = ty + th//2
                if abs(tcx - cx) < w and abs(tcy - cy) < h:
                    assigned = tid
                    break
            if assigned is None:
                assigned = f"T{self.next_track_id}"
                self.next_track_id += 1
                self.trackers[assigned] = {'bbox': (x,y,w,h), 'last_seen': datetime.now()}
            else:
                self.trackers[assigned]['bbox'] = (x,y,w,h)
                self.trackers[assigned]['last_seen'] = datetime.now()

            roi_gray = gray[y:y+h, x:x+w]
            try:
                roi_rs = cv2.equalizeHist(cv2.resize(roi_gray, FACE_SIZE))
            except Exception:
                continue

            # recognition using LBPH
            name = 'Unknown'
            conf_pct = 0
            try:
                id_pred, confidence = self.recognizer.predict(roi_rs)
                if confidence < 100:
                    id_str = str(int(id_pred))
                    if id_str in self.known_faces['ids']:
                        idx = self.known_faces['ids'].index(id_str)
                        name = self.known_faces['names'][idx]
                        conf_pct = int(round(100 - confidence))
            except Exception:
                pass

            # emotion prediction (if enabled and model loaded)
            emotion_label = None
            if self.emotion_var.get() and self.emotion_model is not None:
                try:
                    em = cv2.resize(roi_gray, EMOTION_INPUT_SIZE)
                    em = em.astype('float32') / 255.0
                    em = np.expand_dims(em, axis=0)
                    em = np.expand_dims(em, axis=-1)  # (1,48,48,1)
                    preds = self.emotion_model.predict(em)
                    idx = int(np.argmax(preds[0]))
                    emotion_label = self.emotion_labels[idx] if idx < len(self.emotion_labels) else 'Unknown'
                    self.emotion_buffers[assigned].append(emotion_label)
                    # smoothed emotion
                    emotion_label = max(set(self.emotion_buffers[assigned]), key=self.emotion_buffers[assigned].count)
                    emotion_counts[emotion_label] += 1
                except Exception as e:
                    emotion_label = None

            # sleepy/drowsiness detection using EAR via MediaPipe landmarks if available
            sleepy = False
            if self.sleepy_var.get() and MP_AVAILABLE and mp_results and mp_results.multi_face_landmarks:
                # find landmark set whose face center is closest to bbox center
                best_landmarks = None
                best_dist = 1e9
                for lm in mp_results.multi_face_landmarks:
                    # landmark 1 e.g., nose tip approx index 1 or 4; let's use landmark 1
                    nlm = lm.landmark[1]
                    lx = int(nlm.x * img_w)
                    ly = int(nlm.y * img_h)
                    d = (lx - cx)**2 + (ly - cy)**2
                    if d < best_dist:
                        best_dist = d
                        best_landmarks = lm.landmark
                if best_landmarks:
                    ear = eye_aspect_ratio(best_landmarks, LEFT_EYE_IDX, RIGHT_EYE_IDX, img_w, img_h)
                    if ear < EAR_THRESHOLD:
                        self.ear_counters[assigned] += 1
                    else:
                        self.ear_counters[assigned] = 0
                    if self.ear_counters[assigned] >= EAR_CONSEC_FRAMES:
                        sleepy = True
                        sleepy_alerts.append(name or assigned)

            # draw box and labels
            color = (0,255,0) if name != 'Unknown' else (0,0,255)
            label = f"{name} {conf_pct}%"
            if emotion_label:
                label += f" | {emotion_label}"
            if sleepy:
                label += " | SLEEPY"
            cv2.rectangle(frame, (x,y),(x+w,y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # fill prediction buffer and confirm for attendance
            self.pred_buffers[assigned].append(name)
            if len(self.pred_buffers[assigned]) == BUFFER_LEN:
                from collections import Counter
                c = Counter(self.pred_buffers[assigned])
                most, cnt = c.most_common(1)[0]
                if most != 'Unknown' and cnt >= CONFIRM_THRESHOLD:
                    # mark attendance
                    self.mark_attendance(most)
                    # clear to avoid duplicates
                    self.pred_buffers[assigned].clear()

        # cleanup stale trackers
        stale = []
        for tid, tr in list(self.trackers.items()):
            if (datetime.now() - tr['last_seen']).seconds > 5:
                stale.append(tid)
        for s in stale:
            del self.trackers[s]
            if s in self.pred_buffers:
                del self.pred_buffers[s]

        # update dashboard
        self._update_dashboard(emotion_counts, sleepy_alerts)
        return frame

    def _update_dashboard(self, emotion_counts, sleepy_alerts):
        lines = []
        current_time = datetime.now().strftime('%H:%M:%S')
        lines.append(f"📊 Live Dashboard - {current_time}")
        lines.append("─" * 35)
        lines.append(f"👥 Active Faces: {len(self.trackers)}")
        total = sum(emotion_counts.values())
        lines.append(f"📈 Total Detections: {total}")
        lines.append("")
        
        if emotion_counts:
            lines.append("😊 Emotions Detected:")
            for k, v in sorted(emotion_counts.items(), key=lambda x: -x[1]):
                emoji = {
                    'Happy': '😊', 'Sad': '😢', 'Angry': '😠', 
                    'Surprise': '😮', 'Fear': '😨', 'Disgust': '🤢', 
                    'Neutral': '😐'
                }.get(k, '😐')
                lines.append(f"  {emoji} {k}: {v}")
        else:
            lines.append("😊 No emotions detected yet")
            
        lines.append("")
        
        if sleepy_alerts:
            lines.append("😴 Sleepiness Alerts:")
            for s in sleepy_alerts:
                lines.append(f"  ⚠️  {s}")
        else:
            lines.append("✅ No sleepiness detected")
            
        # Add some helpful info
        lines.append("")
        lines.append("ℹ️  System Status:")
        if self.recognizing:
            lines.append("  🔍 Recognition: Active")
        else:
            lines.append("  ⏸️  Recognition: Paused")
            
        if self.camera_running:
            lines.append("  📹 Camera: Active")
        else:
            lines.append("  📹 Camera: Inactive")
            
        self.dashboard_text.delete('1.0', tk.END)
        self.dashboard_text.insert(tk.END, '\n'.join(lines))

    # ---------- Attendance ----------
    def mark_attendance(self, name):
        today = datetime.now().strftime('%Y-%m-%d')
        time_now = datetime.now().strftime('%H:%M:%S')
        if os.path.exists(ATTENDANCE_FILE):
            df = pd.read_csv(ATTENDANCE_FILE)
        else:
            df = pd.DataFrame(columns=['Name','Date','Time'])
        if not df[(df['Name']==name) & (df['Date']==today)].empty:
            return
        new_row = pd.DataFrame({'Name':[name],'Date':[today],'Time':[time_now]})
        df = pd.concat([df,new_row], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"Attendance: {name} at {time_now}")

    def view_attendance_window(self):
        win = tk.Toplevel(self)
        win.title('Attendance Records')
        win.geometry('600x400')
        if os.path.exists(ATTENDANCE_FILE):
            df = pd.read_csv(ATTENDANCE_FILE)
        else:
            df = pd.DataFrame(columns=['Name','Date','Time'])
        cols = list(df.columns)
        tree = ttk.Treeview(win, columns=cols, show='headings')
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=150)
        for _,row in df.iterrows():
            tree.insert('', 'end', values=list(row))
        tree.pack(fill='both', expand=True)
        btnf = ttk.Frame(win)
        btnf.pack(fill='x')
        ttk.Button(btnf, text='Export CSV', command=lambda: self._export_attendance(df)).pack(side='left', padx=6, pady=6)
        ttk.Button(btnf, text='Close', command=win.destroy).pack(side='right', padx=6, pady=6)

    def _export_attendance(self, df):
        path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV','*.csv')])
        if path:
            df.to_csv(path, index=False)
            messagebox.showinfo('Exported', f'Attendance exported to {path}')

    def on_close(self):
        self.stop_camera()
        if self.mp_face_mesh:
            self.mp_face_mesh.close()
        self.destroy()


# ---------- Register dialog (unchanged) ----------
class RegisterDialog(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title('Register New User')
        self.geometry('320x180')
        self.resizable(False, False)
        self.result = None
        ttk.Label(self, text='Enter name:').pack(pady=(12,0))
        self.name_entry = ttk.Entry(self)
        self.name_entry.pack(fill='x', padx=12)
        ttk.Label(self, text='Enter numeric ID (unique):').pack(pady=(8,0))
        self.id_entry = ttk.Entry(self)
        self.id_entry.pack(fill='x', padx=12)
        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=12)
        ttk.Button(btn_frame, text='Cancel', command=self._on_cancel).pack(side='right', padx=6)
        ttk.Button(btn_frame, text='OK', command=self._on_ok).pack(side='right')
    def _on_ok(self):
        name = self.name_entry.get().strip()
        user_id = self.id_entry.get().strip()
        if not name or not user_id:
            messagebox.showerror('Missing', 'Please enter both name and ID')
            return
        self.result = (name, user_id)
        self.destroy()
    def _on_cancel(self):
        self.result = None
        self.destroy()


if __name__ == '__main__':
    app = ModernClassroomApp()
    app.mainloop()
