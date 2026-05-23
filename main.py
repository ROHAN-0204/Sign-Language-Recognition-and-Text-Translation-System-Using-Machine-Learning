import os
import numpy as np
import threading
import joblib
from gtts import gTTS
from playsound import playsound
from PIL import Image
from PIL import ImageTk
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox

import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# GLOBAL VARIABLES
dataset_path = ""
rf_model = None
knn_model = None
rf_class_indices = {}

rf_accuracy = 0.0
knn_accuracy = 0.0

X = y = None
X_train = X_test = y_train = y_test = None
rf_cm = None
knn_cm = None

prediction_log = []

# TEXT TO SPEECH

def speak(text):
    try:
        tts = gTTS(text=text, lang='en')
        tts.save("voice.mp3")
        playsound("voice.mp3")
        os.remove("voice.mp3")
    except Exception as e:
        print("Voice Error:", e)


    
    def run():
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception:
            pass  # Safely ignore errors from pyttsx3
    threading.Thread(target=run, daemon=True).start()

# GUI ROOT
root = tk.Tk()
root.title("Sign Language Recognition System")
root.geometry("1500x900")
root.configure(bg="#f5f5f5")

# TITLE BAR
title = tk.Label(
    root,
    text="SIGN LANGUAGE TO TEXT TRANSLATION USING MACHINE LEARNING",
    bg="orange",
    fg="white",
    font=("Times New Roman", 18, "bold"),
    height=2,
    width=120
)
title.place(x=0, y=0)

# OUTPUT TEXT AREA
output_text = tk.Text(
    root,
    height=22,
    width=170,
    font=("Consolas", 11,"bold"),
    bg="white",
    fg="black"
)
output_text.place(x=20, y=280)

def log_message(msg):
    output_text.insert("end", msg + "\n")
    output_text.see("end")

# DATASET FUNCTIONS
def load_dataset():
    global dataset_path
    dataset_path = filedialog.askdirectory(title="Select Dataset Folder")
    if dataset_path:
        log_message(f"Dataset Loaded: {dataset_path}")

def preprocess_dataset():
    global X, y, rf_class_indices

    if not dataset_path:
        messagebox.showerror("Error", "Load dataset first")
        return

    X, y = [], []

    classes = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])

    rf_class_indices = {i: c for i, c in enumerate(classes)}
    class_to_idx = {v: k for k, v in rf_class_indices.items()}

    for cls in classes:
        folder = os.path.join(dataset_path, cls)
        for img_file in os.listdir(folder):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = Image.open(os.path.join(folder, img_file)) \
                    .convert("RGB").resize((32, 32))
                X.append(np.array(img).flatten())
                y.append(class_to_idx[cls])

    X = np.array(X)
    y = np.array(y)

    log_message("Preprocessing Completed")
    log_message(f"Samples: {len(X)} | Classes: {len(classes)}")

def split_dataset():
    global X_train, X_test, y_train, y_test

    if X is None:
        messagebox.showerror("Error", "Preprocess dataset first")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    log_message("Dataset Split Completed")
    log_message(f"Train: {len(X_train)} | Test: {len(X_test)}")

# MODEL TRAINING
def train_knn_model():
    global knn_model, knn_accuracy, knn_cm

    knn_model = KNeighborsClassifier(n_neighbors=5, weights="distance")
    knn_model.fit(X_train, y_train)

    preds = knn_model.predict(X_test)
    knn_accuracy = accuracy_score(y_test, preds) * 100
    knn_cm = confusion_matrix(y_test, preds)

    joblib.dump(knn_model, "knn_model.pkl")

    log_message(f"KNN Accuracy: {knn_accuracy:.2f}%")
    log_message(classification_report(y_test, preds))

def train_rf_model():
    global rf_model, rf_accuracy, rf_cm

    rf_model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)

    preds = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, preds) * 100
    rf_cm = confusion_matrix(y_test, preds)

    joblib.dump(rf_model, "rf_model.pkl")
    np.save("rf_classes.npy", rf_class_indices)

    log_message(f"Random Forest Accuracy: {rf_accuracy:.2f}%")
    log_message(classification_report(y_test, preds))

# IMAGE PREDICTION
def predict_image():
    global rf_model, prediction_log  

    if rf_model is None:
        rf_model = joblib.load("rf_model.pkl")

    file = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.png *.jpg *.jpeg")]
    )
    if not file:
        return

    img = Image.open(file).convert("RGB").resize((32, 32))
    arr = np.array(img).flatten().reshape(1, -1)

    pred = rf_model.predict(arr)[0]
    label = rf_class_indices[pred]

    prediction_log.append(label)
    prediction_text.set(f"Predicted Sign: {label}")
    log_message(f" Prediction → {label}")
    speak(label)

    tk_img = ImageTk.PhotoImage(img.resize((200, 200)))
    image_panel.config(image=tk_img)
    image_panel.image = tk_img

# VISUALIZATIONS
def plot_model_comparison():
    if rf_accuracy == 0 or knn_accuracy == 0:
        messagebox.showerror("Error", "Train both RF and KNN models first")
        return

    plt.figure(figsize=(8, 5))
    sns.barplot(
        x=["Random Forest", "KNN"], 
        y=[rf_accuracy, knn_accuracy],
        palette=sns.color_palette(["#4b0082", "#ff7f0e"]) 
    )
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.title("Model Accuracy Comparison")
    for i, acc in enumerate([rf_accuracy, knn_accuracy]):
        plt.text(i, acc + 1, f"{acc:.2f}%", ha='center')
    plt.tight_layout()
    plt.show()

def plot_rf_confusion():
    if rf_cm is None:
        messagebox.showerror("Error", "Train RF model first")
        return

    plt.figure(figsize=(6, 5))
    sns.heatmap(rf_cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=rf_class_indices.values(),
                yticklabels=rf_class_indices.values())
    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.tight_layout()
    plt.show()

def plot_knn_confusion():
    if knn_cm is None:
        messagebox.showerror("Error", "Train KNN model first")
        return

    plt.figure(figsize=(6, 5))
    sns.heatmap(knn_cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=rf_class_indices.values(),
                yticklabels=rf_class_indices.values())
    plt.title("KNN Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.tight_layout()
    plt.show()

def plot_class_distribution():
    if not dataset_path or not rf_class_indices:
        messagebox.showerror("Error", "Dataset not loaded or preprocessed")
        return

    counts = {cls: len([f for f in os.listdir(os.path.join(dataset_path, cls)) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
              for cls in rf_class_indices.values()}

    plt.figure(figsize=(10, 5))
    sns.barplot(
        x=list(counts.keys()), 
        y=list(counts.values()), 
        palette=sns.color_palette("viridis", len(counts))  
    )
    plt.title("Class Distribution in Dataset")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# BUTTON PANEL
font = ('times', 13, 'bold')  

# Main Button Row
btn_load_dataset = tk.Button(root, text="Load Dataset   ", command=load_dataset)
btn_load_dataset.config(bg='Skyblue', fg='Black', font=font)
btn_load_dataset.place(x=20, y=90)

btn_preprocess = tk.Button(root, text="Preprocess Dataset", command=preprocess_dataset)
btn_preprocess.config(bg='Skyblue', fg='Black', font=font)
btn_preprocess.place(x=220, y=90)

btn_split = tk.Button(root, text="Split Dataset   ", command=split_dataset)
btn_split.config(bg='Skyblue', fg='Black', font=font)
btn_split.place(x=440, y=90)

btn_train_knn = tk.Button(root, text="Train KNN       ", command=train_knn_model)
btn_train_knn.config(bg='Skyblue', fg='Black', font=font)
btn_train_knn.place(x=640, y=90)

btn_train_rf = tk.Button(root, text="Train RF        ", command=train_rf_model)
btn_train_rf.config(bg='Skyblue', fg='Black', font=font)
btn_train_rf.place(x=840, y=90)

btn_predict = tk.Button(root, text="Predict Image  ", command=predict_image)
btn_predict.config(bg='Skyblue', fg='Black', font=font)
btn_predict.place(x=1040, y=90)

btn_compare = tk.Button(root, text="Compare Models", command=plot_model_comparison)
btn_compare.config(bg='Skyblue', fg='Black', font=font)
btn_compare.place(x=1240, y=90)

btn_class_dist = tk.Button(root, text="Class Distribution", command=plot_class_distribution)
btn_class_dist.config(bg='Skyblue', fg='Black', font=font)
btn_class_dist.place(x=100, y=160)

# Confusion Matrix Buttons
btn_rf_cm = tk.Button(root, text="RF Confusion    ", command=plot_rf_confusion)
btn_rf_cm.config(bg='Skyblue', fg='Black', font=font)
btn_rf_cm.place(x=400, y=160)

btn_knn_cm = tk.Button(root, text="KNN Confusion   ", command=plot_knn_confusion)
btn_knn_cm.config(bg='Skyblue', fg='Black', font=font)
btn_knn_cm.place(x=650, y=160)

# IMAGE + PREDICTION DISPLAY
prediction_text = tk.StringVar()
prediction_label = tk.Label(
    root,
    textvariable=prediction_text,
    font=("Times New Roman", 14, "bold"),
    bg="#f5f5f5",
    fg="darkblue"
)
prediction_label.place(x=1080, y=160)

image_panel = tk.Label(root, bg="white", width=100, height=100)
image_panel.place(x=1080, y=200)

log_message("Application Started Successfully")
root.mainloop()