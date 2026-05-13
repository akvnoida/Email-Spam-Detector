import tkinter as tk
from tkinter import messagebox
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Function to predict
def detect_spam():
    email = text_input.get("1.0", tk.END)

    if not email.strip():
        messagebox.showwarning("Warning", "Please enter email text")
        return

    data = vectorizer.transform([email])
    prediction = model.predict(data)[0]

    if prediction == 1:
        result_label.config(
            text="🚨 Spam Email",
            fg="red"
        )
    else:
        result_label.config(
            text="✅ Not Spam",
            fg="green"
        )

# GUI Window
root = tk.Tk()
root.title("Email Spam Detector")
root.geometry("500x400")

title = tk.Label(
    root,
    text="Email Spam Detection Tool",
    font=("Arial", 18, "bold")
)
title.pack(pady=10)

text_input = tk.Text(root, height=10, width=50)
text_input.pack(pady=10)

detect_btn = tk.Button(
    root,
    text="Check Email",
    command=detect_spam,
    font=("Arial", 14),
    bg="blue",
    fg="white"
)
detect_btn.pack(pady=10)

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 16, "bold")
)
result_label.pack(pady=20)

root.mainloop()