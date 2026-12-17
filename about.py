import customtkinter as ctk


def show_about(parent):

    window = ctk.CTkToplevel(parent)

    window.title("About Developer")
    window.geometry("480x430")
    window.resizable(False, False)
    window.transient(parent)

    ctk.CTkLabel(
        window,
        text="About Developer",
        font=("Arial", 26, "bold")
    ).pack(pady=(25, 15))

    ctk.CTkLabel(
        window,
        text="Mariam Dia",
        font=("Arial", 22, "bold")
    ).pack(pady=5)

    ctk.CTkLabel(
        window,
        text="Communication Engineering Student",
        font=("Arial", 15)
    ).pack(pady=5)

    ctk.CTkLabel(
        window,
        text="CodeAlpha AI Internship",
        font=("Arial", 15)
    ).pack(pady=5)

    ctk.CTkLabel(
        window,
        text="AI Object Detection and Tracking",
        font=("Arial", 18, "bold")
    ).pack(pady=(25, 10))

    ctk.CTkLabel(
        window,
        text=(
            "A computer vision application for "
            "real-time object detection, tracking, "
            "motion visualization and counting."
        ),
        wraplength=390,
        justify="center",
        font=("Arial", 14)
    ).pack(pady=10)

    ctk.CTkLabel(
        window,
        text="Python | OpenCV | YOLO11 | ByteTrack",
        font=("Arial", 13)
    ).pack(pady=10)

    ctk.CTkButton(
        window,
        text="Close",
        command=window.destroy
    ).pack(pady=20)