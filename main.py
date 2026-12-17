import customtkinter as ctk
import tkinter as tk
import threading

from pathlib import Path
from queue import Queue, Empty
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

from vision import analyze_source
from about import show_about


# 1. Application Settings
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("AI Object Detection and Tracking")
app.geometry("1200x720")
app.minsize(950, 600)

app.grid_columnconfigure(1, weight=1)
app.grid_rowconfigure(1, weight=1)


# 2. Application Variables
source = 0
worker = None
closing = False

pending_status = None
pending_error = None

stop_event = threading.Event()

frame_queue = Queue(maxsize=1)
event_queue = Queue()

settings = {
    "ids": True,
    "confidence": True,
    "trails": True
}


# 3. Theme Control
def change_theme(choice):

    ctk.set_appearance_mode(choice)

    dark = ctk.get_appearance_mode() == "Dark"

    preview.configure(
        bg="#242424" if dark else "#d9d9d9",
        fg="white" if dark else "black"
    )


# 4. Header
header = ctk.CTkFrame(app)

header.grid(
    row=0, column=0, columnspan=3,
    padx=15, pady=15, sticky="ew"
)

header.grid_columnconfigure(0, weight=1)

ctk.CTkLabel(
    header,
    text="AI Object Detection & Tracking",
    font=("Arial", 28, "bold")
).grid(
    row=0, column=0,
    padx=20, pady=15, sticky="w"
)

theme_menu = ctk.CTkOptionMenu(
    header,
    values=["Dark", "Light", "System"],
    command=change_theme,
    width=110
)

theme_menu.set("Dark")

theme_menu.grid(
    row=0, column=1, padx=15
)


# 5. Control Panel
controls = ctk.CTkFrame(app, width=220)

controls.grid(
    row=1, column=0,
    padx=(15, 8), pady=5,
    sticky="nsew"
)

controls.grid_columnconfigure(0, weight=1)
controls.grid_rowconfigure(0, weight=1)

options_panel = ctk.CTkScrollableFrame(
    controls,
    width=190,
    fg_color="transparent"
)

options_panel.grid(
    row=0, column=0,
    padx=5, pady=5,
    sticky="nsew"
)

action_bar = ctk.CTkFrame(
    controls,
    fg_color="transparent"
)

action_bar.grid(
    row=1, column=0,
    padx=10, pady=12,
    sticky="ew"
)

action_bar.grid_columnconfigure(0, weight=1)
action_bar.grid_columnconfigure(1, weight=1)

ctk.CTkLabel(
    options_panel,
    text="Video Source",
    font=("Arial", 18, "bold")
).pack(pady=15)


# 6. Clear Preview
def clear_preview(message):

    preview.configure(
        image="",
        text=message
    )

    preview.image = None

    total_label.configure(text="0")

    classes_label.configure(
        text="Classes: 0"
    )

    counts_label.configure(
        text="No objects detected"
    )


# 7. Select Webcam
def select_webcam():

    global source

    if worker is not None:
        return

    source = 0

    source_label.configure(
        text="Live Webcam"
    )

    clear_preview(
        "Press Start to open the webcam"
    )

    status_label.configure(
        text="Status: Ready"
    )


# 8. Upload Video
def upload_video():

    global source

    if worker is not None:
        return

    path = filedialog.askopenfilename(
        parent=app,
        title="Select a Video",
        filetypes=[
            (
                "Video Files",
                "*.mp4 *.avi *.mov *.mkv *.webm"
            ),
            ("All Files", "*.*")
        ]
    )

    if path:

        source = path

        source_label.configure(
            text=Path(path).name
        )

        clear_preview(
            "Video selected. Press Start."
        )

        status_label.configure(
            text="Status: Ready"
        )


webcam_button = ctk.CTkButton(
    options_panel,
    text="Live Webcam",
    command=select_webcam
)

webcam_button.pack(
    padx=10, pady=5, fill="x"
)

upload_button = ctk.CTkButton(
    options_panel,
    text="Upload Video",
    command=upload_video
)

upload_button.pack(
    padx=10, pady=5, fill="x"
)

source_label = ctk.CTkLabel(
    options_panel,
    text="Live Webcam",
    wraplength=160
)

source_label.pack(pady=12)


# 9. Display Settings
ctk.CTkLabel(
    options_panel,
    text="Display Settings",
    font=("Arial", 18, "bold")
).pack(pady=(20, 10))


def update_settings():

    settings["ids"] = bool(
        ids_checkbox.get()
    )

    settings["confidence"] = bool(
        confidence_checkbox.get()
    )

    settings["trails"] = bool(
        trails_checkbox.get()
    )


ids_checkbox = ctk.CTkCheckBox(
    options_panel,
    text="Tracking IDs",
    command=update_settings
)

ids_checkbox.select()

ids_checkbox.pack(
    padx=10, pady=10, anchor="w"
)

confidence_checkbox = ctk.CTkCheckBox(
    options_panel,
    text="Confidence Score",
    command=update_settings
)

confidence_checkbox.select()

confidence_checkbox.pack(
    padx=10, pady=10, anchor="w"
)

trails_checkbox = ctk.CTkCheckBox(
    options_panel,
    text="Motion Trails",
    command=update_settings
)

trails_checkbox.select()

trails_checkbox.pack(
    padx=10, pady=10, anchor="w"
)


# 10. Control Button States
def set_controls(running):

    if running:

        start_button.configure(state="disabled")
        stop_button.configure(state="normal")
        webcam_button.configure(state="disabled")
        upload_button.configure(state="disabled")

    else:

        start_button.configure(state="normal")
        stop_button.configure(state="disabled")
        webcam_button.configure(state="normal")
        upload_button.configure(state="normal")


# 11. Start Analysis
def start_analysis():

    global worker
    global stop_event
    global frame_queue, event_queue
    global pending_status, pending_error

    if worker is not None or closing:
        return

    # Create a new independent session
    stop_event = threading.Event()

    frame_queue = Queue(maxsize=1)
    event_queue = Queue()

    pending_status = None
    pending_error = None

    clear_preview("Loading model...")

    status_label.configure(
        text="Status: Loading..."
    )

    set_controls(True)

    worker = threading.Thread(
        target=analyze_source,
        args=(
            source,
            stop_event,
            frame_queue,
            event_queue,
            settings
        ),
        daemon=True
    )

    try:

        worker.start()

    except Exception as error:

        worker = None

        set_controls(False)

        clear_preview("Unable to start analysis")

        status_label.configure(
            text="Status: Error"
        )

        messagebox.showerror(
            "Application Error",
            str(error),
            parent=app
        )


# 12. Stop Analysis
def stop_analysis():

    if worker is None:
        return

    stop_event.set()

    stop_button.configure(state="disabled")

    status_label.configure(
        text="Status: Stopping..."
    )


start_button = ctk.CTkButton(
    action_bar,
    text="Start",
    width=75,
    height=42,
    fg_color="#15803d",
    hover_color="#166534",
    command=start_analysis
)

start_button.grid(
    row=0, column=0,
    padx=(0, 4),
    sticky="ew"
)

stop_button = ctk.CTkButton(
    action_bar,
    text="Stop",
    width=75,
    height=42,
    fg_color="#b91c1c",
    hover_color="#991b1b",
    command=stop_analysis,
    state="disabled"
)

stop_button.grid(
    row=0, column=1,
    padx=(4, 0),
    sticky="ew"
)


# 13. Video Panel
video_panel = ctk.CTkFrame(app)

video_panel.grid(
    row=1, column=1,
    padx=8, pady=5,
    sticky="nsew"
)

video_panel.grid_columnconfigure(0, weight=1)
video_panel.grid_rowconfigure(0, weight=1)

preview_holder = ctk.CTkFrame(
    video_panel,
    fg_color=("#d9d9d9", "#242424")
)

preview_holder.grid(
    row=0, column=0,
    padx=10, pady=10,
    sticky="nsew"
)

# Independent video display widget
preview = tk.Label(
    preview_holder,
    text="Select a video source and press Start",
    font=("Arial", 15),
    bg="#242424",
    fg="white",
    borderwidth=0,
    highlightthickness=0,
    wraplength=400
)

preview.place(
    relx=0,
    rely=0,
    relwidth=1,
    relheight=1
)

preview.image = None

status_label = ctk.CTkLabel(
    video_panel,
    text="Status: Ready",
    font=("Arial", 14)
)

status_label.grid(
    row=1, column=0, pady=12
)


# 14. Statistics Panel
statistics = ctk.CTkFrame(
    app,
    width=220
)

statistics.grid(
    row=1, column=2,
    padx=(8, 15), pady=5,
    sticky="ns"
)

ctk.CTkLabel(
    statistics,
    text="Live Statistics",
    font=("Arial", 20, "bold")
).pack(pady=20)

ctk.CTkLabel(
    statistics,
    text="Total Objects",
    font=("Arial", 15)
).pack(pady=5)

total_label = ctk.CTkLabel(
    statistics,
    text="0",
    font=("Arial", 48, "bold"),
    text_color="#22c55e"
)

total_label.pack(pady=10)

classes_label = ctk.CTkLabel(
    statistics,
    text="Classes: 0",
    font=("Arial", 16)
)

classes_label.pack(pady=10)

count_frame = ctk.CTkScrollableFrame(
    statistics,
    width=175
)

count_frame.pack(
    padx=10, pady=10,
    fill="both", expand=True
)

counts_label = ctk.CTkLabel(
    count_frame,
    text="No objects detected",
    justify="left",
    anchor="w",
    font=("Arial", 14)
)

counts_label.pack(
    padx=8, pady=5, fill="x"
)


# 15. Footer
footer = ctk.CTkFrame(app)

footer.grid(
    row=2, column=0, columnspan=3,
    padx=15, pady=15,
    sticky="ew"
)

ctk.CTkLabel(
    footer,
    text="Mariam Dia | CodeAlpha AI Internship",
    font=("Arial", 14)
).pack(
    side="left", padx=20, pady=10
)

ctk.CTkButton(
    footer,
    text="About Developer",
    command=lambda: show_about(app)
).pack(
    side="right", padx=15, pady=10
)


# 16. Finish Analysis
def finish_analysis():

    global worker
    global pending_status, pending_error

    value = pending_status or "Finished"
    error = pending_error

    worker = None

    pending_status = None
    pending_error = None

    status_label.configure(
        text=f"Status: {value}"
    )

    set_controls(False)

    if value == "Stopped":

        clear_preview("Analysis Stopped")

    elif value == "Error":

        clear_preview("Unable to analyze source")

    if error:

        messagebox.showerror(
            "Application Error",
            error,
            parent=app
        )


# 17. Update Video and Statistics
def update_display():

    global pending_status, pending_error

    if closing:
        return

    try:

        frame, counts = frame_queue.get_nowait()

        if not stop_event.is_set():

            image = Image.fromarray(frame)

            width = max(
                1,
                preview_holder.winfo_width() - 4
            )

            height = max(
                1,
                preview_holder.winfo_height() - 4
            )

            scale = min(
                width / image.width,
                height / image.height
            )

            size = (
                max(1, int(image.width * scale)),
                max(1, int(image.height * scale))
            )

            image = image.resize(
                size,
                Image.Resampling.BILINEAR
            )

            display_image = ImageTk.PhotoImage(
                image,
                master=app
            )

            preview.configure(
                image=display_image,
                text=""
            )

            preview.image = display_image

            total_label.configure(
                text=str(sum(counts.values()))
            )

            classes_label.configure(
                text=f"Classes: {len(counts)}"
            )

            count_text = "\n".join(
                f"{name.title()}: {count}"
                for name, count
                in sorted(counts.items())
            )

            counts_label.configure(
                text=count_text
                or "No objects detected"
            )

    except Empty:
        pass

    while True:

        try:

            event, value = (
                event_queue.get_nowait()
            )

        except Empty:
            break

        if event == "status":

            if not stop_event.is_set():

                status_label.configure(
                    text=f"Status: {value}"
                )

        elif event == "error":

            pending_error = value

        elif event == "done":

            pending_status = value

    # Wait for the previous worker to finish
    if worker is not None:

        if not worker.is_alive():

            finish_analysis()

    app.after(30, update_display)


# 18. Safely Close Application
def wait_for_worker():

    if worker is not None and worker.is_alive():

        app.after(50, wait_for_worker)

    else:

        app.destroy()


def close_application():

    global closing

    if closing:
        return

    closing = True

    stop_event.set()

    status_label.configure(
        text="Status: Closing..."
    )

    start_button.configure(state="disabled")
    stop_button.configure(state="disabled")
    webcam_button.configure(state="disabled")
    upload_button.configure(state="disabled")

    wait_for_worker()


app.protocol(
    "WM_DELETE_WINDOW",
    close_application
)


# 19. Run Application
update_display()

app.mainloop()