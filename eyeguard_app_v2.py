import os, time, pickle, threading, cv2, face_recognition
import customtkinter as ctk
from tkinter import messagebox

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SAVE_DIR = "eye_logs"
ENCODINGS_FILE = "face_data.pkl"
TOLERANCE = 0.5
os.makedirs(SAVE_DIR, exist_ok=True)


def load_profiles():
    """Load all profiles. Migrates old single-profile format automatically."""
    if not os.path.exists(ENCODINGS_FILE):
        return {}
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    # Migrate old format: {"name": "X", "encodings": [...]}
    if isinstance(data, dict) and "name" in data and "encodings" in data:
        migrated = {data["name"]: data["encodings"]}
        save_profiles(migrated)
        return migrated
    return data  # already new format: {name: [encodings]}


def save_profiles(profiles):
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(profiles, f)


class EyeGuardApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("EyeGuard")
        self.geometry("420x580")
        self.resizable(False, False)

        self.interval_min = ctk.IntVar(value=18)
        self.running = False
        self.next_check_time = None
        self.tracker_thread = None

        self.profiles = load_profiles()           # {name: [encodings]}
        self.active_profile = ctk.StringVar()     # currently selected name

        if self.profiles:
            self.active_profile.set(list(self.profiles.keys())[0])

        self._build_ui()
        self._update_countdown()

    # ── UI ─────────────────────────────────────────────
    def _build_ui(self):
        ctk.CTkLabel(self, text="👁️  EyeGuard",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(pady=(20, 4))

        self.status_label = ctk.CTkLabel(self, text="⏸ Stopped",
                                          font=ctk.CTkFont(size=13),
                                          text_color="gray")
        self.status_label.pack()

        self.countdown_label = ctk.CTkLabel(self, text="Next check: —",
                                             font=ctk.CTkFont(size=12),
                                             text_color="gray")
        self.countdown_label.pack(pady=(0, 8))

        # ── Profile section ───────────────────────────
        profile_frame = ctk.CTkFrame(self)
        profile_frame.pack(padx=20, fill="x", pady=(0, 8))

        ctk.CTkLabel(profile_frame, text="Active Profile",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(8, 2))

        dropdown_row = ctk.CTkFrame(profile_frame, fg_color="transparent")
        dropdown_row.pack(padx=12, pady=(0, 8), fill="x")

        self.profile_dropdown = ctk.CTkOptionMenu(
            dropdown_row,
            variable=self.active_profile,
            values=self._profile_names(),
            command=self._on_profile_change,
            width=200
        )
        self.profile_dropdown.pack(side="left")

        ctk.CTkButton(dropdown_row, text="🗑 Delete",
                      width=80, fg_color="#7f1d1d", hover_color="#991b1b",
                      command=self._delete_profile).pack(side="left", padx=(8, 0))

        self.profile_info = ctk.CTkLabel(profile_frame,
                                          text=self._profile_info_text(),
                                          font=ctk.CTkFont(size=11),
                                          text_color="gray")
        self.profile_info.pack(anchor="w", padx=12, pady=(0, 8))

        # ── Enroll new face ───────────────────────────
        enroll_frame = ctk.CTkFrame(self)
        enroll_frame.pack(padx=20, fill="x", pady=(0, 8))

        ctk.CTkLabel(enroll_frame, text="Enroll New Face",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(8, 4))

        enroll_row = ctk.CTkFrame(enroll_frame, fg_color="transparent")
        enroll_row.pack(padx=12, pady=(0, 10), fill="x")

        self.name_entry = ctk.CTkEntry(enroll_row, placeholder_text="Enter name...", width=180)
        self.name_entry.pack(side="left")

        ctk.CTkButton(enroll_row, text="📷 Enroll",
                      width=100, fg_color="#2d6a4f", hover_color="#1b4332",
                      command=self._enroll_face).pack(side="left", padx=(8, 0))

        # ── Interval ──────────────────────────────────
        interval_frame = ctk.CTkFrame(self)
        interval_frame.pack(padx=20, fill="x", pady=(0, 8))

        ctk.CTkLabel(interval_frame, text="Check Interval",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(8, 2))

        self.slider_label = ctk.CTkLabel(interval_frame,
                                          text=f"{self.interval_min.get()} minutes")
        self.slider_label.pack()

        ctk.CTkSlider(interval_frame, from_=5, to=60, number_of_steps=55,
                      variable=self.interval_min,
                      command=self._on_slider).pack(padx=16, pady=(0, 10), fill="x")

        # ── Start/Stop ────────────────────────────────
        self.start_btn = ctk.CTkButton(self, text="▶ Start",
                                        width=200, height=38,
                                        font=ctk.CTkFont(size=14, weight="bold"),
                                        command=self._toggle)
        self.start_btn.pack(pady=8)

        # ── Log ───────────────────────────────────────
        ctk.CTkLabel(self, text="Recent Activity",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=(4, 2))
        self.log_box = ctk.CTkTextbox(self, height=130, font=ctk.CTkFont(size=11),
                                       state="disabled")
        self.log_box.pack(padx=20, fill="x", pady=(0, 12))

    # ── Helpers ────────────────────────────────────────
    def _profile_names(self):
        return list(self.profiles.keys()) if self.profiles else ["(none)"]

    def _profile_info_text(self):
        name = self.active_profile.get()
        if name and name in self.profiles:
            count = len(self.profiles[name])
            return f"{count} samples enrolled"
        return "No profile selected"

    def _on_profile_change(self, name):
        self.profile_info.configure(text=self._profile_info_text())

    def _on_slider(self, val):
        self.slider_label.configure(text=f"{int(val)} minutes")

    def _refresh_dropdown(self):
        names = self._profile_names()
        self.profile_dropdown.configure(values=names)
        if names and names[0] != "(none)":
            self.active_profile.set(names[0])
        self.profile_info.configure(text=self._profile_info_text())

    # ── Delete profile ────────────────────────────────
    def _delete_profile(self):
        name = self.active_profile.get()
        if name not in self.profiles:
            return
        if messagebox.askyesno("Delete Profile", f"Delete profile '{name}'?"):
            del self.profiles[name]
            save_profiles(self.profiles)
            self._refresh_dropdown()
            self._log(f"🗑 Deleted profile: {name}")

    # ── Enroll ────────────────────────────────────────
    def _enroll_face(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Name Required", "Enter a name before enrolling.")
            return
        if name in self.profiles:
            if not messagebox.askyesno("Overwrite?", f"Profile '{name}' exists. Re-enroll?"):
                return
        self._log(f"Enrolling '{name}' — sit still, capturing 15 frames...")
        threading.Thread(target=self._run_enrollment, args=(name,), daemon=True).start()

    def _run_enrollment(self, name):
        cap = cv2.VideoCapture(0)
        encodings, captured = [], 0

        while captured < 15:
            ret, frame = cap.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb)
            encs = face_recognition.face_encodings(rgb, boxes)
            if encs:
                encodings.append(encs[0])
                captured += 1
                self._log(f"  Captured {captured}/15...")
                time.sleep(0.3)

        cap.release()

        if encodings:
            self.profiles[name] = encodings
            save_profiles(self.profiles)
            self.active_profile.set(name)
            self._refresh_dropdown()
            self._log(f"✅ Enrolled '{name}' with 15 samples!")
            self.name_entry.delete(0, "end")
        else:
            self._log("❌ No face detected. Try better lighting.")

    # ── Start / Stop ──────────────────────────────────
    def _toggle(self):
        if not self.running:
            name = self.active_profile.get()
            if name not in self.profiles:
                messagebox.showwarning("No Profile", "Enroll a face first.")
                return
            self.running = True
            self.start_btn.configure(text="⏹ Stop", fg_color="#c0392b",
                                     hover_color="#922b21")
            self.status_label.configure(text="● Running", text_color="#2ecc71")
            self.next_check_time = time.time() + self.interval_min.get() * 60
            self.tracker_thread = threading.Thread(target=self._tracker_loop, daemon=True)
            self.tracker_thread.start()
            self._log(f"Tracker started — watching for '{name}'.")
        else:
            self.running = False
            self.start_btn.configure(text="▶ Start", fg_color=("#3B8ED0", "#1F6AA5"),
                                     hover_color=("#36719F", "#144870"))
            self.status_label.configure(text="⏸ Stopped", text_color="gray")
            self.next_check_time = None
            self._log("Tracker stopped.")

    # ── Tracker loop ──────────────────────────────────
    def _tracker_loop(self):
        while self.running:
            sleep_secs = self.interval_min.get() * 60
            self.next_check_time = time.time() + sleep_secs
            time.sleep(sleep_secs)
            if not self.running:
                break

            self._log("Interval hit — checking camera...")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                self._log("⚠️ Camera unavailable.")
                continue

            time.sleep(0.5)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                self._log("⚠️ Frame grab failed.")
                continue

            ts = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(os.path.join(SAVE_DIR, f"snap_{ts}.jpg"), frame)

            if self._is_known(frame):
                name = self.active_profile.get()
                self._log(f"✅ {name} detected → popup shown")
                threading.Thread(target=self._show_popup, daemon=True).start()
            else:
                self._log("👻 Not recognized → skipped")

    # ── Face check ────────────────────────────────────
    def _is_known(self, frame):
        name = self.active_profile.get()
        if name not in self.profiles:
            return False
        known = self.profiles[name]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, boxes)
        for enc in encs:
            if any(face_recognition.compare_faces(known, enc, tolerance=TOLERANCE)):
                return True
        return False

    # ── Popup ─────────────────────────────────────────
    def _show_popup(self):
        popup = ctk.CTkToplevel(self)
        popup.title("Eye Break")
        popup.geometry("300x160")
        popup.attributes("-topmost", True)
        popup.resizable(False, False)

        ctk.CTkLabel(popup, text="👁️  Eye Break Time!",
                     font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(18, 6))
        ctk.CTkLabel(popup, text="Look 20 feet away for 20 seconds.",
                     font=ctk.CTkFont(size=12)).pack()

        btn_row = ctk.CTkFrame(popup, fg_color="transparent")
        btn_row.pack(pady=14)

        ctk.CTkButton(btn_row, text="✓ Done", width=100,
                      command=lambda: self._on_done(popup)).grid(row=0, column=0, padx=8)
        ctk.CTkButton(btn_row, text="Snooze 5m", width=100,
                      fg_color="gray", hover_color="#555",
                      command=lambda: self._on_snooze(popup)).grid(row=0, column=1, padx=8)

        popup.after(30000, lambda: popup.destroy() if popup.winfo_exists() else None)

    def _on_done(self, popup):
        self._log("✅ User acknowledged eye break.")
        popup.destroy()

    def _on_snooze(self, popup):
        # Push next check 5 mins from now
        self.next_check_time = time.time() + 5 * 60
        self._log("💤 Snoozed — next check in 5 mins.")
        popup.destroy()

    # ── Countdown ─────────────────────────────────────
    def _update_countdown(self):
        if self.next_check_time and self.running:
            remaining = int(self.next_check_time - time.time())
            if remaining > 0:
                m, s = divmod(remaining, 60)
                self.countdown_label.configure(text=f"Next check in: {m:02d}:{s:02d}")
            else:
                self.countdown_label.configure(text="Checking now...")
        else:
            self.countdown_label.configure(text="Next check: —")
        self.after(1000, self._update_countdown)

    # ── Log ───────────────────────────────────────────
    def _log(self, msg):
        ts = time.strftime("%H:%M")
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"{ts}  {msg}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")


if __name__ == "__main__":
    app = EyeGuardApp()
    app.mainloop()
