"""Large before/after preview window.

The window is intentionally a thin Tk view over the same preview worker used by
the sidebar. It requests full-frame images at an explicit zoom, so panning and
zooming never load a second resize implementation into the GUI process.
"""

from __future__ import annotations

import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from .preview import PreviewClient, preview_summary
from .ui_view import PillButton

ZOOM_STEPS = (0.05, 0.1, 0.2, 0.25, 0.33, 0.5, 0.67, 0.75,
              1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


class LargePreviewWindow:
    """Resizable two-pane preview with fit/100%/zoom and scrollbars."""

    def __init__(self, app, project_dir: Path) -> None:
        self.app = app
        self.project_dir = Path(project_dir)
        self.win = tk.Toplevel(app)
        self.win.title("Превью до/после — крупный просмотр")
        self.win.geometry("1280x860")
        self.win.minsize(900, 600)
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        self._temp = tempfile.TemporaryDirectory(prefix="batchresize-large-preview-")
        self._client = PreviewClient(
            Path(app.worker), self.project_dir, Path(self._temp.name),
            app._events, name="preview-large")
        self._request_id = 0
        self._after = None
        self._draw_after = None
        self._last_box = None
        self._paused = False
        self._closed = False
        self._zoom = None
        self._center = [0.5, 0.5]
        self._pan_start = None
        self._images: dict[str, tk.PhotoImage] = {}
        self._data = None
        self._canvases: dict[str, tk.Canvas] = {}
        self.zoom_var = tk.StringVar(master=self.win, value="Вписать")
        self.status_var = tk.StringVar(master=self.win, value="Загрузка…")
        self.info_var = tk.StringVar(master=self.win, value="")

        self._build()
        self.schedule(immediate=True)

    # -- layout -------------------------------------------------------------
    def _build(self) -> None:
        toolbar = ttk.Frame(self.win, padding=(10, 8))
        toolbar.pack(fill="x")
        self._pill_buttons = []

        def add_button(text, command, width=None, padx=0):
            kwargs = {"text": text, "command": command}
            if width is not None:
                kwargs["width"] = width
            btn = PillButton(toolbar, **kwargs)
            btn.pack(side="left", padx=padx)
            self._pill_buttons.append(btn)

        add_button("−", lambda: self.zoom_by(-1), width=3)
        ttk.Label(toolbar, textvariable=self.zoom_var, width=10,
                  anchor="center").pack(side="left", padx=4)
        add_button("+", lambda: self.zoom_by(1), width=3)
        add_button("Вписать", self.fit, padx=(12, 0))
        add_button("100%", self.actual, padx=(6, 0))
        ttk.Label(toolbar, text="Колесо — зум · внутри рамки — панорама · разделитель между рамками — перетаскивание мышью",
                  style="Muted.TLabel").pack(side="left", padx=(18, 0))
        ttk.Label(toolbar, textvariable=self.status_var,
                  style="Muted.TLabel").pack(side="right")
        ttk.Label(self.win, textvariable=self.info_var, style="Muted.TLabel",
                  justify="left", padding=(12, 0, 12, 6)).pack(fill="x")

        body = ttk.Frame(self.win, padding=(8, 0, 8, 8))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        self.panes = tk.PanedWindow(
            body, orient="horizontal", sashwidth=10, sashpad=0,
            sashrelief="flat", bd=0, bg="#CBD5E3", opaque=False)
        self.panes.grid(row=0, column=0, sticky="nsew")

        for column, (key, title) in enumerate(
                (("original", "Оригинал"), ("result", "Результат"))):
            pane = ttk.Frame(self.panes)
            self.panes.add(pane, minsize=200, stretch="always")
            pane.columnconfigure(0, weight=1)
            pane.rowconfigure(1, weight=1)
            ttk.Label(pane, text=title, style="Eyebrow.TLabel").grid(
                row=0, column=0, sticky="w", pady=(0, 4))

            canvas = tk.Canvas(pane, background="#101827",
                               highlightthickness=1,
                               highlightbackground="#26324A", bd=0)
            vbar = ttk.Scrollbar(pane, orient="vertical",
                                 command=canvas.yview)
            hbar = ttk.Scrollbar(pane, orient="horizontal",
                                 command=canvas.xview)
            canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
            canvas.grid(row=1, column=0, sticky="nsew")
            vbar.grid(row=1, column=1, sticky="ns")
            hbar.grid(row=2, column=0, sticky="ew")
            canvas.bind("<Configure>", self._on_configure)
            canvas.bind("<ButtonPress-1>",
                        lambda event, k=key: self._pan_start_event(k, event))
            canvas.bind("<B1-Motion>", self._pan_move_event)
            canvas.bind("<ButtonRelease-1>", self._pan_end_event)
            canvas.bind("<MouseWheel>", self._on_wheel)
            canvas.bind("<Button-4>", lambda _event: self.zoom_by(1))
            canvas.bind("<Button-5>", lambda _event: self.zoom_by(-1))
            self._canvases[key] = canvas

    def apply_palette(self, p: dict) -> None:
        """Match the window and splitters to the application's color theme."""
        if self._closed:
            return
        try:
            self.win._root()._ui_palette = p
        except tk.TclError:
            pass
        self.win.configure(background=p['bg'])
        self.panes.configure(bg=p['sash_bg'])
        for btn in self._pill_buttons:
            try:
                btn.apply_palette()
            except tk.TclError:
                pass
        for canvas in self._canvases.values():
            canvas.configure(background=p['preview_bg'], highlightbackground=p['preview_border'])
        self._draw_all()

    # -- zoom state ---------------------------------------------------------
    def _current_zoom(self) -> float:
        if self._zoom is not None:
            return self._zoom
        data = self._data or {}
        width = int(((data.get("original") or {}).get("w")) or 0)
        source_w = int(data.get("source_w") or 0)
        if width and source_w:
            return width / float(source_w)
        return 0.25

    def _zoom_label(self) -> None:
        if self._zoom is None:
            self.zoom_var.set("Вписать")
        else:
            self.zoom_var.set(f"{round(self._zoom * 100)}%")

    def zoom_by(self, direction: int) -> None:
        current = self._current_zoom()
        if direction > 0:
            target = next((z for z in ZOOM_STEPS if z > current + 1e-6), None)
        else:
            target = next((z for z in reversed(ZOOM_STEPS)
                           if z < current - 1e-6), None)
        if target is None:
            return
        self._zoom = target
        self._zoom_label()
        self.status_var.set("Обновление…")
        self._schedule_request(160)

    def fit(self) -> None:
        self._zoom = None
        self._center = [0.5, 0.5]
        self._zoom_label()
        self.status_var.set("Обновление…")
        self._schedule_request(10)

    def actual(self) -> None:
        self._zoom = 1.0
        self._zoom_label()
        self.status_var.set("Обновление…")
        self._schedule_request(40)

    def _on_wheel(self, event) -> str:
        if getattr(event, "delta", 0):
            self.zoom_by(1 if event.delta > 0 else -1)
        return "break"

    # -- data flow ----------------------------------------------------------
    def schedule(self, immediate: bool = False) -> None:
        if self._closed or self._paused:
            return
        self._cancel_after()
        source = self.app.preview_source_var.get().strip()
        if not source or not Path(source).expanduser().is_file():
            self.status_var.set("Файл превью не выбран")
            self._clear_images()
            return
        self._request_id = -1
        self._after = self.win.after(10 if immediate else 420, self._request)

    def _schedule_request(self, delay: int) -> None:
        if self._closed or self._paused:
            return
        self._cancel_after()
        self._request_id = -1
        self._after = self.win.after(max(1, int(delay)), self._request)

    def _cancel_after(self) -> None:
        if self._after is not None:
            try:
                self.win.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None

    def _box(self) -> tuple[int, int]:
        widths = [c.winfo_width() for c in self._canvases.values()]
        heights = [c.winfo_height() for c in self._canvases.values()]
        width = max([80, *widths])
        height = max([80, *heights])
        if width < 120 or height < 120:
            return 560, 680
        return width, height

    def _request(self) -> None:
        self._after = None
        if self._closed or self._paused:
            return
        if self.app._is_running() or getattr(self.app, "_preview_suspended", False):
            return
        source = Path(self.app.preview_source_var.get().strip()).expanduser()
        if not source.is_file():
            self.status_var.set("Файл превью не найден")
            self._clear_images()
            return
        try:
            params = self.app._preview_params()
        except (ValueError, KeyError) as exc:
            self.status_var.set(f"Проверьте параметры: {exc}")
            return
        width, height = self._box()
        payload = {
            "source": str(source),
            "view": "fit" if self._zoom is None else "viewport",
            "box_w": width,
            "box_h": height,
            "params": params,
        }
        if self._zoom is not None:
            payload["zoom"] = self._zoom
            payload["center_x"] = self._center[0]
            payload["center_y"] = self._center[1]
        self._request_id = self._client.request(payload)
        self.status_var.set("Обновление…")

    def handle_event(self, payload: dict) -> None:
        kind = payload.get("kind")
        if kind == "log":
            self.app._log_line(f"large preview: {payload.get('text', '')}")
            return
        if kind == "dead":
            self.status_var.set(str(payload.get("error", "Превью недоступно")))
            return
        if kind == "invalidated":
            return
        if payload.get("id") != self._request_id:
            return
        if not payload.get("ok"):
            error = str(payload.get("error", "неизвестная ошибка"))
            self.status_var.set(f"Ошибка превью: {error}")
            self.app._log_line(f"large preview: {error}")
            return
        images: dict[str, tk.PhotoImage] = {}
        for key in ("original", "result"):
            path = (payload.get(key) or {}).get("path")
            if not path:
                self.status_var.set("Превью не содержит изображения")
                return
            try:
                images[key] = tk.PhotoImage(master=self.win, file=path)
            except tk.TclError:
                self.status_var.set("Не удалось загрузить изображение превью")
                return
        self._images = images
        self._data = payload
        if payload.get("view") == "fit":
            self._zoom = None
        self._zoom_label()
        short, detail = preview_summary(payload)
        self.info_var.set(short + (f"\n{detail}" if detail else ""))
        self.status_var.set("Готово" + (" · приближённо"
                                       if payload.get("approximate") else ""))
        self._draw_all()

    # -- painting -----------------------------------------------------------
    def _clear_images(self) -> None:
        self._images = {}
        self._data = None
        self.info_var.set("")
        self._draw_all()

    def _draw_all(self) -> None:
        for key in ("original", "result"):
            self._draw_pane(key)

    def _draw_pane(self, key: str) -> None:
        canvas = self._canvases[key]
        canvas.delete("all")
        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)
        image = self._images.get(key)
        if image is None:
            canvas.configure(scrollregion=(0, 0, width, height))
            canvas.create_text(width / 2, height / 2,
                               text="Нет изображения", fill="#93A4C3",
                               font=("Segoe UI", 10))
            return
        iw, ih = image.width(), image.height()
        x = max(0, (width - iw) // 2)
        y = max(0, (height - ih) // 2)
        canvas.create_image(x, y, image=image, anchor="nw")
        canvas.configure(scrollregion=(0, 0, max(width, iw), max(height, ih)))
        if iw > width:
            canvas.xview_moveto(max(0.0, (iw - width) / 2.0 / iw))
        else:
            canvas.xview_moveto(0.0)
        if ih > height:
            canvas.yview_moveto(max(0.0, (ih - height) / 2.0 / ih))
        else:
            canvas.yview_moveto(0.0)

    def _pan_start_event(self, _key: str, event) -> None:
        if self._zoom is None or self._data is None:
            return
        self._pan_start = (_key, event.x, event.y, self._center[0], self._center[1])
        try:
            event.widget.configure(cursor="fleur")
        except tk.TclError:
            pass

    def _pan_move_event(self, event) -> None:
        if self._pan_start is None or self._zoom is None:
            return
        data = self._data or {}
        pane, start_x, start_y, center_x, center_y = self._pan_start
        if pane == "result":
            source_w = max(1, int(data.get("result_w") or 1))
            source_h = max(1, int(data.get("result_h") or 1))
        else:
            source_w = max(1, int(data.get("source_w") or 1))
            source_h = max(1, int(data.get("source_h") or 1))
        dx = event.x - start_x
        dy = event.y - start_y
        self._center[0] = min(1.0, max(0.0, center_x - dx / (self._zoom * source_w)))
        self._center[1] = min(1.0, max(0.0, center_y - dy / (self._zoom * source_h)))
        self.status_var.set("Перемещение…")
        self._schedule_request(50)

    def _pan_end_event(self, event) -> None:
        if self._pan_start is None:
            return
        self._pan_start = None
        try:
            event.widget.configure(cursor="")
        except tk.TclError:
            pass
        if self._zoom is not None:
            self._schedule_request(1)

    def _on_configure(self, _event=None) -> None:
        # Coalesce geometry events; avoid spawning a worker render on every event.
        if self._closed or self._draw_after is not None:
            return
        self._draw_after = self.win.after_idle(self._on_configure_idle)

    def _on_configure_idle(self) -> None:
        self._draw_after = None
        if self._closed:
            return
        box = self._box()
        prev = self._last_box
        self._last_box = box
        if self._data is not None:
            self._draw_all()
            if prev is not None and self._after is None and (
                    abs(box[0] - prev[0]) > 12 or abs(box[1] - prev[1]) > 12):
                self.schedule()

    # -- lifecycle ----------------------------------------------------------
    def show(self) -> None:
        if self._closed:
            return
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()
        self.schedule()

    def pause(self) -> None:
        if self._closed:
            return
        self._paused = True
        self._cancel_after()
        self._client.cancel()
        self.status_var.set("Превью приостановлено во время обработки")

    def resume(self) -> None:
        if self._closed:
            return
        self._paused = False
        self.schedule()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel_after()
        if self._draw_after is not None:
            try:
                self.win.after_cancel(self._draw_after)
            except tk.TclError:
                pass
            self._draw_after = None
        self._client.close()
        try:
            self._temp.cleanup()
        except (OSError, PermissionError):
            pass
        if getattr(self.app, "_large_preview", None) is self:
            self.app._large_preview = None
        try:
            self.win.destroy()
        except tk.TclError:
            pass
