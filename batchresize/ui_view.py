"""Adaptive desktop view. Generated Designer components have no controller logic.

Tk/ttk only: no Pillow, NumPy, CUDA, Figma token, or network at GUI import time.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from tkinter import font as tkfont
from .ui_generated import DesignerBrand
from .source_quality import QUALITY_SOURCE

BG = '#F4F6FA'
INK = '#17243B'
MUTED = '#596981'
BLUE = '#2361D1'
BORDER = '#DFE5EF'
SIDE = '#142035'

PALETTE_LABELS = {'light': 'Светлая', 'dark': 'Тёмная', 'neon': 'Neon Green'}

PALETTES = {
    'light': {
        'bg': '#F4F6FA', 'card_bg': '#FFFFFF', 'entry_bg': '#FFFFFF',
        'ink': '#17243B', 'muted': '#596981',
        'accent': '#2361D1', 'accent_text': '#FFFFFF', 'accent_hover': '#194FAF', 'accent_pressed': '#174BBA',
        'accent_glow': '#A1C1FF', 'border': '#DFE5EF',
        'button_bg': '#F4F7FC', 'button_hover': '#E9F0FC', 'button_pressed': '#DFE8F7',
        'disabled_bg': '#F3F5F8', 'disabled_fg': '#748097', 'disabled_accent': '#6B84AE',
        'info_bg': '#EEF4FF', 'info_text': '#335687', 'info_title': '#234A87',
        'side_bg': '#142035', 'side_fg': '#B7C4DB', 'side_muted': '#AAB7CF',
        'side_active_bg': '#263B5E', 'side_active_fg': '#FFFFFF', 'side_active_border': '#8FBAFF',
        'sash_bg': '#D5DDEA', 'root_sash_bg': '#C9D4E5',
        'preview_bg': '#101827', 'preview_border': '#26324A',
        'log_bg': '#17243B', 'log_fg': '#E0E8F7', 'log_select': '#365889',
        'hint_info': '#2563EB', 'hint_warn': '#D97706', 'hint_err': '#DC2626', 'hint_ok': '#047857',
        'scale_trough': '#E6ECF6', 'progress_trough': '#E9EDF5', 'check_border': '#7B8DA7',
        'drop_bg': '#F5F8FF', 'drop_border': '#8AB0EB', 'drop_active': '#2F6EE5',
        'drop_title': '#234A87', 'drop_muted': '#4B6A9B',
        'list_bg': '#FFFFFF', 'list_fg': '#1E293B', 'list_select_bg': '#DBEAFE',
        'list_select_fg': '#1E3A8A', 'list_border': '#CBD9F0',
    },
    'dark': {
        'bg': '#0E1420', 'card_bg': '#172030', 'entry_bg': '#101723',
        'ink': '#E8EEF8', 'muted': '#9AA8C2',
        'accent': '#4C8DFF', 'accent_text': '#FFFFFF', 'accent_hover': '#2563EB', 'accent_pressed': '#1D4ED8',
        'accent_glow': '#4C8DFF', 'border': '#28344B',
        'button_bg': '#202B3D', 'button_hover': '#2A384F', 'button_pressed': '#334563',
        'disabled_bg': '#1A2332', 'disabled_fg': '#5D6B84', 'disabled_accent': '#3E547C',
        'info_bg': '#16263F', 'info_text': '#A8C6FA', 'info_title': '#7FB0FF',
        'side_bg': '#0A0F19', 'side_fg': '#B0BDD3', 'side_muted': '#7E8DA6',
        'side_active_bg': '#1D3156', 'side_active_fg': '#FFFFFF', 'side_active_border': '#4C8DFF',
        'sash_bg': '#33425B', 'root_sash_bg': '#28344B',
        'preview_bg': '#0B111C', 'preview_border': '#2B3A55',
        'log_bg': '#0B111C', 'log_fg': '#DCE6F7', 'log_select': '#2E4E86',
        'hint_info': '#6EA8FF', 'hint_warn': '#FBBF24', 'hint_err': '#F87171', 'hint_ok': '#34D399',
        'scale_trough': '#28344B', 'progress_trough': '#28344B', 'check_border': '#4C5B75',
        'drop_bg': '#111C2E', 'drop_border': '#35558A', 'drop_active': '#4C8DFF',
        'drop_title': '#A8C6FA', 'drop_muted': '#8FA3C4',
        'list_bg': '#101723', 'list_fg': '#E8EEF8', 'list_select_bg': '#1D3156',
        'list_select_fg': '#FFFFFF', 'list_border': '#28344B',
    },
    'neon': {
        'bg': '#070D09', 'card_bg': '#0F1812', 'entry_bg': '#09120C',
        'ink': '#E6FFF0', 'muted': '#8CCBA5',
        'accent': '#00FF66', 'accent_text': '#03140A', 'accent_hover': '#5CFF96', 'accent_pressed': '#00CC52',
        'accent_glow': '#00FF66', 'border': '#1D3B29',
        'button_bg': '#13241A', 'button_hover': '#1B3625', 'button_pressed': '#214730',
        'disabled_bg': '#101C14', 'disabled_fg': '#4A735B', 'disabled_accent': '#1E7A45',
        'info_bg': '#0E2A19', 'info_text': '#8FFFBF', 'info_title': '#39FF88',
        'side_bg': '#050A07', 'side_fg': '#8CF5B4', 'side_muted': '#6EC98F',
        'side_active_bg': '#123B24', 'side_active_fg': '#39FF88', 'side_active_border': '#00FF66',
        'sash_bg': '#1B4A2D', 'root_sash_bg': '#163B24',
        'preview_bg': '#060C08', 'preview_border': '#1E4D30',
        'log_bg': '#050B07', 'log_fg': '#B8FFD2', 'log_select': '#155E33',
        'hint_info': '#39FF88', 'hint_warn': '#D4FF4D', 'hint_err': '#FF5C7A', 'hint_ok': '#00FF66',
        'scale_trough': '#14331F', 'progress_trough': '#14331F', 'check_border': '#2E7A4B',
        'drop_bg': '#0A1A10', 'drop_border': '#1E5C35', 'drop_active': '#00FF66',
        'drop_title': '#39FF88', 'drop_muted': '#6EC98F',
        'list_bg': '#09120C', 'list_fg': '#E6FFF0', 'list_select_bg': '#123B24',
        'list_select_fg': '#39FF88', 'list_border': '#1E4D30',
    },
}

_THEME_STATE_FILE = Path(__file__).resolve().parents[1] / '.batchresize-ui.json'


def _load_ui_state() -> dict:
    try:
        data = json.loads(_THEME_STATE_FILE.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save_ui_state(**updates) -> None:
    data = _load_ui_state()
    data.update(updates)
    try:
        _THEME_STATE_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    except OSError:
        pass


def _load_theme_name() -> str:
    name = str(_load_ui_state().get('theme', 'light'))
    return name if name in PALETTES else 'light'


def _save_theme_name(name: str) -> None:
    _save_ui_state(theme=name)


_HEX_DIGITS = frozenset('0123456789abcdef')


def _norm_hex(widget, color: str) -> str:
    """Normalise a Tk color name to lowercase #rrggbb.

    Hex strings are parsed in pure Python: calling ``winfo_rgb`` for every
    widget option during a theme switch costs one Tcl round-trip each, which
    adds up to hundreds of slow calls.  Only named colors fall back to Tk.
    """
    try:
        text = str(color).strip()
    except (TypeError, ValueError):
        return ''
    if text.startswith('#'):
        digits = text[1:].lower()
        if len(digits) == 6 and all(c in _HEX_DIGITS for c in digits):
            return '#' + digits
        if len(digits) == 3 and all(c in _HEX_DIGITS for c in digits):
            return '#' + ''.join(c * 2 for c in digits)
    try:
        r, g, b = widget.winfo_rgb(color)
        return f'#{r >> 8:02x}{g >> 8:02x}{b >> 8:02x}'
    except (tk.TclError, ValueError, TypeError):
        return ''


def _paint_indicator(image, p: dict, selected: bool, disabled: bool) -> None:
    # Build the whole 27x20 bitmap and push it with a single ``image.put``:
    # every put() fires Tk_ImageChanged and makes all ttk widgets using the
    # image recompute their layout, so per-pixel/per-row puts are very costly.
    w, h = 27, 20
    bg = p['card_bg']
    rows = [[bg] * w for _ in range(h)]
    border = p['check_border']
    for y in range(1, 19):
        rows[y][1:19] = [border] * 18
    fill = p['accent'] if selected and not disabled else (p['disabled_bg'] if disabled else p['entry_bg'])
    for y in range(2, 18):
        rows[y][2:18] = [fill] * 16
    if selected:
        color = p['accent_text'] if not disabled else p['muted']
        for x, y in [(5,9),(6,10),(7,11),(8,12),(9,11),(10,10),(11,9),(12,8),(13,7),(14,6)]:
            for yy in (y, y + 1):
                rows[yy][x] = color
                rows[yy][x + 1] = color
    image.put(rows)


def _paint_knob(image, p: dict, disabled: bool) -> None:
    bg = p['card_bg']
    rows = [[bg] * 20 for _ in range(20)]
    color = p['accent'] if not disabled else p['disabled_fg']
    for y in range(20):
        dy2 = (y - 9.5) ** 2
        row = rows[y]
        for x in range(20):
            if (dy2 + (x - 9.5) ** 2) ** 0.5 < 9:
                row[x] = color
    image.put(rows)


def _repaint_state_images(app, p: dict) -> None:
    imgs = getattr(app, '_state_images', None)
    if not imgs or len(imgs) < 6:
        return
    sig = tuple(p[k] for k in ('card_bg', 'check_border', 'accent', 'disabled_bg',
                               'entry_bg', 'accent_text', 'muted', 'disabled_fg'))
    if getattr(app, '_state_images_sig', None) == sig:
        return
    app._state_images_sig = sig
    plain, checked, disabled, disabled_checked, ball, muted_ball = imgs[:6]
    _paint_indicator(plain, p, False, False)
    _paint_indicator(checked, p, True, False)
    _paint_indicator(disabled, p, False, True)
    _paint_indicator(disabled_checked, p, True, True)
    _paint_knob(ball, p, False)
    _paint_knob(muted_ball, p, True)


def _state_images(app, style, p: dict):
    imgs = [tk.PhotoImage(master=app, width=27, height=20) for _ in range(4)] + [
        tk.PhotoImage(master=app, width=20, height=20) for _ in range(2)]
    app._state_images = imgs
    _repaint_state_images(app, p)
    plain, checked, disabled, disabled_checked, ball, muted_ball = imgs
    style.element_create('Modern.Check.indicator','image',plain,
        ('disabled','selected',disabled_checked),('disabled',disabled),('selected',checked))
    style.layout('TCheckbutton',[('Checkbutton.padding',{'sticky':'nswe','children':[
        ('Modern.Check.indicator',{'side':'left','sticky':'w'}),
        ('Checkbutton.focus',{'side':'left','sticky':'w','children':[
            ('Checkbutton.label',{'sticky':'nswe'})]})]})])
    style.element_create('Modern.Scale.slider','image',ball,('disabled',muted_ball))
    style.layout('Horizontal.TScale',[('Horizontal.Scale.trough',{'sticky':'we','children':[
        ('Modern.Scale.slider',{'side':'left','sticky':''})]})])


# --- Pill buttons ---------------------------------------------------------
# ttk nine-slice image elements (``image`` + ``-border``) are pathologically
# slow on Windows Tk 8.6: one repaint of a single button costs ~35-70 ms
# (measured: 30 buttons -> ~2 s per window-resize step) because ttk redraws the
# slices through Tk_PhotoPutZoomedBlock.  Each pill is therefore drawn as a
# capsule on its own tiny Canvas (6 shapes + text): native C drawing, fast
# repaint, same geometry and colors as the previous nine-slice artwork.

def _pill_colors(p: dict, role: str, state: str):
    """(fill, outline, text) for a button role/state from the palette."""
    if role == 'primary':
        table = {
            'normal': (p['accent'], p['accent'], p['accent_text']),
            'active': (p['accent_hover'], p['accent_hover'], p['accent_text']),
            'pressed': (p['accent_pressed'], p['accent_pressed'], p['accent_text']),
            'disabled': (p['disabled_accent'], p['disabled_accent'], p['accent_text']),
        }
    elif role == 'nav':
        table = {
            'normal': (p['side_bg'], p['side_bg'], p['side_fg']),
            'active': (p['side_active_bg'], p['side_active_bg'], p['side_active_fg']),
            'pressed': (p['side_active_bg'], p['side_active_border'], p['side_active_fg']),
            'disabled': (p['side_bg'], p['side_bg'], p['side_muted']),
        }
    elif role == 'nav_active':
        table = {
            'normal': (p['side_active_bg'], p['side_active_bg'], p['side_active_fg']),
            'active': (p['side_active_bg'], p['side_active_border'], p['side_active_fg']),
            'pressed': (p['side_active_bg'], p['side_active_border'], p['side_active_fg']),
            'disabled': (p['side_bg'], p['side_bg'], p['side_muted']),
        }
    else:
        table = {
            'normal': (p['button_bg'], p['border'], p['ink']),
            'active': (p['button_hover'], p['accent'], p['ink']),
            'pressed': (p['button_pressed'], p['accent'], p['ink']),
            'disabled': (p['disabled_bg'], p['border'], p['disabled_fg']),
        }
    return table[state]


class PillButton(ttk.Frame):
    """ttk.Button-compatible capsule button drawn on a Canvas.

    Keeps the ttk.Button API used by the app and tests: ``invoke()``,
    ``state()``/``instate()``, ``configure(text=/style=/command=)``,
    ``cget('text'/'style')`` and the usual geometry managers.
    """

    _STYLE_SPECS = {
        # style -> (font key, pad_x, pad_y, corner token, colour role, text anchor)
        'TButton': ('f8', 20, 18, 'card_bg', 'base', 'center'),
        'Shell.TButton': ('f8', 20, 18, 'bg', 'base', 'center'),
        'Primary.TButton': ('f8', 26, 22, 'card_bg', 'primary', 'center'),
        'Theme.TButton': ('f8', 18, 16, 'bg', 'base', 'center'),
        'ThemeActive.TButton': ('f8', 18, 16, 'bg', 'primary', 'center'),
        'Nav.TButton': ('f9', 52, 30, 'side_bg', 'nav', 'w'),
        'NavActive.TButton': ('f9', 52, 30, 'side_bg', 'nav_active', 'w'),
    }
    _FONTS = {'f8': ('Segoe UI', 8, 'bold'), 'f9': ('Segoe UI', 9, 'bold')}

    def __init__(self, master, text='', style='TButton', command=None, **kw):
        cursor = kw.pop('cursor', 'hand2')
        takefocus = kw.pop('takefocus', True)
        width_chars = kw.pop('width', None)
        self._pill_text = text
        self._pill_style = style
        self._pill_command = command
        self._pill_width_chars = width_chars
        self._pill_hover = False
        self._pill_pressed = False
        self._pill_items = None
        self._canvas = None
        super().__init__(master, style='TFrame', cursor=cursor, takefocus=takefocus)
        root = self._root()
        buttons = getattr(root, '_pill_buttons', None)
        if buttons is None:
            buttons = root._pill_buttons = []
        buttons.append(self)
        palette = self._palette()
        spec = self._spec()
        self._canvas = tk.Canvas(self, highlightthickness=0, bd=0, bg=palette[spec[3]])
        self._canvas.pack(fill='both', expand=True)
        self._canvas.bind('<Configure>', self._redraw)
        for widget in (self, self._canvas):
            widget.bind('<Enter>', self._on_enter, add='+')
            widget.bind('<Leave>', self._on_leave, add='+')
            widget.bind('<ButtonPress-1>', self._on_press, add='+')
            widget.bind('<ButtonRelease-1>', self._on_release, add='+')
            widget.bind('<space>', self._on_key, add='+')
            widget.bind('<Return>', self._on_key, add='+')
        self.bind('<Destroy>', self._on_destroy, add='+')
        self._update_size()

    # -- internal -----------------------------------------------------------
    def _palette(self):
        return getattr(self._root(), '_ui_palette', PALETTES['light'])

    def _spec(self):
        return self._STYLE_SPECS.get(self._pill_style or 'TButton', self._STYLE_SPECS['TButton'])

    def _font(self, key):
        root = self._root()
        cache = getattr(root, '_pill_fonts', None)
        if cache is None:
            cache = root._pill_fonts = {}
        font = cache.get(key)
        if font is None:
            family, size, weight = self._FONTS[key]
            font = cache[key] = tkfont.Font(root=root, family=family, size=size, weight=weight)
        return font

    def _update_size(self):
        if self._canvas is None:
            return
        spec = self._spec()
        font = self._font(spec[0])
        text_w = font.measure(self._pill_text)
        if self._pill_width_chars:
            try:
                text_w = max(text_w, font.measure('0') * int(self._pill_width_chars))
            except (TypeError, ValueError):
                pass
        self._canvas.configure(width=text_w + spec[1], height=font.metrics('linespace') + spec[2])
        self._redraw()

    def _pill_state(self):
        try:
            flags = self.state()
        except tk.TclError:
            flags = ()
        if 'disabled' in flags:
            return 'disabled'
        if self._pill_pressed and self._pill_hover:
            return 'pressed'
        if self._pill_hover:
            return 'active'
        return 'normal'

    # -- painting -----------------------------------------------------------
    def _redraw(self, _event=None):
        canvas = self._canvas
        if canvas is None:
            return
        try:
            if not canvas.winfo_exists():
                return
        except tk.TclError:
            return
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w <= 1 or h <= 1:
            try:
                w = int(canvas.cget('width'))
                h = int(canvas.cget('height'))
            except (tk.TclError, ValueError):
                return
        if w <= 1 or h <= 1:
            return
        p = self._palette()
        spec = self._spec()
        corner = p[spec[3]]
        fill, outline, fg = _pill_colors(p, spec[4], self._pill_state())
        if canvas.cget('bg') != corner:
            canvas.configure(bg=corner)
        items = self._pill_items
        if items is None:
            items = {
                'ol': canvas.create_oval(0, 0, 0, 0, outline=''),
                'or': canvas.create_oval(0, 0, 0, 0, outline=''),
                'om': canvas.create_rectangle(0, 0, 0, 0, outline=''),
                'il': canvas.create_oval(0, 0, 0, 0, outline=''),
                'ir': canvas.create_oval(0, 0, 0, 0, outline=''),
                'im': canvas.create_rectangle(0, 0, 0, 0, outline=''),
                'text': canvas.create_text(0, 0, text=self._pill_text),
            }
            self._pill_items = items
        for key in ('ol', 'or', 'om'):
            canvas.itemconfigure(items[key], fill=outline, outline='')
        for key in ('il', 'ir', 'im'):
            canvas.itemconfigure(items[key], fill=fill, outline='')
        r = h / 2.0
        canvas.coords(items['ol'], 0, 0, h, h)
        canvas.coords(items['or'], w - h, 0, w, h)
        canvas.coords(items['om'], r, 0, w - r, h)
        ih = h - 2
        if ih >= 2:
            ir = ih / 2.0
            canvas.coords(items['il'], 1, 1, 1 + ih, h - 1)
            canvas.coords(items['ir'], w - 1 - ih, 1, w - 1, h - 1)
            canvas.coords(items['im'], 1 + ir, 1, w - 1 - ir, h - 1)
        else:
            for key in ('il', 'ir', 'im'):
                canvas.coords(items[key], 0, 0, 0, 0)
        txt = items['text']
        canvas.itemconfigure(txt, text=self._pill_text, fill=fg, font=self._font(spec[0]))
        if spec[5] == 'w':
            canvas.itemconfigure(txt, anchor='w')
            canvas.coords(txt, 22, h / 2.0)
        else:
            canvas.itemconfigure(txt, anchor='center')
            canvas.coords(txt, w / 2.0, h / 2.0)

    def apply_palette(self):
        self._redraw()

    # -- events -------------------------------------------------------------
    def _on_enter(self, _event=None):
        self._pill_hover = True
        self._redraw()

    def _on_leave(self, _event=None):
        self._pill_hover = False
        self._pill_pressed = False
        self._redraw()

    def _on_press(self, _event=None):
        if 'disabled' in self.state():
            return
        self._pill_pressed = True
        self._redraw()

    def _on_release(self, event=None):
        was = self._pill_pressed
        self._pill_pressed = False
        self._redraw()
        if was and event is not None and self._canvas is not None:
            w = self._canvas.winfo_width()
            h = self._canvas.winfo_height()
            if 0 <= event.x < w and 0 <= event.y < h:
                self.invoke()

    def _on_key(self, _event=None):
        self.invoke()
        return 'break'

    def _on_destroy(self, event):
        if event.widget is not self:
            return
        try:
            self._root()._pill_buttons.remove(self)
        except (AttributeError, ValueError, tk.TclError):
            pass

    # -- ttk.Button-compatible API -----------------------------------------
    def invoke(self):
        if 'disabled' in self.state():
            return ''
        if self._pill_command is not None:
            return self._pill_command()
        return ''

    def state(self, statespec=None):
        result = super().state(statespec)
        if statespec is not None:
            self._redraw()
        return result

    def configure(self, cnf=None, **kw):
        if isinstance(cnf, str):
            return self.cget(cnf)
        if cnf:
            kw = {**cnf, **kw}
            cnf = None
        changed = False
        if 'text' in kw:
            self._pill_text = kw.pop('text')
            changed = True
        if 'style' in kw:
            self._pill_style = kw.pop('style')
            changed = True
        if 'command' in kw:
            self._pill_command = kw.pop('command')
            changed = True
        kw.pop('state', None)
        result = None
        if kw or (cnf is None and not changed):
            result = super().configure(cnf, **kw)
        if changed:
            self._update_size()
        return result

    config = configure

    def cget(self, key):
        if key == 'text':
            return self._pill_text
        if key == 'style':
            return self._pill_style
        if key == 'command':
            return self._pill_command
        return super().cget(key)


def configure_style(app, palette: dict | None = None):
    p = palette or PALETTES['light']
    style = ttk.Style(app)
    # Re-selecting the already active theme makes Tk broadcast <<ThemeChanged>>
    # to every ttk widget, forcing a full layout/redraw pass on each switch.
    if style.theme_use() != 'clam':
        style.theme_use('clam')
    app.option_add('*TEntry.font', ('Segoe UI', 10))
    app.option_add('*TCombobox.font', ('Segoe UI', 10))
    app.option_add('*TCombobox*Listbox.font', ('Segoe UI', 10))
    style.configure('.', font=('Segoe UI', 10), background=p['card_bg'], foreground=p['ink'])
    style.configure('TFrame', background=p['card_bg'])
    style.configure('Shell.TFrame', background=p['bg'])
    style.configure('Card.TFrame', background=p['card_bg'])
    style.configure('TLabel', background=p['card_bg'], foreground=p['ink'])
    style.configure('Muted.TLabel', background=p['card_bg'], foreground=p['muted'])
    style.configure('Title.TLabel', font=('Segoe UI', 22, 'bold'), background=p['bg'], foreground=p['ink'])
    style.configure('Subtitle.TLabel', foreground=p['muted'], background=p['bg'])
    style.configure('Heading.TLabel', background=p['card_bg'], foreground=p['ink'], font=('Segoe UI', 14, 'bold'))
    style.configure('Eyebrow.TLabel', background=p['card_bg'], foreground=p['muted'], font=('Segoe UI', 9, 'bold'))
    style.configure('Metric.TLabel', background=p['card_bg'], foreground=p['ink'], font=('Segoe UI', 17, 'bold'))
    style.configure('TEntry', fieldbackground=p['entry_bg'], foreground=p['ink'], insertcolor=p['ink'],
                    bordercolor=p['border'], lightcolor=p['border'], darkcolor=p['border'], padding=(11, 10))
    style.map('TEntry', bordercolor=[('focus', p['accent'])],
              fieldbackground=[('disabled', p['disabled_bg'])], foreground=[('disabled', p['disabled_fg'])])
    style.configure('TCombobox', fieldbackground=p['entry_bg'], background=p['button_bg'], foreground=p['ink'],
                    bordercolor=p['border'], lightcolor=p['border'], darkcolor=p['border'],
                    arrowcolor=p['muted'], arrowsize=14, padding=(10, 9))
    style.map('TCombobox', fieldbackground=[('readonly', p['entry_bg']), ('disabled', p['disabled_bg'])],
              background=[('readonly', p['button_bg']), ('active', p['button_hover'])],
              arrowcolor=[('disabled', p['disabled_fg'])],
              foreground=[('readonly', p['ink']), ('disabled', p['disabled_fg'])])
    app.option_add('*TCombobox*Listbox.background', p['entry_bg'])
    app.option_add('*TCombobox*Listbox.foreground', p['ink'])
    app.option_add('*TCombobox*Listbox.selectBackground', p['accent'])
    app.option_add('*TCombobox*Listbox.selectForeground', p['accent_text'])
    # Buttons are ~25% smaller than the original layout and drawn as capsule pills.
    style.configure('TButton', font=('Segoe UI', 8, 'bold'), padding=(0, 0), width=0,
                    background=p['button_bg'], foreground=p['ink'], bordercolor=p['border'],
                    focusthickness=0, focuscolor=p['accent'])
    style.map('TButton', foreground=[('disabled', p['disabled_fg']), ('active', p['ink'])])
    style.configure('Shell.TButton', font=('Segoe UI', 8, 'bold'), padding=(0, 0), width=0,
                    background=p['button_bg'], foreground=p['ink'], bordercolor=p['border'],
                    focusthickness=0, focuscolor=p['accent'])
    style.map('Shell.TButton', foreground=[('disabled', p['disabled_fg']), ('active', p['ink'])])
    style.configure('Primary.TButton', background=p['accent'], foreground=p['accent_text'],
                    bordercolor=p['accent'], padding=(1, 0), font=('Segoe UI', 8, 'bold'),
                    width=0, focusthickness=0)
    style.map('Primary.TButton', foreground=[('disabled', p['accent_text']), ('active', p['accent_text'])])
    style.configure('Theme.TButton', font=('Segoe UI', 8, 'bold'), padding=(0, 0), width=0,
                    background=p['button_bg'], foreground=p['ink'])
    style.configure('ThemeActive.TButton', font=('Segoe UI', 8, 'bold'), padding=(0, 0), width=0,
                    background=p['accent'], foreground=p['accent_text'])
    style.configure('Nav.TButton', font=('Segoe UI', 9, 'bold'), padding=(10, 0), width=0,
                    background=p['side_bg'], foreground=p['side_fg'], focusthickness=0)
    style.map('Nav.TButton', foreground=[('active', p['side_active_fg']), ('disabled', p['side_muted'])])
    style.configure('NavActive.TButton', font=('Segoe UI', 9, 'bold'), padding=(10, 0), width=0,
                    background=p['side_active_bg'], foreground=p['side_active_fg'], focusthickness=0)
    style.map('NavActive.TButton', foreground=[('active', p['side_active_fg'])])
    style.configure('TCheckbutton', background=p['card_bg'], foreground=p['ink'], padding=(0, 5),
                    indicatorcolor=p['entry_bg'], indicatorbackground=p['card_bg'], indicatorsize=17, wraplength=360)
    style.map('TCheckbutton', background=[('active', p['card_bg'])], foreground=[('disabled', p['disabled_fg'])])
    style.configure('TRadiobutton', background=p['card_bg'], foreground=p['ink'], padding=(0, 5), indicatorsize=17, wraplength=360)
    style.map('TRadiobutton', background=[('active', p['card_bg'])], foreground=[('disabled', p['disabled_fg'])])
    style.configure('TSeparator', background=p['border'])
    style.configure('Horizontal.TProgressbar', troughcolor=p['progress_trough'], background=p['accent'],
                    bordercolor=p['progress_trough'], lightcolor=p['accent'], darkcolor=p['accent'], thickness=7)
    style.configure('Horizontal.TScale', background=p['card_bg'], troughcolor=p['scale_trough'])
    if getattr(app, '_state_images', None):
        _repaint_state_images(app, p)
    else:
        _state_images(app, style, p)
    style.configure('Vertical.TScrollbar', background=p['sash_bg'], troughcolor=p['card_bg'],
                    bordercolor=p['card_bg'], arrowcolor=p['muted'], arrowsize=11)
    style.map('Vertical.TScrollbar', background=[('active', p['border'])])
    style.configure('Horizontal.TScrollbar', background=p['sash_bg'], troughcolor=p['card_bg'],
                    bordercolor=p['card_bg'], arrowcolor=p['muted'], arrowsize=11)


class ScrollPage(ttk.Frame):
    """Per-page vertical scrolling, including keyboard/trackpad-friendly bindings."""
    # Minimum interval between body re-layouts while the user drags a splitter
    # or the window border.  The trailing timer always applies the final width.
    _RELAYOUT_MS = 50

    def __init__(self, master):
        super().__init__(master, style='Card.TFrame')
        self.canvas = tk.Canvas(self, background='white', highlightthickness=0, bd=0)
        self.scroll = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.scroll.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.body = ttk.Frame(self.canvas, padding=(24,22,18,24))
        self.window_id = self.canvas.create_window(0,0,window=self.body,anchor='nw')
        self.canvas.bind('<Configure>', self._resize)
        self.body.bind('<Configure>', self._on_body_configure)
        self.body.columnconfigure(0,weight=1)
        self._last_canvas_width = None
        self._applied_width = None
        self._width_after = None
        self._scroll_after = None
        self._force_next = False

    def _resize(self, event):
        if event.width == self._last_canvas_width:
            return
        self._last_canvas_width = event.width
        # First layout (and the first Configure after a page is shown) is applied
        # immediately so the page never flashes at a stale width.
        if self._force_next or self._applied_width is None:
            self._force_next = False
            if self._width_after is not None:
                try:
                    self.after_cancel(self._width_after)
                except tk.TclError:
                    pass
                self._width_after = None
            self._apply_width()
            return
        # Throttle (not debounce): relayout at most once per interval during a
        # drag so the content keeps following the splitter, and always apply
        # the final width because the timer reads the latest value.
        if self._width_after is None:
            self._width_after = self.after(self._RELAYOUT_MS, self._apply_width)

    def _apply_width(self):
        self._width_after = None
        width = self._last_canvas_width
        if width is None or width == self._applied_width:
            return
        self._applied_width = width
        try:
            self.canvas.itemconfigure(self.window_id, width=width)
        except tk.TclError:
            return
        self._on_body_configure()

    def sync_width(self):
        """Apply the current canvas width right away (used when a page is shown)."""
        if self._width_after is not None:
            try:
                self.after_cancel(self._width_after)
            except tk.TclError:
                pass
            self._width_after = None
        width = self.canvas.winfo_width()
        if width > 1:
            self._last_canvas_width = width
            self._apply_width()
        self._force_next = True

    def _on_body_configure(self, _event=None):
        # Coalesce bursts of geometry events into one scrollregion update per idle cycle.
        if self._scroll_after is not None:
            return
        self._scroll_after = self.after_idle(self._update_scrollregion)

    def _update_scrollregion(self):
        self._scroll_after = None
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox('all'))
        except tk.TclError:
            pass


class ModernView:
    PAGES = [('Папки', 'Источник и назначение'), ('Размер', 'Геометрия изображения'),
             ('JPEG', 'Качество и сохранение'), ('Движок', 'Ресурсы и надёжность'),
             ('Upscale', 'Нейросеть-апскейлер')]

    def __init__(self, app, sizing_modes, quality_choices, subsampling_choices, size_presets):
        self.app = app
        self.sizing_modes, self.quality_choices = sizing_modes, quality_choices
        self.subsampling_choices, self.size_presets = subsampling_choices, size_presets
        self.controls = []
        self._summary_pending = False
        self.theme_name = _load_theme_name()
        self.palette = PALETTES[self.theme_name]
        app._ui_palette = self.palette
        self._theme_buttons = {}
        configure_style(app, self.palette)
        app.configure(bg=self.palette['bg'])
        app.rowconfigure(0,weight=1)
        app.columnconfigure(0,weight=1)
        app.columnconfigure(1,weight=1)
        # Root horizontal splitter: navigation sidebar <-> main workspace.
        self.root_paned=tk.PanedWindow(app,orient='horizontal',sashwidth=7,sashpad=0,
            sashrelief='flat',bd=0,bg='#C9D4E5',opaque=False)
        self.root_paned.grid(row=0,column=0,columnspan=2,sticky='nsew')
        side = tk.Frame(self.root_paned,bg=SIDE,width=216)
        self.root_paned.add(side,minsize=170,stretch='never')
        side.grid_propagate(False)
        side.columnconfigure(0,weight=1)
        side.rowconfigure(6,weight=1)
        DesignerBrand(side).grid(row=0,column=0,sticky='ew',pady=(6,24))
        self.nav = []
        for i,(title,subtitle) in enumerate(self.PAGES):
            b=PillButton(side,text=f'{i+1:02d}   {title}',style='Nav.TButton',
                cursor='hand2',command=lambda j=i:self.show_page(j),takefocus=True)
            b.grid(row=i+1,column=0,sticky='ew',padx=14,pady=3)
            self.nav.append(b)
        self.side_note=tk.Label(side,text='ЛОКАЛЬНО, БЕЗ ОБЛАКА\n\nФайлы остаются\nна вашем компьютере.',bg=SIDE,fg='#AAB7CF',justify='left',
                                anchor='w',font=('Segoe UI',9),wraplength=168,padx=24,pady=20)
        self.side_note.grid(row=7,column=0,sticky='ew')
        tk.Label(side,text='DESKTOP  /  UI 01',bg=SIDE,fg='#AAB7CF',anchor='w',
                 font=('Segoe UI',9,'bold'),padx=24,pady=20).grid(row=8,column=0,sticky='ew')

        main=ttk.Frame(self.root_paned,padding=(24,24,24,20),style='Shell.TFrame')
        self.root_paned.add(main,minsize=560,stretch='always')
        main.columnconfigure(0,weight=1)
        main.rowconfigure(1,weight=1)
        header=ttk.Frame(main,style='Shell.TFrame')
        header.grid(row=0,column=0,sticky='ew',pady=(0,22))
        theme_box=ttk.Frame(header,style='Shell.TFrame');theme_box.pack(side='right',anchor='n')
        ttk.Label(theme_box,text='Тема:',style='Subtitle.TLabel').pack(side='left',padx=(0,8),pady=(4,0))
        for key,label in PALETTE_LABELS.items():
            btn=PillButton(theme_box,text=label,style='Theme.TButton',
                           command=lambda k=key:self.apply_theme(k))
            btn.pack(side='left',padx=(0,6))
            self._theme_buttons[key]=btn
        ttk.Label(header,text='Пакетная обработка',style='Title.TLabel').pack(anchor='w')
        ttk.Label(header,text='Меньше размер. Больше возможностей.',style='Subtitle.TLabel').pack(anchor='w',pady=(6,0))
        # Vertical splitter: workspace (settings + summary) <-> event log panel.
        self.main_paned=tk.PanedWindow(main,orient='vertical',sashwidth=8,sashpad=0,
            sashrelief='flat',bd=0,bg='#D5DDEA',opaque=False)
        self.main_paned.grid(row=1,column=0,sticky='nsew')
        body=ttk.Frame(self.main_paned,style='Shell.TFrame')
        self.main_paned.add(body,minsize=240,stretch='always')
        body.rowconfigure(0,weight=1)
        body.columnconfigure(0,weight=1)
        # Horizontal splitter: settings card <-> summary/preview card.
        self.cols_paned=tk.PanedWindow(body,orient='horizontal',sashwidth=10,sashpad=0,
            sashrelief='flat',bd=0,bg=BG,opaque=False)
        self.cols_paned.grid(row=0,column=0,columnspan=2,sticky='nsew')
        self.settings=tk.Frame(self.cols_paned,bg='white',highlightbackground=BORDER,highlightthickness=1)
        self.cols_paned.add(self.settings,minsize=320,stretch='always')
        self.settings.rowconfigure(0,weight=1);self.settings.columnconfigure(0,weight=1)
        self.pages=[]
        for i in range(5):
            p=ScrollPage(self.settings);p.grid(row=0,column=0,sticky='nsew');self.pages.append(p)
        self._input(self.pages[0].body)
        self._resize_page(self.pages[1].body)
        self._jpeg(self.pages[2].body)
        self._engine(self.pages[3].body)
        self._upscale(self.pages[4].body)
        self._summary(body)
        self._footer(main)
        self.current_page=0
        self.show_page(0)
        for var in [app.width_var,app.height_var,app.sizing_var,app.sizing_value_var,
                    app.mode_var,app.allow_upscale_var,app.jpeg_quality_var,app.backend_var,
                    app.filter_var,app.bg_color_var,app.overwrite_var,app.skip_existing_var,
                    app.max_file_size_var,app.min_quality_var,app.quality_var,app.enhance_preset_var,app.sharpen_preset_var,app.chroma_denoise_var,app.clarity_var,app.vibrance_var,app.auto_levels_var,app.dither_var]:
            var.trace_add('write',self._schedule_summary)
        app.bind('<MouseWheel>',self._wheel,add='+')
        app.bind('<Button-4>',lambda e:self._wheel(e,-3),add='+')
        app.bind('<Button-5>',lambda e:self._wheel(e,3),add='+')
        app.bind('<Control-Return>',lambda e:app._start(),add='+')
        self.apply_theme(self.theme_name,save=False)
        self.update_summary()
        self.set_running(False)

    def show_page(self,i):
        self.current_page=i
        # Only the visible page stays managed by grid: unmapped pages skip all
        # layout and repaint work on every window/splitter resize step.
        for j,page in enumerate(self.pages):
            if j==i:
                page.grid()
            else:
                page.grid_remove()
        self.pages[i].tkraise()
        self.pages[i].sync_width()
        self._update_primary_label()
        if getattr(self,'_nav_active',None)!=i:
            self._nav_active=i
            for j,b in enumerate(self.nav):
                b.configure(style='NavActive.TButton' if i==j else 'Nav.TButton')

    def _theme_maps(self):
        """Hex -> palette token reverse maps (computed once, reused on switches)."""
        cached=getattr(self,'_theme_token_maps',None)
        if cached is not None:
            return cached

        def rev(tokens,extra=()):
            out={}
            for tok in tokens:
                for pal in PALETTES.values():
                    out[_norm_hex(self.app,pal[tok])]=tok
            for hex_val,tok in extra:
                out[hex_val.lower()]=tok
            return out

        bg_map=rev(['card_bg','bg','side_bg','info_bg','button_bg','preview_bg','disabled_bg'])
        fg_map=rev(['ink','muted','info_text','info_title','hint_info','hint_warn','hint_err','hint_ok',
                    'side_fg','side_muted'],[('#64748b','muted')])
        hint_hexes={_norm_hex(self.app,pal[k]) for pal in PALETTES.values()
                    for k in ('hint_info','hint_warn','hint_err','hint_ok')}
        hl_map=rev(['border','preview_border'])
        cached=(bg_map,fg_map,hint_hexes,hl_map)
        self._theme_token_maps=cached
        return cached

    def _recolor_bindings(self):
        """Classic tk widgets -> {option: palette token} bindings, cached.

        Walking the whole widget tree and calling cget()/winfo_rgb() per option
        on every theme switch costs hundreds of Tcl round-trips.  Widgets and
        their colors are static after construction, so the token mapping is
        computed once and reused (rebuilt when the large preview window opens
        or closes, because it adds/removes a subtree).
        """
        lp=getattr(self.app,'_large_preview',None)
        cached=getattr(self,'_recolor_cache',None)
        if cached is not None and cached[2] is lp:
            return cached[0],cached[1]
        bg_map,fg_map,_hint_hexes,hl_map=self._theme_maps()
        special={self.app.log,self.preview_canvas}
        nav_set=set(self.nav)
        bindings=[]
        labels=[]

        def visit(w):
            for child in w.winfo_children():
                # PillButton paints itself from the palette; its canvas must not
                # be treated as a regular classic widget.
                if isinstance(child, PillButton):
                    continue
                visit(child)
            if w in special or w in nav_set:
                return
            if isinstance(w,ttk.Widget):
                if isinstance(w,ttk.Label):
                    labels.append(w)
                return
            opts={}
            for opt,mp in (('bg',bg_map),('background',bg_map),('fg',fg_map),('foreground',fg_map)):
                try:
                    val=w.cget(opt)
                except tk.TclError:
                    continue
                if isinstance(val,str) and val:
                    tok=mp.get(_norm_hex(w,val))
                    if tok:
                        opts[opt]=tok
            for opt in ('highlightbackground','highlightcolor'):
                try:
                    tok=hl_map.get(_norm_hex(w,w.cget(opt)))
                    if tok:
                        opts[opt]=tok
                except tk.TclError:
                    pass
            if opts:
                bindings.append((w,opts))

        visit(self.app)
        self._recolor_cache=(bindings,labels,lp)
        return bindings,labels

    def apply_theme(self,name,save=True):
        """Apply light/dark/neon palette to styles and classic tk widgets."""
        if name not in PALETTES:
            name='light'
        p=PALETTES[name]
        self.theme_name=name;self.palette=p
        self.app._ui_palette=p
        self.app.configure(bg=p['bg'])
        configure_style(self.app,p)
        for btn in list(getattr(self.app,'_pill_buttons',[])):
            try:
                btn.apply_palette()
            except tk.TclError:
                pass
        bindings,labels=self._recolor_bindings()
        for w,opts in bindings:
            try:
                w.configure(**{opt:p[tok] for opt,tok in opts.items()})
            except tk.TclError:
                pass
        bg_map,fg_map,hint_hexes,hl_map=self._theme_maps()
        for w in labels:
            try:
                cur=_norm_hex(w,w.cget('foreground'))
                if cur in hint_hexes and cur in fg_map:
                    w.configure(foreground=p[fg_map[cur]])
            except tk.TclError:
                pass
        # Sizes measured for footer/toolbar reflow depend on fonts/styles.
        self._actions_req=None
        self._tools_required=None
        side=self.nav[0].master
        side.configure(bg=p['side_bg'])
        for w in side.winfo_children():
            if isinstance(w,tk.Label):
                w.configure(bg=p['side_bg'],fg=p['side_muted'])
            elif isinstance(w,DesignerBrand):
                w.configure(bg=p['side_bg'])
                w.canvas.configure(bg=p['side_bg'])
                accent_fills={'#397cf6'}|{pal['accent'].lower() for pal in PALETTES.values()}
                for item in w.canvas.find_all():
                    try:
                        if str(w.canvas.itemcget(item,'fill')).lower() in accent_fills:
                            w.canvas.itemconfigure(item,fill=p['accent'])
                    except tk.TclError:
                        pass
        self.app.log.configure(bg=p['log_bg'],fg=p['log_fg'],insertbackground=p['ink'],
                               selectbackground=p['log_select'])
        self._recolor_drop_zone(p)
        self.preview_canvas.configure(background=p['preview_bg'],highlightbackground=p['preview_border'])
        if self._preview_data is not None:
            self._draw_preview()
        self.root_paned.configure(bg=p['root_sash_bg'])
        self.cols_paned.configure(bg=p['sash_bg'])
        self.main_paned.configure(bg=p['sash_bg'])
        for key,btn in self._theme_buttons.items():
            btn.configure(style='ThemeActive.TButton' if key==name else 'Theme.TButton')
        lp=getattr(self.app,'_large_preview',None)
        if lp is not None and hasattr(lp,'apply_palette'):
            try:
                lp.apply_palette(p)
            except tk.TclError:
                pass
        if save:
            _save_theme_name(name)

    def _recolor_drop_zone(self,p):
        """Drop-zone frame and folder listbox follow the active palette."""
        parts=getattr(self,'_drop_zone_parts',None)
        if not parts:
            return
        try:
            for key in ('zone','head','lb_frame','btns'):
                parts[key].configure(bg=p['drop_bg'])
            parts['zone'].configure(highlightbackground=p['drop_border'],
                                    highlightcolor=p['drop_active'])
            parts['title'].configure(bg=p['drop_bg'],fg=p['drop_title'])
            parts['count'].configure(bg=p['drop_bg'],fg=p['drop_muted'])
            parts['listbox'].configure(
                bg=p['list_bg'],fg=p['list_fg'],
                selectbackground=p['list_select_bg'],selectforeground=p['list_select_fg'],
                highlightbackground=p['list_border'],highlightcolor=p['drop_active'])
        except tk.TclError:
            pass

    def _wheel(self,event,units=None):
        # Scroll only the active settings page, never combobox popups/log/summary.
        if isinstance(event.widget,(ttk.Combobox,tk.Text)):
            return
        page=(self.summary_page if str(event.widget).startswith(str(self.summary_page))
              else self.pages[self.current_page])
        try:
            if not str(event.widget).startswith(str(page)):
                return
        except tk.TclError:
            return
        if units is None:
            if not event.delta:return
            units=-1 if event.delta>0 else 1
            if abs(event.delta)>=120:units=-int(event.delta/120)*3
        if page.body.winfo_height()>page.canvas.winfo_height():
            page.canvas.yview_scroll(units,'units')

    def heading(self,p,number,title,subtitle):
        ttk.Label(p,text=f'{number}  /  НАСТРОЙКИ',style='Eyebrow.TLabel').grid(row=0,column=0,sticky='w')
        ttk.Label(p,text=title,style='Heading.TLabel').grid(row=1,column=0,sticky='w',pady=(8,6))
        ttk.Label(p,text=subtitle,style='Muted.TLabel',wraplength=390).grid(row=2,column=0,sticky='w',pady=(0,10))

    def label(self,p,row,text):
        ttk.Label(p,text=text,font=('Segoe UI',10,'bold')).grid(row=row,column=0,sticky='w',pady=(8,7))

    def control(self,w):
        self.controls.append(w);return w

    def entry(self,p,row,var,width=None):
        w=self.control(ttk.Entry(p,textvariable=var,width=width or 16))
        w.grid(row=row,column=0,sticky='ew');return w

    def combo(self,p,row,values,variable=None):
        w=self.control(ttk.Combobox(p,state='readonly',values=values,textvariable=variable,width=12))
        w.grid(row=row,column=0,sticky='ew');return w

    def check(self,p,row,text,var):
        w=self.control(ttk.Checkbutton(p,text=text,variable=var));w.grid(row=row,column=0,sticky='w',pady=2);return w

    def _input(self,p):
        a=self.app
        self.heading(p,'01','Начнём с ваших файлов','Выберите профиль, исходную папку и место для готовых JPEG.')
        self.label(p,3,'Профиль задачи')
        a.profile_combo=self.control(ttk.Combobox(
            p,state='readonly',values=a._profile_labels(),textvariable=a.profile_var))
        a.profile_combo.grid(row=4,column=0,sticky='ew')
        a.profile_combo.bind('<<ComboboxSelected>>',a._on_profile_selected)
        profile_buttons=ttk.Frame(p)
        profile_buttons.grid(row=5,column=0,sticky='ew',pady=(8,4))
        profile_buttons.columnconfigure((0,1),weight=1)
        for index,(text,command) in enumerate([
                ('Сохранить',a._save_profile),('Дублировать',a._duplicate_profile),
                ('Переименовать',a._rename_profile),('Удалить',a._delete_profile),
                ('Импорт…',a._import_profiles),('Экспорт…',a._export_profile)]):
            self.control(PillButton(profile_buttons,text=text,command=command)).grid(
                row=index//2,column=index%2,sticky='ew',padx=(0,6),pady=2)
        ttk.Label(p,textvariable=a.profile_status_var,style='Muted.TLabel',
                  wraplength=380).grid(row=6,column=0,sticky='w',pady=(2,8))
        self.label(p,7,'Исходные папки')
        drop_zone=tk.Frame(
            p,bg='#F5F8FF',highlightthickness=2,
            highlightbackground='#8AB0EB',highlightcolor='#2F6EE5',
            padx=10,pady=10)
        drop_zone.grid(row=8,column=0,sticky='ew',pady=(0,4))
        drop_zone.columnconfigure(0,weight=1)
        drop_head=tk.Frame(drop_zone,bg='#F5F8FF')
        drop_head.grid(row=0,column=0,sticky='ew',pady=(0,6))
        drop_head.columnconfigure(0,weight=1)
        drop_title=tk.Label(
            drop_head,text='Перетащите сюда папки (одну или несколько)',
            font=('Segoe UI',9,'bold'),fg='#234A87',bg='#F5F8FF',anchor='w')
        drop_title.grid(row=0,column=0,sticky='w')
        drop_count=tk.Label(
            drop_head,textvariable=a.drop_hint_var,
            font=('Segoe UI',8),fg='#4B6A9B',bg='#F5F8FF',anchor='e')
        drop_count.grid(row=0,column=1,sticky='e',padx=(8,0))
        lb_frame=tk.Frame(drop_zone,bg='#F5F8FF')
        lb_frame.grid(row=1,column=0,sticky='ew')
        lb_frame.columnconfigure(0,weight=1)
        a.input_dirs_listbox=tk.Listbox(
            lb_frame,height=4,activestyle='none',selectmode='extended',
            exportselection=False,bg='#FFFFFF',fg='#1E293B',
            selectbackground='#DBEAFE',selectforeground='#1E3A8A',
            relief='flat',highlightthickness=1,highlightbackground='#CBD9F0',
            font=('Segoe UI',9))
        a.input_dirs_listbox.grid(row=0,column=0,sticky='ew')
        a.input_dirs_listbox.bind('<Delete>',lambda _e:a._remove_input_dir())
        a.input_dirs_listbox.bind('<BackSpace>',lambda _e:a._remove_input_dir())
        drop_btns=tk.Frame(drop_zone,bg='#F5F8FF')
        drop_btns.grid(row=2,column=0,sticky='ew',pady=(8,0))
        self.control(PillButton(drop_btns,text='+ Добавить папку…',command=a._add_input_dir)).pack(side='left')
        self.control(PillButton(drop_btns,text='Удалить',command=a._remove_input_dir)).pack(side='left',padx=(6,0))
        self.control(PillButton(drop_btns,text='Очистить',command=a._clear_input_dirs)).pack(side='left',padx=(6,0))
        self._drop_zone_parts={
            'zone':drop_zone,'head':drop_head,'title':drop_title,'count':drop_count,
            'lb_frame':lb_frame,'listbox':a.input_dirs_listbox,'btns':drop_btns,
        }
        a._sync_input_listbox()
        a._register_drop_zone(drop_zone)
        self.label(p,9,'Папка результатов')
        line=ttk.Frame(p);line.grid(row=10,column=0,sticky='ew');line.columnconfigure(0,weight=1)
        self.control(ttk.Entry(line,textvariable=a.output_var,width=12)).grid(row=0,column=0,sticky='ew',padx=(0,8))
        self.control(PillButton(line,text='Обзор…',command=lambda v=a.output_var:a._browse(v))).grid(row=0,column=1)
        info=tk.Frame(p,bg='#EEF4FF',padx=14,pady=12)
        info.grid(row=11,column=0,sticky='ew',pady=(12,8))
        tk.Label(info,text='Оригиналы — отдельно',font=('Segoe UI',10,'bold'),fg='#234A87',bg='#EEF4FF',anchor='w').pack(anchor='w')
        tk.Label(info,text='Подпапки сканируются автоматически.\nВ папке результатов создаётся папка с именем каждой исходной папки\nи сохраняется вся иерархия вложенных папок.',font=('Segoe UI',9),fg='#335687',bg='#EEF4FF',justify='left').pack(anchor='w',pady=(5,0))
        self.label(p,12,'Лимит файлов')
        line=ttk.Frame(p);line.grid(row=13,column=0,sticky='ew')
        self.control(ttk.Entry(line,textvariable=a.limit_var,width=9)).pack(side='left')
        ttk.Label(line,text='Пусто — обработать все',style='Muted.TLabel').pack(side='left',padx=12)
        self.control(PillButton(p,text='Посчитать изображения',command=a._count_files)).grid(row=14,column=0,sticky='w',pady=(12,8))
        ttk.Label(p,textvariable=a.recursive_note,style='Muted.TLabel',wraplength=380).grid(row=15,column=0,sticky='w')
        nav_box = ttk.Frame(p); nav_box.grid(row=16, column=0, sticky='ew', pady=(18,4))
        PillButton(nav_box, text='Далее: Размер и геометрия  →', style='Primary.TButton', command=lambda: self.show_page(1)).pack(side='right')

    def _resize_page(self,p):
        a=self.app
        self.heading(p,'02','Размер и геометрия','Настройте способ масштабирования, границы и способ вписывания.')
        self.label(p,3,'Способ изменения размера')
        a.sizing_combo=self.combo(p,4,[x[1] for x in self.sizing_modes]);a.sizing_combo.current(0)
        a.sizing_combo.bind('<<ComboboxSelected>>',a._on_sizing_change)
        self.sizing_mode_hint=ttk.Label(p,text='',style='Muted.TLabel',wraplength=380,font=('Segoe UI',9,'bold'))
        self.sizing_mode_hint.grid(row=5,column=0,sticky='w',pady=(2,6))
        self.preset_label=ttk.Label(p,text='Пресет размера (для режима по границам)',font=('Segoe UI',10,'bold'))
        self.preset_label.grid(row=6,column=0,sticky='w',pady=(4,2))
        a.preset_combo=self.combo(p,7,[*self.size_presets,'custom']);a.preset_combo.set('web_1024')
        a.preset_combo.bind('<<ComboboxSelected>>',a._on_preset_change)
        dims=ttk.Frame(p);dims.grid(row=8,column=0,sticky='ew',pady=(8,0));dims.columnconfigure((0,2),weight=1)
        ttk.Label(dims,text='Ширина, px',style='Muted.TLabel').grid(row=0,column=0,sticky='w',pady=(0,4))
        self.width_entry=self.control(ttk.Entry(dims,textvariable=a.width_var,width=10))
        self.width_entry.grid(row=1,column=0,sticky='ew')
        ttk.Label(dims,text='×').grid(row=1,column=1,padx=10)
        ttk.Label(dims,text='Высота, px',style='Muted.TLabel').grid(row=0,column=2,sticky='w',pady=(0,4))
        self.height_entry=self.control(ttk.Entry(dims,textvariable=a.height_var,width=10))
        self.height_entry.grid(row=1,column=2,sticky='ew')
        self.sizing_value_label=ttk.Label(p,text='Значение масштаба',font=('Segoe UI',10,'bold'))
        self.sizing_value_label.grid(row=9,column=0,sticky='w',pady=(10,2))
        self.sizing_value_entry=self.entry(p,10,a.sizing_value_var)
        self.label(p,11,'Способ вписывания в рамку')
        fit_modes=[
            (12,'Contain — вписать целиком без обрезки (пропорции сохраняются)','contain'),
            (13,'Cover — заполнить рамку и обрезать излишки (под точный размер)','cover'),
            (14,'Pad — вписать целиком и дополнить канву полями до размера','pad')
        ]
        for row,text,val in fit_modes:
            self.control(ttk.Radiobutton(p,text=text,variable=a.mode_var,value=val,command=a._sync_fit_mode)).grid(row=row,column=0,sticky='w')
        anchor_frame=ttk.Frame(p);anchor_frame.grid(row=15,column=0,sticky='ew',pady=(6,2))
        ttk.Label(anchor_frame,text='Точка привязки кадрирования / полей:',style='Muted.TLabel').pack(side='left',padx=(0,8))
        a.crop_anchor_combo=self.control(ttk.Combobox(
            anchor_frame,state='readonly',width=14,textvariable=a.crop_anchor_var,
            values=['center','top','bottom','left','right','top-left','top-right','bottom-left','bottom-right']))
        a.crop_anchor_combo.pack(side='left')
        self.crop_anchor_hint=ttk.Label(p,text='',style='Muted.TLabel',wraplength=380)
        self.crop_anchor_hint.grid(row=16,column=0,sticky='w')
        self.check(p,17,'Разрешить увеличение маленьких фото (upscale)',a.allow_upscale_var)
        sharpen_frame=ttk.Frame(p);sharpen_frame.grid(row=18,column=0,sticky='ew',pady=(8,2))
        ttk.Label(sharpen_frame,text='Резкость контуров (Unsharp Mask):',style='Muted.TLabel').pack(side='left',padx=(0,8))
        a.sharpen_combo=self.control(ttk.Combobox(
            sharpen_frame,state='readonly',width=12,textvariable=a.sharpen_preset_var,
            values=['off','weak','standard']))
        a.sharpen_combo.pack(side='left')
        self.label(p,19,'Фильтр ресайза (алгоритм интерполяции)')
        self.combo(p,20,['lanczos3','mitchell','area','bilinear','nearest','box'],a.filter_var)
        ttk.Label(p,text='lanczos3 — наивысшая резкость фото; mitchell — мягкий без ореолов; area — чистое уменьшение.',style='Muted.TLabel',wraplength=380).grid(row=21,column=0,sticky='w',pady=(4,8))
        nav_box=ttk.Frame(p);nav_box.grid(row=22,column=0,sticky='ew',pady=(14,4))
        PillButton(nav_box,text='← Назад: Папки',command=lambda:self.show_page(0)).pack(side='left')
        PillButton(nav_box,text='Далее: Качество JPEG  →',style='Primary.TButton',command=lambda:self.show_page(2)).pack(side='right')

    def _jpeg(self,p):
        a=self.app
        self.heading(p,'03','Качество и сохранение','Выходной формат — JPEG. Баланс качества, размера и метаданных.')
        self.label(p,3,'Пресет качества')
        a.quality_combo=self.combo(p,4,[x[1] for x in self.quality_choices])
        default_index=next((i for i,(key,_) in enumerate(self.quality_choices)
                            if key=='balanced'),2)
        a.quality_combo.current(default_index)
        a.quality_combo.bind('<<ComboboxSelected>>',a._on_quality_change)
        self.label(p,5,'Шкала качества JPEG (1–100)')
        row=ttk.Frame(p);row.grid(row=6,column=0,sticky='ew');row.columnconfigure(0,weight=1)
        a.quality_scale=self.control(ttk.Scale(row,from_=1,to=100,orient='horizontal',command=a._on_quality_scale))
        a.quality_scale.grid(row=0,column=0,sticky='ew',padx=(0,16));a.quality_scale.set(80)
        self.quality_metric_label=ttk.Label(row,textvariable=a.jpeg_quality_var,style='Metric.TLabel',width=5)
        self.quality_metric_label.grid(row=0,column=1)
        self.label(p,7,'Цветовая субдискретизация (Chroma Subsampling)')
        a.subsampling_combo=self.combo(p,8,[x[1] for x in self.subsampling_choices]);a.subsampling_combo.current(0)
        a.subsampling_combo.bind('<<ComboboxSelected>>',a._on_subsampling_change)
        self.label(p,9,'Ограничение размера файла (Target Size Limit)')
        limit_row=ttk.Frame(p);limit_row.grid(row=10,column=0,sticky='ew')
        self.max_file_size_entry=self.control(ttk.Entry(limit_row,textvariable=a.max_file_size_var,width=12))
        self.max_file_size_entry.pack(side='left')
        ttk.Label(limit_row,text='Пусто — без ограничения (например, 500KB, 1.5MB)',style='Muted.TLabel').pack(side='left',padx=12)
        minq_frame=ttk.Frame(p);minq_frame.grid(row=11,column=0,sticky='ew',pady=(6,2))
        self.min_quality_label=ttk.Label(minq_frame,text='Минимальное качество для подбора:')
        self.min_quality_label.pack(side='left',padx=(0,8))
        self.min_quality_entry=self.control(ttk.Entry(minq_frame,textvariable=a.min_quality_var,width=6))
        self.min_quality_entry.pack(side='left')
        self.min_quality_hint=ttk.Label(p,text='',style='Muted.TLabel',wraplength=380)
        self.min_quality_hint.grid(row=12,column=0,sticky='w')
        self.allow_downscale_check=self.check(p,13,'Разрешить уменьшение разрешения при недостижимости лимита',a.allow_downscale_var)
        self.label(p,14,'Фильтры улучшения JPEG (Enhancements)')
        enh_row=ttk.Frame(p);enh_row.grid(row=15,column=0,sticky='ew',pady=(2,4))
        ttk.Label(enh_row,text='Пресет фильтров:',style='Muted.TLabel').pack(side='left',padx=(0,8))
        a.enhance_preset_combo=self.control(ttk.Combobox(
            enh_row,state='readonly',width=16,textvariable=a.enhance_preset_var,
            values=['off','portrait','landscape','product','web_punchy','custom']))
        a.enhance_preset_combo.pack(side='left')
        a.enhance_preset_combo.bind('<<ComboboxSelected>>',a._on_enhance_preset_change)
        self.enhance_preset_hint=ttk.Label(p,text='',style='Muted.TLabel',wraplength=380)
        self.enhance_preset_hint.grid(row=16,column=0,sticky='w',pady=(0,8))

        filters_box=ttk.Frame(p);filters_box.grid(row=17,column=0,sticky='ew',pady=(0,6))
        filters_box.columnconfigure((0,1),weight=1)
        cd_frame=ttk.Frame(filters_box);cd_frame.grid(row=0,column=0,sticky='w',padx=(0,12),pady=(0,4))
        ttk.Label(cd_frame,text='Цветной шум (Cb/Cr):',style='Muted.TLabel').pack(side='left',padx=(0,6))
        a.chroma_denoise_combo=self.control(ttk.Combobox(
            cd_frame,state='readonly',width=10,textvariable=a.chroma_denoise_var,
            values=['off','weak','standard','strong']))
        a.chroma_denoise_combo.pack(side='left')
        a.chroma_denoise_combo.bind('<<ComboboxSelected>>',lambda e:a._on_enhance_detail_change())

        cl_frame=ttk.Frame(filters_box);cl_frame.grid(row=0,column=1,sticky='w',pady=(0,4))
        ttk.Label(cl_frame,text='Микроконтраст (Clarity):',style='Muted.TLabel').pack(side='left',padx=(0,6))
        a.clarity_combo=self.control(ttk.Combobox(
            cl_frame,state='readonly',width=10,textvariable=a.clarity_var,
            values=['off','weak','standard','strong']))
        a.clarity_combo.pack(side='left')
        a.clarity_combo.bind('<<ComboboxSelected>>',lambda e:a._on_enhance_detail_change())

        vb_label_row=ttk.Frame(p);vb_label_row.grid(row=18,column=0,sticky='ew',pady=(4,2))
        ttk.Label(vb_label_row,text='Умная сочность (Vibrance с защитой скинтонов):',style='Muted.TLabel').pack(side='left')

        vb_scale_row=ttk.Frame(p);vb_scale_row.grid(row=19,column=0,sticky='ew',pady=(0,6))
        vb_scale_row.columnconfigure(0,weight=1)
        a.vibrance_scale=self.control(ttk.Scale(
            vb_scale_row,from_=-100,to=100,orient='horizontal',
            command=a._on_vibrance_scale))
        a.vibrance_scale.grid(row=0,column=0,sticky='ew',padx=(0,16))
        a.vibrance_scale.set(0)
        self.vibrance_metric_label=ttk.Label(vb_scale_row,text='0%',style='Metric.TLabel',width=6)
        self.vibrance_metric_label.grid(row=0,column=1)

        self.auto_levels_check=self.check(p,20,'Адаптивные автоуровни (Auto-Levels / расширение диапазона)',a.auto_levels_var)
        self.auto_levels_check.configure(command=a._on_enhance_detail_change)
        self.dither_check=self.check(p,21,'TPDF дизеринг при квантовании (устранение постеризации)',a.dither_var)
        self.dither_check.configure(command=a._on_enhance_detail_change)
        a._update_enhance_hint()

        self.label(p,22,'Цвет канвы и фона (#RRGGBB)')
        self.entry(p,23,a.bg_color_var)
        ttk.Label(p,text='Используется для прозрачных PNG/WebP и для полей канвы в режиме Pad.',style='Muted.TLabel',wraplength=380).grid(row=24,column=0,sticky='w')
        self.label(p,25,'Метаданные и цветовой профиль')
        self.check(p,26,'Сохранять EXIF с нормализацией ориентации',a.exif_var)
        self.check(p,27,'Сохранять цветовой профиль ICC',a.icc_var)
        self.check(p,28,'Очищать персональные данные (GPS, серийные номера, авторство)',a.strip_personal_var)
        self.check(p,29,'Преобразовывать цвета в Web sRGB (для интернет-публикаций)',a.web_srgb_var)
        self.check(p,30,'Линейный цвет (Linear-light resampling & blending)',a.linear_light_var)
        self.label(p,31,'Существующие результаты в целевой папке')
        for row,text_row,val in [
            (32,'Перезаписывать существующие файлы при повторном запуске','overwrite'),
            (33,'Пропускать уже готовые файлы (с проверкой хеша и структуры)','skip')]:
            self.control(ttk.Radiobutton(p,text=text_row,variable=a.write_mode_var,value=val,command=a._sync_write_mode)).grid(row=row,column=0,sticky='w')
        nav_box=ttk.Frame(p);nav_box.grid(row=34,column=0,sticky='ew',pady=(14,4))
        PillButton(nav_box,text='← Назад: Размер',command=lambda:self.show_page(1)).pack(side='left')
        PillButton(nav_box,text='Далее: Движок и ресурсы  →',style='Primary.TButton',command=lambda:self.show_page(3)).pack(side='right')

    def _engine(self,p):
        import os
        a=self.app
        cpu_cores = os.cpu_count() or 8
        self.heading(p,'04','Движок и ресурсы','Выбор маршрута обработки, потоков и аппаратных ресурсов.')
        self.label(p,3,'Backend (движок выполнения)')
        self.combo(p,4,['auto','gpu','hybrid','cpu'],a.backend_var)
        ttk.Label(p,text='auto — автовыбор GPU при наличии (CUDA), иначе CPU. hybrid — декод CPU, ресайз GPU.',style='Muted.TLabel',wraplength=380).grid(row=5,column=0,sticky='w',pady=(4,0))
        self.label(p,6,'Многопоточность и очереди конвейера')
        rows=ttk.Frame(p);rows.grid(row=7,column=0,sticky='ew',pady=(8,0));rows.columnconfigure(1,weight=1)
        grid_items = [
            ('Потоки обработки (Processors / CPU ядра)', getattr(a, 'processors_var', a.workers_var), f'Пусто — Авто (CPU: {min(8, cpu_cores)} воркеров, GPU: 1 координатор). В системе: {cpu_cores} ядер'),
            ('Потоки чтения с диска (Readers)', getattr(a, 'readers_var', a.workers_var), 'Чтение исходных файлов с накопителя в память'),
            ('Потоки записи на диск (Writers)', getattr(a, 'writers_var', a.workers_var), 'Атомарная запись готовых результатов на диск'),
            ('Размер GPU batch (параллелизм GPU)', a.batch_var, 'Сколько фото видеокарта обрабатывает одновременно на CUDA'),
            ('Глубина очереди между стадиями', a.queue_var, 'Буфер задач между чтением, обработкой и записью'),
            ('Оценочный VRAM бюджет, GiB', a.vram_var, 'Мягкий ориентир памяти GPU для формирования пачек'),
        ]
        for i,(label,var,hint) in enumerate(grid_items):
            ttk.Label(rows,text=label).grid(row=i*2,column=0,sticky='w',padx=(0,12),pady=(4,1))
            self.control(ttk.Entry(rows,textvariable=var,width=8)).grid(row=i*2,column=1,sticky='ew',pady=(4,1))
            ttk.Label(rows,text=hint,style='Muted.TLabel',wraplength=380).grid(row=i*2+1,column=0,columnspan=2,sticky='w',pady=(0,5))
        note_frame = ttk.Frame(p)
        note_frame.grid(row=8, column=0, sticky='ew', pady=(8, 8))
        ttk.Label(note_frame, text=f'ℹ Как работает многопоточность:\n'
                                   f'• В режиме CPU обработка масштабируется по ядрам процессора (доступно ядер: {cpu_cores}).\n'
                                   '• В режиме GPU 1 поток-координатор отправляет пачки в CUDA, где ядра видеокарты работают параллельно.',
                  style='Muted.TLabel', wraplength=380).pack(anchor='w')
        self.label(p,9,'Надёжность')
        self.check(p,10,'CPU fallback при отказе GPU',a.fallback_var)
        self.check(p,11,'Пытаться читать усечённые JPEG',a.truncated_var)
        self.check(p,12,'Оптимизировать таблицы Huffman',a.huffman_var)
        self.check(p,13,'fsync перед публикацией результата',a.fsync_var)
        self.label(p,14,'Уведомления по окончании обработки')
        self.check(p,15,'Показывать всплывающее уведомление',a.notify_var)
        self.check(p,16,'Звуковой сигнал по завершении',a.notify_sound_var)
        snd_row=ttk.Frame(p);snd_row.grid(row=17,column=0,sticky='ew',pady=(4,2))
        ttk.Label(snd_row,text='Звук:',style='Muted.TLabel').pack(side='left',padx=(0,8))
        sound_labels=list(a.NOTIFY_SOUND_LABELS.values())
        a.notify_sound_combo=self.control(ttk.Combobox(
            snd_row,state='readonly',width=22,
            values=sound_labels,textvariable=a.notify_sound_label_var))
        a.notify_sound_combo.pack(side='left')
        a.notify_sound_combo.bind('<<ComboboxSelected>>',a._on_notify_sound_change)
        ttk.Label(p,text='Уведомление и звук срабатывают, когда все папки обработаны (в том числе с ошибками).',
                  style='Muted.TLabel',wraplength=380).grid(row=18,column=0,sticky='w',pady=(2,0))
        ttk.Label(p,text=f'Python рабочего процесса:\n{a.worker}',style='Muted.TLabel',wraplength=390).grid(row=19,column=0,sticky='w',pady=(8,0))
        nav_box=ttk.Frame(p);nav_box.grid(row=20,column=0,sticky='ew',pady=(14,4))
        PillButton(nav_box,text='← Назад: Качество JPEG',command=lambda:self.show_page(2)).pack(side='left')

    def _upscale(self,p):
        a=self.app
        from . import upscale as up
        self.heading(p,'05','Upscale — нейросеть','Увеличение разрешения фото и иллюстраций в 2–4 раза моделями Real-ESRGAN (ONNX Runtime / DirectML).')
        for row,label,var in [(3,'Исходная папка',a.up_input_var),(5,'Папка результатов',a.up_output_var)]:
            self.label(p,row,label)
            line=ttk.Frame(p);line.grid(row=row+1,column=0,sticky='ew');line.columnconfigure(0,weight=1)
            self.control(ttk.Entry(line,textvariable=var,width=12)).grid(row=0,column=0,sticky='ew',padx=(0,8))
            self.control(PillButton(line,text='Обзор…',command=lambda v=var:a._browse(v))).grid(row=0,column=1)
        self.label(p,7,'Пресет настроек')
        a.up_preset_combo=self.combo(p,8,[preset['title'] for preset in up.PRESETS.values()],a.up_preset_var)
        a.up_preset_combo.bind('<<ComboboxSelected>>',a._on_upscale_preset_change)
        self.label(p,9,'Модель апскейлера')
        model_row=ttk.Frame(p);model_row.grid(row=10,column=0,sticky='ew');model_row.columnconfigure(0,weight=1)
        a.up_model_combo=self.control(ttk.Combobox(model_row,state='readonly',values=up.model_labels(),
            textvariable=a.up_model_var,width=12))
        a.up_model_combo.grid(row=0,column=0,sticky='ew',padx=(0,8))
        a.up_model_combo.bind('<<ComboboxSelected>>',a._on_upscale_model_selected)
        self.control(PillButton(model_row,text='Скачать',command=a._upscale_download)).grid(row=0,column=1)
        self.up_model_info=ttk.Label(p,textvariable=a.up_model_info_var,style='Muted.TLabel',
            wraplength=390,font=('Segoe UI',9))
        self.up_model_info.grid(row=11,column=0,sticky='w',pady=(4,8))
        self.label(p,12,'Устройство вывода')
        self.combo(p,13,['auto','gpu','cpu'],a.up_device_var)
        ttk.Label(p,text='auto — DirectML (GPU через DirectX 12), иначе CPU; gpu — только GPU; cpu — только процессор.',
            style='Muted.TLabel',wraplength=380).grid(row=14,column=0,sticky='w',pady=(0,6))
        self.label(p,15,'Плитка, перекрытие и потоки обработки')
        tile_row=ttk.Frame(p);tile_row.grid(row=16,column=0,sticky='ew');tile_row.columnconfigure((0,1,2),weight=1)
        ttk.Label(tile_row,text='Плитка (0 = авто)',style='Muted.TLabel').grid(row=0,column=0,sticky='w',pady=(0,3))
        ttk.Label(tile_row,text='Перекрытие, px',style='Muted.TLabel').grid(row=0,column=1,sticky='w',pady=(0,3),padx=(10,0))
        ttk.Label(tile_row,text='Потоки (0 = авто)',style='Muted.TLabel').grid(row=0,column=2,sticky='w',pady=(0,3),padx=(10,0))
        self.control(ttk.Entry(tile_row,textvariable=a.up_tile_var,width=7)).grid(row=1,column=0,sticky='ew',padx=(0,10))
        self.control(ttk.Entry(tile_row,textvariable=a.up_overlap_var,width=7)).grid(row=1,column=1,sticky='ew',padx=(0,10))
        self.control(ttk.Entry(tile_row,textvariable=a.up_threads_var,width=7)).grid(row=1,column=2,sticky='ew')
        ttk.Label(p,text='Плитка: больше — быстрее, но требует больше VRAM (GTX 1060 6GB: x4plus — 256, x2plus/general/anime — 512). '
                         'Потоки: на GPU — фоновые потоки чтения/записи (перекрывают сохранение с работой GPU, авто = 2); '
                         'на CPU — потоки ONNX Runtime (0 = все ядра, для 8 ядер ставьте 8).',
            style='Muted.TLabel',wraplength=380).grid(row=17,column=0,sticky='w',pady=(4,8))
        self.label(p,18,'Формат результата и качество JPEG')
        fmt_row=ttk.Frame(p);fmt_row.grid(row=19,column=0,sticky='ew');fmt_row.columnconfigure(0,weight=1)
        a.up_format_combo=self.combo(fmt_row,0,['png','jpeg','same'],a.up_format_var)
        a.up_format_combo.grid(row=0,column=0,sticky='ew',padx=(0,10))
        self.control(ttk.Entry(fmt_row,textvariable=a.up_jpeg_quality_var,width=6)).grid(row=0,column=1,sticky='e')
        ttk.Label(p,text='png — без потерь; jpeg — с указанным качеством (1–100); same — как у исходника.',
            style='Muted.TLabel',wraplength=380).grid(row=20,column=0,sticky='w',pady=(4,6))
        self.label(p,21,'Суффикс имени файла')
        self.entry(p,22,a.up_suffix_var)
        self.label(p,23,'Альфа-канал и пост-обработка')
        post_row=ttk.Frame(p);post_row.grid(row=24,column=0,sticky='ew');post_row.columnconfigure((0,1),weight=1)
        ttk.Label(post_row,text='Альфа-канал',style='Muted.TLabel').grid(row=0,column=0,sticky='w',pady=(0,3))
        ttk.Label(post_row,text='Резкость (Unsharp Mask)',style='Muted.TLabel').grid(row=0,column=1,sticky='w',pady=(0,3),padx=(10,0))
        self.combo(post_row,1,['lanczos','nearest'],a.up_alpha_var).grid(row=1,column=0,sticky='ew',padx=(0,10))
        self.combo(post_row,1,['off','weak','standard'],a.up_sharpen_var).grid(row=1,column=1,sticky='ew')
        self.label(p,25,'Ограничение длинной стороны и лимит файлов')
        lim_row=ttk.Frame(p);lim_row.grid(row=26,column=0,sticky='ew');lim_row.columnconfigure((0,1),weight=1)
        ttk.Label(lim_row,text='Макс. сторона, px (0/пусто — без ограничения)',style='Muted.TLabel').grid(row=0,column=0,sticky='w',pady=(0,3))
        ttk.Label(lim_row,text='Лимит файлов (пусто — все)',style='Muted.TLabel').grid(row=0,column=1,sticky='w',pady=(0,3),padx=(10,0))
        self.control(ttk.Entry(lim_row,textvariable=a.up_max_side_var,width=8)).grid(row=1,column=0,sticky='ew',padx=(0,10))
        self.control(ttk.Entry(lim_row,textvariable=a.up_limit_var,width=8)).grid(row=1,column=1,sticky='ew')
        self.check(p,27,'Пропускать уже готовые файлы',a.up_skip_existing_var)
        self.check(p,28,'Перезаписывать существующие результаты',a.up_overwrite_var)
        action_row=ttk.Frame(p);action_row.grid(row=29,column=0,sticky='ew',pady=(12,4))
        self.control(PillButton(action_row,text='Бенчмарк',command=a._upscale_benchmark)).pack(side='left')
        self.control(PillButton(action_row,text='Начать апскейл  →',style='Primary.TButton',command=a._upscale_start)).pack(side='right')
        self.up_cancel_button=PillButton(p,text='Остановить апскейл',command=a._cancel)
        self.up_cancel_button.grid(row=30,column=0,sticky='w',pady=(4,4))
        self.up_cancel_button.state(['disabled'])
        ttk.Label(p,textvariable=a.up_status_var,font=('Segoe UI',10,'bold'),wraplength=380).grid(row=31,column=0,sticky='w',pady=(6,2))
        ttk.Label(p,textvariable=a.up_bench_var,style='Muted.TLabel',wraplength=380,font=('Segoe UI',9)).grid(row=32,column=0,sticky='w',pady=(2,8))

    def _summary(self,parent):
        a=self.app
        card=tk.Frame(self.cols_paned,bg='white',highlightbackground=BORDER,highlightthickness=1,width=322)
        self.cols_paned.add(card,minsize=240,stretch='never')
        card.pack_propagate(False)
        self.summary_card=card
        card.columnconfigure(0,weight=1);card.rowconfigure(0,weight=1)
        self.summary_page=ScrollPage(card);self.summary_page.grid(row=0,column=0,sticky='nsew')
        body=self.summary_page.body;body.configure(padding=(16,18,16,16))
        ttk.Label(body,text='ПРЕВЬЮ',style='Eyebrow.TLabel').pack(anchor='w')
        title=ttk.Frame(body);title.pack(fill='x',pady=(8,10))
        ttk.Label(title,text='Настоящий JPEG',font=('Segoe UI',12,'bold')).pack(side='left')
        self._preview_data=None;self._preview_images={}
        self._preview_size=None;self._preview_draw_after=None
        self.preview_canvas=tk.Canvas(body,height=190,background='#101827',
            highlightthickness=1,highlightbackground='#26324A',bd=0)
        self.preview_canvas.pack(fill='x',pady=(0,8))
        self.preview_canvas.bind('<Configure>',self._preview_resized)
        self.preview_canvas.bind('<ButtonPress-1>',lambda e:self.preview_canvas.scan_mark(e.x,e.y))
        self.preview_canvas.bind('<B1-Motion>',lambda e:self.preview_canvas.scan_dragto(e.x,e.y,gain=1))
        self.preview_canvas.bind('<Double-Button-1>',lambda e:a._open_large_preview())
        self.clear_preview()
        self.preview_choose=self.control(PillButton(body,text='Выбрать изображение…',command=a._choose_preview_file))
        self.preview_choose.pack(fill='x',pady=(0,8))
        mode_row=ttk.Frame(body);mode_row.pack(fill='x',pady=(0,6))
        ttk.Label(mode_row,text='Показ',style='Muted.TLabel').pack(side='left')
        self.preview_mode_combo=self.control(ttk.Combobox(mode_row,state='readonly',
            values=['Результат','Оригинал','До / после'],textvariable=a.preview_mode_var,width=13))
        self.preview_mode_combo.pack(side='right')
        view_row=ttk.Frame(body);view_row.pack(fill='x',pady=(0,8))
        self.preview_fit_button=self.control(PillButton(view_row,text='Вписать',command=lambda:a._set_preview_view('fit')))
        self.preview_fit_button.pack(side='left')
        self.preview_actual_button=self.control(PillButton(view_row,text='100%',command=lambda:a._set_preview_view('actual')))
        self.preview_actual_button.pack(side='left',padx=(6,0))
        self.preview_large_button=self.control(PillButton(view_row,text='\u0411\u043e\u043b\u044c\u0448\u043e\u0435 \u043e\u043a\u043d\u043e',command=a._open_large_preview))
        self.preview_large_button.pack(side='right')
        ttk.Label(body,textvariable=a.preview_status_var,style='Muted.TLabel',
            font=('Segoe UI',9),wraplength=276).pack(anchor='w',pady=(0,4))
        ttk.Label(body,textvariable=a.preview_info_var,font=('Segoe UI',9,'bold'),
            wraplength=276).pack(anchor='w',pady=(0,2))
        ttk.Label(body,textvariable=a.preview_meta_var,style='Muted.TLabel',
            font=('Segoe UI',9),wraplength=276).pack(anchor='w',pady=(0,8))
        self.set_preview_view('fit')
        self.summary_size=tk.StringVar();self.summary_quality=tk.StringVar();self.summary_mode=tk.StringVar();self.summary_backend=tk.StringVar();self.summary_write=tk.StringVar()
        for label,var in [('ГРАНИЦЫ / МАСШТАБ',self.summary_size),('КАЧЕСТВО',self.summary_quality),('ГЕОМЕТРИЯ',self.summary_mode),('ДВИЖОК',self.summary_backend)]:
            ttk.Separator(body).pack(fill='x',pady=(0,6))
            ttk.Label(body,text=label,style='Eyebrow.TLabel').pack(anchor='w')
            ttk.Label(body,textvariable=var,font=('Segoe UI',11,'bold'),wraplength=276).pack(anchor='w',pady=(5,6))
        ttk.Label(body,textvariable=self.summary_write,style='Muted.TLabel',wraplength=276).pack(anchor='w',pady=(4,0))

    # -- real preview panel --------------------------------------------------
    def clear_preview(self,text='Выберите изображение для превью'):
        self._preview_data=None;self._preview_images={}
        canvas=self.preview_canvas;canvas.delete('all');canvas.configure(scrollregion='')
        width=max(canvas.winfo_width(),240)
        canvas.create_text(width/2,95,text=text,fill='#93A4C3',width=250,
            justify='center',font=('Segoe UI',9))

    def _preview_resized(self,event=None):
        if event is not None:
            size=(event.width,event.height)
            if size==self._preview_size:
                return
            self._preview_size=size
        # Coalesce Configure bursts: one redraw + one preview re-schedule per
        # idle cycle instead of cancel/reschedule on every pixel.
        if self._preview_draw_after is None:
            self._preview_draw_after=self.app.after_idle(self._draw_preview_queued)

    def _draw_preview_queued(self):
        self._preview_draw_after=None
        if self._preview_data is None:
            self.clear_preview()
        else:
            self._draw_preview()
        self.app._on_preview_resize(None)

    def show_preview(self,data):
        images={}
        for key in ('original','result'):
            path=(data.get(key) or {}).get('path')
            if not path:
                return False
            try:
                images[key]=tk.PhotoImage(master=self.app,file=path)
            except tk.TclError:
                return False
        self._preview_images=images;self._preview_data=data
        self._draw_preview()
        return True

    def _draw_preview(self):
        canvas=self.preview_canvas;data=self._preview_data
        canvas.delete('all')
        if not data:
            self.clear_preview();return
        cw=max(canvas.winfo_width(),120);ch=max(canvas.winfo_height(),120)
        mode=self.app.preview_mode_var.get()
        if mode=='До / после':
            half=cw/2
            for key,label,x0 in (('original','До',0),('result','После',half)):
                image=self._preview_images.get(key)
                if image is None:continue
                x=x0+(half-image.width())/2;y=(ch-image.height())/2
                canvas.create_image(x,y,image=image,anchor='nw')
                canvas.create_text(x0+8,8,text=label,fill='#E7EEFB',anchor='nw',
                    font=('Segoe UI',9,'bold'))
            canvas.create_line(half,10,half,ch-10,fill='#3A4B6C')
            canvas.configure(scrollregion=(0,0,cw,ch))
            return
        key='original' if mode=='Оригинал' else 'result'
        image=self._preview_images.get(key)
        if image is None:return
        if self.app.preview_view_var.get()=='actual' and (image.width()>cw or image.height()>ch):
            canvas.configure(scrollregion=(0,0,max(cw,image.width()),max(ch,image.height())))
            canvas.create_image(0,0,image=image,anchor='nw')
            canvas.xview_moveto(0);canvas.yview_moveto(0)
        else:
            canvas.configure(scrollregion=(0,0,cw,ch))
            canvas.create_image(cw/2,ch/2,image=image,anchor='center')

    def set_preview_view(self,view):
        before=self.app.preview_mode_var.get()=='До / после'
        if before:view='fit'
        self.app.preview_view_var.set(view)
        self.preview_fit_button.configure(text='Вписать ✓' if view=='fit' else 'Вписать')
        self.preview_actual_button.configure(text='100% ✓' if view=='actual' else '100%')
        self.preview_actual_button.state(['disabled'] if before else ['!disabled'])
        if self._preview_data is not None:
            self._draw_preview()

    def _primary_action(self):
        """Footer primary button follows the active tab: Upscale tab runs the upscaler."""
        if getattr(self, 'current_page', 0) == 4:
            self.app._upscale_start()
        else:
            self.app._start()

    def _update_primary_label(self):
        button = getattr(self, 'start_button', None)
        if button is None:
            return
        text = 'Начать апскейл  →' if getattr(self, 'current_page', 0) == 4 else 'Начать обработку  →'
        if button.cget('text') != text:
            button.configure(text=text)

    def _footer(self,parent):
        a=self.app
        panel=tk.Frame(parent,bg='white',highlightbackground=BORDER,highlightthickness=1)
        panel.grid(row=2,column=0,sticky='ew',pady=(18,0))
        panel.columnconfigure(0,weight=1)
        body=ttk.Frame(panel,padding=(20,16));body.grid(row=0,column=0,sticky='ew');body.columnconfigure(0,weight=1)
        left=ttk.Frame(body);left.grid(row=0,column=0,sticky='ew',padx=(0,16));left.columnconfigure(0,weight=1)
        self.status_label=ttk.Label(left,textvariable=a.status_var,font=('Segoe UI',10,'bold'),wraplength=450)
        self.status_label.grid(row=0,column=0,sticky='w')
        a.progress=ttk.Progressbar(left,mode='determinate',maximum=100)
        a.progress.grid(row=1,column=0,sticky='ew',pady=(10,8))
        self.metrics=tk.StringVar(value='0 файлов  ·  Готово к запуску')
        self.metrics_label=ttk.Label(left,textvariable=self.metrics,style='Muted.TLabel',font=('Segoe UI',9))
        self.metrics_label.grid(row=2,column=0,sticky='w')
        actions=ttk.Frame(body);actions.grid(row=0,column=1,sticky='e')
        self.cancel_button=PillButton(actions,text='Остановить',command=a._cancel)
        self.cancel_button.pack(side='left',padx=(0,8))
        self.start_button=PillButton(actions,text='Начать обработку  →',style='Primary.TButton',command=self._primary_action)
        self.start_button.pack(side='left')
        tools=ttk.Frame(parent,style='Shell.TFrame');tools.grid(row=3,column=0,sticky='ew',pady=(10,0))
        self.log_button=PillButton(tools,text='Журнал событий  +',style='Shell.TButton',command=self.toggle_log)
        self.log_button.grid(row=0,column=0,sticky='w')
        self.output_button=PillButton(tools,text='Открыть результаты ↗',style='Shell.TButton',command=a._open_output)
        self.output_button.grid(row=0,column=1,sticky='w',padx=8)
        self.doctor_button=PillButton(tools,text='Проверить окружение',style='Shell.TButton',command=a._doctor)
        self.doctor_button.grid(row=0,column=2,sticky='e')
        tools.columnconfigure(2,weight=1)
        self._footer_stack = None
        self._toolbar_stack = None
        self._footer_width = None
        self._tools_width = None
        self._footer_wrap = None
        self._footer_after = None
        self._tools_after = None
        self._ui_scale = None
        self._actions_req = None
        self._tools_required = None
        body.bind('<Configure>',lambda e:self._schedule_reflow('footer', e.width, left, actions),add='+')
        tools.bind('<Configure>',lambda e:self._schedule_reflow('tools', e.width),add='+')
        self.log_panel=tk.Frame(parent,bg='white',highlightbackground=BORDER,highlightthickness=1)
        self.log_panel.columnconfigure(0,weight=1);self.log_panel.rowconfigure(1,weight=1)
        log_header = tk.Frame(self.log_panel, bg='white')
        log_header.grid(row=0, column=0, columnspan=2, sticky='ew', padx=8, pady=(4, 4))
        log_header.columnconfigure(0, weight=1)
        ttk.Label(log_header, textvariable=a.threads_var, style='Muted.TLabel').grid(row=0, column=0, sticky='w')
        log_btn_box = ttk.Frame(log_header)
        log_btn_box.grid(row=0, column=1, sticky='e')
        self.copy_log_button = PillButton(log_btn_box, text='Копировать лог', command=a._copy_log)
        self.copy_log_button.pack(side='left', padx=(0, 4))
        self.save_log_button = PillButton(log_btn_box, text='Сохранить в файл…', command=a._save_log)
        self.save_log_button.pack(side='left', padx=(0, 4))
        self.clear_log_button = PillButton(log_btn_box, text='Очистить', command=a._clear_log)
        self.clear_log_button.pack(side='left')
        a.log=tk.Text(self.log_panel,height=7,wrap='word',state='disabled',bg='#17243B',fg='#E0E8F7',
                       insertbackground='white',selectbackground='#365889',bd=0,padx=12,pady=10,font=('Consolas',9))
        a.log.grid(row=1,column=0,sticky='nsew')
        scroll=ttk.Scrollbar(self.log_panel,command=a.log.yview);scroll.grid(row=1,column=1,sticky='ns');a.log.configure(yscrollcommand=scroll.set)
        self.log_visible=False

    def _schedule_reflow(self,kind,width,*args):
        # Coalesce resize bursts; ignore repeated Configure events with the same width.
        width_attr='_footer_width' if kind=='footer' else '_tools_width'
        after_attr='_footer_after' if kind=='footer' else '_tools_after'
        if getattr(self,width_attr)==width:
            return
        setattr(self,width_attr,width)
        if getattr(self,after_attr) is not None:
            return
        if kind=='footer':
            self._footer_after=self.app.after_idle(lambda:self._reflow_footer(self._footer_width,*args))
        else:
            self._tools_after=self.app.after_idle(lambda:self._reflow_tools(self._tools_width))

    def _reflow_footer(self,width,left,actions):
        self._footer_after=None
        if not self.app.winfo_exists():
            return
        scale=self._ui_scale
        if scale is None:
            scale=max(1.,float(self.app.tk.call('tk','scaling'))/1.3333)
            self._ui_scale=scale
        req=self._actions_req
        if req is None:
            req=self._actions_req=actions.winfo_reqwidth()
        stacked=width < req+260*scale+16
        if stacked != self._footer_stack:
            self._footer_stack=stacked
            left.grid_configure(row=0,column=0,columnspan=2 if stacked else 1,padx=(0,0 if stacked else 16))
            actions.grid_configure(row=1 if stacked else 0,column=0 if stacked else 1,
                columnspan=2 if stacked else 1,sticky='e',pady=(12,0) if stacked else 0)
        # Quantise wraplength in 16px steps: every change makes the label
        # re-measure and re-wrap its text, which is needless per-pixel work.
        wrap=max(180,(width-(0 if stacked else req+16))//16*16)
        if wrap!=self._footer_wrap:
            self._footer_wrap=wrap
            self.status_label.configure(wraplength=wrap)
            self.metrics_label.configure(wraplength=wrap)

    def _reflow_tools(self,width):
        self._tools_after=None
        if not self.app.winfo_exists():
            return
        required=self._tools_required
        if required is None:
            required=sum(b.winfo_reqwidth() for b in [self.log_button,self.output_button,self.doctor_button])+16
            self._tools_required=required
        stacked=required>width
        if stacked!=self._toolbar_stack:
            self._toolbar_stack=stacked
            self.doctor_button.grid_configure(row=1 if stacked else 0,column=0 if stacked else 2,
                columnspan=3 if stacked else 1,sticky='ew' if stacked else 'e',pady=(8,0) if stacked else 0)

    def toggle_log(self):
        self.log_visible=not self.log_visible
        self._tools_required=None
        if self.log_visible:
            self.main_paned.add(self.log_panel,minsize=110,stretch='never')
            self.log_button.configure(text='Журнал событий  −')
        else:
            self.main_paned.forget(self.log_panel)
            self.log_button.configure(text='Журнал событий  +')
        tools=self.log_button.master
        try:
            self._tools_width=None
            self._schedule_reflow('tools',tools.winfo_width())
        except tk.TclError:
            pass

    def set_running(self,running):
        for control in self.controls:
            control.state(['disabled'] if running else ['!disabled'])
        self.start_button.state(['disabled'] if running else ['!disabled'])
        self.doctor_button.state(['disabled'] if running else ['!disabled'])
        self.cancel_button.state(['!disabled'] if running else ['disabled'])
        up_cancel=getattr(self,'up_cancel_button',None)
        if up_cancel is not None:
            up_cancel.state(['!disabled'] if running else ['disabled'])
        if not running:
            self.set_preview_view(self.app.preview_view_var.get())

    def _schedule_summary(self,*args):
        if not self._summary_pending:
            self._summary_pending=True
            self.app.after_idle(self.update_summary)

    def update_summary(self):
        self._summary_pending=False;a=self.app
        name = a.preset_combo.get()
        if name in self.size_presets:
            try:
                if (int(a.width_var.get()), int(a.height_var.get())) != self.size_presets[name]:
                    a.preset_combo.set('custom')
            except ValueError:
                a.preset_combo.set('custom')
        mode=a.sizing_var.get()
        if mode=='resolution':text=f'{a.width_var.get() or "—"} × {a.height_var.get() or "—"} px'
        else:text=f'{a.sizing_value_var.get() or "—"} '+{'percent':'%','megapixels':'МП','longest':'px · длинная сторона','shortest':'px · короткая сторона'}.get(mode,'')
        self.summary_size.set(text)
        if a.quality_var.get() == QUALITY_SOURCE:
            quality_text=f'Как у исходника  ·  {a.filter_var.get()}'
        else:
            quality_text=f'{a.jpeg_quality_var.get()} / 100  ·  {a.filter_var.get()}'
        sharpen_val = getattr(a, 'sharpen_preset_var', None)
        if sharpen_val and sharpen_val.get() in ('weak', 'standard'):
            quality_text += f'  ·  резкость: {sharpen_val.get()}'
        enh_val = getattr(a, 'enhance_preset_var', None)
        if enh_val and enh_val.get() not in ('off', ''):
            quality_text += f'  ·  фильтры: {enh_val.get()}'
        limit=a.max_file_size_var.get().strip()
        if limit:
            try:
                min_quality=min(int(a.min_quality_var.get()),int(a.jpeg_quality_var.get()))
            except ValueError:
                min_quality=int(a.min_quality_var.get() or 30)
            quality_text+=f'\nПредел {limit}  ·  мин. качество {min_quality}'
        self.summary_quality.set(quality_text)
        mode_val = a.mode_var.get()
        anchor = getattr(a, 'crop_anchor_var', None)
        anchor_text = f' ({anchor.get()})' if anchor and mode_val in ('cover', 'pad') else ''
        fit_map = {'contain':'Целиком, без обрезки','cover':'Заполнение + обрезка','pad':'Вписывание + поля'}
        fit_title = fit_map.get(mode_val, mode_val) + anchor_text
        if a.allow_upscale_var.get():
            fit_title += '\nУвеличение разрешено'
        else:
            fit_title += '\nБез увеличения'
        self.summary_mode.set(fit_title)
        self.summary_backend.set({'auto':'Автовыбор','gpu':'CUDA + automatic codec','hybrid':'CPU decode + CUDA','cpu':'Только CPU'}.get(a.backend_var.get(),'—'))
        write_text = 'Пропуск: с проверкой manifest' if a.skip_existing_var.get() or not a.overwrite_var.get() else 'Перезапись результатов'
        if getattr(a, 'strip_personal_var', None) and a.strip_personal_var.get():
            write_text += '  ·  Очистка GPS'
        if getattr(a, 'web_srgb_var', None) and a.web_srgb_var.get():
            write_text += '  ·  Web sRGB'
        self.summary_write.set(write_text)
