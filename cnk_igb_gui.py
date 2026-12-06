#!/usr/bin/env python3
"""The CNK IGB Editor's window over Crash Nitro Kart's .igb files (PS2, Xbox retail, Xbox prototype): the model in
3D (textured, lit), its bones (picked in the view or in their tree, the selected one's weights painted on the skin),
its animations and scene transform sequences played, facial bones posed, blend shapes moved with sliders, every
serialized object inspected; files opened loose or straight from the game's ASSETS.GFC (whose platform it tells);
the model out to glTF (Blender) or OBJ, its textures to PNG; a glTF and PNG textures back into the .igb.

Double-click to open, or: cnk_igb_gui.py [file.igb | file.glb | file.gltf]
"""
from __future__ import annotations

import array
import base64
import ctypes
import json
import struct
import math
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cnk_assets  # noqa: E402
import cnk_gob  # noqa: E402
import i18n  # noqa: E402
import igb_file  # noqa: E402
import igb_gltf  # noqa: E402
import igb_inspector  # noqa: E402
import igb_model  # noqa: E402
import igb_scene  # noqa: E402
import png_util  # noqa: E402
from i18n import tr  # noqa: E402
from gl_core import (GL, GL_BLEND, GL_ONE, GL_COLOR_ARRAY, GL_COLOR_BUFFER_BIT, GL_CULL_FACE, GL_DEPTH_BUFFER_BIT,  # noqa
                     GL_DEPTH_TEST, GL_FILL, GL_FLOAT, GL_FRONT_AND_BACK, GL_LEQUAL, GL_LINE, GL_LINEAR, GL_LINES,
                     GL_MODELVIEW, GL_PACK_ALIGNMENT, GL_PROJECTION, GL_REPEAT, GL_RGBA, GL_TEXTURE_2D,
                     GL_TEXTURE_COORD_ARRAY, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_NEAREST, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TRIANGLES, GL_UNPACK_ALIGNMENT,
                     GL_UNSIGNED_BYTE, GL_UNSIGNED_INT, GL_VERTEX_ARRAY, PIXELFORMATDESCRIPTOR)
from igb_model import IDENTITY  # noqa: E402

SETTINGS = Path.home() / ".cnk-igb-editor.json"  # (i18n reads its «language» from here too)
MAX_BONES = 128  # the shader's matrices
FOV = 0.8
GL_POINTS = 0
HEAT_HELP = "Weights: blue 0, green 0.5, red 1"
NO_SHAPES = "No blendshapes in this model.\n\nCrash Nitro Kart character expressions use facial bones (MouthJaw, Lower_Jaw, Eye_L/R, Eyebrow_L/R…), which can be inspected and posed in the Face tab and in animations.\n\nBlendshapes appear when imported from a glTF with Blender shape keys and are included in glTF exports; the game IGB format cannot store them."
HELP = "Open a Crash Nitro Kart IGB file, either loose or from the disc's ASSETS.GFC archive (Archive tab).\n\nBones: click a joint in the view or a name in the tree to display its skin weights (blue: zero, red: full). Animations: select a clip and press Play.\n\nExport glTF sends meshes, bones, weights, textures and animations to Blender (File > Import > glTF 2.0). After editing, export glTF with skinning and keep mesh and bone names. Open the original IGB here, choose “Import glTF…”, then “Save .igb…”. The original skeleton is preserved; vertices retain the strongest bone influences supported by the file.\n\nReplace textures with PNG files in the Texture tab. Images are converted to the original dimensions and colors."


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {}


def save_settings(settings: dict) -> None:
    try:
        SETTINGS.write_text(json.dumps(settings, indent=1))
    except OSError:
        pass


class Shader:
    """The OpenGL 2.0 program: a skin through its bones' matrices (or a rigid mesh through one), lit from the
    camera, its texture, or the selected bone's weights as colours."""
    _sigs = {
        "glCreateShader": (ctypes.c_uint, [ctypes.c_uint]),
        "glShaderSource": (None, [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p]),
        "glCompileShader": (None, [ctypes.c_uint]),
        "glGetShaderiv": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]),
        "glGetShaderInfoLog": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p]),
        "glCreateProgram": (ctypes.c_uint, []),
        "glAttachShader": (None, [ctypes.c_uint, ctypes.c_uint]),
        "glBindAttribLocation": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_char_p]),
        "glLinkProgram": (None, [ctypes.c_uint]),
        "glGetProgramiv": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]),
        "glUseProgram": (None, [ctypes.c_uint]),
        "glGetUniformLocation": (ctypes.c_int, [ctypes.c_uint, ctypes.c_char_p]),
        "glUniformMatrix4fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_ubyte, ctypes.c_void_p]),
        "glUniform1i": (None, [ctypes.c_int, ctypes.c_int]),
        "glUniform3f": (None, [ctypes.c_int] + [ctypes.c_float] * 3),
        "glVertexAttribPointer": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_ubyte, ctypes.c_int,
                                         ctypes.c_void_p]),
        "glEnableVertexAttribArray": (None, [ctypes.c_uint]),
        "glDisableVertexAttribArray": (None, [ctypes.c_uint]),
    }
    VERTEX = b"""#version 120
uniform mat4 bones[%d];
uniform mat4 rigid;
uniform int skinned;
uniform int heat;
uniform int sel;
uniform int lit;
uniform vec3 light;
attribute vec4 joints;
attribute vec4 weights;
attribute vec3 normal;
vec3 ramp(float w) {
    vec3 cold = vec3(0.08, 0.12, 0.45), mid = vec3(0.1, 0.85, 0.2), hot = vec3(1.0, 0.15, 0.1);
    return w < 0.5 ? mix(cold, mid, w * 2.0) : mix(mid, hot, (w - 0.5) * 2.0);
}
void main() {
    mat4 m = rigid;
    if (skinned != 0) {
        m = bones[int(joints.x)] * weights.x + bones[int(joints.y)] * weights.y
          + bones[int(joints.z)] * weights.z + bones[int(joints.w)] * weights.w;
    }
    vec4 s = m * vec4(gl_Vertex.xyz, 1.0);
    gl_Position = gl_ModelViewProjectionMatrix * vec4(s.xyz, 1.0);
    float l = 1.0;
    if (lit != 0) {
        vec3 n = (m * vec4(normal, 0.0)).xyz;
        float len = length(n);
        l = len > 0.0001 ? 0.45 + 0.65 * abs(dot(n / len, light)) : 1.0;
    }
    vec4 c = gl_Color;
    if (heat != 0) {
        float w = 0.0;
        if (int(joints.x) == sel) w += weights.x;
        if (int(joints.y) == sel) w += weights.y;
        if (int(joints.z) == sel) w += weights.z;
        if (int(joints.w) == sel) w += weights.w;
        c = vec4(ramp(clamp(w, 0.0, 1.0)), 1.0);
    }
    gl_TexCoord[0] = gl_MultiTexCoord0;
    gl_FrontColor = vec4(c.rgb * l, c.a);
}
""" % MAX_BONES
    FRAGMENT = b"""#version 120
uniform sampler2D tex;
uniform int textured;
uniform int blended;
void main() {
    vec4 c = textured != 0 ? texture2D(tex, gl_TexCoord[0].st) * gl_Color : gl_Color;
    if (blended != 0) {  // translucent or added: its alpha and colour mix with what is behind
        if (c.a < 0.004) discard;
        gl_FragColor = c;
        return;
    }
    if (c.a < 0.35) discard;
    gl_FragColor = vec4(c.rgb, 1.0);
}
"""

    def __init__(self, lib):
        get = lib.wglGetProcAddress
        get.argtypes, get.restype = [ctypes.c_char_p], ctypes.c_void_p
        for name, (res, args) in self._sigs.items():
            addr = get(name.encode())
            if not addr:
                raise OSError(f"{name} missing")
            setattr(self, name[2:], ctypes.WINFUNCTYPE(res, *args)(addr))
        self.program = self.CreateProgram()
        for kind, src in ((0x8B31, self.VERTEX), (0x8B30, self.FRAGMENT)):
            sh = self.CreateShader(kind)
            self.ShaderSource(sh, 1, ctypes.byref(ctypes.c_char_p(src)), None)
            self.CompileShader(sh)
            ok = ctypes.c_int()
            self.GetShaderiv(sh, 0x8B81, ctypes.byref(ok))
            if not ok.value:
                log = ctypes.create_string_buffer(2048)
                self.GetShaderInfoLog(sh, 2048, None, log)
                raise OSError(log.value.decode("latin-1", "replace"))
            self.AttachShader(self.program, sh)
        self.BindAttribLocation(self.program, 1, b"joints")
        self.BindAttribLocation(self.program, 2, b"weights")
        self.BindAttribLocation(self.program, 3, b"normal")
        self.LinkProgram(self.program)
        ok = ctypes.c_int()
        self.GetProgramiv(self.program, 0x8B82, ctypes.byref(ok))
        if not ok.value:
            raise OSError("shader link")
        self.loc = {n: self.GetUniformLocation(self.program, n.encode())
                    for n in ("bones", "rigid", "skinned", "heat", "sel", "lit", "light", "tex", "textured",
                              "blended")}


class GpuMesh:
    """A mesh's arrays for OpenGL: positions (rewritten when blend shapes move), normals, texcoords, colours, the
    four heaviest bones and weights, triangles."""

    def __init__(self, m: igb_model.Mesh, place: list = IDENTITY):
        """place: what puts the vertices in the model (a part that moves with a bone is in that bone's space)."""
        self.mesh = m
        n = len(m.pos)
        pos = m.pos if place is IDENTITY else [igb_model.point(p, place) for p in m.pos]
        nrm = m.nrm if place is IDENTITY or not m.nrm else [igb_model.direction(v, place) for v in m.nrm]
        self.base = array.array("f", [v for p in pos for v in p])
        self.posa = array.array("f", self.base)
        nrm = array.array("f", [v for p in (nrm or [(0.0, 0.0, 0.0)] * n) for v in p])
        uv = array.array("f", [v for t in (m.uv or [(0.0, 0.0)] * n) for v in t])
        k = getattr(m, "color_scale", 2.0) / 255.0  # PS2 colours: 128 is 1.0; Xbox: full range
        col = array.array("f", [min(1.0, c * k) for cc in (m.col or [(255, 255, 255, 255)] * n) for c in cc]
                          if m.col else [1.0] * (4 * n))
        joints, weights = array.array("f"), array.array("f")
        for i in range(n):
            vw = m.weights[i] if m.weights is not None else [(max(0, m.bone), 1.0)]
            top = sorted(vw, key=lambda x: -x[1])[:4]
            total = sum(w for _, w in top) or 1.0
            top += [(0, 0.0)] * (4 - len(top))
            joints.extend(float(min(j, MAX_BONES - 1)) for j, _ in top)
            weights.extend(w / total for _, w in top)
        idx = array.array("I", [i for t in m.tris for i in t])
        self.count = len(idx)
        self.pos = (ctypes.c_float * max(1, 3 * n)).from_buffer(self.posa)
        self.nrm = (ctypes.c_float * max(1, 3 * n)).from_buffer(nrm)
        self.uv = (ctypes.c_float * max(1, 2 * n)).from_buffer(uv)
        self.col = (ctypes.c_float * max(1, 4 * n)).from_buffer(col)
        self.joints = (ctypes.c_float * max(1, 4 * n)).from_buffer(joints)
        self.weights = (ctypes.c_float * max(1, 4 * n)).from_buffer(weights)
        self.idx = (ctypes.c_uint * max(1, self.count)).from_buffer(idx)
        self._keep = (nrm, uv, col, joints, weights, idx)
        self.shape_weights: tuple = ()

    def blend(self, weights: list[float]) -> None:
        """The blend shapes' deltas added at their weights."""
        w = tuple(weights)
        if w == self.shape_weights:
            return
        self.shape_weights = w
        pos = self.posa
        pos[:] = self.base
        for k, (_, deltas) in enumerate(self.mesh.shapes):  # (a skin's: in the model's space as its vertices)
            f = w[k] if k < len(w) else 0.0
            if f:
                for i, d in enumerate(deltas):
                    if d[0] or d[1] or d[2]:
                        pos[3 * i] += d[0] * f
                        pos[3 * i + 1] += d[1] * f
                        pos[3 * i + 2] += d[2] * f


class View(ttk.Frame):
    """The 3D view: an orbit camera round the model (Z up), the meshes, the bones on top."""

    def __init__(self, parent, app: "Viewer"):
        super().__init__(parent)
        self.app = app
        self.canvas = tk.Frame(self, width=640, height=480, background="#1e1f24", takefocus=1)
        self.canvas.pack(fill="both", expand=True)
        # A file with pictures and nothing to draw in 3D (a font, an image) shows its first picture here instead.
        self.image_panel = tk.Label(self, background="#1e1f24", foreground="#ccc", compound="top")
        self.preview_photo: tk.PhotoImage | None = None
        self.gl: GL | None = None
        self.sh: Shader | None = None
        self.hdc = self.hglrc = None
        self.gdi32 = None
        self.gpu: dict[int, GpuMesh] = {}
        self.textures: dict[int, int] = {}
        self.target = [0.0, 0.0, 0.5]
        self.yaw, self.pitch, self.dist = 1.25, 0.25, 3.0  # from the front (the characters look down +Y)
        self.drag: tuple | None = None
        self.moved = False
        self.cam = None
        self.size = (1, 1)
        self.offset = [0.0, 0.0, 0.0]  # how far the pose shown has moved the model from its rest (followed)
        self.message = ""
        c = self.canvas
        c.bind("<Map>", lambda e: self.after_idle(self.start_gl))
        c.bind("<Configure>", lambda e: self.draw())
        c.bind("<ButtonPress-1>", lambda e: self.press(e, "turn"))
        c.bind("<ButtonPress-3>", lambda e: self.press(e, "pan"))
        c.bind("<ButtonPress-2>", lambda e: self.press(e, "pan"))
        c.bind("<B1-Motion>", self.motion)
        c.bind("<B3-Motion>", self.motion)
        c.bind("<B2-Motion>", self.motion)
        c.bind("<ButtonRelease-1>", self.release)
        c.bind("<ButtonRelease-3>", lambda e: setattr(self, "drag", None))
        c.bind("<ButtonRelease-2>", lambda e: setattr(self, "drag", None))
        c.bind("<MouseWheel>", self.wheel)
        c.bind("<Double-Button-1>", lambda e: self.frame_model())
        c.bind("<KeyPress-f>", lambda e: self.frame_model())

    # OpenGL.

    def start_gl(self) -> None:
        if self.hglrc:
            return
        if sys.platform != "win32":
            self.app.status(tr("The 3D view requires Windows OpenGL, which is unavailable on this system."))
            return
        try:
            self.gl = GL()
            self.gl.lib.glPointSize.argtypes, self.gl.lib.glPointSize.restype = [ctypes.c_float], None
            self.gl.PointSize = self.gl.lib.glPointSize
            user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
            user32.GetDC.argtypes, user32.GetDC.restype = [ctypes.c_void_p], ctypes.c_void_p
            gdi32.ChoosePixelFormat.argtypes = [ctypes.c_void_p, ctypes.POINTER(PIXELFORMATDESCRIPTOR)]
            gdi32.SetPixelFormat.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(PIXELFORMATDESCRIPTOR)]
            gdi32.SwapBuffers.argtypes = [ctypes.c_void_p]
            self.gdi32 = gdi32
            self.hdc = user32.GetDC(self.canvas.winfo_id())
            pfd = PIXELFORMATDESCRIPTOR(nSize=ctypes.sizeof(PIXELFORMATDESCRIPTOR), nVersion=1,
                                        dwFlags=0x4 | 0x20 | 0x1, iPixelType=0, cColorBits=32, cDepthBits=24,
                                        cAlphaBits=8)
            fmt = gdi32.ChoosePixelFormat(self.hdc, ctypes.byref(pfd))
            if not fmt or not gdi32.SetPixelFormat(self.hdc, fmt, ctypes.byref(pfd)):
                raise OSError("pixel format")
            self.hglrc = self.gl.wglCreateContext(self.hdc)
            if not self.hglrc or not self.gl.wglMakeCurrent(self.hdc, self.hglrc):
                raise OSError("OpenGL context")
            self.sh = Shader(self.gl.lib)
        except (OSError, AttributeError) as e:
            self.gl = self.sh = None
            self.hglrc = None
            self.app.status(tr("OpenGL unavailable ({0}): the 3D view is disabled; import and export remain available.",
                               e))
            return
        self.draw()

    def current(self) -> bool:
        return bool(self.gl and self.hglrc and self.gl.wglMakeCurrent(self.hdc, self.hglrc))

    def show_picture(self, texture) -> None:
        """Show a picture in place of the 3D view (None: back to the 3D view)."""
        if texture is None:
            self.preview_photo = None
            self.image_panel.configure(image="", text="")
            if self.image_panel.winfo_ismapped():
                self.image_panel.pack_forget()
                self.canvas.pack(fill="both", expand=True)
            return
        side = max(256, min(self.winfo_width(), self.winfo_height()) - 40)
        self.preview_photo = photo(texture.w, texture.h, texture.rgba, side)
        self.image_panel.configure(image=self.preview_photo, text=f"{texture.name}  {texture.w}×{texture.h}")
        if not self.image_panel.winfo_ismapped():
            self.canvas.pack_forget()
            self.image_panel.pack(fill="both", expand=True)

    def reset(self) -> None:
        """A new model: its arrays and textures made again when drawn."""
        if self.textures and self.current():
            ids = (ctypes.c_uint * len(self.textures))(*self.textures.values())
            self.gl.DeleteTextures(len(self.textures), ids)
        self.textures = {}
        self.gpu = {}

    def texture(self, k: int) -> int:
        model = self.app.model
        if k < 0 or model is None or k >= len(model.textures):
            return 0
        if k not in self.textures:
            t = model.textures[k]
            tex = ctypes.c_uint()
            gl = self.gl
            gl.GenTextures(1, ctypes.byref(tex))
            gl.BindTexture(GL_TEXTURE_2D, tex.value)
            filt = GL_NEAREST if self.app.pixel_filter() else GL_LINEAR
            for p, v in ((GL_TEXTURE_MIN_FILTER, filt), (GL_TEXTURE_MAG_FILTER, filt),
                         (GL_TEXTURE_WRAP_S, GL_REPEAT), (GL_TEXTURE_WRAP_T, GL_REPEAT)):
                gl.TexParameteri(GL_TEXTURE_2D, p, v)
            gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1)
            gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, t.w, t.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, t.rgba)
            self.textures[k] = tex.value
        return self.textures[k]

    def drop_texture(self, k: int) -> None:
        if k in self.textures and self.current():
            self.gl.DeleteTextures(1, (ctypes.c_uint * 1)(self.textures.pop(k)))

    # The camera.

    def frame_model(self) -> None:
        model = self.app.model
        if model is None:
            return
        shown = [m for m in model.meshes if self.app.visible(m)]
        lo, hi = bounds_of(model, shown)
        if not shown and not model.bones:
            pts = [p for pts, _ in self.app.scene_paths(every=True) for p in pts]
            if pts:
                lo = tuple(min(p[k] for p in pts) for k in range(3))
                hi = tuple(max(p[k] for p in pts) for k in range(3))
        self.offset = self.pose_offset()
        self.target = [(a + b) / 2 + o for a, b, o in zip(lo, hi, self.offset)]
        size = max(1e-3, max(b - a for a, b in zip(lo, hi)))
        self.dist = size * 1.6
        self.draw()

    def pose_offset(self) -> list[float]:
        """Where the pose shown has taken the model's main bone (the one most of the skin hangs on) from its rest:
        the diorama's animations put Tiny where he stands in the diorama, far from where he was modelled."""
        model = self.app.model
        if model is None or not model.bones:
            return [0.0, 0.0, 0.0]
        count = [0] * len(model.bones)
        for m in model.meshes:
            for vw in m.weights or ():
                for b, w in vw:
                    if w > 0.5 and b < len(count):
                        count[b] += 1
        ref = max(range(len(count)), key=count.__getitem__) if any(count) else 0
        pose = self.app.pose()
        if not pose or ref >= len(pose):
            return [0.0, 0.0, 0.0]
        return [pose[ref][12 + k] - model.bones[ref].bind[12 + k] for k in range(3)]

    def follow(self) -> None:
        """The camera moved with the model when another pose takes it elsewhere."""
        off = self.pose_offset()
        self.target = [t + n - o for t, n, o in zip(self.target, off, self.offset)]
        self.offset = off
        self.draw()

    def eye(self) -> list[float]:
        cp = math.cos(self.pitch)
        return [self.target[0] + self.dist * cp * math.cos(self.yaw),
                self.target[1] + self.dist * cp * math.sin(self.yaw),
                self.target[2] + self.dist * math.sin(self.pitch)]

    def basis(self) -> tuple[list, list, list, list]:
        e = self.eye()
        f = [t - x for t, x in zip(self.target, e)]
        n = math.sqrt(sum(v * v for v in f)) or 1.0
        f = [v / n for v in f]
        r = [f[1], -f[0], 0.0]  # f x up (0, 0, 1)
        n = math.sqrt(sum(v * v for v in r)) or 1.0
        r = [v / n for v in r] if n > 1e-6 else [1.0, 0.0, 0.0]
        u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
        return e, f, r, u

    def press(self, e, mode: str) -> None:
        self.canvas.focus_set()
        self.drag = (mode, e.x, e.y, self.yaw, self.pitch, list(self.target))
        self.moved = False

    def motion(self, e) -> None:
        if not self.drag:
            return
        mode, x0, y0, yaw, pitch, target = self.drag
        dx, dy = e.x - x0, e.y - y0
        if abs(dx) + abs(dy) > 3:
            self.moved = True
        if mode == "turn":
            self.yaw = yaw - dx * 0.01
            self.pitch = max(-1.55, min(1.55, pitch + dy * 0.01))
        else:
            _, _, r, u = self.basis()
            k = self.dist * 0.0015
            self.target = [t - r[i] * dx * k + u[i] * dy * k for i, t in enumerate(target)]
        self.draw()

    def release(self, e) -> None:
        if self.drag and not self.moved:
            self.pick(e.x, e.y)
        self.drag = None

    def wheel(self, e) -> None:
        self.dist *= 0.88 if e.delta > 0 else 1 / 0.88
        self.draw()

    def project(self, p) -> tuple[float, float, float] | None:
        """A point on the screen (x, y in pixels, its depth), None behind the camera."""
        e, f, r, u = self.basis()
        d = [p[k] - e[k] for k in range(3)]
        z = sum(d[k] * f[k] for k in range(3))
        if z < 1e-4:
            return None
        w, h = self.size
        top = math.tan(FOV / 2)
        x = sum(d[k] * r[k] for k in range(3)) / z / (top * w / h)
        y = sum(d[k] * u[k] for k in range(3)) / z / top
        return (x + 1) / 2 * w, (1 - y) / 2 * h, z

    def pick(self, x: int, y: int) -> None:
        """The bone whose joint is nearest the click (within 12 pixels)."""
        model = self.app.model
        if model is None or not model.bones or not self.app.bones_var.get():
            return
        pose = self.app.pose()
        best, best_d = None, 144.0
        for i in range(len(model.bones)):
            s = self.project(pose[i][12:15])
            if s is None:
                continue
            d = (s[0] - x) ** 2 + (s[1] - y) ** 2
            if d < best_d:
                best, best_d = i, d
        if best is not None:
            self.app.select_bone(best)

    # Drawing.

    def draw(self, size: tuple[int, int] | None = None) -> None:
        if not self.current():
            return
        gl, app = self.gl, self.app
        w, h = size or (max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height()))
        self.size = (w, h)
        gl.Viewport(0, 0, w, h)
        gl.ClearColor(0.12, 0.125, 0.145, 1.0)
        gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        model = app.model
        near = max(1e-3, self.dist * 0.01)
        gl.MatrixMode(GL_PROJECTION)
        gl.LoadIdentity()
        top = near * math.tan(FOV / 2)
        gl.Frustum(-top * w / h, top * w / h, -top, top, near, near * 20000)
        gl.MatrixMode(GL_MODELVIEW)
        e, f, r, u = self.basis()
        view = [r[0], u[0], -f[0], 0.0, r[1], u[1], -f[1], 0.0, r[2], u[2], -f[2], 0.0,
                -sum(r[k] * e[k] for k in range(3)), -sum(u[k] * e[k] for k in range(3)),
                sum(f[k] * e[k] for k in range(3)), 1.0]
        gl.LoadMatrixf((ctypes.c_float * 16)(*view))
        gl.Enable(GL_DEPTH_TEST)
        gl.DepthFunc(GL_LEQUAL)
        gl.Disable(GL_CULL_FACE)
        gl.Disable(GL_BLEND)
        if app.grid_var.get():
            self.draw_grid(model)
        if model is not None:
            pose = app.pose()
            if app.mesh_var.get():
                self.draw_meshes(model, pose, f)
            if app.bones_var.get() and model.bones:
                self.draw_bones(model, pose)
            self.draw_paths(model)
        if size is None:
            self.gdi32.SwapBuffers(self.hdc)

    def draw_grid(self, model) -> None:
        gl = self.gl
        lo, hi = bounds_of(model, [m for m in model.meshes if self.app.visible(m)]) if model else \
            ((-1, -1, 0), (1, 1, 1))
        size = max(hi[0] - lo[0], hi[1] - lo[1], 1e-3)
        step = 10 ** math.floor(math.log10(size / 2))
        n = int(size / step) + 2
        cx, cy = round(self.target[0] / step) * step, round(self.target[1] / step) * step
        z = lo[2] + self.offset[2] if model and model.meshes else 0.0
        gl.Begin(GL_LINES)
        for k in range(-n, n + 1):
            c = 0.32 if k else 0.45
            gl.Color4f(c, c, c + 0.03, 1.0)
            gl.Vertex3f(cx + k * step, cy - n * step, z)
            gl.Vertex3f(cx + k * step, cy + n * step, z)
            gl.Vertex3f(cx - n * step, cy + k * step, z)
            gl.Vertex3f(cx + n * step, cy + k * step, z)
        gl.End()

    def draw_meshes(self, model: igb_model.Model, pose: list | None, fwd: list) -> None:
        gl, sh, app = self.gl, self.sh, self.app
        if sh is None:
            return
        skins = model.skin_matrices(pose)[:MAX_BONES]
        palette = (ctypes.c_float * (16 * max(1, len(skins))))(*[v for m in skins or [IDENTITY] for v in m])
        sh.UseProgram(sh.program)
        sh.UniformMatrix4fv(sh.loc["bones"], max(1, len(skins)), 0, palette)
        sh.Uniform1i(sh.loc["lit"], 1 if app.light_var.get() else 0)
        sh.Uniform3f(sh.loc["light"], *fwd)
        sh.Uniform1i(sh.loc["tex"], 0)
        sel = app.bone if app.bone is not None else -1
        heat = 1 if app.heat_var.get() and sel >= 0 else 0
        gl.PolygonMode(GL_FRONT_AND_BACK, GL_LINE if app.wire_var.get() else GL_FILL)
        gl.EnableClientState(GL_VERTEX_ARRAY)
        gl.EnableClientState(GL_COLOR_ARRAY)
        for a in (1, 2, 3):
            sh.EnableVertexAttribArray(a)
        # A track's sky first, as a backdrop that writes no depth: the track shows through it from outside. Then
        # what is solid, then what is translucent (the cut-out of its texture blended, as the scene's blend
        # attributes say) and last what is added (glows, sheens), neither hiding what is behind it.
        lit = 1 if app.light_var.get() else 0
        textured = bool(app.tex_var.get())
        looks = [igb_model.mesh_look(model, m) if textured or m.blend else (None, m.depth_write)
                 for m in model.meshes]
        order = sorted(range(len(model.meshes)), key=lambda k: draw_rank(model.meshes[k], looks[k][0]))
        state = None
        for k in order:
            m = model.meshes[k]
            if not app.visible(m) or not m.tris:
                continue
            blend, zwrite = looks[k]
            want = (is_sky(m), blend, zwrite)
            if want != state:
                state = want
                gl.DepthMask(0 if is_sky(m) or (blend and not zwrite) else 1)
                if blend:
                    gl.Enable(GL_BLEND)
                    gl.BlendFunc(*(BLEND_FACTORS.get(v, GL_ONE) for v in blend))
                else:
                    gl.Disable(GL_BLEND)
                sh.Uniform1i(sh.loc["blended"], 1 if blend else 0)
            sh.Uniform1i(sh.loc["lit"], 0 if m.unlit else lit)
            g = self.gpu.get(k)
            if g is None or g.mesh is not m:
                on_bone = not m.skinned and 0 <= m.bone < len(model.bones)
                g = self.gpu[k] = GpuMesh(m, model.bones[m.bone].bind if on_bone else IDENTITY)
            if m.shapes:
                g.blend(app.shape_weights(k))
            skinned = m.skinned or 0 <= m.bone < len(model.bones)
            # (more bones than the shader takes: drawn in the rest pose)
            sh.Uniform1i(sh.loc["skinned"], 1 if skinned and len(model.bones) <= MAX_BONES else 0)
            rigid = app.rigid_matrix(m) if not skinned else IDENTITY
            sh.UniformMatrix4fv(sh.loc["rigid"], 1, 0, (ctypes.c_float * 16)(*rigid))
            sh.Uniform1i(sh.loc["heat"], heat if m.skinned or m.bone >= 0 else 0)
            sh.Uniform1i(sh.loc["sel"], sel)
            tex = self.texture(m.texture) if app.tex_var.get() and m.uv and not (heat and skinned) else 0
            if tex:
                gl.Enable(GL_TEXTURE_2D)
                gl.BindTexture(GL_TEXTURE_2D, tex)
                gl.EnableClientState(GL_TEXTURE_COORD_ARRAY)
                gl.TexCoordPointer(2, GL_FLOAT, 0, g.uv)
            else:
                gl.Disable(GL_TEXTURE_2D)
                gl.DisableClientState(GL_TEXTURE_COORD_ARRAY)
            sh.Uniform1i(sh.loc["textured"], 1 if tex else 0)
            gl.VertexPointer(3, GL_FLOAT, 0, g.pos)
            gl.ColorPointer(4, GL_FLOAT, 0, g.col)
            sh.VertexAttribPointer(1, 4, GL_FLOAT, 0, 0, g.joints)
            sh.VertexAttribPointer(2, 4, GL_FLOAT, 0, 0, g.weights)
            sh.VertexAttribPointer(3, 3, GL_FLOAT, 0, 0, g.nrm)
            gl.DrawElements(GL_TRIANGLES, g.count, GL_UNSIGNED_INT, g.idx)
        gl.DepthMask(1)
        gl.Disable(GL_BLEND)
        sh.Uniform1i(sh.loc["blended"], 0)
        for a in (1, 2, 3):
            sh.DisableVertexAttribArray(a)
        gl.DisableClientState(GL_TEXTURE_COORD_ARRAY)
        gl.DisableClientState(GL_COLOR_ARRAY)
        gl.DisableClientState(GL_VERTEX_ARRAY)
        gl.Disable(GL_TEXTURE_2D)
        gl.PolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        sh.UseProgram(0)

    def draw_bones(self, model: igb_model.Model, pose: list) -> None:
        gl, app = self.gl, self.app
        sel = app.bone
        far = self.dist * 50
        pts = [p[12:15] for p in pose]
        ok = [all(abs(v - t) < far for v, t in zip(p, self.target)) for p in pts]
        reach = app.skeleton_reach()
        for i, b in enumerate(model.bones):  # a helper bone parked far away (a prop put out of sight)
            if 0 <= b.parent < len(pts) and i not in app.weighted_bones() and                     math.dist(pts[i], pts[b.parent]) > reach:
                ok[i] = False
        gl.Disable(GL_DEPTH_TEST)
        gl.LineWidth(2.0)
        gl.Begin(GL_LINES)
        for i, b in enumerate(model.bones):
            p = b.parent
            if p < 0 or not ok[i] or not ok[p]:
                continue
            if i == sel:
                gl.Color4f(1.0, 0.85, 0.1, 1.0)
            elif p == sel:
                gl.Color4f(1.0, 0.55, 0.15, 1.0)
            else:
                gl.Color4f(0.25, 0.85, 1.0, 1.0)
            gl.Vertex3f(*pts[p])
            gl.Vertex3f(*pts[i])
        gl.End()
        gl.PointSize(6.0)
        gl.Begin(GL_POINTS)
        for i in range(len(model.bones)):
            if ok[i] and i != sel:
                gl.Color4f(0.9, 0.95, 1.0, 1.0)
                gl.Vertex3f(*pts[i])
        gl.End()
        if sel is not None and 0 <= sel < len(pts) and ok[sel]:
            gl.PointSize(11.0)
            gl.Begin(GL_POINTS)
            gl.Color4f(1.0, 0.85, 0.1, 1.0)
            gl.Vertex3f(*pts[sel])
            gl.End()
            # Its axes (x red, y green, z blue).
            m = pose[sel]
            k = self.dist * 0.06
            gl.Begin(GL_LINES)
            for axis, col in ((0, (1.0, 0.25, 0.25)), (1, (0.3, 1.0, 0.3)), (2, (0.35, 0.5, 1.0))):
                d = m[axis * 4:axis * 4 + 3]
                n = math.sqrt(sum(v * v for v in d)) or 1.0
                gl.Color4f(*col, 1.0)
                gl.Vertex3f(*pts[sel])
                gl.Vertex3f(*[pts[sel][j] + d[j] / n * k for j in range(3)])
            gl.End()
        gl.PointSize(1.0)
        gl.LineWidth(1.0)
        gl.Enable(GL_DEPTH_TEST)

    def draw_paths(self, model: igb_model.Model) -> None:
        """A scene clip's animated nodes: each one's path, and its axes where it is now (cameras, helpers). Only
        for a file of such nodes alone: in a track the moving parts show themselves."""
        if any(m.tris for m in model.meshes):
            return
        paths = self.app.scene_paths()
        if not paths:
            return
        gl = self.gl
        gl.Disable(GL_DEPTH_TEST)
        gl.LineWidth(1.5)
        for pts, now in paths:
            gl.Color4f(1.0, 0.75, 0.2, 1.0)
            gl.Begin(GL_LINES)
            for a, b in zip(pts, pts[1:]):
                gl.Vertex3f(*a)
                gl.Vertex3f(*b)
            gl.End()
            k = self.dist * 0.05
            o = now[12:15]
            gl.Begin(GL_LINES)
            for axis, col in ((0, (1.0, 0.25, 0.25)), (1, (0.3, 1.0, 0.3)), (2, (0.35, 0.5, 1.0))):
                d = now[axis * 4:axis * 4 + 3]
                n = math.sqrt(sum(v * v for v in d)) or 1.0
                gl.Color4f(*col, 1.0)
                gl.Vertex3f(*o)
                gl.Vertex3f(*[o[j] + d[j] / n * k for j in range(3)])
            gl.End()
            gl.PointSize(8.0)
            gl.Begin(GL_POINTS)
            gl.Color4f(1.0, 1.0, 1.0, 1.0)
            gl.Vertex3f(*o)
            gl.End()
        gl.PointSize(1.0)
        gl.LineWidth(1.0)
        gl.Enable(GL_DEPTH_TEST)

    def snapshot(self, w: int, h: int) -> tuple[int, int, bytes] | None:
        """The view drawn into a framebuffer of w x h (not on screen): RGBA rows from the top."""
        if not self.current():
            return None
        gl = self.gl
        get = gl.lib.wglGetProcAddress
        get.argtypes, get.restype = [ctypes.c_char_p], ctypes.c_void_p
        u, vp = ctypes.c_uint, ctypes.c_void_p

        def fn(name, *args):
            addr = get(name.encode())
            if not addr:
                raise OSError(f"{name} missing")
            return ctypes.WINFUNCTYPE(None, *args)(addr)
        try:
            gen_fb, bind_fb = fn("glGenFramebuffers", ctypes.c_int, vp), fn("glBindFramebuffer", u, u)
            gen_rb, bind_rb = fn("glGenRenderbuffers", ctypes.c_int, vp), fn("glBindRenderbuffer", u, u)
            storage = fn("glRenderbufferStorage", u, u, ctypes.c_int, ctypes.c_int)
            attach = fn("glFramebufferRenderbuffer", u, u, u, u)
            del_fb, del_rb = fn("glDeleteFramebuffers", ctypes.c_int, vp), fn("glDeleteRenderbuffers", ctypes.c_int, vp)
        except OSError:
            return None
        fb, rb = ctypes.c_uint(), (ctypes.c_uint * 2)()
        gen_fb(1, ctypes.byref(fb))
        gen_rb(2, rb)
        bind_fb(0x8D40, fb.value)
        bind_rb(0x8D41, rb[0])
        storage(0x8D41, 0x8058, w, h)
        attach(0x8D40, 0x8CE0, 0x8D41, rb[0])
        bind_rb(0x8D41, rb[1])
        storage(0x8D41, 0x81A6, w, h)
        attach(0x8D40, 0x8D00, 0x8D41, rb[1])
        buf = (ctypes.c_ubyte * (w * h * 4))()
        keep = self.size
        try:
            self.draw((w, h))
            gl.PixelStorei(GL_PACK_ALIGNMENT, 1)
            gl.ReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, buf)
        finally:
            bind_fb(0x8D40, 0)
            del_rb(2, rb)
            del_fb(1, ctypes.byref(fb))
            self.size = keep
        data = bytearray(b"".join(bytes(buf[(h - 1 - y) * w * 4:(h - y) * w * 4]) for y in range(h)))
        data[3::4] = b"\xff" * (w * h)
        return w, h, bytes(data)

    def destroy(self) -> None:
        self.reset()
        if self.gl and self.hglrc:
            self.gl.wglMakeCurrent(None, None)
            self.gl.wglDeleteContext(self.hglrc)
            self.hglrc = None
        super().destroy()


def is_sky(m: igb_model.Mesh) -> bool:
    """A track's sky dome, horizon or clouds (not a skylight)."""
    name = m.name.lower()
    return "sky" in name and "light" not in name


# Alchemy's blend factors in OpenGL's.
BLEND_FACTORS = {0: 0, 1: 1, 2: 0x0300, 3: 0x0301, 4: 0x0302, 5: 0x0303, 6: 0x0306, 7: 0x0307, 8: 0x0304, 9: 0x0305,
                 10: 0x0308}


def draw_rank(m: igb_model.Mesh, blend: tuple | None) -> int:
    """When a mesh is drawn: the sky (solid, then its see-through layers), solid, translucent, added."""
    if is_sky(m):
        return 1 if blend else 0
    if not blend:
        return 2
    return 4 if blend[1] == 1 else 3


def bounds_of(model: igb_model.Model | None, meshes: list) -> tuple[tuple, tuple]:
    """The box round the meshes: round the biggest one and those near it (a prop the rest pose leaves far away,
    like the diorama's dumbbell, left out)."""
    if model is None:
        return (-1.0, -1.0, 0.0), (1.0, 1.0, 1.0)
    ground = [m for m in meshes if not is_sky(m)]  # a track's sky dome round everything
    meshes = ground or meshes
    meshes = [m for m in meshes if m.tris] or meshes  # (a billboard the game fills has no place of its own)
    if len(meshes) > 12:
        # A track or a level: where its triangles are (each mesh sampled by how many it has, so the detailed play
        # area counts more than a horizon, a beach or a moon of a few huge triangles), the middle 90% each way.
        pts = []
        for m in meshes:
            place = model.bones[m.bone].bind if 0 <= m.bone < len(model.bones) else \
                (IDENTITY if m.skinned else m.matrix)
            pts += [igb_model.point(p, place) for p in igb_model.drawn_points(m, max(4, min(600, len(m.tris) // 2)))]
        if pts:
            cut = len(pts) // 20
            lo, hi = [], []
            for k in range(3):
                vs = sorted(p[k] for p in pts)
                margin = (vs[len(vs) - 1 - cut] - vs[cut]) * 0.1
                lo.append(vs[cut] - margin)
                hi.append(vs[len(vs) - 1 - cut] + margin)
            return tuple(lo), tuple(hi)
    boxes = []
    for m in sorted(meshes, key=lambda m: -len(m.pos)):
        place = model.bones[m.bone].bind if 0 <= m.bone < len(model.bones) else \
            (IDENTITY if m.skinned else m.matrix)
        ps = [igb_model.point(p, place) for p in igb_model.drawn_points(m, 500)]
        if ps:
            boxes.append(ps)
    pts = []
    if boxes:
        main = boxes[0]
        lo = [min(p[k] for p in main) for k in range(3)]
        hi = [max(p[k] for p in main) for k in range(3)]
        mid = [(a + b) / 2 for a, b in zip(lo, hi)]
        size = max(max(b - a for a, b in zip(lo, hi)), 1e-3)
        for ps in boxes:
            c = [sum(p[k] for p in ps) / len(ps) for k in range(3)]
            if ps is main or max(abs(c[k] - mid[k]) for k in range(3)) < 2 * size:
                pts += ps
    if not pts:
        pts = [tuple(b.bind[12:15]) for b in model.bones if max(abs(v) for v in b.bind[12:15]) < 100]
    if not pts:
        return (-1.0, -1.0, 0.0), (1.0, 1.0, 1.0)
    return tuple(min(p[k] for p in pts) for k in range(3)), tuple(max(p[k] for p in pts) for k in range(3))


def raw_insert(box: tk.Listbox, text: str) -> None:
    """A line into a list as it is (file and bone names are not to be translated)."""
    box.tk.call(box._w, "insert", "end", text)


def raw_label(label, text: str) -> None:
    """A label's text as it is (already translated, with names in it)."""
    label.tk.call(label._w, "configure", "-text", text)


def raw_text(tree: ttk.Treeview, iid: str, text: str) -> None:
    tree.tk.call(tree._w, "item", iid, "-text", text)


def photo(w: int, h: int, rgba: bytes, side: int) -> tk.PhotoImage:
    """A picture for Tk, at most side x side (shrunk by whole steps, or blown up by whole steps)."""
    ph = tk.PhotoImage(data=base64.b64encode(png_util.png_bytes(w, h, rgba)).decode("ascii"), format="png")
    big = max(w, h)
    if big > side:
        k = -(-big // side)
        return ph.subsample(k, k)
    if big * 2 <= side:
        k = side // big
        return ph.zoom(k, k)
    return ph


PREVIEW_BYTES = 4096
TEXT_SUFFIXES = (".csv", ".txt", ".ini", ".cfg", ".xml", ".lua", ".dat", ".h", ".ntsc", ".pal", ".sln", ".opt")
FACE_FIELDS = ("Rotation X", "Rotation Y", "Rotation Z", "Translation X", "Translation Y", "Translation Z")


def transform_parents(f: igb_file.IGB) -> dict[int, int]:
    """Each scene node's parent node (the first that lists it)."""
    out: dict[int, int] = {}
    for o in f.objects:
        if isinstance(o, igb_file.Obj) and not isinstance(o, igb_file.External) and o.is_a("igNode"):
            for k in igb_model.node_kids(f, o):
                out.setdefault(k.index, o.index)
    return out


class Viewer(tk.Tk):
    def __init__(self, path: Path | None):
        super().__init__()
        self.title("IGB Viewer — Crash Nitro Kart")
        self.geometry("1320x840")
        self.minsize(1000, 660)
        self.settings = load_settings()
        self.base: igb_model.Model | None = None      # the .igb open (what is saved into)
        self.imported: igb_model.Model | None = None  # a glTF imported over it (what is shown and saved)
        self.model: igb_model.Model | None = None     # what is shown
        self.base_data: bytes | None = None
        self.base_name = ""
        self.base_platform: str | None = None
        self.tex_changes: dict[int, tuple[int, int, bytes]] = {}  # the base's textures replaced by PNGs
        self.gob: cnk_gob.Gob | None = None
        self.gob_entries: list[cnk_gob.Entry] = []
        self.hidden: set[int] = set()
        self.bone: int | None = None
        self.clip: int | None = None
        self.time = 0.0
        self.playing = False
        self.last_tick = time.perf_counter()
        self.shape_vars: dict[int, list[tk.DoubleVar]] = {}
        self.images: dict[str, tk.PhotoImage] = {}
        self.offsets: dict[int, list[float]] = {}  # Face / pose: preview edits per bone
        self.face_bone: int | None = None
        self._paths_cache: dict = {}
        self._parents: dict[int, int] = {}
        self.build()
        self.protocol("WM_DELETE_WINDOW", self.quit_viewer)
        gfc = self.settings.get("igb_gfc")
        if gfc and Path(gfc).is_file():
            self.after(30, lambda: self.open_gob(Path(gfc), quiet=True))
        if path:
            self.after(60, lambda: self.open_path(path))
        self.tick()

    # Layout.

    def build(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Head.TLabel", font=("Segoe UI", 11, "bold"))
        bar = ttk.Frame(self, padding=(6, 6, 6, 2))
        bar.pack(fill="x")
        ttk.Button(bar, text="Open .igb…", command=self.ask_open).pack(side="left")
        ttk.Button(bar, text="Open ASSETS.GFC…", command=self.ask_gob).pack(side="left", padx=(4, 0))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(bar, text="Export glTF…", command=self.export_gltf).pack(side="left")
        ttk.Button(bar, text="Export OBJ…", command=self.export_obj).pack(side="left", padx=(4, 0))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(bar, text="Import glTF…", command=self.import_gltf).pack(side="left")
        self.undo_button = ttk.Button(bar, text="Discard import", command=self.drop_import, state="disabled")
        self.undo_button.pack(side="left", padx=(4, 0))
        self.save_button = ttk.Button(bar, text="Save .igb…", command=self.save_igb, state="disabled")
        self.save_button.pack(side="left", padx=(4, 0))
        ttk.Button(bar, text="?", width=3, command=self.help).pack(side="right")
        self.language_choice = i18n.selector(bar, self.settings, save_settings, self.reopen)
        self.language_choice.pack(side="right", padx=(0, 6))
        self.title_label = ttk.Label(self, text="No file open", style="Head.TLabel", padding=(8, 2))
        self.title_label.pack(fill="x")
        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=6, pady=4)
        side = ttk.Frame(body)
        body.add(side, weight=0)
        right = ttk.Frame(body)
        body.add(right, weight=1)
        # The selector above the sidebar reaches every tab, however narrow the sidebar is.
        self.tab_choice = ttk.Combobox(side, state="readonly")
        self.tab_choice.pack(fill="x", pady=(0, 4))
        self.tab_choice.bind("<<ComboboxSelected>>", lambda e: self.tabs.select(self.tab_choice.current()))
        left = ttk.Notebook(side, width=380)
        left.pack(fill="both", expand=True)
        self.tabs = left
        self.build_archive(left)
        self.build_meshes(left)
        self.build_bones(left)
        self.build_anims(left)
        self.build_face(left)
        self.build_shapes(left)
        self.build_textures(left)
        self.inspector = igb_inspector.Inspector(left)
        left.add(self.inspector, text="IGB data")
        self.inspector.set_file(None)
        self.tab_choice.configure(values=[left.tab(t, "text") for t in left.tabs()])
        self.tab_choice.current(0)
        left.bind("<<NotebookTabChanged>>", lambda e: self.tab_choice.current(left.index("current")))
        opts = ttk.Frame(right)
        opts.pack(fill="x")
        self.mesh_var = tk.BooleanVar(value=True)
        self.tex_var = tk.BooleanVar(value=True)
        self.light_var = tk.BooleanVar(value=True)
        self.wire_var = tk.BooleanVar(value=False)
        self.bones_var = tk.BooleanVar(value=True)
        self.heat_var = tk.BooleanVar(value=True)
        self.grid_var = tk.BooleanVar(value=True)
        for text, var in (("Mesh", self.mesh_var), ("Texture", self.tex_var), ("Lighting", self.light_var),
                          ("Wireframe", self.wire_var), ("Bones", self.bones_var),
                          ("Selected bone weights", self.heat_var), ("Grid", self.grid_var)):
            ttk.Checkbutton(opts, text=text, variable=var, command=self.redraw).pack(side="left", padx=(0, 8))
        ttk.Button(opts, text="Frame model", command=lambda: self.view.frame_model()).pack(side="right")
        self.view = View(right, self)
        self.view.pack(fill="both", expand=True, pady=(4, 0))
        ttk.Label(right, text="Left: orbit (click a joint to select its bone) — right: pan — wheel: zoom — "
                              "double-click or F: frame model", foreground="#666").pack(fill="x")
        self.status_label = ttk.Label(self, text="", relief="sunken", anchor="w", padding=(6, 2))
        self.status_label.pack(fill="x", side="bottom")

    def build_archive(self, nb: ttk.Notebook) -> None:
        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="Archive")
        self.gob_label = ttk.Label(f, text="Open ASSETS.GFC to browse models, tracks, images and other files.",
                                   wraplength=350, justify="left")
        self.gob_label.pack(fill="x")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(6, 0))
        self.category_choice = ttk.Combobox(row, state="readonly", width=16,
                                            values=[tr(c) for c in cnk_assets.CATEGORIES])
        self.category_choice.pack(side="left")
        cats = list(cnk_assets.CATEGORIES)
        saved = self.settings.get("igb_category")
        self.category_choice.current(cats.index(saved) if saved in cats else 1)
        self.category_choice.bind("<<ComboboxSelected>>", lambda e: self.fill_gob())
        ttk.Button(row, text="All", command=lambda: (self.category_choice.current(0), self.fill_gob())).pack(
            side="left", padx=(4, 0))
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 4))
        ttk.Label(row, text="Search:").pack(side="left")
        self.filter_var = tk.StringVar(value=self.settings.get("igb_search", ""))
        ttk.Entry(row, textvariable=self.filter_var).pack(side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Button(row, text="Reset", command=lambda: self.filter_var.set("")).pack(side="left", padx=(4, 0))
        self.filter_var.trace_add("write", lambda *a: self.fill_gob())
        lf = ttk.Frame(f)
        lf.pack(fill="both", expand=True)
        self.gob_list = tk.Listbox(lf, activestyle="dotbox", exportselection=False)
        sb = ttk.Scrollbar(lf, command=self.gob_list.yview)
        self.gob_list.configure(yscrollcommand=sb.set)
        self.gob_list.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.gob_list.bind("<Double-Button-1>", lambda e: self.open_from_gob())
        self.gob_list.bind("<Return>", lambda e: self.open_from_gob())
        self.gob_count = ttk.Label(f, text="", foreground="#666")
        self.gob_count.pack(fill="x")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Open", command=self.open_from_gob).pack(side="left")
        ttk.Button(row, text="Extract file…", command=self.extract_from_gob).pack(side="left", padx=(4, 0))
        self.gob_preview = tk.Text(f, height=7, wrap="none", state="disabled", font=("Consolas", 8))
        self.gob_preview.pack(fill="x", pady=(4, 0))

    def build_meshes(self, nb: ttk.Notebook) -> None:
        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="Mesh")
        ttk.Label(f, text="Click a checkbox to show or hide a mesh. glTF and OBJ exports include visible meshes.",
                  wraplength=350, justify="left").pack(fill="x")
        cols = ("vis", "verts", "tris", "kind")
        self.mesh_tree = ttk.Treeview(f, columns=cols, show="tree headings", selectmode="browse", height=12)
        self.mesh_tree.heading("#0", text="Mesh")
        self.mesh_tree.heading("vis", text="")
        self.mesh_tree.heading("verts", text="Vertices")
        self.mesh_tree.heading("tris", text="Triangles")
        self.mesh_tree.heading("kind", text="Type")
        self.mesh_tree.column("#0", width=130)
        self.mesh_tree.column("vis", width=26, anchor="center", stretch=False)
        self.mesh_tree.column("verts", width=55, anchor="e", stretch=False)
        self.mesh_tree.column("tris", width=60, anchor="e", stretch=False)
        self.mesh_tree.column("kind", width=90, stretch=False)
        self.mesh_tree.pack(fill="both", expand=True, pady=(6, 0))
        self.mesh_tree.bind("<ButtonRelease-1>", self.mesh_click)
        self.mesh_info = ttk.Label(f, text="", wraplength=350, justify="left", foreground="#444")
        self.mesh_info.pack(fill="x", pady=(6, 0))
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Show all", command=lambda: self.show_meshes(True)).pack(side="left")
        ttk.Button(row, text="Best LOD only", command=lambda: self.show_meshes(False)).pack(side="left",
                                                                                         padx=(4, 0))

    def build_bones(self, nb: ttk.Notebook) -> None:
        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="Bones")
        self.bone_tree = ttk.Treeview(f, columns=("bm",), show="tree headings", selectmode="browse")
        self.bone_tree.heading("#0", text="Bone")
        self.bone_tree.heading("bm", text="Matrix")
        self.bone_tree.column("#0", width=230)
        self.bone_tree.column("bm", width=60, anchor="e", stretch=False)
        sb = ttk.Scrollbar(f, command=self.bone_tree.yview)
        self.bone_tree.configure(yscrollcommand=sb.set)
        lower = ttk.Frame(f)
        lower.pack(side="bottom", fill="x")
        self.bone_info = ttk.Label(lower, text="", wraplength=350, justify="left", foreground="#444")
        self.bone_info.pack(fill="x", pady=(6, 0))
        ttk.Label(lower, text=HEAT_HELP, foreground="#666").pack(fill="x")
        self.bone_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.bone_tree.bind("<<TreeviewSelect>>", self.bone_picked)

    def build_anims(self, nb: ttk.Notebook) -> None:
        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="Animations")
        lf = ttk.Frame(f)
        lf.pack(fill="both", expand=True)
        self.anim_list = tk.Listbox(lf, activestyle="dotbox", exportselection=False)
        sb = ttk.Scrollbar(lf, command=self.anim_list.yview)
        self.anim_list.configure(yscrollcommand=sb.set)
        self.anim_list.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.anim_list.bind("<<ListboxSelect>>", lambda e: self.anim_picked())
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(6, 0))
        self.play_button = ttk.Button(row, text="▶ Play", width=9, command=self.toggle_play)
        self.play_button.pack(side="left")
        ttk.Button(row, text="Rest pose", command=self.rest_pose).pack(side="left", padx=(4, 0))
        ttk.Label(row, text="Speed:").pack(side="left", padx=(10, 2))
        self.speed_var = tk.StringVar(value="1×")
        ttk.Combobox(row, textvariable=self.speed_var, values=("0.25×", "0.5×", "1×", "2×"), width=6,
                     state="readonly").pack(side="left")
        self.time_var = tk.DoubleVar(value=0.0)
        self.time_scale = ttk.Scale(f, from_=0.0, to=1.0, variable=self.time_var, command=self.scrub)
        self.time_scale.pack(fill="x", pady=(6, 0))
        self.time_label = ttk.Label(f, text="rest pose")
        self.time_label.pack(fill="x")

    def build_face(self, nb: ttk.Notebook) -> None:
        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="Face / pose")
        ttk.Label(f, text="Expressions use the model's actual bones. Edits preview on top of the animation and do "
                          "not change the original file.", wraplength=350, justify="left").pack(fill="x")
        prow = ttk.Frame(f)
        prow.pack(fill="x", pady=(4, 0))
        ttk.Label(prow, text="Expression").pack(side="left")
        self.expression_choice = ttk.Combobox(prow, state="readonly", width=30)
        self.expression_choice.pack(side="left", fill="x", expand=True, padx=4)
        self.expression_choice.bind("<<ComboboxSelected>>", lambda e: self.expression_picked())
        ttk.Button(prow, text="Capture frame", command=self.capture_expression).pack(side="left")
        self.expressions: list[tuple[str, dict, dict]] = []
        self.expression: dict = {}
        self.face_only = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Facial bones only", variable=self.face_only, command=self.fill_face).pack(
            anchor="w", pady=(4, 0))
        lf = ttk.Frame(f)
        lf.pack(fill="both", expand=True, pady=(4, 0))
        self.face_list = tk.Listbox(lf, height=8, activestyle="dotbox", exportselection=False)
        sb = ttk.Scrollbar(lf, command=self.face_list.yview)
        self.face_list.configure(yscrollcommand=sb.set)
        self.face_list.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.face_list.bind("<<ListboxSelect>>", lambda e: self.face_picked())
        self.face_info = ttk.Label(f, text="", wraplength=350, justify="left", foreground="#444")
        self.face_info.pack(fill="x", pady=(4, 0))
        self.face_vars: list[tk.DoubleVar] = []
        self.face_scales: list[ttk.Scale] = []
        self.face_values: list[ttk.Label] = []
        grid = ttk.Frame(f)
        grid.pack(fill="x")
        for k, name in enumerate(FACE_FIELDS):
            ttk.Label(grid, text=name, width=14).grid(row=k, column=0, sticky="w")
            v = tk.DoubleVar(value=0.0)
            sc = ttk.Scale(grid, from_=-180.0 if k < 3 else -1.0, to=180.0 if k < 3 else 1.0, variable=v,
                           length=190, command=lambda x, k=k: self.face_moved(k))
            sc.grid(row=k, column=1, sticky="we", padx=4)
            val = ttk.Label(grid, text="0", width=7)
            val.grid(row=k, column=2, sticky="e")
            self.face_vars.append(v)
            self.face_scales.append(sc)
            self.face_values.append(val)
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Reset bone", command=self.face_reset_bone).pack(side="left")
        ttk.Button(row, text="Reset all", command=self.face_reset_all).pack(side="left", padx=(4, 0))
        self.face_indices: list[int] = []

    def build_shapes(self, nb: ttk.Notebook) -> None:
        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="Blendshape")
        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Button(top, text="Reset all", command=self.zero_shapes).pack(side="left")
        holder = ttk.Frame(f)
        holder.pack(fill="both", expand=True, pady=(6, 0))
        self.shape_canvas = tk.Canvas(holder, highlightthickness=0, background="#f5f5f5")
        sb = ttk.Scrollbar(holder, command=self.shape_canvas.yview)
        self.shape_canvas.configure(yscrollcommand=sb.set)
        self.shape_canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.shape_frame = ttk.Frame(self.shape_canvas)
        self.shape_canvas.create_window((0, 0), window=self.shape_frame, anchor="nw")
        self.shape_frame.bind("<Configure>", lambda e: self.shape_canvas.configure(
            scrollregion=self.shape_canvas.bbox("all")))

    def build_textures(self, nb: ttk.Notebook) -> None:
        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="Texture")
        self.texture_tab = f
        self.tex_list = tk.Listbox(f, height=6, exportselection=False)
        self.tex_list.pack(fill="x")
        self.tex_list.bind("<<ListboxSelect>>", lambda e: self.tex_picked())
        self.tex_preview = tk.Label(f, anchor="center", background="#f0f0f0")
        self.tex_preview.pack(fill="both", expand=True, pady=6)
        self.tex_info = ttk.Label(f, text="", wraplength=350, justify="left", foreground="#444")
        self.tex_info.pack(fill="x")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="3D filtering:").pack(side="left")
        self.filter_choice = ttk.Combobox(row, state="readonly", width=10, values=[tr("Linear"), tr("Pixel")])
        self.filter_choice.current(1 if self.settings.get("igb_pixel") else 0)
        self.filter_choice.pack(side="left", padx=(4, 0))
        self.filter_choice.bind("<<ComboboxSelected>>", lambda e: self.filter_changed())
        ttk.Button(row, text="Enlarge…", command=self.enlarge_texture).pack(side="left", padx=(8, 0))
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Export PNG…", command=self.export_png).pack(side="left")
        ttk.Button(row, text="Replace with PNG…", command=self.replace_png).pack(side="left", padx=(4, 0))

    def status(self, text: str) -> None:
        raw_label(self.status_label, text)

    def redraw(self) -> None:
        if hasattr(self, "view"):
            self.view.draw()

    def pixel_filter(self) -> bool:
        return hasattr(self, "filter_choice") and self.filter_choice.current() == 1

    def filter_changed(self) -> None:
        self.settings["igb_pixel"] = self.pixel_filter()
        save_settings(self.settings)
        self.view.reset()
        self.redraw()

    # Opening.

    def ask_open(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Open a model",
                                          initialdir=self.settings.get("igb_dir") or None,
                                          filetypes=[("Models, archives and images",
                                                      "*.igb *.glb *.gltf *.gfc *.png *.tga"),
                                                     ("Alchemy .igb", "*.igb"), ("glTF", "*.glb *.gltf"),
                                                     ("CNK archives", "*.gfc *.GFC"), ("All files", "*.*")])
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path) -> None:
        self.settings["igb_dir"] = str(path.parent)
        save_settings(self.settings)
        suffix = path.suffix.lower()
        if suffix in (".glb", ".gltf"):
            self.open_gltf_alone(path)
            return
        if suffix == ".gfc":
            self.open_gob(path)
            return
        try:
            data = path.read_bytes()
        except OSError as e:
            messagebox.showerror("Open", tr("Could not read the file: {0}", e), parent=self)
            return
        if suffix in (".png", ".tga"):
            self.show_image(data, path.name, str(path))
            return
        self.load_igb(data, path.name, str(path))

    def load_igb(self, data: bytes, name: str, where: str, platform: str | None = None) -> bool:
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            model = igb_model.from_igb(data, name if "/" in name else where.replace("\\", "/"), platform)
        except (igb_file.IgbError, igb_model.ModelError, ValueError, KeyError, IndexError, struct.error) as e:
            messagebox.showerror("Open", tr("{0}: could not read this IGB ({1}).", name, e), parent=self)
            return False
        finally:
            self.config(cursor="")
        model.source = name
        self.base, self.base_data, self.base_name, self.imported = model, data, Path(name).name, None
        self.base_platform = model.platform
        self.tex_changes = {}
        self.show(model)
        plat = tr(igb_model.PLATFORM_NAMES.get(model.platform, model.platform))
        raw_label(self.title_label, f"{Path(name).name}  —  {where}  ·  {plat}")
        msg = tr("Opened {0}: {1} bones, {2} meshes, {3} textures, {4} animations.", Path(name).name,
                 len(model.bones), len(model.meshes), len(model.textures), len(model.clips))
        if model.notes:
            msg += "  " + model.notes[0] + (f" (+{len(model.notes) - 1})" if len(model.notes) > 1 else "")
        self.status(msg)
        if not model.meshes and model.textures and not model.clips:  # a font or an image-only file
            self.tabs.select(self.tabs.tabs().index(str(self.tex_list.master)))
        return True

    def show_image(self, data: bytes, name: str, where: str) -> None:
        """A PNG or TGA (loose or from the archive) on its own, in the Texture tab."""
        try:
            w, h, rgba = cnk_assets.image(data, name)
        except (ValueError, png_util.PngError) as e:
            messagebox.showerror("Open", str(e), parent=self)
            return
        model = igb_model.Model()
        model.source = name
        model.textures = [igb_model.Texture(Path(name).name, w, h, rgba)]
        self.base = self.base_data = self.imported = None
        self.base_name = ""
        self.tex_changes = {}
        self.show(model)
        raw_label(self.title_label, f"{Path(name).name}  —  {where}")
        self.status(tr("{0} — {1}×{2} original pixels", Path(name).name, w, h))
        self.tabs.select(self.tabs.tabs().index(str(self.tex_list.master)))

    def open_gltf_alone(self, path: Path) -> None:
        try:
            model = igb_gltf.load(path)
        except (igb_gltf.GltfError, ValueError, KeyError, IndexError, OSError) as e:
            messagebox.showerror("Open", tr("{0}: could not read glTF ({1}).", path.name, e), parent=self)
            return
        self.base = self.base_data = None
        self.imported = None
        self.base_name = ""
        self.tex_changes = {}
        self.show(model)
        raw_label(self.title_label, f"{path.name}  —  {path}")
        self.status(tr("Opened {0}: {1} bones, {2} meshes, {3} blendshapes, {4} animations. To write to an IGB, "
                       "open that IGB first, then choose “Import glTF…”.", path.name, len(model.bones),
                       len(model.meshes), sum(len(m.shapes) for m in model.meshes), len(model.clips)))

    def show(self, model: igb_model.Model) -> None:
        """A model in the view and the tabs."""
        self.model = model
        self.view.reset()
        self.bone = None
        self.clip = None
        self.time = 0.0
        self.playing = False
        self.offsets = {}
        self.face_bone = None
        self._paths_cache = {}
        f = getattr(model, "igb", None)
        self._parents = transform_parents(f) if f is not None else {}
        self.play_button.configure(text="▶ Play")
        best = min((m.lod for m in model.meshes if m.lod != igb_model.SHADOW), default=0)
        self.hidden = {k for k, m in enumerate(model.meshes) if m.lod != best or m.effect}
        self.fill_meshes()
        self.fill_bones()
        self.fill_anims()
        self.fill_face()
        self.fill_shapes()
        self.fill_expressions()
        self.fill_textures()
        self.inspector.set_file(f, getattr(model, "notes", ()))
        picture_only = not model.meshes and bool(model.textures)
        self.view.show_picture(model.textures[0] if picture_only else None)
        if picture_only:
            self.tabs.select(self.texture_tab)
        self.undo_button.configure(state="normal" if self.imported is not None else "disabled")
        self.save_button.configure(state="normal" if self.base is not None and
                                   (self.imported is not None or self.tex_changes) else "disabled")
        self.view.frame_model()
        motion = getattr(model, "scene_motion", None)
        if motion is not None and not model.bones and model.clips and                 any(m.transforms and m.tris for m in model.meshes):
            # A track or a prop: its moving parts (clouds, fans, doors) play from the start.
            self.anim_list.selection_set(0)
            self.anim_picked()

    # The archive.

    def ask_gob(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Open a Crash Nitro Kart archive",
                                          initialdir=str(Path(self.settings["igb_gfc"]).parent)
                                          if self.settings.get("igb_gfc") else None,
                                          filetypes=[("CNK archives", "*.gfc *.GFC *.gob *.GOB"),
                                                     ("All files", "*.*")])
        if path:
            path = Path(path)
            if path.suffix.lower() == ".gob":
                path = next((path.with_suffix(x) for x in (".GFC", ".gfc") if path.with_suffix(x).is_file()), path)
            self.open_gob(path)

    def open_gob(self, path: Path, quiet: bool = False) -> None:
        try:
            gob = cnk_gob.Gob(path)
        except (OSError, cnk_gob.GobError, ValueError) as e:
            if not quiet:
                messagebox.showerror("Archive", tr("Could not open {0}: {1}", path.name, e), parent=self)
            return
        self.gob = gob
        self.settings["igb_gfc"] = str(path)
        save_settings(self.settings)
        plat = tr(igb_model.PLATFORM_NAMES.get(gob.platform, gob.platform))
        raw_label(self.gob_label, tr("{0}\n{1} files, {2} IGBs. Double-click to open.", path, len(gob.files),
                                     len(gob.igbs())) + f"  ·  {plat}")
        self.fill_gob()
        if not quiet:
            self.tabs.select(0)

    def fill_gob(self) -> None:
        if self.gob is None:
            return
        words = self.filter_var.get().strip().lower().split()
        k = self.category_choice.current()
        category = cnk_assets.CATEGORIES[k] if 0 <= k < len(cnk_assets.CATEGORIES) else "All"
        self.settings["igb_search"] = self.filter_var.get()
        self.settings["igb_category"] = category
        files = sorted(self.gob.files, key=lambda e: e.path.lower())
        self.gob_entries = [e for e in files if cnk_assets.category_match(e.path, category)
                            and all(w in e.path.lower() for w in words)]
        self.gob_list.delete(0, "end")
        for e in self.gob_entries:
            raw_insert(self.gob_list, f"{e.path}   ({max(1, e.size // 1024)} KB)")
        raw_label(self.gob_count, tr("{0} / {1} files visible", len(self.gob_entries), len(files)))

    def gob_selected(self) -> cnk_gob.Entry | None:
        sel = self.gob_list.curselection()
        return self.gob_entries[sel[0]] if sel and sel[0] < len(self.gob_entries) else None

    def preview_text(self, text: str) -> None:
        self.gob_preview.configure(state="normal")
        self.gob_preview.delete("1.0", "end")
        self.gob_preview.insert("end", text)
        self.gob_preview.configure(state="disabled")

    def open_from_gob(self) -> None:
        e = self.gob_selected()
        if e is None:
            return
        try:
            data = self.gob.read(e)
        except (OSError, cnk_gob.GobError, ValueError) as ex:
            messagebox.showerror("Archive", f"{e.path}: {ex}", parent=self)
            return
        suffix = Path(e.path).suffix.lower()
        plat = getattr(self.gob, "platform", None)
        if suffix == ".igb":
            self.preview_text("")
            self.load_igb(data, e.path, f"ASSETS.GOB: {e.path}", plat)
        elif suffix in (".png", ".tga"):
            self.preview_text("")
            self.show_image(data, e.path, f"ASSETS.GOB: {e.path}")
        else:  # text or bytes: a look, and the whole file through «Extract file…»
            head = data[:PREVIEW_BYTES]
            printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in head)
            if suffix in TEXT_SUFFIXES or (head and printable > 0.95 * len(head)):
                body = head.decode("latin-1")
            else:
                body = "\n".join(f"{o:08X}  {head[o:o + 16].hex(' '):47}  "
                                 + "".join(chr(b) if 32 <= b < 127 else "." for b in head[o:o + 16])
                                 for o in range(0, min(len(head), 1024), 16))
            self.preview_text(tr("{0}\n{1} bytes · data preview; full extraction available", e.path, len(data))
                              + "\n\n" + body)

    def extract_from_gob(self) -> None:
        e = self.gob_selected()
        if e is None:
            return
        suffix = Path(e.path).suffix or ".bin"
        path = filedialog.asksaveasfilename(parent=self, title="Extract the file", initialfile=Path(e.path).name,
                                            initialdir=self.settings.get("igb_dir") or None,
                                            defaultextension=suffix, filetypes=[("All files", "*.*")])
        if path:
            try:
                Path(path).write_bytes(self.gob.read(e))
            except (OSError, cnk_gob.GobError) as ex:
                messagebox.showerror("Extract", str(ex), parent=self)
                return
            self.status(tr("Extracted {0}.", Path(path).name))

    # Meshes.

    def visible(self, m: igb_model.Mesh) -> bool:
        model = self.model
        if model is None:
            return False
        try:
            k = model.meshes.index(m)
        except ValueError:
            return False
        return k not in self.hidden

    def fill_meshes(self) -> None:
        t = self.mesh_tree
        t.delete(*t.get_children())
        model = self.model
        for k, m in enumerate(model.meshes if model else []):
            if m.skinned:
                kind = tr("skin")
            elif m.bone >= 0:
                kind = tr("on a bone")
            else:
                kind = tr("rigid")
            if m.effect:
                kind = tr("effect sprite")
            elif m.lod == igb_model.SHADOW:
                kind = tr("shadow")
            elif m.lod:
                kind += f", LOD {m.lod}"
            t.insert("", "end", iid=str(k), values=("☐" if k in self.hidden else "☑", len(m.pos), len(m.tris), kind))
            raw_text(t, str(k), m.name)
        raw_label(self.mesh_info, "")

    def mesh_click(self, e) -> None:
        row = self.mesh_tree.identify_row(e.y)
        if not row:
            return
        k = int(row)
        m = self.model.meshes[k]
        if self.mesh_tree.identify_column(e.x) == "#1":
            self.hidden ^= {k}
            self.mesh_tree.set(row, "vis", "☐" if k in self.hidden else "☑")
            self.redraw()
        tex = self.model.textures[m.texture].name if 0 <= m.texture < len(self.model.textures) else tr("none")
        lines = [m.name, tr("Texture: {0}", tex)]
        if m.skinned:
            lines.append(tr("Skinned to {0} bones", len({b for vw in m.weights for b, w in vw if w > 0})))
        elif 0 <= m.bone < len(self.model.bones):
            lines.append(tr("Follows bone {0}", self.model.bones[m.bone].name))
        else:
            lines.append(tr("Fixed (does not follow bones)"))
        if m.shapes:
            lines.append(tr("Blendshapes: {0}", len(m.shapes)))
        raw_label(self.mesh_info, "\n".join(lines))

    def show_meshes(self, everything: bool) -> None:
        if self.model is None:
            return
        best = min((m.lod for m in self.model.meshes if m.lod != igb_model.SHADOW), default=0)
        self.hidden = set() if everything else {k for k, m in enumerate(self.model.meshes) if m.lod != best}
        self.fill_meshes()
        self.redraw()

    # Bones.

    def fill_bones(self) -> None:
        t = self.bone_tree
        t.delete(*t.get_children())
        model = self.model
        if model is None:
            return
        for i, b in enumerate(model.bones):
            parent = str(b.parent) if 0 <= b.parent < i else ""
            t.insert(parent, "end", iid=str(i), values=(b.bm if b.bm >= 0 else "",), open=True)
            raw_text(t, str(i), b.name)
        raw_label(self.bone_info, tr("{0} bones. Select one here or click its joint in the view.", len(model.bones))
                  if model.bones else tr("This model has no bones."))

    def bone_picked(self, _e=None) -> None:
        sel = self.bone_tree.selection()
        if not sel:
            return
        i = int(sel[0])
        if i == self.bone:
            return
        self.bone = i
        self.describe_bone()
        self.redraw()

    def select_bone(self, i: int) -> None:
        self.bone = i
        self.bone_tree.selection_set(str(i))
        self.bone_tree.see(str(i))
        self.describe_bone()
        if i in self.face_indices:
            k = self.face_indices.index(i)
            self.face_list.selection_clear(0, "end")
            self.face_list.selection_set(k)
            self.face_list.see(k)
            self.face_picked()
        self.redraw()

    def describe_bone(self) -> None:
        model, i = self.model, self.bone
        if model is None or i is None or i >= len(model.bones):
            return
        b = model.bones[i]
        verts = 0
        for m in model.meshes:
            if m.skinned:
                verts += sum(1 for vw in m.weights if any(k == i and w > 0 for k, w in vw))
        parent = model.bones[b.parent].name if 0 <= b.parent < len(model.bones) else tr("None")
        kids = [c.name for c in model.bones if c.parent == i]
        p = b.bind[12:15]
        lines = [b.name, tr("Parent: {0}", parent), tr("Children: {0}", len(kids)), tr("Moves {0} vertices", verts),
                 tr("Rest position: {0:.3f}, {1:.3f}, {2:.3f}", p[0], p[1], p[2])]
        if b.bm < 0 and model.igb is not None:
            lines.append(tr("No skinning matrix: this is a helper (IK or attachment) and does not deform the skin."))
        raw_label(self.bone_info, "\n".join(lines))
        self.status(tr("Selected bone: {0}", b.name))

    # Animations.

    def fill_anims(self) -> None:
        self.anim_list.delete(0, "end")
        for c in self.model.clips if self.model else []:
            raw_insert(self.anim_list, f"{c.name}   ({c.length:.2f} s)")
        raw_label(self.time_label, tr("rest pose"))

    def anim_picked(self) -> None:
        sel = self.anim_list.curselection()
        if not sel:
            return
        self.clip = sel[0]
        self.time = 0.0
        c = self.model.clips[self.clip]
        self.time_scale.configure(to=max(0.01, c.length))
        self.time_var.set(0.0)
        if isinstance(c, igb_scene.SceneClip) and not self.model.bones:
            self.status(tr("Animated node path and axes; select a clip."))
        if not self.playing:
            self.toggle_play()
        self.view.follow()

    def toggle_play(self) -> None:
        if self.clip is None and self.model and self.model.clips:
            self.anim_list.selection_set(0)
            self.anim_picked()
            return
        self.playing = not self.playing and self.clip is not None
        self.play_button.configure(text="⏸ Pause" if self.playing else "▶ Play")
        self.last_tick = time.perf_counter()

    def rest_pose(self) -> None:
        self.clip = None
        self.playing = False
        self.play_button.configure(text="▶ Play")
        self.anim_list.selection_clear(0, "end")
        raw_label(self.time_label, tr("rest pose"))
        self.view.follow()

    def scrub(self, value) -> None:
        if self.clip is None:
            return
        self.time = float(value)
        self.update_time_label()
        if not self.playing:
            self.redraw()

    def update_time_label(self) -> None:
        if self.clip is not None and self.model:
            c = self.model.clips[self.clip]
            raw_label(self.time_label, f"{c.name}: {self.time:.2f} / {c.length:.2f} s")

    def current_clip(self):
        model = self.model
        if model is None or self.clip is None or self.clip >= len(model.clips):
            return None
        return model.clips[self.clip]

    def pose(self) -> list | None:
        model = self.model
        if model is None or not model.bones:
            return []
        clip = self.current_clip()
        base = [b.bind for b in model.bones]
        animated = clip is not None and not isinstance(clip, igb_scene.SceneClip)
        if animated:
            try:
                base = clip.pose(self.time)
            except (IndexError, ValueError, ZeroDivisionError):
                animated = False
        if self.expression:
            base = igb_model.apply_locals(model.bones, base, self.expression)
        if self.offsets:
            base = igb_model.offset_pose(model.bones, base, self.offsets)
        path = getattr(model, "actor_path", ())
        if animated and path and model.igb is not None:
            # The clip moves the character relative to where it stands in the scene (a trophy's FootPivot turns
            # and carries it while it dances).
            motion, (phase, at) = getattr(model, "scene_motion", None), self.motion_at()
            place = motion.world(path, phase, at) if motion is not None and phase is not None else                 igb_model.static_world(model.igb, path)
            base = [igb_model.mul(m, place) for m in base]
        return base

    def weighted_bones(self) -> set[int]:
        """The bones some vertex moves with (cached per model)."""
        model = self.model
        key = id(model)
        if getattr(self, "_weighted_key", None) != key:
            used = set()
            for m in model.meshes if model is not None else ():
                if m.weights:
                    used.update(b for row in m.weights for b, w in row if w > 0)
                if m.bone >= 0:
                    used.add(m.bone)
            self._weighted, self._weighted_key, self._reach = used, key, None
        return self._weighted

    def skeleton_reach(self) -> float:
        """How big the skinned skeleton is: a bone link longer than this is not part of the body."""
        self.weighted_bones()
        if self._reach is None:
            model = self.model
            pts = [model.bones[i].bind[12:15] for i in self._weighted if i < len(model.bones)] or                 [b.bind[12:15] for b in model.bones] or [(0.0, 0.0, 0.0)]
            size = max(max(p[k] for p in pts) - min(p[k] for p in pts) for k in range(3))
            self._reach = max(size * 1.5, 1e-3)
        return self._reach

    def scene_phase(self) -> int | None:
        """The scene clip chosen, if a scene clip (cameras, helpers) is what plays."""
        clip = self.current_clip()
        return clip.scene_phase if isinstance(clip, igb_scene.SceneClip) else None

    def motion_phase(self) -> int | None:
        """The scene-animation phase playing: the scene clip's, or the one that goes with the skeletal clip (props
        such as the yo-yo or the laptop's lid move with the character)."""
        phase = self.scene_phase()
        if phase is not None:
            return phase
        return self.motion_at()[0]

    def motion_at(self) -> tuple[int | None, float]:
        """The scene-animation phase playing and the time within it: a chained clip's segment picks the phase
        that goes with the clip playing in it, at the time within that clip."""
        phase = self.scene_phase()
        if phase is not None:
            return phase, self.time
        clip, index, at = self.current_clip(), self.clip, self.time
        if isinstance(clip, igb_model.SequenceClip):
            k, at = clip.segment(self.time)
            index, clip = clip.parts[k][0], clip.parts[k][1]
        if clip is None:
            return None, at
        return igb_model.clip_phase(getattr(self.model, "scene_motion", None), clip, index), at

    def rigid_matrix(self, m: igb_model.Mesh) -> list:
        """A rigid mesh's place: moved by the scene animation playing when its transforms are animated."""
        motion, (phase, at) = getattr(self.model, "scene_motion", None), self.motion_at()
        if motion is None or not m.transforms:
            return m.matrix
        if phase is None:  # no clip: the scene's first frame (an animated transform may store no place of its own)
            phase, at = 0, 0.0
        return motion.world(m.transforms, phase, at)

    def node_path(self, index: int) -> tuple[int, ...]:
        """The igTransforms from the root down to a node (itself included)."""
        f = self.model.igb if self.model is not None else None
        out, seen = [], set()
        while index is not None and index not in seen and f is not None:
            seen.add(index)
            if f.objects[index].is_a("igTransform"):
                out.append(index)
            index = self._parents.get(index)
        return tuple(reversed(out))

    def scene_paths(self, every: bool = False) -> list:
        """For the scene clip playing (or every phase): each animated node's path and its matrix now."""
        model = self.model
        motion = getattr(model, "scene_motion", None) if model is not None else None
        if motion is None:
            return []
        phases = range(len(motion.lengths)) if every else ([self.scene_phase()] if self.scene_phase() is not None
                                                           else [])
        out = []
        for phase in phases:
            for index in sorted(i for i, p in motion.channels if p == phase):
                key = (index, phase)
                if key not in self._paths_cache:
                    path = self.node_path(index)
                    length = motion.lengths[phase]
                    count = min(240, max(2, round(length * 30)))
                    self._paths_cache[key] = (path, [tuple(motion.world(path, phase, length * k / (count - 1))[12:15])
                                                     for k in range(count)])
                path, pts = self._paths_cache[key]
                out.append((pts, motion.world(path, phase, self.time if not every else 0.0)))
        return out

    def tick(self) -> None:
        now = time.perf_counter()
        dt, self.last_tick = min(0.1, now - self.last_tick), now
        if self.playing and self.clip is not None and self.model:
            c = self.model.clips[self.clip]
            speed = float(self.speed_var.get().rstrip("×") or 1)
            self.time += dt * speed
            if self.time > c.length:
                self.time = 0.0 if c.length <= 0 else self.time % c.length
            self.time_var.set(self.time)
            self.update_time_label()
            self.redraw()
        self._tick_id = self.after(33, self.tick)

    # Face / pose.

    def fill_expressions(self) -> None:
        """The expression presets found in the file (and the frames captured from it)."""
        model = self.model
        self.expression = {}
        try:
            self.expressions = igb_model.expression_presets(model) if model is not None else []
        except (IndexError, ValueError, ZeroDivisionError):
            self.expressions = []
        self.expression_choice.configure(values=[tr("Neutral")] + [n for n, _, _ in self.expressions])
        self.expression_choice.current(0)
        self.expression_choice.configure(state="readonly" if self.expressions or model and model.bones else
                                         "disabled")

    def expression_picked(self) -> None:
        k = self.expression_choice.current() - 1
        self.expression = {}
        for vs in self.shape_vars.values():
            for v in vs:
                v.set(0.0)
        if 0 <= k < len(self.expressions):
            _, bones, shapes = self.expressions[k]
            self.expression = dict(bones)
            for mesh, weights in shapes.items():
                for v, w in zip(self.shape_vars.get(mesh, []), weights or []):
                    v.set(round(w, 3))
        self.redraw()

    def capture_expression(self) -> None:
        """Keep the face of the frame shown as a preset (this session)."""
        model, clip = self.model, self.current_clip()
        if model is None or clip is None:
            self.status(tr("Choose an animation and a frame first."))
            return
        face = igb_model.facial_bones(model.bones)
        bones = {}
        if face and isinstance(clip, igb_model.IgbClip):
            local = igb_model.local_matrices(model.bones, clip.pose(self.time))
            bones = {i: local[i] for i in face}
        shapes = {}
        for k, m in enumerate(model.meshes):
            w = igb_model.morph_weights(m, self.time % (getattr(m, "morph_length", 0) or 1e9))
            if w is not None:
                shapes[k] = w
        if not bones and not shapes:
            self.status(tr("This model has no facial bones or morph targets."))
            return
        self.expressions.append((tr("Captured: {0} at {1:.2f} s", clip.name, self.time), bones, shapes))
        self.expression_choice.configure(values=[tr("Neutral")] + [n for n, _, _ in self.expressions],
                                         state="readonly")
        self.expression_choice.current(len(self.expressions))
        self.expression_picked()

    def fill_face(self) -> None:
        self.face_list.delete(0, "end")
        model = self.model
        bones = model.bones if model else []
        if not bones:
            self.face_indices = []
            raw_label(self.face_info, tr("This file contains no skeleton."))
            return
        self.face_indices = igb_model.facial_bones(bones) if self.face_only.get() else list(range(len(bones)))
        for i in self.face_indices:
            raw_insert(self.face_list, bones[i].name + ("  *" if i in self.offsets else ""))
        size = max((b - a for a, b in zip(*model.bounds())), default=1.0) or 1.0
        for sc in self.face_scales[3:]:
            sc.configure(from_=-size * 0.25, to=size * 0.25)
        raw_label(self.face_info, "" if self.face_indices else
                  tr("No facial bones. Disable the filter to see all bones."))
        self.face_bone = None
        for v, lab in zip(self.face_vars, self.face_values):
            v.set(0.0)
            lab.configure(text="0")

    def face_picked(self) -> None:
        sel = self.face_list.curselection()
        if not sel and self.face_indices and self.face_list.size():  # nothing chosen yet: the first bone
            self.face_list.selection_set(0)
            sel = (0,)
        if not sel or sel[0] >= len(self.face_indices):
            return
        i = self.face_indices[sel[0]]
        self.face_bone = None  # (no edit while the sliders are set)
        values = self.offsets.get(i, [0.0] * 6)
        for k, (v, lab) in enumerate(zip(self.face_vars, self.face_values)):
            v.set(values[k])
            lab.configure(text=f"{values[k]:.0f}" if k < 3 else f"{values[k]:.3f}")
        self.face_bone = i
        raw_label(self.face_info, tr("{0}\nRotations in degrees; translations in model units. Children follow the "
                                     "bone.", self.model.bones[i].name))
        if self.bone != i:
            self.bone = i
            self.bone_tree.selection_set(str(i))
            self.describe_bone()
        self.redraw()

    def face_moved(self, k: int) -> None:
        v = self.face_vars[k].get()
        self.face_values[k].configure(text=f"{v:.0f}" if k < 3 else f"{v:.3f}")
        i = self.face_bone
        if i is None:
            return
        values = self.offsets.setdefault(i, [0.0] * 6)
        values[k] = v
        if not any(values):
            del self.offsets[i]
        self.redraw()

    def face_changed(self) -> None:
        """Apply every slider to the chosen bone at once."""
        for k in range(len(self.face_vars)):
            self.face_moved(k)

    def zero_face(self) -> None:
        self.face_reset_all()

    def face_reset_bone(self) -> None:
        if self.face_bone is not None:
            self.offsets.pop(self.face_bone, None)
            self.face_picked()

    def face_reset_all(self) -> None:
        self.offsets = {}
        self.expression = {}
        if self.expressions or self.expression_choice.cget("values"):
            self.expression_choice.current(0)
        keep = self.face_list.curselection()
        self.fill_face()
        if keep:
            self.face_list.selection_set(keep[0])
            self.face_picked()
        self.redraw()

    # Blend shapes.

    def fill_shapes(self) -> None:
        for w in self.shape_frame.winfo_children():
            w.destroy()
        self.shape_vars = {}
        model = self.model
        with_shapes = [(k, m) for k, m in enumerate(model.meshes if model else []) if m.shapes]
        if not with_shapes:
            ttk.Label(self.shape_frame, text=NO_SHAPES, wraplength=340, justify="left").pack(fill="x", padx=4,
                                                                                            pady=4)
            return
        for k, m in with_shapes:
            head = ttk.Label(self.shape_frame, style="Head.TLabel")
            raw_label(head, f"{m.name} ({len(m.shapes)})")
            head.pack(fill="x", padx=4, pady=(6, 2))
            start = list(getattr(m, "default_weights", []) or [])
            vars_ = []
            for s, (name, _) in enumerate(m.shapes):
                row = ttk.Frame(self.shape_frame)
                row.pack(fill="x", padx=4)
                lab = ttk.Label(row, width=18)
                raw_label(lab, name)
                lab.pack(side="left")
                v = tk.DoubleVar(value=start[s] if s < len(start) else 0.0)
                val = ttk.Label(row, text=f"{v.get():.2f}", width=5)
                ttk.Scale(row, from_=0.0, to=1.0, variable=v, length=180,
                          command=lambda x, lab=val: (lab.configure(text=f"{float(x):.2f}"), self.redraw())
                          ).pack(side="left", padx=4)
                val.pack(side="left")
                vars_.append(v)
            self.shape_vars[k] = vars_

    def shape_weights(self, k: int) -> list[float]:
        """The sliders' weights; while an animation is chosen, the file's own morph animation (prototype faces)
        drives the targets the sliders leave at zero."""
        sliders = [v.get() for v in self.shape_vars.get(k, [])]
        model = self.model
        if model is None or self.current_clip() is None or not 0 <= k < len(model.meshes):
            return sliders
        mesh = model.meshes[k]
        length = getattr(mesh, "morph_length", 0) or 0
        t = self.time % length if length > 0 else self.time
        played = igb_model.morph_weights(mesh, t)
        if played is None:
            return sliders
        return [sliders[i] if i < len(sliders) and sliders[i] else w for i, w in enumerate(played)]

    def zero_shapes(self) -> None:
        for vs in self.shape_vars.values():
            for v in vs:
                v.set(0.0)
        for row in self.shape_frame.winfo_children():
            kids = row.winfo_children() if isinstance(row, ttk.Frame) else []
            if len(kids) == 3:
                kids[2].configure(text="0.00")
        self.redraw()

    # Textures.

    def is_font(self) -> bool:
        model = self.model
        return bool(model and not model.meshes and model.textures and model.igb is not None)

    def fill_textures(self) -> None:
        self.tex_list.delete(0, "end")
        for k, t in enumerate(self.model.textures if self.model else []):
            mark = "  *" if k in self.tex_changes else ""
            raw_insert(self.tex_list, f"{t.name}   {t.w}×{t.h}{mark}")
        self.tex_preview.configure(image="", background="#1e1f24" if self.is_font() else "#f0f0f0")
        raw_label(self.tex_info, "")
        if self.model and self.model.textures:
            self.tex_list.selection_set(0)
            self.tex_picked()

    def texture_format(self, t: igb_model.Texture) -> str:
        if self.model is not self.base or self.base is None or t.image < 0:
            return ""
        f = self.base.igb
        img = f.objects[t.image]
        fmt, bits = f.get(img, igb_model.IM_FMT, 0), f.get(img, igb_model.IM_BITS, 0)
        names = {igb_model.FMT_DXT1: "DXT1", igb_model.FMT_DXT3: "DXT3", igb_model.FMT_DXT5: "DXT5",
                 igb_model.FMT_L8: "L8", igb_model.FMT_RGBA5551: "RGBA5551"}
        if fmt in names:
            return tr("Stored as: {0}", names[fmt])
        if bits == 8:
            return tr("Stored as: 256 colors")
        if bits == 4:
            return tr("Stored as: 16 colors")
        return tr("Stored as: RGB(A)")

    def tex_picked(self) -> None:
        sel = self.tex_list.curselection()
        if not sel or self.model is None:
            return
        t = self.model.textures[sel[0]]
        if not self.model.meshes:  # the picture shown in place of the 3D view follows the choice
            self.view.show_picture(t)
        try:
            self.images["tex"] = photo(t.w, t.h, t.rgba, 320)
            self.tex_preview.configure(image=self.images["tex"])
        except tk.TclError:
            self.tex_preview.configure(image="")
        users = [m.name for m in self.model.meshes if m.texture == sel[0]]
        lines = [tr("{0} — {1}×{2} original pixels", t.name, t.w, t.h),
                 tr("Used by: {0}", ", ".join(users)) if users else tr("Not used by any mesh")]
        fmt = self.texture_format(t)
        if fmt:
            lines.append(fmt)
        raw_label(self.tex_info, "\n".join(lines))

    def enlarge_texture(self) -> None:
        """The texture at its own pixels, enlarged 100-800% (no smoothing), in a window that scrolls."""
        sel = self.tex_list.curselection()
        if not sel or self.model is None:
            return
        t = self.model.textures[sel[0]]
        win = tk.Toplevel(self)
        win.title("Original pixels enlarged")
        top = ttk.Frame(win, padding=4)
        top.pack(fill="x")
        info = ttk.Label(top)
        raw_label(info, tr("Original: {0}×{1} · Zoom:", t.w, t.h))
        info.pack(side="left")
        zoom = ttk.Combobox(top, state="readonly", width=6, values=("100%", "200%", "300%", "400%", "600%", "800%"))
        zoom.current(min(5, max(0, {1: 5, 2: 3, 3: 2}.get(max(1, 512 // max(t.w, t.h)), 0))))
        zoom.pack(side="left", padx=4)
        holder = ttk.Frame(win)
        holder.pack(fill="both", expand=True)
        canvas = tk.Canvas(holder, background="#1e1f24" if self.is_font() else "#808080", highlightthickness=0)
        xs = ttk.Scrollbar(holder, orient="horizontal", command=canvas.xview)
        ys = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        canvas.pack(fill="both", expand=True)
        base = tk.PhotoImage(data=base64.b64encode(png_util.png_bytes(t.w, t.h, t.rgba)).decode("ascii"),
                             format="png")

        def draw(_e=None):
            k = int(zoom.get().rstrip("%")) // 100
            img = base.zoom(k, k) if k > 1 else base
            canvas.delete("all")
            canvas.create_image(0, 0, image=img, anchor="nw")
            canvas.image = img
            canvas.configure(scrollregion=(0, 0, t.w * k, t.h * k))
        zoom.bind("<<ComboboxSelected>>", draw)
        win.geometry(f"{min(1000, t.w * 4 + 40)}x{min(800, t.h * 4 + 80)}")
        draw()

    def export_png(self) -> None:
        sel = self.tex_list.curselection()
        if not sel or self.model is None:
            return
        t = self.model.textures[sel[0]]
        path = filedialog.asksaveasfilename(parent=self, title="Export the texture", defaultextension=".png",
                                            initialfile=Path(t.name).stem + ".png",
                                            initialdir=self.settings.get("igb_out") or None,
                                            filetypes=[("PNG", "*.png")])
        if path:
            Path(path).write_bytes(png_util.png_bytes(t.w, t.h, t.rgba))
            self.settings["igb_out"] = str(Path(path).parent)
            save_settings(self.settings)
            self.status(tr("Exported {0}.", Path(path).name))

    def replace_png(self) -> None:
        sel = self.tex_list.curselection()
        if not sel or self.model is None:
            return
        if self.base is None:
            messagebox.showinfo("Texture", tr("Open an IGB to replace its textures."), parent=self)
            return
        k = sel[0]
        t = self.model.textures[k]
        path = filedialog.askopenfilename(parent=self, title="Replace the texture with a PNG",
                                          initialdir=self.settings.get("igb_out") or None,
                                          filetypes=[("PNG", "*.png")])
        if not path:
            return
        try:
            w, h, rgba = igb_gltf.rgba_of(Path(path).read_bytes(), Path(path).name)
        except (OSError, ValueError, TypeError) as e:
            messagebox.showerror("Texture", tr("Could not read PNG: {0}", e), parent=self)
            return
        target = k
        if self.model is not self.base:  # an imported model: the base's texture with that name
            target = next((j for j, b in enumerate(self.base.textures) if igb_model.same_texture(b.name, t.name)),
                          -1)
            if target < 0:
                messagebox.showerror("Texture", tr("No texture named “{0}” in the IGB.", t.name), parent=self)
                return
        bt = self.base.textures[target]
        if (w, h) != (bt.w, bt.h):
            if not messagebox.askokcancel("Texture", tr("The PNG is {0}×{1} and the game texture is {2}×{3}. Resize "
                                                        "it to match?", w, h, bt.w, bt.h), parent=self):
                return
        self.tex_changes[target] = (w, h, rgba)
        # What it will look like: through the file's own format and size.
        try:
            data, _ = igb_model.with_textures(self.base, {target: (w, h, rgba)})
            look = igb_model.from_igb(data, self.base.source, self.base_platform).textures[target]
            t.w, t.h, t.rgba = look.w, look.h, look.rgba
        except (igb_model.ModelError, igb_file.IgbError, ValueError) as e:
            del self.tex_changes[target]
            messagebox.showerror("Texture", tr("Could not write the texture: {0}", e), parent=self)
            return
        self.view.drop_texture(k)
        self.fill_textures()
        self.tex_list.selection_clear(0, "end")
        self.tex_list.selection_set(k)
        self.tex_picked()
        self.save_button.configure(state="normal")
        self.redraw()
        self.status(tr("Texture {0} replaced (converted to the game's colors). Choose “Save .igb…” to write it.",
                       t.name))

    # Out.

    def export_gltf(self) -> None:
        if self.model is None:
            return
        stem = Path(self.base_name or self.model.source or tr("model")).stem
        path = filedialog.asksaveasfilename(parent=self, title="Export to glTF", defaultextension=".glb",
                                            initialfile=stem + ".glb",
                                            initialdir=self.settings.get("igb_out") or None,
                                            filetypes=[("Binary glTF", "*.glb"), ("glTF (text)", "*.gltf")])
        if not path:
            return
        meshes = [m for k, m in enumerate(self.model.meshes) if k not in self.hidden]
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            igb_gltf.save(self.model, Path(path), meshes)
        except (OSError, ValueError) as e:
            messagebox.showerror("Export", str(e), parent=self)
            return
        finally:
            self.config(cursor="")
        self.settings["igb_out"] = str(Path(path).parent)
        save_settings(self.settings)
        self.status(tr("Exported {0}: {1} meshes, {2} bones, {3} animations. In Blender: File > Import > glTF 2.0.",
                       Path(path).name, len(meshes), len(self.model.bones), len(self.model.clips)))

    def export_obj(self) -> None:
        if self.model is None:
            return
        stem = Path(self.base_name or self.model.source or tr("model")).stem
        path = filedialog.asksaveasfilename(parent=self, title="Export to OBJ", defaultextension=".obj",
                                            initialfile=stem + ".obj",
                                            initialdir=self.settings.get("igb_out") or None,
                                            filetypes=[("Wavefront OBJ", "*.obj")])
        if not path:
            return
        shown = igb_model.Model()
        shown.__dict__.update(self.model.__dict__)
        shown.meshes = [m for k, m in enumerate(self.model.meshes) if k not in self.hidden]
        igb_model.write_obj(shown, Path(path))
        self.status(tr("Exported {0} (geometry and texture coordinates only).", Path(path).name))

    # In.

    def import_gltf(self) -> None:
        if self.base is None:
            if messagebox.askyesno("Import glTF", tr("No IGB is open. Open this file for viewing? To write to an "
                                                     "IGB, open that IGB first."), parent=self):
                path = filedialog.askopenfilename(parent=self, title="Open a glTF",
                                                  initialdir=self.settings.get("igb_out") or None,
                                                  filetypes=[("glTF", "*.glb *.gltf")])
                if path:
                    self.open_gltf_alone(Path(path))
            return
        path = filedialog.askopenfilename(parent=self, title="Import a glTF into the model",
                                          initialdir=self.settings.get("igb_out") or None,
                                          filetypes=[("glTF", "*.glb *.gltf")])
        if not path:
            return
        try:
            other = igb_gltf.load(Path(path))
        except (igb_gltf.GltfError, ValueError, KeyError, IndexError, OSError) as e:
            messagebox.showerror("Import", tr("Could not read glTF: {0}", e), parent=self)
            return
        pairs = igb_model.match_meshes(self.base, other)
        if not pairs:
            messagebox.showerror("Import", tr("No glTF mesh matches a mesh name in the IGB ({0}): use the names "
                                              "from the export.", ", ".join(m.name for m in self.base.meshes[:6])),
                                 parent=self)
            return
        # The bones the file does not have, and what the save will do.
        names = {n.lower() for n in igb_model.unique_names([b.name for b in self.base.bones])}
        extra = [b.name for b in other.bones if b.name.split("|")[-1].lower() not in names]
        self.imported = other
        other.source = Path(path).name
        self.show(other)
        msg = [tr("Imported {0} onto {1}: {2} meshes to replace ({3}).", Path(path).name, self.base_name,
                  len(pairs), ", ".join(a.name for a, _ in pairs))]
        if extra:
            msg.append(tr("Bones missing from the IGB (their weights go to the parent): {0}.", ", ".join(extra[:6])))
        if any(m.shapes for m in other.meshes):
            msg.append(tr("Blendshapes can be previewed but cannot be stored in the IGB."))
        msg.append(tr("Choose “Save .igb…” to write it."))
        self.status(" ".join(msg))

    def drop_import(self) -> None:
        if self.base is None:
            return
        self.imported = None
        self.show(self.base)
        self.status(tr("Restored the original IGB {0}.", self.base_name))

    def save_igb(self) -> None:
        if self.base is None:
            return
        notes: list[str] = []
        try:
            data = self.base_data
            if self.imported is not None:
                data, notes = igb_model.apply(self.base, self.imported)
            if self.tex_changes:
                again = igb_model.from_igb(data, self.base.source, self.base_platform)
                data, more = igb_model.with_textures(again, self.tex_changes)
                notes += more
            check = igb_model.from_igb(data, self.base.source, self.base_platform)  # read back: it must open
        except (igb_model.ModelError, igb_file.IgbError, ValueError, KeyError, IndexError) as e:
            messagebox.showerror("Save", tr("Could not write the IGB: {0}", e), parent=self)
            return
        path = filedialog.asksaveasfilename(parent=self, title="Save the IGB", defaultextension=".igb",
                                            initialfile=self.base_name,
                                            initialdir=self.settings.get("igb_out") or None,
                                            filetypes=[("Alchemy .igb", "*.igb")])
        if not path:
            return
        try:
            Path(path).write_bytes(data)
        except OSError as e:
            messagebox.showerror("Save", str(e), parent=self)
            return
        self.settings["igb_out"] = str(Path(path).parent)
        save_settings(self.settings)
        size = f"{len(self.base_data) // 1024} → {len(data) // 1024} KB"
        messagebox.showinfo("Save", tr("Wrote {0} ({1}, {2} meshes).\n\n", Path(path).name, size, len(check.meshes))
                            + "\n".join(notes[:14]), parent=self)
        self.status(tr("Wrote {0} ({1}).", Path(path).name, size))

    # The rest.

    def help(self) -> None:
        messagebox.showinfo("IGB Viewer", HELP, parent=self)

    def reopen(self) -> bool:
        save_settings(self.settings)
        self.destroy()
        i18n.use()
        Viewer(None).mainloop()
        return True

    def destroy(self) -> None:
        if getattr(self, "_tick_id", None):
            try:
                self.after_cancel(self._tick_id)
            except tk.TclError:
                pass
            self._tick_id = None
        super().destroy()

    def quit_viewer(self) -> None:
        save_settings(self.settings)
        self.destroy()


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    i18n.install()
    Viewer(path).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
