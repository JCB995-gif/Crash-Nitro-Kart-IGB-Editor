#!/usr/bin/env python3
"""A model out of an Alchemy .igb (Crash Nitro Kart's): its skeleton (bones, parents, bind poses), its meshes
(skinned to the skeleton or rigid, with positions, normals, colours, texcoords, bone weights, triangles), their
textures and the skeleton's animations; and a model's meshes and textures written back into the .igb they came from.

Space: the file's own (Z up, a point times a matrix, matrices as 16 floats row by row). A bone's bind pose is the
inverse of its inverse bind matrix (igSkeleton's, by its blend matrix index); a bone without one (an IK helper) sits
at its translation in its parent's bind. A skin's vertices are in the model's space: a vertex weighted to bones goes
by each one's inverse bind times its pose.

Geometry is igGeometryAttr1_5 over an igVertexArray1_1: streams by slot (0 positions, 1 normals, 2 colours, 11
texcoords) and, for a skin, its weights and its indices into the igBlendMatrixSelect's palette of blend matrices; no
index list: triangle strips one after another through the vertices (their lengths in igPrimLengthArray1_1), every
other triangle turned, or a plain list of triangles. Written back, a mesh's triangles go into strips again.

    igb_model.py <file.igb>                     what the model has
    igb_model.py <file.igb> --obj <out.obj>     its meshes as OBJ (to look at)
"""
from __future__ import annotations

import bisect
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import igb_file  # noqa: E402
from i18n import tr  # noqa: E402

IDENTITY = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
VF_POS, VF_NRM, VF_COL = 1, 2, 4
S_POS, S_NRM, S_COL, S_UV = 0, 1, 2, 11
PRIM_TRIS, PRIM_STRIPS = 3, 4
SHADOW = 99  # the LOD of a shadow volume's geometry
MAX_STRIP = 64  # the longest strip written (the game's own are shorter)
NEUTRAL = (128, 128, 128, 128)  # a PS2 colour of 1.0

# Fields by their place in the class (igb_file.IGB.get).
G_NAME, G_BOX, G_KIDS, G_ATTRS = 0, 1, 3, 4             # igGroup, igGeometry, igAttrSet, igTransform...
T_MATRIX = 4                                            # igTransform
GA_VA, GA_INDEX, GA_PRIM, GA_COUNT, GA_OFFSET, GA_LENGTHS = 1, 2, 3, 4, 5, 10   # igGeometryAttr1_5
IA_MEM, IA_COUNT = 0, 1                                 # igIndexArray (Xbox retail: strips through its indices)
VA_STREAMS, VA_COUNT, VA_FORMAT, VA_WEIGHTS, VA_INDICES = 0, 1, 4, 5, 6  # igVertexArray1_1
PL_MEM, PL_COUNT = 0, 1                                 # igPrimLengthArray1_1
TB_TEXTURE = 1                                          # igTextureBindAttr
# How a geometry is drawn, from the attributes above it: blending on (igBlendStateAttr), its factors (Alchemy's: 0
# zero, 1 one, 2 source colour, 3 one minus it, 4 source alpha, 5 one minus it, 6 destination colour, 7 one minus it,
# 8 destination alpha, 9 one minus it), depth writes, lighting.
LOOK_ATTRS = {"igBlendStateAttr": ("blend", 1), "igBlendFunctionAttr": ("func", (1, 2)),
              "igDepthWriteStateAttr": ("zwrite", 1), "igLightingStateAttr": ("lit", 1)}
TA_IMAGE = 8                                            # igTextureAttr
IM_W, IM_H, IM_FMT, IM_SIZE, IM_PX, IM_CLUT, IM_BITS, IM_PITCH, IM_NAME = 0, 1, 9, 10, 11, 15, 16, 17, 20  # igImage
CL_DATA = 3                                             # igClut
SI_ROOT = 2                                             # igSceneInfo
BOX_MIN, BOX_MAX = 0, 1                                 # igAABox
SQ_XLATE, SQ_QUAT, SQ_SCALE, SQ_TIMES = 0, 1, 2, 8       # igTransformSequence1_5
# Animation classes by field place (a prototype file numbers their slots one higher; the order is the same).
SK_NAME, SK_XLATE, SK_BONES, SK_INVERSE, SK_COUNT = 0, 1, 2, 3, 4          # igSkeleton
BI_NAME, BI_PARENT, BI_BM = 0, 1, 2                                        # igSkeletonBoneInfo
DB_SKELETONS = 2                                                           # igAnimationDatabase
AN_NAME, AN_BINDINGS, AN_TRACKS, AN_TRANSITIONS, AN_DURATION = 0, 2, 3, 4, 7  # igAnimation
TD_TARGET, TD_PARAMS, TP_BLEND = 0, 2, 2  # igAnimationTransitionDefinition, igAnimationTransitionParams (ns)
AB_SKELETON, AB_MAP = 0, 1                                                 # igAnimationBinding
TR_NAME, TR_SOURCE, TR_QUAT, TR_XLATE = 0, 1, 2, 3                         # igAnimationTrack
SN_NAME, SN_ROOT = 0, 1                                                    # igSkin
BMS_INDICES = 6                                                            # igBlendMatrixSelect
MVB_BONE = 4                                                               # igModelViewMatrixBoneSelect


class ModelError(ValueError):
    pass


# Platforms: the same game data, built three ways.
PS2, XBOX, XBOX_PROTO = "ps2", "xbox", "xbox-proto"
PLATFORM_NAMES = {PS2: "PS2", XBOX: "Xbox (retail)", XBOX_PROTO: "Xbox (prototype)"}


def guess_platform(f: igb_file.IGB, name: str = "") -> str:
    """The platform a file was built for, without its archive: its path (ps2/..., xbox/...), else its contents (Xbox
    index arrays or DXT images). A loose Xbox file is taken as retail; the archive tells the prototype apart."""
    path = "/" + name.replace("\\", "/").lower().lstrip("./")
    if "/ps2/" in path:
        return PS2
    if "/xbox/" in path:
        return XBOX
    if f.of("igIndexArray") or any(f.get(i, IM_FMT, 0) in (14, 15, 16) for i in f.of("igImage")):
        return XBOX
    return PS2


def color_scale(platform: str, indexed: bool) -> float:
    """What a vertex colour byte is multiplied by to give 0-255: the PS2's 128 is 1.0 (x2); Xbox colours are full
    range. A mesh with an index array is Xbox-built whatever the archive; one without is the platform's."""
    return 1.0 if indexed or platform in (XBOX, XBOX_PROTO) else 2.0


# Matrices (16 floats row by row, a point times the matrix).

def mul(a: list, b: list) -> list:
    return [a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c]
            for r in range(4) for c in range(4)]


def inverse(m: list) -> list:
    """An affine matrix's inverse (the 3x3 by cofactors, then the translation)."""
    a, b, c, d, e, f, g, h, i = m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-20:
        return list(IDENTITY)
    r = [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
         (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
         (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]
    t = m[12:15]
    p = [-(t[0] * r[k] + t[1] * r[3 + k] + t[2] * r[6 + k]) for k in range(3)]
    return [r[0], r[1], r[2], 0.0, r[3], r[4], r[5], 0.0, r[6], r[7], r[8], 0.0, p[0], p[1], p[2], 1.0]


def plain(m: list) -> list:
    """IDENTITY itself for a matrix that is the identity (what is placed by it stays as it is, bit for bit)."""
    return IDENTITY if m == IDENTITY else m


def point(p, m: list) -> tuple:
    x, y, z = p[0], p[1], p[2]
    return (x * m[0] + y * m[4] + z * m[8] + m[12], x * m[1] + y * m[5] + z * m[9] + m[13],
            x * m[2] + y * m[6] + z * m[10] + m[14])


def direction(p, m: list) -> tuple:
    x, y, z = p[0], p[1], p[2]
    return (x * m[0] + y * m[4] + z * m[8], x * m[1] + y * m[5] + z * m[9], x * m[2] + y * m[6] + z * m[10])


def normalised(v) -> tuple:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / n for x in v)


def quat_matrix(q) -> list:
    """An Alchemy quaternion (x, y, z, w) as a 3x3 for row vectors: Alchemy's turn the other way round from the
    usual (their conjugate's matrix)."""
    x, y, z, w = -q[0], -q[1], -q[2], q[3]
    return [[1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
            [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
            [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]]


def slerp(a, b, u: float) -> list:
    d = sum(x * y for x, y in zip(a, b))
    if d < 0:
        b, d = [-x for x in b], -d
    if d > 0.9995:
        q = [x + (y - x) * u for x, y in zip(a, b)]
    else:
        th = math.acos(min(1.0, d))
        s0, s1 = math.sin((1 - u) * th) / math.sin(th), math.sin(u * th) / math.sin(th)
        q = [x * s0 + y * s1 for x, y in zip(a, b)]
    n = math.sqrt(sum(x * x for x in q)) or 1.0
    return [x / n for x in q]


FACIAL_WORDS = {"ear", "ears", "eye", "eyes", "eyebrow", "eyebrows", "brow", "brows", "eyelid", "lid", "lip", "lips",
                "mouth", "jaw", "snout", "nose", "cheek", "chin", "tongue", "teeth", "tooth", "pupil"}


def facial_bones(bones: list) -> list[int]:
    """The bones of the face (jaw, eyes, eyebrows, ears, lips...), by the words of their names: «Forearm» is not an
    ear, «MouthJaw_1» and «C_L_PolarEye» are facial."""
    import re
    out = []
    for i, b in enumerate(bones):
        words = {w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", b.name)}
        if words & FACIAL_WORDS:
            out.append(i)
    return out


def euler_matrix(rx: float, ry: float, rz: float) -> list:
    """Degrees about X, then Y, then Z, as a 4x4 for row vectors."""
    out = list(IDENTITY)
    for axis, deg in ((0, rx), (1, ry), (2, rz)):
        if not deg:
            continue
        c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        r = list(IDENTITY)
        i, j = [(1, 2), (2, 0), (0, 1)][axis]
        r[i * 4 + i], r[i * 4 + j], r[j * 4 + i], r[j * 4 + j] = c, s_, -s_, c
        out = mul(out, r)
    return out


def offset_pose(bones: list, pose: list[list], offsets: dict) -> list[list]:
    """A pose (each bone's matrix in the model) with preview edits laid over it: per bone (rx, ry, rz degrees, tx, ty,
    tz) in its own space. Its children follow it. The pose given is not changed; with no edits it is returned."""
    if not offsets:
        return pose
    out = []
    for i, m in enumerate(pose):
        p = bones[i].parent if i < len(bones) else -1
        if 0 <= p < len(out) and out[p] is not pose[p]:
            m = mul(mul(m, inverse(pose[p])), out[p])  # the same place under its moved parent
        o = offsets.get(i)
        if o and any(o):
            d = euler_matrix(o[0], o[1], o[2])
            d[12:15] = [o[3], o[4], o[5]]
            m = mul(d, m)
        out.append(m if m is not pose[i] else list(m))
    return out


def local_matrices(bones: list, pose: list[list]) -> list[list]:
    """Each bone's matrix relative to its parent in a pose (its own for a root)."""
    return [mul(m, inverse(pose[bones[i].parent])) if 0 <= bones[i].parent < len(pose) else list(m)
            for i, m in enumerate(pose)]


def apply_locals(bones: list, pose: list[list], local: dict) -> list[list]:
    """A pose with some bones set relative to their parents (an expression); their children follow them."""
    if not local:
        return pose
    out = []
    for i, m in enumerate(pose):
        p = bones[i].parent if i < len(bones) else -1
        if i in local and 0 <= p < len(out):
            m = mul(local[i], out[p])
        elif 0 <= p < len(out) and out[p] is not pose[p]:
            m = mul(mul(m, inverse(pose[p])), out[p])
        out.append(m if m is not pose[i] else list(m))
    return out


def _local_distance(a: list, b: list) -> float:
    return sum(abs(x - y) for x, y in zip(a[:12], b[:12])) + 10 * sum(abs(x - y) for x, y in zip(a[12:15], b[12:15]))


def expression_presets(model: "Model", samples: int = 48) -> list[tuple[str, dict, dict]]:
    """Expressions found in the file itself: per animation its most expressive frame for the face (facial bones
    relative to their parents, and/or morph target weights), and every morph target alone.
    Each is (name, {bone: local matrix}, {mesh index: weights})."""
    out = []
    face = facial_bones(model.bones)
    rest_local = local_matrices(model.bones, [b.bind for b in model.bones]) if face else []
    morphed = [(k, m) for k, m in enumerate(model.meshes) if getattr(m, "morph_tracks", None)]
    for clip in model.clips:
        if not isinstance(clip, IgbClip) and not morphed:
            continue
        best, best_t, best_local = -1.0, 0.0, None
        for j in range(samples):
            t = clip.length * j / max(1, samples - 1)
            score, local = 0.0, None
            if face and isinstance(clip, IgbClip):
                try:
                    local = local_matrices(model.bones, clip.pose(t))
                except (IndexError, ValueError, ZeroDivisionError):
                    local = None
                if local is not None:
                    score += sum(_local_distance(local[i], rest_local[i]) for i in face)
            for _, m in morphed:
                score += sum(abs(w) for w in morph_weights(m, t) or [])
            if score > best:
                best, best_t, best_local = score, t, local
        if best <= 1e-4:
            continue
        bones = {i: best_local[i] for i in face} if best_local is not None else {}
        shapes = {k: morph_weights(m, best_t) for k, m in morphed}
        out.append((tr("{0}: most expressive frame ({1:.2f} s)", clip.name, best_t), bones, shapes))
        if hasattr(clip, "_cache"):
            clip._cache.clear()
    for k, m in morphed:
        for s_, (name, _) in enumerate(m.shapes):
            w = [0.0] * len(m.shapes)
            w[s_] = 1.0
            out.append((tr("{0} at full weight", name), {}, {k: w}))
    return out


UNSET_LIMIT = 1e7  # farther than this a coordinate is filler, not a place (0xCDCDCDCD is 4.3e8)


def drawn_points(m: "Mesh", most: int = 400) -> list[tuple]:
    """Some of the vertices a mesh's triangles use (in its own space): a billboard the game fills has none."""
    used = sorted({i for t in m.tris for i in t}) if m.tris else []
    step = max(1, len(used) // most)
    return [m.pos[i] for i in used[::step] if i not in m.unset_vertices]


# The model.

class Bone:
    def __init__(self, name: str, parent: int, bind: list, bm: int = -1, trans=(0.0, 0.0, 0.0)):
        self.name, self.parent, self.bind, self.bm, self.trans = name, parent, bind, bm, tuple(trans)


class Texture:
    def __init__(self, name: str, w: int, h: int, rgba: bytes, image: int = -1):
        self.name, self.w, self.h, self.rgba, self.image = name, w, h, rgba, image
        self.changed = False
        self._soft: tuple | None = None

    @property
    def soft(self) -> bool:
        """Whether its alpha is see-through in steps (water, clouds, lava) rather than cut out (leaves, fences):
        a quarter of its pixels neither clear nor solid."""
        if self._soft is None or self._soft[0] is not self.rgba:
            alpha = self.rgba[3::4]
            some = sum(1 for v in alpha[::7] if 16 <= v < 240)
            self._soft = (self.rgba, some * 4 > len(alpha[::7]))
        return self._soft[1]


class Mesh:
    """A mesh: per vertex a position, a normal, a colour (0-255, 128 the PS2's 1.0), texcoords, its bones' weights
    [(bone, weight)]; triangles; its texture; for a rigid mesh the matrix that places it (or the bone it moves
    with); blend shapes [(name, [delta per vertex])]."""

    def __init__(self, name: str):
        self.name = name
        self.pos: list[tuple] = []
        self.nrm: list[tuple] | None = None
        self.col: list[tuple] | None = None
        self.uv: list[tuple] | None = None
        self.weights: list[list[tuple[int, float]]] | None = None  # None: rigid
        self.tris: list[tuple[int, int, int]] = []
        self.strips: list[int] | None = None  # the vertices' strips as read (they run through all of them)
        self.indexed = False  # its strips run through an igIndexArray (Xbox retail), not the vertices in order
        self.indices: list[int] | None = None  # those indices as read
        self.texture = -1
        self.matrix = list(IDENTITY)  # a rigid mesh's place (its vertices are written in its own space)
        self.bone = -1                # a rigid mesh moving with a bone (igModelViewMatrixBoneSelect)
        self.lod = 0                  # 0 the most detailed, more the farther ones (igLod's children)
        self.shapes: list[tuple[str, list[tuple]]] = []
        self.attr = -1                # the igGeometryAttr1_5 it came from
        self.skin_name = ""
        self.transforms: tuple[int, ...] = ()  # the igTransforms above it, root first (scene animation moves them)
        self.color_scale = 2.0        # a colour byte times this is 0-255 (PS2: 128 is 1.0; Xbox: 1.0)
        self.unset_vertices: set[int] = set()  # placeholders the game fills at run time (NaN): no triangles use them
        self.blend: tuple[int, int] | None = None  # (source, destination) blend factors: translucent or added
        self.depth_write = True       # False: it is drawn over without hiding what is drawn after it (glows, water)
        self.unlit = False            # its scene turns lighting off for it (its colours are baked)
        self.effect = False           # a particle effect's sprite template (fire, smoke): the game places copies

    @property
    def skinned(self) -> bool:
        return self.weights is not None


class Clip:
    """An animation: its length in seconds and every bone's matrix in the model at a time."""

    def __init__(self, name: str, length: float):
        self.name, self.length = name, length

    def pose(self, t: float) -> list[list]:
        raise NotImplementedError


class Model:
    def __init__(self):
        self.bones: list[Bone] = []
        self.meshes: list[Mesh] = []
        self.textures: list[Texture] = []
        self.clips: list[Clip] = []
        self.notes: list[str] = []
        self.igb: igb_file.IGB | None = None
        self.source = ""
        self.platform = PS2
        self.scene_motion = None      # igb_scene.Motion: transforms animated without a skeleton (cameras, props)
        self.actor_path: tuple[int, ...] = ()  # the igTransforms the animated character hangs from, root first

    def skin_matrices(self, pose: list[list] | None) -> list[list]:
        """Each bone's inverse bind times its pose (identity at rest)."""
        if pose is None:
            return [list(IDENTITY) for _ in self.bones]
        return [mul(inverse(b.bind), pose[i]) if i < len(pose) else list(IDENTITY) for i, b in enumerate(self.bones)]

    def bounds(self) -> tuple[tuple, tuple]:
        pts = [point(p, m.matrix if not m.skinned and m.bone < 0 else
                     (self.bones[m.bone].bind if 0 <= m.bone < len(self.bones) else IDENTITY))
               for m in self.meshes for p in drawn_points(m)]
        pts += [tuple(b.bind[12:15]) for b in self.bones if abs(b.bind[12]) + abs(b.bind[13]) + abs(b.bind[14]) < 1e4]
        if not pts:
            return (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)
        return tuple(min(p[k] for p in pts) for k in range(3)), tuple(max(p[k] for p in pts) for k in range(3))


# Reading.

# Morph targets (prototype trophy faces, the rocket): igMorphInstance -> igMorphBase (per target the moved vertices'
# indices, ended by 0x40000000, and their offsets at 1% weight) and igMorphSequence (per target weights 0-100 at times).
MI_BASE, MI_SEQUENCE = 6, 11
MB_DELTAS, MB_INDICES = 4, 5
MS_DATA, MS_END = 3, 10
MD_TIMES, MD_WEIGHTS = 1, 2
MORPH_TICK = 262144 / 1e9   # a morph time unit: 2^18 ns
MORPH_END = 0x40000000


def read_morphs(f: igb_file.IGB, model: "Model") -> None:
    """Each igMorphInstance's targets as its mesh's blend shapes, and their weights over time (morph_tracks)."""
    by_attr = {m.attr: m for m in model.meshes if m.attr >= 0}
    for inst in f.of("igMorphInstance"):
        mesh = next((by_attr[a.index] for a in node_attrs(f, inst) if a.index in by_attr), None)
        base = f.gref(inst, MI_BASE)
        if mesh is None or not isinstance(base, igb_file.Obj) or mesh.shapes:
            continue
        n = len(mesh.pos)
        deltas = f.items(f.gref(base, MB_DELTAS))
        indices = f.items(f.gref(base, MB_INDICES))
        shapes = []
        for k, (dl, il) in enumerate(zip(deltas, indices)):
            if not isinstance(dl, igb_file.Obj) or not isinstance(il, igb_file.Obj):
                continue
            d = f.data_list(dl, "3f")
            idx = [v[0] for v in f.data_list(il, "i")]
            out = [(0.0, 0.0, 0.0)] * n
            for i, v in zip(idx, d):
                if 0 <= i < n and i != MORPH_END:
                    out[i] = (v[0] * 100, v[1] * 100, v[2] * 100)  # at full weight (100%)
            shapes.append((tr("Morph {0}", k + 1), out))
        if not shapes:
            continue
        mesh.shapes = shapes
        seq = f.gref(inst, MI_SEQUENCE)
        tracks = []
        if isinstance(seq, igb_file.Obj):
            for sd in f.items(f.gref(seq, MS_DATA)):
                if not isinstance(sd, igb_file.Obj):
                    tracks.append(([], []))
                    continue
                times = [v[0] * MORPH_TICK for v in f.data_list(f.gref(sd, MD_TIMES), "I")]
                weights = [v[0] / 100 for v in f.data_list(f.gref(sd, MD_WEIGHTS), "f")]
                tracks.append((times, weights))
            mesh.morph_length = (f.get(seq, MS_END, 0) or 0) * MORPH_TICK
        mesh.morph_tracks = tracks[:len(shapes)]


def morph_weights(mesh: "Mesh", t: float) -> list[float] | None:
    """A mesh's morph target weights at a time of its morph animation (None: it has none)."""
    tracks = getattr(mesh, "morph_tracks", None)
    if not tracks:
        return None
    out = []
    for times, weights in tracks:
        if not weights:
            out.append(0.0)
            continue
        v = IgbClip._at(times, [(w,) for w in weights], t)
        out.append(v[0] if v is not None else 0.0)
    return out


def scene_parents(f: igb_file.IGB) -> dict[int, int]:
    """Each scene node's parent node (the first that lists it)."""
    out: dict[int, int] = {}
    for o in f.objects:
        if isinstance(o, igb_file.Obj) and o.is_a("igNode"):
            for k in node_kids(f, o):
                out.setdefault(k.index, o.index)
    return out


def actor_path(f: igb_file.IGB) -> tuple[int, ...]:
    """Where the animated character stands: the igTransforms above its igActor (prototype) or above the
    vvInstancedNode that places the actor (retail), root first. Its animations are relative to that place: a
    trophy's dance turns round FootPivot, Coco sits at Coco_Dummy."""
    node = None
    for o in f.objects:
        if isinstance(o, igb_file.Obj) and (o.is_a("igActor") or o.is_a("vvInstancedNode") and
                                            any(isinstance(v, str) and v.startswith("igActor")
                                                for v in o.slots.values())):
            node = o
            break
    if node is None:
        return ()
    parents = scene_parents(f)
    path, i, seen = [], parents.get(node.index), set()
    while i is not None and i not in seen:
        seen.add(i)
        if f.objects[i].is_a("igTransform"):
            path.append(i)
        i = parents.get(i)
    return tuple(reversed(path))


def static_world(f: igb_file.IGB, path: tuple[int, ...]) -> list:
    """The matrix of a chain of igTransforms as stored (root first)."""
    out = list(IDENTITY)
    for i in path:
        m = f.get(f.objects[i], T_MATRIX)
        if isinstance(m, tuple) and len(m) == 16:
            out = mul(list(m), out)
    return out


def clip_phase(motion, clip, index: int) -> int | None:
    """The scene-animation phase that plays with a skeletal clip: the one as long as it, else by its place."""
    if motion is None or not motion.lengths:
        return None
    length = getattr(clip, "length", 0)
    order = getattr(clip, "order", None)  # its place in the actor's list of names: the phases come in that order
    near = [k for k, n in enumerate(motion.lengths) if abs(n - length) < 0.05]
    if near:
        return order if order in near else min(near, key=lambda k: abs(motion.lengths[k] - length))
    if order is not None:
        index = order
    return index if index < len(motion.lengths) else 0


def node_kids(f: igb_file.IGB, o) -> list:
    """A node's children: the items of every node list it refers to (vvInstancedNode and the light sets have two)."""
    out = []
    for s in sorted(o.slots):
        if o.kinds[s] != b"ObjectRef":
            continue
        t = f.ref(o, s)
        if isinstance(t, igb_file.Obj) and t.is_a("igNodeList"):
            out += [k for k in f.items(t) if isinstance(k, igb_file.Obj)]
    return out


def node_attrs(f: igb_file.IGB, o) -> list:
    lst = f.gref(o, G_ATTRS)
    return [a for a in f.items(lst) if isinstance(a, igb_file.Obj)] if isinstance(lst, igb_file.Obj) and \
        lst.is_a("igAttrList") else []


FMT_L8, FMT_RGB, FMT_RGBA, FMT_RGBA5551 = 0, 5, 7, 8          # igImage pixel formats (linear on every platform)
FMT_DXT1, FMT_DXT3, FMT_DXT5 = 14, 15, 16                     # Xbox block compression
FMT_CLUT8, FMT_CLUT4 = 65536, 65537                           # indexed through an igClut
BYTES_PER_PIXEL = {FMT_L8: 1, FMT_RGB: 3, FMT_RGBA: 4, FMT_RGBA5551: 2}


def _alpha_scale(alphas) -> int:
    """2 for PS2-range alpha (0-128, 128 opaque), 1 for full-range alpha."""
    return 2 if max(alphas, default=0) <= 0x80 else 1


def picture(f: igb_file.IGB, img) -> tuple[int, int, bytes]:
    """An igImage as RGBA. Palettes are in logical order (index k is entry k) on every platform; their alpha is
    PS2-range (0-128) when no entry goes above 128, else full range. DXT1/3/5 through igb_texture; L8, RGB888,
    RGBA8888 and RGBA5551 linear. A format not known, or pixels missing, is a ModelError (no grey placeholder)."""
    w, h = f.get(img, IM_W, 0) or 0, f.get(img, IM_H, 0) or 0
    px = f.gref(img, IM_PX)
    px = px.data if isinstance(px, igb_file.Mem) else b""
    fmt = f.get(img, IM_FMT, 0)
    bits = f.get(img, IM_BITS, 0)
    if not (0 < w <= 4096 and 0 < h <= 4096):
        raise ModelError(f"image {getattr(img, 'index', '?')}: size {w}x{h}")
    n = w * h
    clut = f.gref(img, IM_CLUT)
    if fmt in (FMT_DXT1, FMT_DXT3, FMT_DXT5):
        import igb_texture  # noqa: E402
        try:
            return w, h, igb_texture.decode(w, h, px, fmt)
        except ValueError as ex:
            raise ModelError(f"image {getattr(img, 'index', '?')}: {ex}") from None
    if bits in (4, 8) and isinstance(clut, igb_file.Obj) and isinstance(f.gref(clut, CL_DATA), igb_file.Mem):
        raw = f.gref(clut, CL_DATA).data
        pal = [raw[4 * i:4 * i + 4] for i in range(len(raw) // 4)]
        scale = _alpha_scale(e[3] for e in pal)
        pal = [bytes((r, g, b, min(255, a * scale))) for r, g, b, a in pal]
        pal += [b"\0\0\0\xff"] * ((1 << bits) - len(pal))
        need = n if bits == 8 else (n + 1) // 2
        if len(px) < need:
            raise ModelError(f"image {getattr(img, 'index', '?')}: {len(px)} bytes of pixels for {need}")
        if bits == 8:
            return w, h, b"".join(pal[px[i]] for i in range(n))
        return w, h, b"".join(pal[(px[i >> 1] >> (4 * (i & 1))) & 15] for i in range(n))
    size = BYTES_PER_PIXEL.get(fmt)
    if size is None:
        raise ModelError(f"image {getattr(img, 'index', '?')}: pixel format {fmt} ({bits} bits) not handled")
    if len(px) < size * n:
        raise ModelError(f"image {getattr(img, 'index', '?')}: {len(px)} bytes of pixels for {size * n}")
    if fmt == FMT_L8:
        return w, h, b"".join(bytes((v, v, v, 255)) for v in px[:n])
    if fmt == FMT_RGB:
        return w, h, b"".join(px[3 * i:3 * i + 3] + b"\xff" for i in range(n))
    if fmt == FMT_RGBA:
        scale = _alpha_scale(px[3:4 * n:4])
        return w, h, b"".join(px[4 * i:4 * i + 3] + bytes((min(255, px[4 * i + 3] * scale),)) for i in range(n))
    out = bytearray()  # RGBA5551: red in the top bits, alpha the lowest
    for v in struct.unpack_from(f.e + f"{n}H", px, 0):
        out += bytes(((v >> 11 & 31) * 255 // 31, (v >> 6 & 31) * 255 // 31, (v >> 1 & 31) * 255 // 31,
                      255 if v & 1 else 0))
    return w, h, bytes(out)


def read_skeleton(f: igb_file.IGB, sk) -> list[Bone]:
    infos = [b for b in f.items(f.gref(sk, SK_BONES)) if b is not None]
    tm = f.gref(sk, SK_XLATE)
    tm = tm.data if isinstance(tm, igb_file.Mem) else b""
    inv = f.gref(sk, SK_INVERSE)
    inv = inv.data if isinstance(inv, igb_file.Mem) else b""
    bones = []
    for k, b in enumerate(infos):
        t = struct.unpack_from(f.e + "3f", tm, 12 * k) if 12 * k + 12 <= len(tm) else (0.0, 0.0, 0.0)
        if not all(abs(x) < 1e6 for x in t):  # unset: 0xCDCDCDCD
            t = (0.0, 0.0, 0.0)
        bm = f.get(b, BI_BM, -1)
        parent = f.get(b, BI_PARENT, -1)
        parent = parent if 0 <= parent < k else -1
        if 0 <= bm < len(inv) // 64:
            bind = inverse(list(struct.unpack_from(f.e + "16f", inv, 64 * bm)))
        else:  # no bind of its own: its translation in its parent's
            pm = bones[parent].bind if parent >= 0 else IDENTITY
            bind = list(pm[:12]) + list(point(t, pm)) + [1.0]
        bones.append(Bone(str(f.get(b, BI_NAME, "") or "") or f"bone{k}", parent, bind, bm, t))
    return bones


def main_skeleton(f: igb_file.IGB):
    db = f.of("igAnimationDatabase")
    for d in db:
        sks = [s for s in f.items(f.gref(d, DB_SKELETONS)) if s is not None]
        if sks:
            return sks[0]
    sks = f.of("igSkeleton")
    return max(sks, key=lambda s: f.get(s, SK_COUNT, 0) or 0) if sks else None


class _Walk:
    """The geometries under a node, each with what reaches it from above: its texture, its skin's palette, its
    place, the bone it moves with, its LOD."""

    def __init__(self, f: igb_file.IGB):
        self.f = f
        self.out: list[tuple] = []
        self.seen: set[int] = set()

    def walk(self, o, tex, palette, matrix, bone, lod, skin, depth=0, path=(), look=None):
        f = self.f
        look = look or {}
        if o is None or depth > 64 or o.index in path:
            return
        path = path + (o.index,)
        if o.is_a("vvStencilShadowVolume"):
            lod = SHADOW
        if o.is_a("igTransform"):
            m = f.get(o, T_MATRIX)
            if isinstance(m, tuple) and len(m) == 16:
                matrix = mul(list(m), matrix)
        if o.is_a("igBlendMatrixSelect"):
            il = f.gref(o, BMS_INDICES)
            palette = [v[0] for v in f.data_list(il, "i")]
            skin = skin or str(f.get(o, G_NAME, "") or "")
        if o.is_a("igModelViewMatrixBoneSelect"):
            bone = f.get(o, MVB_BONE, -1)
        for a in node_attrs(f, o):
            if isinstance(a, igb_file.Obj) and a.is_a("igTextureBindAttr"):
                ta = f.gref(a, TB_TEXTURE)
                img = f.gref(ta, TA_IMAGE) if isinstance(ta, igb_file.Obj) else None
                if isinstance(img, igb_file.Obj):
                    tex = img
            elif isinstance(a, igb_file.Obj) and a.name in LOOK_ATTRS:
                key, slot = LOOK_ATTRS[a.name]
                value = tuple(f.get(a, k) for k in slot) if isinstance(slot, tuple) else f.get(a, slot)
                if value is not None:
                    look = {**look, key: value}
        if o.is_a("igGeometry"):
            if o.index not in self.seen:
                self.seen.add(o.index)
                xf = tuple(i for i in path if f.objects[i].is_a("igTransform"))
                self.out.append((o, tex, palette, matrix, bone, lod, skin, xf, look))
            return
        kids = node_kids(f, o)
        is_lod = o.is_a("igLod")
        for k, kid in enumerate(kids):
            self.walk(kid, tex, palette, matrix, bone, max(lod, k) if is_lod and lod < SHADOW else lod, skin,
                      depth + 1, path, look)


def strip_triangles(n_lengths: list[int], prim: int, count: int, nverts: int) -> list[tuple[int, int, int]]:
    """The triangles of strips one after another through the vertices (every other one turned), or of a list."""
    tris = []
    if prim == PRIM_STRIPS:
        at = 0
        for L in n_lengths:
            for k in range(L - 2):
                a, b, c = at + k, at + k + 1, at + k + 2
                if k % 2:
                    b, c = c, b
                if c < nverts:
                    tris.append((a, b, c))
            at += L
    elif prim == PRIM_TRIS:
        for k in range(min(count, nverts // 3)):
            tris.append((3 * k, 3 * k + 1, 3 * k + 2))
    return tris


def index_array(f: igb_file.IGB, attr):
    """The geometry's igIndexArray (Xbox retail), or None: its strips run through these indices, not the vertices."""
    ia = f.gref(attr, GA_INDEX)
    return ia if isinstance(ia, igb_file.Obj) and ia.is_a("igIndexArray") else None


def read_indices(f: igb_file.IGB, ia) -> list[int] | None:
    """An igIndexArray's indices (16-bit, or 32-bit when its block holds four bytes each)."""
    mem, n = f.gref(ia, IA_MEM), f.get(ia, IA_COUNT, 0) or 0
    if not isinstance(mem, igb_file.Mem) or not n:
        return None
    size = 4 if len(mem.data) >= 4 * n else 2
    if len(mem.data) < size * n:
        raise ModelError(f"index array {ia.index}: {n} indices declared, {len(mem.data)} bytes present")
    return list(struct.unpack_from(f.e + f"{n}{'I' if size == 4 else 'H'}", mem.data, 0))


def write_indices(f: igb_file.IGB, ia, idx: list[int]) -> None:
    mem = f.gref(ia, IA_MEM)
    size = 4 if max(idx, default=0) > 65535 else 2
    mem.data = struct.pack(f.e + f"{len(idx)}{'I' if size == 4 else 'H'}", *idx)
    mem.size = len(mem.data)
    f.put(ia, IA_COUNT, len(idx))


def streams(f: igb_file.IGB, va) -> dict[int, igb_file.Mem]:
    """The vertex array's streams by slot (0 positions, 1 normals, 2 colours, 11 texcoords)."""
    table = f.gref(va, VA_STREAMS)
    out = {}
    if not isinstance(table, igb_file.Mem):
        return out
    for k in range(len(table.data) // 4):
        v = struct.unpack_from(f.e + "i", table.data, 4 * k)[0]
        if 0 <= v < len(f.objects) and isinstance(f.objects[v], igb_file.Mem):
            out[k] = f.objects[v]
    return out


def read_geometry(f: igb_file.IGB, attr, palette: list[int] | None, bm_bone: dict[int, int]) -> Mesh:
    va = f.gref(attr, GA_VA)
    m = Mesh("")
    m.attr = attr.index
    if not isinstance(va, igb_file.Obj):
        return m
    n, fmt = f.get(va, VA_COUNT, 0), f.get(va, VA_FORMAT, 0)
    st = streams(f, va)
    e = f.e
    if S_POS not in st or len(st[S_POS].data) < 12 * n:
        return m
    m.pos = [struct.unpack_from(e + "3f", st[S_POS].data, 12 * i) for i in range(n)]
    if S_NRM in st and len(st[S_NRM].data) >= 12 * n:
        m.nrm = [struct.unpack_from(e + "3f", st[S_NRM].data, 12 * i) for i in range(n)]
    if S_COL in st and len(st[S_COL].data) >= 4 * n:
        m.col = [tuple(st[S_COL].data[4 * i:4 * i + 4]) for i in range(n)]
    if S_UV in st and len(st[S_UV].data) >= 8 * n:
        m.uv = [struct.unpack_from(e + "2f", st[S_UV].data, 8 * i) for i in range(n)]
    nw, ni = (fmt >> 4) & 15, (fmt >> 8) & 15
    bw, bi = f.gref(va, VA_WEIGHTS), f.gref(va, VA_INDICES)
    if palette is not None and ni and isinstance(bi, igb_file.Mem):
        m.weights = []
        for i in range(n):
            ws = struct.unpack_from(e + f"{nw}f", bw.data, 4 * nw * i) if isinstance(bw, igb_file.Mem) and nw and \
                4 * nw * (i + 1) <= len(bw.data) else ()
            ix = tuple(bi.data[ni * i:ni * i + ni])
            if not nw:
                ws = (1.0,)
            if len(ws) == ni - 1:  # the last weight is what the others leave
                ws = ws + (1.0 - sum(ws),)
            vw = []
            for j, w in zip(ix, ws):  # (a weight of 0 kept: its index goes back as it was)
                if w >= 0:
                    bm = palette[j] if j < len(palette) else j
                    vw.append((bm_bone.get(bm, 0), w))
            m.weights.append(vw or [(bm_bone.get(palette[0] if palette else 0, 0), 1.0)])
    prim, count = f.get(attr, GA_PRIM, PRIM_STRIPS), f.get(attr, GA_COUNT, 0)
    ia = index_array(f, attr)
    idx = read_indices(f, ia) if ia is not None else None
    if idx is not None:  # Xbox retail: the strips (or the list) run through the indices, from the offset on
        offset = f.get(attr, GA_OFFSET, 0) or 0
        idx = idx[offset:]
        if prim == PRIM_STRIPS:
            pl = f.gref(attr, GA_LENGTHS)
            lm = f.gref(pl, PL_MEM) if isinstance(pl, igb_file.Obj) else None
            k = f.get(pl, PL_COUNT, 0) if isinstance(pl, igb_file.Obj) else 0
            lens = list(struct.unpack_from(e + f"{k}I", lm.data, 0)) if isinstance(lm, igb_file.Mem) and                 4 * k <= len(lm.data) else [len(idx)]
            if count:  # the primitives drawn: the first count strips
                lens = lens[:count]
            if sum(lens) > len(idx):
                raise ModelError(f"geometry {attr.index}: strips need {sum(lens)} indices, {len(idx)} present")
        else:
            lens = []
        used = idx[:sum(lens)] if prim == PRIM_STRIPS else idx[:3 * count]
        if any(i >= n for i in used):
            raise ModelError(f"geometry {attr.index}: index {max(used)} past its {n} vertices")
        m.tris = [(idx[a], idx[b], idx[c]) for a, b, c in strip_triangles(lens, prim, count, len(idx))]
        m.indices = used
        m.indexed = True
    elif prim == PRIM_STRIPS:
        pl = f.gref(attr, GA_LENGTHS)
        lm = f.gref(pl, PL_MEM) if isinstance(pl, igb_file.Obj) else None
        k = f.get(pl, PL_COUNT, 0) if isinstance(pl, igb_file.Obj) else 0
        lens = list(struct.unpack_from(e + f"{k}I", lm.data, 0)) if isinstance(lm, igb_file.Mem) and \
            4 * k <= len(lm.data) else []
        m.strips = lens
        m.tris = strip_triangles(lens, prim, count, n)
    else:
        m.tris = strip_triangles([], prim, count, n)
    # Vertices the game fills at run time (NaN, or the exporter's 0xCDCDCDCD fill: a glow's or a sun flare's
    # billboard) and their triangles left out of the preview.
    m.unset_vertices = {i for i, p in enumerate(m.pos) if not all(math.isfinite(x) and abs(x) < UNSET_LIMIT
                                                                   for x in p)}
    m.had_tris = bool(m.tris)
    if m.unset_vertices:
        m.tris = [t for t in m.tris if not (t[0] in m.unset_vertices or t[1] in m.unset_vertices or
                                            t[2] in m.unset_vertices)]
    # Triangles of nothing (the strips' joins) left out.
    m.tris = [t for t in m.tris if len({m.pos[t[0]], m.pos[t[1]], m.pos[t[2]]}) == 3]
    return m


def from_igb(data: bytes, name: str = "", platform: str | None = None) -> Model:
    """A model out of an .igb. platform (PS2, XBOX, XBOX_PROTO; from the archive) decides what the file alone
    cannot: the colour range of meshes without an index array. Without it the file's path or contents decide."""
    f = igb_file.IGB(data)
    model = Model()
    model.igb, model.source = f, name
    model.platform = platform if platform in PLATFORM_NAMES else guess_platform(f, name)
    sk = main_skeleton(f)
    if sk is not None:
        model.bones = read_skeleton(f, sk)
    bm_bone = {b.bm: i for i, b in enumerate(model.bones) if b.bm >= 0}
    walk = _Walk(f)
    for si in f.of("igSceneInfo"):  # the scene first: what it says above a skin (its texture) holds for it
        root = f.gref(si, SI_ROOT)
        if isinstance(root, igb_file.Obj):
            walk.walk(root, None, None, list(IDENTITY), -1, 0, "")
    for skin in f.of("igSkin"):  # then the skins reached from the animation database only
        root = f.gref(skin, SN_ROOT)
        if isinstance(root, igb_file.Obj):
            walk.walk(root, None, None, list(IDENTITY), -1, 0, str(f.get(skin, SN_NAME, "") or ""))
    for vol in f.of("vvStencilShadowVolume"):  # the karts' shadow volumes (from a shadow attribute, not seen)
        walk.walk(vol, None, None, list(IDENTITY), -1, SHADOW, "")
    for g in f.of("igGeometry"):  # anything left hanging
        if g.index not in walk.seen:
            walk.walk(g, None, None, list(IDENTITY), -1, 0, "")
    default_tex = None
    for si in f.of("igSceneInfo"):
        root = f.gref(si, SI_ROOT)
        for a in node_attrs(f, root) if isinstance(root, igb_file.Obj) else []:
            if a.is_a("igTextureBindAttr") and isinstance(f.gref(f.gref(a, TB_TEXTURE), TA_IMAGE), igb_file.Obj):
                default_tex = f.gref(f.gref(a, TB_TEXTURE), TA_IMAGE)
    images = f.of("igImage")
    tex_index: dict[int, int] = {}

    def texture(img) -> int:
        if img is None:
            img = default_tex if default_tex is not None else (images[0] if len(images) == 1 else None)
        if img is None:
            return -1
        if img.index not in tex_index:
            nm = str(f.get(img, IM_NAME, "") or "").replace("\\", "/").rsplit("/", 1)[-1] or f"texture{img.index}"
            try:
                w, h, rgba = picture(f, img)
            except ModelError:  # shown as a checker, and said: never a silent grey square
                model.notes.append(tr("image #{0}: unsupported format {1} or truncated data ({2}×{3})", img.index,
                                      f.get(img, IM_FMT, 0), f.get(img, IM_W, 0), f.get(img, IM_H, 0)))
                w = h = 8
                rgba = b"".join(bytes((255, 0, 255, 255)) if (x // 2 + y // 2) % 2 else bytes((0, 0, 0, 255))
                                for y in range(8) for x in range(8))
            tex_index[img.index] = len(model.textures)
            model.textures.append(Texture(nm, w, h, rgba, img.index))
        return tex_index[img.index]

    names: dict[str, int] = {}
    for g, tex, palette, matrix, bone, lod, skin, xf, look in walk.out:
        for attr in node_attrs(f, g):
            if not attr.is_a("igGeometryAttr"):
                continue
            m = read_geometry(f, attr, palette, bm_bone)
            if not m.pos:
                continue
            base = str(f.get(g, G_NAME, "") or "") or f"geometry{g.index}"
            names[base] = names.get(base, 0) + 1
            m.name = base if names[base] == 1 else f"{base}#{names[base]}"
            m.texture = texture(tex) if lod != SHADOW else -1
            m.matrix, m.lod, m.skin_name, m.transforms = matrix, lod, skin, xf
            m.color_scale = color_scale(model.platform, m.indexed)
            m.effect = "SpriteGroup" in str(g.name)
            if look.get("blend") and look.get("func"):
                m.blend = tuple(look["func"])
            m.depth_write = bool(look.get("zwrite", True))
            m.unlit = look.get("lit") is not None and not look["lit"]
            if m.unset_vertices and m.had_tris:
                model.notes.append(tr("{0}: {1} undefined vertices in the file (generated by the game); original bytes "
                                      "are available in IGB data.", m.name, len(m.unset_vertices)))
            if m.weights is None and 0 <= bone < len(model.bones):
                m.bone = bone
            model.meshes.append(m)
    for img in images:  # textures no mesh uses, to see and to change too
        texture(img)
    model.clips = read_clips(f, model.bones)
    model.actor_path = actor_path(f)
    read_morphs(f, model)
    import igb_scene  # noqa: E402 - transforms animated without a skeleton
    motion = igb_scene.Motion(f)
    if motion.lengths:
        model.scene_motion = motion
        model.notes += motion.notes
        if not model.clips:
            model.clips = motion.clips()
    for m in model.meshes:
        if m.skinned and m.weights and not model.bones:
            m.weights = None
    return model


# Animations (igAnimation: per bone a track of quaternions and translations at times).

class IgbClip(Clip):
    """An igAnimation on the model's bones: per bone a track of rotations, translations and scales at times. The
    binding used is the one for the model's own skeleton (the skin's) when the animation has several."""

    def __init__(self, f: igb_file.IGB, anim, bones: list[Bone], skeleton=None):
        super().__init__(str(f.get(anim, AN_NAME, "") or f"anim{anim.index}"),
                         (f.get(anim, AN_DURATION, 0) or 0) / 1e9)
        self.bones = bones
        self.object_index = anim.index  # the igAnimation it was read from
        self.order: int | None = None  # its place in the actor's list of animation names
        bindings = [b for b in f.items(f.gref(anim, AN_BINDINGS)) if isinstance(b, igb_file.Obj)]
        binding = next((b for b in bindings if skeleton is not None and f.gref(b, AB_SKELETON) is skeleton),
                       bindings[0] if bindings else None)
        sk = f.gref(binding, AB_SKELETON) if binding is not None else None
        own = read_skeleton(f, sk) if isinstance(sk, igb_file.Obj) else bones
        mem = f.gref(binding, AB_MAP) if binding is not None else None
        track_of = list(struct.unpack_from(f.e + f"{len(mem.data) // 4}i", mem.data, 0))             if isinstance(mem, igb_file.Mem) else []
        # The clip's skeleton's bones on the model's (by name, when they are not the same list).
        by_name = {b.name: i for i, b in enumerate(own)}
        self.of_bone = []
        for i, b in enumerate(bones):
            k = i if i < len(own) and own[i].name == b.name else by_name.get(b.name, -1)
            self.of_bone.append(track_of[k] if 0 <= k < len(track_of) else -1)
        if skeleton is not None and sk is skeleton:  # the skin's own rig: its rest translations
            self.trans = [b.trans for b in bones]
        else:
            self.trans = [own[by_name[b.name]].trans if b.name in by_name else b.trans for b in bones]
        self.tracks = []
        for t in f.items(f.gref(anim, AN_TRACKS)):
            if not isinstance(t, igb_file.Obj):
                self.tracks.append(None)
                continue
            src = f.gref(t, TR_SOURCE)
            const_q = f.get(t, TR_QUAT, (0.0, 0.0, 0.0, 1.0))
            const_q = tuple(const_q) if isinstance(const_q, tuple) and len(const_q) == 4 else (0.0, 0.0, 0.0, 1.0)
            if not isinstance(src, igb_file.Obj) or not src.is_a("igTransformSequence"):
                self.tracks.append(([], [const_q], [], []))
                continue
            times = [v[0] / 1e9 for v in f.data_list(f.gref(src, SQ_TIMES), "q")]
            quats = [tuple(v) for v in f.data_list(f.gref(src, SQ_QUAT), "4f")]
            xl = [tuple(v) for v in f.data_list(f.gref(src, SQ_XLATE), "3f")]
            scales = [tuple(v) for v in f.data_list(f.gref(src, SQ_SCALE), "3f")]
            self.tracks.append((times, quats or [const_q], xl, scales))
        if self.length <= 0:
            self.length = max((tr[0][-1] for tr in self.tracks if tr and tr[0]), default=1.0)
        self._cache: dict[int, list] = {}

    @staticmethod
    def _at(times: list, values: list, t: float):
        if not values:
            return None
        if len(values) == 1 or not times or t <= times[0]:
            return values[0]
        i = bisect.bisect_right(times, t) - 1
        if i >= min(len(times), len(values)) - 1:
            return values[min(len(times), len(values)) - 1]
        u = (t - times[i]) / ((times[i + 1] - times[i]) or 1.0)
        a, b = values[i], values[i + 1]
        return slerp(a, b, u) if len(a) == 4 else [x + (y - x) * u for x, y in zip(a, b)]

    def pose(self, t: float) -> list[list]:
        key = round(t * 1000)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out = []
        for b, bone in enumerate(self.bones):
            k = self.of_bone[b]
            q, tr, sc = None, None, None
            if 0 <= k < len(self.tracks) and self.tracks[k]:
                times, quats, xl = self.tracks[k][:3]
                scales = self.tracks[k][3] if len(self.tracks[k]) > 3 else []
                q = self._at(times, quats, t)
                tr = self._at(times, xl, t) if xl else None
                sc = self._at(times, scales, t) if scales else None
            if q is None:
                if bone.parent >= 0:  # no track: the bind's turn from its parent
                    loc = mul(bone.bind, inverse(self.bones[bone.parent].bind))
                    r = [loc[0:3], loc[4:7], loc[8:11]]
                else:
                    r = [bone.bind[0:3], bone.bind[4:7], bone.bind[8:11]]
            else:
                r = quat_matrix(q)
            tr = tr or self.trans[b]
            if sc is not None:
                r = [[v * sc[i] for v in row] for i, row in enumerate(r)]
            m = [*r[0], 0.0, *r[1], 0.0, *r[2], 0.0, *tr, 1.0]
            p = bone.parent
            out.append(mul(m, out[p]) if 0 <= p < len(out) else m)
        if len(self._cache) > 4000:
            self._cache.clear()
        self._cache[key] = out
        return out


def _orthonormal(m: list) -> list:
    """A blended matrix's rotation made orthonormal again (Gram-Schmidt on its rows), its translation kept."""
    x, y = m[0:3], m[4:7]
    n = math.sqrt(sum(v * v for v in x)) or 1.0
    x = [v / n for v in x]
    d = sum(a * b for a, b in zip(x, y))
    y = [b - d * a for a, b in zip(x, y)]
    n = math.sqrt(sum(v * v for v in y)) or 1.0
    y = [v / n for v in y]
    z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
    return [*x, 0.0, *y, 0.0, *z, 0.0, *m[12:15], 1.0]


class SequenceClip(Clip):
    """Clips the game plays one after the other: each igAnimation's transition definition names the one that
    follows it and how long the two blend (an actor's anim1 then anim2, then anim1 again...). Its time runs
    through every segment in turn."""

    def __init__(self, bones: list[Bone], parts: list[tuple[int, Clip, float]]):
        super().__init__(" → ".join(c.name for _, c, _ in parts), sum(c.length for _, c, _ in parts))
        self.bones = bones
        self.parts = parts  # (index in the model's clips, clip, blend in seconds from the one before)
        self._cache: dict[int, list] = {}

    def segment(self, t: float) -> tuple[int, float]:
        """The part playing at a time (its place in the sequence) and the time within it."""
        t = t % self.length if self.length > 0 else 0.0
        for k, (_, c, _) in enumerate(self.parts):
            if t < c.length or k == len(self.parts) - 1:
                return k, min(t, c.length)
            t -= c.length
        return 0, 0.0

    def pose(self, t: float) -> list[list]:
        key = round(t * 1000)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        k, local = self.segment(t)
        _, clip, blend = self.parts[k]
        out = clip.pose(local)
        if blend > 0 and local < blend:  # still blending out of the part before
            _, before, _ = self.parts[k - 1]
            u = local / blend
            a = local_matrices(self.bones, before.pose(before.length))
            b = local_matrices(self.bones, out)
            mixed = [_orthonormal([x + (y - x) * u for x, y in zip(p, q)]) for p, q in zip(a, b)]
            out = []
            for i, m in enumerate(mixed):
                p = self.bones[i].parent
                out.append(mul(m, out[p]) if 0 <= p < len(out) else m)
        if len(self._cache) > 4000:
            self._cache.clear()
        self._cache[key] = out
        return out


def actor_order(f: igb_file.IGB) -> list[str]:
    """The animation names an actor lists (igStringObjList on the vvActor / igActor), in its order."""
    for a in f.of("vvActor") + f.of("igActor"):
        for s in sorted(a.slots):
            lst = f.ref(a, s) if a.kinds[s] == b"ObjectRef" else None
            if not isinstance(lst, igb_file.Obj) or not lst.is_a("igStringObjList"):
                continue
            names = []
            for so in f.items(lst):
                mem = f.ref(so, 2) if isinstance(so, igb_file.Obj) else None
                if isinstance(mem, igb_file.Mem):
                    names.append(mem.data.split(b"\0", 1)[0].decode("latin-1"))
            if names:
                return names
    return []


def sequence_clip(f: igb_file.IGB, bones: list[Bone], clips: list[Clip]) -> SequenceClip | None:
    """The animations chained by their transitions, from the actor's first, as the game plays them (None when
    no animation leads to another)."""
    by_object = {c.object_index: i for i, c in enumerate(clips) if isinstance(c, IgbClip)}
    following: dict[int, tuple[int, float]] = {}
    for i, c in enumerate(clips):
        if not isinstance(c, IgbClip):
            continue
        anim = f.objects[c.object_index]
        for d in f.items(f.gref(anim, AN_TRANSITIONS)):
            if not isinstance(d, igb_file.Obj):
                continue
            target = f.gref(d, TD_TARGET)
            params = f.gref(d, TD_PARAMS)
            blend = (f.get(params, TP_BLEND, 0) or 0) / 1e9 if isinstance(params, igb_file.Obj) else 0.0
            if isinstance(target, igb_file.Obj) and target.index in by_object and by_object[target.index] != i:
                following.setdefault(i, (by_object[target.index], blend))
                break
    if not following:
        return None
    names = {c.name: i for i, c in enumerate(clips) if isinstance(c, IgbClip)}
    first = next((names[n] for n in actor_order(f) if n in names and names[n] in following),
                 min(following))
    parts, seen, at, blend = [], set(), first, 0.0
    while at not in seen and clips[at].length > 0:
        seen.add(at)
        parts.append((at, clips[at], blend if parts else 0.0))
        if at not in following:
            break
        at, blend = following[at]
    if at == first and parts:  # the loop comes back to the start: blend into it as well
        parts[0] = (parts[0][0], parts[0][1], blend)
    # Only a file that is one performance (a trophy's actor): every clip in the chain. A racer's clips are picked
    # by the game's state, not played in a row.
    whole = len(parts) == sum(isinstance(c, IgbClip) for c in clips)
    return SequenceClip(bones, parts) if len(parts) > 1 and whole else None


def mesh_look(model: Model, m: Mesh) -> tuple[tuple[int, int] | None, bool]:
    """How a mesh is blended and whether it writes depth: as its scene's attributes say, else see-through when a
    scenery mesh's texture is (the game draws water, clouds and lava over what is behind them without saying so)."""
    if m.blend:
        return m.blend, m.depth_write
    tex = model.textures[m.texture] if 0 <= m.texture < len(model.textures) else None
    if tex is not None and m.uv and not m.skinned and m.bone < 0 and tex.soft:
        return (4, 5), False
    return None, m.depth_write


def read_clips(f: igb_file.IGB, bones: list[Bone]) -> list[Clip]:
    if not bones:
        return []
    out = []
    skeleton = main_skeleton(f)
    for a in f.of("igAnimation"):
        try:
            out.append(IgbClip(f, a, bones, skeleton))
        except (struct.error, IndexError, ValueError):
            pass
    names = actor_order(f)
    for c in out:
        c.order = names.index(c.name) if c.name in names else None
    try:
        chain = sequence_clip(f, bones, out)
    except (struct.error, IndexError, ValueError):
        chain = None
    if chain is None:
        return out
    chain.parts = [(i + 1, c, b) for i, c, b in chain.parts]  # the chain goes first in the list
    return [chain, *out]


# Writing a model's meshes back into its .igb.

def stripify(tris: list[tuple[int, int, int]], longest: int = MAX_STRIP) -> list[list[int]]:
    """Triangles as strips (each a list of vertex ids, the decoder turning every other triangle), greedy: each strip
    starts at the triangle with the fewest neighbours left (the mesh's edges are used up from outside in), goes
    the longest of its three ways round, and grows at both ends (the end before its first triangle walked as a
    strip of its own the other way, then turned round; a strip with an odd number of triangles before it gets its
    first vertex twice, a triangle of nothing that keeps the others facing the right way)."""
    import heapq
    tris = [t for t in tris if len(set(t)) == 3]
    by_edge: dict[tuple[int, int], list[int]] = {}
    for k, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            by_edge.setdefault((min(u, v), max(u, v)), []).append(k)
    near = [set() for _ in tris]
    for ts in by_edge.values():
        for t in ts:
            near[t].update(x for x in ts if x != t)
    used = [False] * len(tris)
    free = [len(n) for n in near]
    heap = [(free[k], k) for k in range(len(tris))]
    heapq.heapify(heap)

    def same_way(t, s) -> bool:
        return t in (s, (s[1], s[2], s[0]), (s[2], s[0], s[1]))

    def grow(strip: list[int], taken: set, flip: bool, room: int) -> None:
        """More triangles across the strip's last edge (flip: the triangles faced the other way round)."""
        while room > 0:
            u, v = strip[-2], strip[-1]
            k = len(strip) - 2  # the next triangle's place in the strip
            nxt = None
            for t in by_edge.get((min(u, v), max(u, v)), ()):
                if used[t] or t in taken:
                    continue
                x = next(i for i in tris[t] if i != u and i != v)
                want = (u, v, x) if (k % 2 == 0) != flip else (u, x, v)
                if same_way(want, tris[t]):
                    nxt = (t, x)
                    break
            if nxt is None:
                return
            taken.add(nxt[0])
            strip.append(nxt[1])
            room -= 1

    strips = []
    while heap:
        _, start = heapq.heappop(heap)
        if used[start]:
            continue
        best = None
        a, b, c = tris[start]
        for s0 in ((a, b, c), (b, c, a), (c, a, b)):
            fwd, taken = list(s0), {start}
            grow(fwd, taken, False, longest - 3)
            # Before the first triangle: from it the other way round (c b a ...), walked, then turned round.
            back = [s0[2], s0[1], s0[0]]
            grow(back, taken, True, longest - len(fwd))
            pre = back[3:][::-1]  # the vertices before a b c
            strip = pre + fwd
            if len(pre) % 2:  # an odd number of triangles before: one of nothing first, to keep the faces right
                strip = [strip[0]] + strip
            if best is None or len(taken) > len(best[1]) or \
                    (len(taken) == len(best[1]) and len(strip) < len(best[0])):
                best = (strip, taken)
        for t in best[1]:
            used[t] = True
            for n in near[t]:
                if not used[n]:
                    free[n] -= 1
                    heapq.heappush(heap, (free[n], n))
        strips.append(best[0])
    return strips


def weld(m: Mesh) -> list[tuple[int, int, int]]:
    """The mesh's triangles over one vertex for each set of values (a strip runs on across the vertices that are
    the same in all but their number: copies made by the strips, or by Blender's import)."""
    def r(v, d):
        return tuple(round(x, d) + 0.0 for x in v)
    first: dict[tuple, int] = {}
    same = []
    for i, p in enumerate(m.pos):  # (values that differ by a float's rounding are the same: Blender's normals)
        key = (r(p, 5), r(m.nrm[i], 3) if m.nrm else None, r(m.uv[i], 5) if m.uv else None,
               m.col[i] if m.col else None,
               tuple(sorted((b, round(w, 4)) for b, w in m.weights[i] if w > 0)) if m.weights is not None else None)
        same.append(first.setdefault(key, i))
    return [(same[a], same[b], same[c]) for a, b, c in m.tris]


def _pack(e: str, fmt: str, rows) -> bytes:
    return b"".join(struct.pack(e + fmt, *r) for r in rows)


def _box(f: igb_file.IGB, box, pts) -> None:
    if isinstance(box, igb_file.Obj) and box.is_a("igAABox") and pts:
        lo = tuple(min(p[k] for p in pts) for k in range(3))
        hi = tuple(max(p[k] for p in pts) for k in range(3))
        f.put(box, BOX_MIN, lo)
        f.put(box, BOX_MAX, hi)


def _same_weights(a, b, tol: float = 1e-4) -> bool:
    """Two vertices' weights the same, bone by bone (through glTF they come back rounded)."""
    def total(ws):
        out: dict[int, float] = {}
        for bone, w in ws:
            if w > 0:
                out[bone] = out.get(bone, 0.0) + w
        return out
    ta, tb = total(a), total(b)
    return ta.keys() == tb.keys() and all(abs(ta[k] - tb[k]) <= tol for k in ta)


def write_mesh(f: igb_file.IGB, model: Model, old: Mesh, new: Mesh, notes: list[str]) -> None:
    """A mesh read from the file (old) given new's vertices and triangles: the vertex array's streams, the weights
    and palette, the strips. new is in the model's space (old's matrix or bone taken off here)."""
    attr = f.objects[old.attr]
    va = f.gref(attr, GA_VA)
    e = f.e
    fmt = f.get(va, VA_FORMAT, 0)
    st = streams(f, va)
    # The order the vertices go in: the old one when nothing but the vertices' values changed, else new strips.
    ia = index_array(f, attr) if old.indexed else None
    tri_list = ia is None and f.get(attr, GA_PRIM, PRIM_STRIPS) == PRIM_TRIS  # three vertices a triangle, in order
    if ia is not None:  # Xbox retail: the vertices once each, the strips through the index array
        same = len(new.pos) == len(old.pos) and sorted(new.tris) == sorted(old.tris)
    elif tri_list:
        same = len(new.pos) == len(old.pos) and list(map(tuple, new.tris)) == list(map(tuple, old.tris))
    else:
        same = (old.strips is not None and len(new.pos) == len(old.pos) and new.strips == old.strips and
                sorted(new.tris) == sorted(old.tris))
    strip_idx = None
    if same and (ia is not None or tri_list):
        order, lengths = list(range(len(new.pos))), None
    elif tri_list:  # the triangles as they are, each with its own three vertices
        order, lengths = [i for t in new.tris for i in t], None
    elif same:
        order, lengths = list(range(len(new.pos))), list(old.strips)
    else:
        strips = stripify(weld(new))
        order = [i for s in strips for i in s]
        lengths = [len(s) for s in strips]
        if ia is not None:
            at: dict[int, int] = {}
            strip_idx = [at.setdefault(i, len(at)) for i in order]
            order = list(at)
    if not order:
        notes.append(tr("{0}: no triangles; left unchanged", old.name))
        return
    if len(order) > 65535:
        raise ModelError(tr("{0}: {1} strip vertices (too many)", old.name, len(order)))
    # Back into the mesh's own space.
    if old.skinned:
        place = IDENTITY
    elif 0 <= old.bone < len(model.bones):
        place = plain(inverse(model.bones[old.bone].bind))
    else:
        place = plain(inverse(old.matrix))
    pos = [new.pos[i] if place is IDENTITY else point(new.pos[i], place) for i in order]
    st[S_POS].data = _pack(e, "3f", pos)
    st[S_POS].size = len(st[S_POS].data)
    if S_NRM in st:
        nrm = new.nrm or [(0.0, 0.0, 1.0)] * len(new.pos)
        st[S_NRM].data = _pack(e, "3f", (nrm[i] if place is IDENTITY else normalised(direction(nrm[i], place))
                                         for i in order))
        st[S_NRM].size = len(st[S_NRM].data)
    if S_COL in st:
        col = new.col or [NEUTRAL] * len(new.pos)
        st[S_COL].data = b"".join(bytes(max(0, min(255, int(c))) for c in col[i]) for i in order)
        st[S_COL].size = len(st[S_COL].data)
    if S_UV in st:
        uv = new.uv or [(0.0, 0.0)] * len(new.pos)
        st[S_UV].data = _pack(e, "2f", (uv[i] for i in order))
        st[S_UV].size = len(st[S_UV].data)
    nw, ni = (fmt >> 4) & 15, (fmt >> 8) & 15
    keep_weights = same and old.weights is not None and new.weights is not None and         len(old.weights) == len(new.weights) and all(_same_weights(a, b) for a, b in zip(old.weights, new.weights))
    if old.skinned and ni and not keep_weights:  # (weights equal to the file's keep its bytes)
        bms = [model.bones[i].bm for i in range(len(model.bones))]

        def bm_of(bone: int) -> int:  # a bone without a blend matrix: the nearest parent with one
            while 0 <= bone < len(bms) and bms[bone] < 0:
                bone = model.bones[bone].parent
            return bms[bone] if 0 <= bone < len(bms) else 0

        # The palette: the old one, the blend matrices the new weights need after it.
        bms_node = None
        for o in f.of("igBlendMatrixSelect"):
            if any(isinstance(g, igb_file.Obj) and old.attr in [a.index for a in node_attrs(f, g)]
                   for g in _geometries_under(f, o)):
                bms_node = o
                break
        il = f.gref(bms_node, BMS_INDICES) if bms_node is not None else None
        palette = [v[0] for v in f.data_list(il, "i")]
        slot = {bm: k for k, bm in enumerate(palette)}
        weights = new.weights or [[(0, 1.0)]] * len(new.pos)
        dropped = 0
        wrows, irows = [], []
        for i in order:
            acc: dict[int, float] = {}
            for b, w in weights[i]:
                if w >= 0:
                    bm = bm_of(b)
                    acc[bm] = acc.get(bm, 0.0) + w
            top = sorted(acc.items(), key=lambda x: -x[1])
            if sum(1 for _, w in top if w > 0) > ni:
                dropped += 1
            top = top[:ni] or [(palette[0] if palette else 0, 1.0)]
            if top[0][1] <= 0:
                top = [(top[0][0], 1.0)]
            top = [(bm if w > 0 or bm in slot else top[0][0], w) for bm, w in top]
            total = sum(w for _, w in top) or 1.0
            if abs(total - 1.0) < 1e-6:  # as they are (back unchanged)
                total = 1.0
            top = [(bm, w / total) for bm, w in top]
            for bm, _ in top:
                if bm not in slot:
                    slot[bm] = len(palette)
                    palette.append(bm)
            top += [(top[0][0], 0.0)] * (ni - len(top))
            irows.append(bytes(slot[bm] for bm, _ in top))
            ws = [w for _, w in top]
            wrows.append(ws[:nw] + [0.0] * (nw - len(ws[:nw])))
        if max(palette, default=0) > 255 or len(palette) > 255:
            raise ModelError(tr("{0}: too many palette matrices ({1})", old.name, len(palette)))
        if dropped:
            notes.append(tr("{0}: {1} vertices had more than {2} bones; kept the {3} strongest influences", old.name, dropped, ni, ni))
        bw, bi = f.gref(va, VA_WEIGHTS), f.gref(va, VA_INDICES)
        if isinstance(bw, igb_file.Mem) and nw:
            bw.data = b"".join(struct.pack(e + f"{nw}f", *r) for r in wrows)
            bw.size = len(bw.data)
        bi.data = b"".join(irows)
        bi.size = len(bi.data)
        if il is not None and len(palette) != len(f.data_list(il, "i")):
            f.set_list(il, struct.pack(e + f"{len(palette)}i", *palette), len(palette))
            notes.append(tr("{0}: the bone palette now contains {1} matrices", old.name, len(palette)))
    f.put(va, VA_COUNT, len(order))
    if tri_list:
        if not same:
            f.put(attr, GA_COUNT, len(order) // 3)
        notes.append(tr("{0}: {1} triangles, {2} vertices", old.name, len(new.tris), len(order))
                     + (tr(" (unchanged)") if same else ""))
        for g in f.of("igGeometry"):
            if old.attr in [a.index for a in node_attrs(f, g)]:
                _box(f, f.gref(g, G_BOX), pos)
        return
    if ia is not None:
        if same:  # the index array and the strips stay as they are
            notes.append(tr("{0}: {1} triangles, {2} vertices", old.name, len(new.tris), len(order)) + tr(" (unchanged)"))
        else:
            prim = f.get(attr, GA_PRIM, PRIM_STRIPS)
            f.put(attr, GA_OFFSET, 0)
            if prim == PRIM_STRIPS:
                write_indices(f, ia, strip_idx)
                pl = f.gref(attr, GA_LENGTHS)
                lm = f.gref(pl, PL_MEM)
                lm.data = struct.pack(e + f"{len(lengths)}I", *lengths)
                lm.size = len(lm.data)
                f.put(pl, PL_COUNT, len(lengths))
                f.put(attr, GA_COUNT, len(lengths))
            else:
                tris3 = strip_triangles(lengths, PRIM_STRIPS, len(lengths), len(strip_idx))
                write_indices(f, ia, [strip_idx[i] for t in tris3 for i in t])
                f.put(attr, GA_COUNT, len(tris3))
            notes.append(tr("{0}: {1} triangles, {2} vertices, {3} indices in {4} strips", old.name, len(new.tris),
                            len(order), len(strip_idx), len(lengths)))
        for g in f.of("igGeometry"):
            if old.attr in [a.index for a in node_attrs(f, g)]:
                _box(f, f.gref(g, G_BOX), pos)
        return
    notes.append(tr("{0}: {1} triangles, {2} vertices in {3} strips", old.name, len(new.tris), len(order), len(lengths))
                 + (tr(" (unchanged)") if same else ""))
    prim = f.get(attr, GA_PRIM, PRIM_STRIPS)
    if prim == PRIM_STRIPS:
        pl = f.gref(attr, GA_LENGTHS)
        lm = f.gref(pl, PL_MEM)
        lm.data = struct.pack(e + f"{len(lengths)}I", *lengths)
        lm.size = len(lm.data)
        f.put(pl, PL_COUNT, len(lengths))
        f.put(attr, GA_COUNT, len(lengths))
    else:  # a list of triangles: the strips' triangles as threes
        tris3 = strip_triangles(lengths, PRIM_STRIPS, len(lengths), len(order))
        rows = [i for t in tris3 for i in t]
        for k in list(st):
            mem = st[k]
            size = {S_POS: 12, S_NRM: 12, S_COL: 4, S_UV: 8}.get(k)
            if size:
                mem.data = b"".join(mem.data[size * i:size * i + size] for i in rows)
                mem.size = len(mem.data)
        for mem, size in ((f.gref(va, VA_WEIGHTS), 4 * nw), (f.gref(va, VA_INDICES), ni)):
            if isinstance(mem, igb_file.Mem) and size:
                mem.data = b"".join(mem.data[size * i:size * i + size] for i in rows)
                mem.size = len(mem.data)
        f.put(va, VA_COUNT, len(rows))
        f.put(attr, GA_COUNT, len(tris3))
    for g in f.of("igGeometry"):
        if old.attr in [a.index for a in node_attrs(f, g)]:
            _box(f, f.gref(g, G_BOX), pos)


def _geometries_under(f: igb_file.IGB, o, depth: int = 0) -> list:
    if o is None or depth > 64:
        return []
    if o.is_a("igGeometry"):
        return [o]
    return [g for k in node_kids(f, o) for g in _geometries_under(f, k, depth + 1)]


def _halve(w: int, h: int, rgba: bytes) -> tuple[int, int, bytes]:
    """A mip level down (2x2 box filter)."""
    nw, nh = max(1, w // 2), max(1, h // 2)
    out = bytearray()
    for y in range(nh):
        for x in range(nw):
            acc = [0, 0, 0, 0]
            for dy in (0, 1):
                for dx in (0, 1):
                    o = 4 * (min(h - 1, 2 * y + dy) * w + min(w - 1, 2 * x + dx))
                    for k in range(4):
                        acc[k] += rgba[o + k]
            out += bytes((v + 2) // 4 for v in acc)
    return nw, nh, bytes(out)


def _level_size(w: int, h: int, fmt: int, bits: int) -> int:
    if fmt in (FMT_DXT1, FMT_DXT3, FMT_DXT5):
        return ((w + 3) // 4) * ((h + 3) // 4) * (8 if fmt == FMT_DXT1 else 16)
    if bits in (4, 8) and fmt in (FMT_CLUT8, FMT_CLUT4):
        return w * h if bits == 8 else (w * h + 1) // 2
    return w * h * BYTES_PER_PIXEL.get(fmt, 4)


def encode_picture(f: igb_file.IGB, img, w: int, h: int, rgba: bytes) -> None:
    """A picture into an igImage of its own size and kind. A palette is rebuilt in logical order with its alpha in
    the range it had; DXT is recompressed (lossy). Mip levels stored after the image are rebuilt from it."""
    iw, ih = f.get(img, IM_W, 0), f.get(img, IM_H, 0)
    if (w, h) != (iw, ih):  # to the image's size (nearest texel)
        rgba = b"".join(rgba[4 * ((y * h // ih) * w + (x * w // iw)):4 * ((y * h // ih) * w + (x * w // iw)) + 4]
                        for y in range(ih) for x in range(iw))
    px = f.gref(img, IM_PX)
    clut = f.gref(img, IM_CLUT)
    bits = f.get(img, IM_BITS, 0)
    fmt = f.get(img, IM_FMT, 0)
    if fmt in (FMT_DXT1, FMT_DXT3, FMT_DXT5):
        import igb_texture  # noqa: E402

        def level(lw, lh, data):
            return igb_texture.encode(lw, lh, data, fmt)
    elif bits in (4, 8) and isinstance(clut, igb_file.Obj):
        import png_util  # noqa: E402 - the palette's median cut
        cd = f.gref(clut, CL_DATA)
        count = len(cd.data) // 4
        scale = _alpha_scale(cd.data[3::4])
        pixels = [tuple(rgba[4 * i:4 * i + 4]) for i in range(iw * ih)]
        palette, _ = png_util.quantise(pixels, min(count, 1 << bits))
        palette = list(palette) + [(0, 0, 0, 255)] * (count - len(palette))
        cd.data = b"".join(bytes((r, g, b, (a + 1) // 2 if scale == 2 else a)) for r, g, b, a in palette)

        def level(lw, lh, data):
            index = png_util.nearest(palette, [tuple(data[4 * i:4 * i + 4]) for i in range(lw * lh)])
            if bits == 8:
                return bytes(index)
            return bytes(index[i] | ((index[i + 1] if i + 1 < len(index) else 0) << 4)
                         for i in range(0, len(index), 2))
    elif fmt in BYTES_PER_PIXEL:
        alpha_scale = _alpha_scale(px.data[3::4]) if fmt == FMT_RGBA else 1

        def level(lw, lh, data):
            n = lw * lh
            if fmt == FMT_L8:
                return bytes((data[4 * i] * 299 + data[4 * i + 1] * 587 + data[4 * i + 2] * 114 + 500) // 1000
                             for i in range(n))
            if fmt == FMT_RGB:
                return b"".join(data[4 * i:4 * i + 3] for i in range(n))
            if fmt == FMT_RGBA:
                return b"".join(data[4 * i:4 * i + 3] + bytes(((data[4 * i + 3] + 1) // 2 if alpha_scale == 2
                                                               else data[4 * i + 3],)) for i in range(n))
            return struct.pack(f.e + f"{n}H", *(((data[4 * i] * 31 + 127) // 255 << 11) |
                                                ((data[4 * i + 1] * 31 + 127) // 255 << 6) |
                                                ((data[4 * i + 2] * 31 + 127) // 255 << 1) |
                                                (1 if data[4 * i + 3] >= 128 else 0) for i in range(n)))
    else:
        raise ModelError(f"image {getattr(img, 'index', '?')}: pixel format {fmt} cannot be written")
    out = bytearray(level(iw, ih, rgba))
    lw, lh, data = iw, ih, rgba
    while len(out) < len(px.data) and (lw > 1 or lh > 1):  # the mip chain after it, when there is one
        lw, lh, data = _halve(lw, lh, data)
        if len(out) + _level_size(lw, lh, fmt, bits) > len(px.data):
            break
        out += level(lw, lh, data)
    px.data = bytes(out) + px.data[len(out):]
    px.size = len(px.data)


def same_texture(a: str, b: str) -> bool:
    """Two names of one texture («Tiny_GAME.png» in the .igb, «Tiny_GAME» in the glTF)."""
    def stem(n: str) -> str:
        n = n.replace("\\", "/").rsplit("/", 1)[-1]
        return n.rsplit(".", 1)[0].lower() if "." in n else n.lower()
    return stem(a) == stem(b)


def match_meshes(model: Model, other: Model) -> list[tuple[Mesh, Mesh]]:
    """The other model's meshes on this one's, by name (Blender's «.001» endings left out)."""
    def base(name: str) -> str:
        name = name.split("|")[-1]
        while len(name) > 4 and name[-4] == "." and name[-3:].isdigit():
            name = name[:-4]
        return name
    by = {}
    for m in other.meshes:
        by.setdefault(base(m.name), []).append(m)
    out = []
    for m in model.meshes:
        cands = by.get(base(m.name)) or []
        if cands:
            out.append((m, cands.pop(0)))
    return out


def merge(meshes: list[Mesh]) -> Mesh:
    """Several pieces (a mesh Blender split by material) as one."""
    if len(meshes) == 1:
        return meshes[0]
    out = Mesh(meshes[0].name)
    out.nrm = [] if all(m.nrm for m in meshes) else None
    out.col = [] if any(m.col for m in meshes) else None
    out.uv = [] if all(m.uv for m in meshes) else None
    out.weights = [] if all(m.weights is not None for m in meshes) else None
    for m in meshes:
        base = len(out.pos)
        out.pos += m.pos
        if out.nrm is not None:
            out.nrm += m.nrm
        if out.col is not None:
            out.col += m.col or [NEUTRAL] * len(m.pos)
        if out.uv is not None:
            out.uv += m.uv
        if out.weights is not None:
            out.weights += m.weights
        out.tris += [(a + base, b + base, c + base) for a, b, c in m.tris]
    out.texture = meshes[0].texture
    return out


def unique_names(names: list[str]) -> list[str]:
    """Names made different as the glTF export makes them (a second «Pant_BackR01» is «Pant_BackR01.1»)."""
    seen: dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}.{seen[n] - 1}")
    return out


def bones_onto(model: Model, other: Model) -> dict[int, int]:
    """The other model's bones on this one's, by name (case aside, a «Armature|» prefix aside); a bone this one has
    not: its nearest parent that it has."""
    def key(n: str) -> str:
        return n.split("|")[-1].split(":")[-1].lower()
    by = {key(n): i for i, n in enumerate(unique_names([b.name for b in model.bones]))}
    out = {}
    for i, b in enumerate(other.bones):
        k, j = by.get(key(b.name)), i
        while k is None and j >= 0:
            j = other.bones[j].parent
            k = by.get(key(other.bones[j].name)) if j >= 0 else None
        out[i] = k if k is not None else 0
    return out


def apply(model: Model, other: Model) -> tuple[bytes, list[str]]:
    """The .igb of model (read from it) with the meshes and textures of other in place of its own (by name): the
    file's bytes and what was done. other's bones are matched to the file's by name: the skeleton stays the file's."""
    if model.igb is None:
        raise ModelError("il modello non viene da un .igb")
    f = igb_file.IGB(model.igb.write())  # a copy to change
    notes: list[str] = []
    onto = bones_onto(model, other)
    pairs = match_meshes(model, other)
    done = set()
    for old, new in pairs:
        nm = new
        if nm.weights is not None:
            nm = _rebound(nm, onto)
        write_mesh(f, model, old, nm, notes)
        if nm.shapes:
            notes.append(tr("{0}: {1} blendshapes not written (the game's IGB cannot store imported ones)",
                            old.name, len(nm.shapes)))
        done.add(old.name)

    for m in model.meshes:
        if m.name not in done:
            notes.append(tr("{0}: not found in the imported file; left unchanged", m.name))
    for t in other.textures:
        if not t.changed:
            continue
        mine = next((k for k in model.textures if same_texture(k.name, t.name)), None)
        if mine is None or mine.image < 0:
            notes.append(tr("texture {0}: no matching name in the file", t.name))
            continue
        encode_picture(f, f.objects[mine.image], t.w, t.h, t.rgba)
        notes.append(tr("texture {0}: replaced", t.name))
    return f.write(), notes


def _rebound(m: Mesh, onto: dict[int, int]) -> Mesh:
    out = Mesh(m.name)
    out.__dict__.update(m.__dict__)
    out.weights = [[(onto.get(b, 0), w) for b, w in vw] for vw in m.weights]
    return out


def with_textures(model: Model, changes: dict[int, tuple[int, int, bytes]]) -> tuple[bytes, list[str]]:
    """The .igb with some of its textures' pictures replaced (index into model.textures -> w, h, rgba)."""
    f = igb_file.IGB(model.igb.write())
    notes = []
    for k, (w, h, rgba) in changes.items():
        t = model.textures[k]
        img = f.objects[t.image]
        try:
            same = picture(f, img) == (w, h, bytes(rgba))
        except ModelError:
            same = False
        if same:  # an image as it was keeps its bytes (DXT is lossy)
            notes.append(tr("texture {0}: unchanged", t.name))
            continue
        encode_picture(f, img, w, h, rgba)
        notes.append(tr("texture {0}: replaced", t.name))
    return f.write(), notes


# Looking.

def write_obj(model: Model, path: Path) -> None:
    lines, base = [f"# {model.source}"], 1
    for m in model.meshes:
        lines.append(f"o {m.name}")
        place = model.bones[m.bone].bind if 0 <= m.bone < len(model.bones) else (IDENTITY if m.skinned else m.matrix)
        lines += [f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in (point(q, place) for q in m.pos)]
        uv = m.uv or [(0.0, 0.0)] * len(m.pos)
        lines += [f"vt {t[0]:.6f} {1 - t[1]:.6f}" for t in uv]
        lines += [f"f {a + base}/{a + base} {b + base}/{b + base} {c + base}/{c + base}" for a, b, c in m.tris]
        base += len(m.pos)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def describe(model: Model) -> list[str]:
    out = [f"{len(model.bones)} bones, {len(model.meshes)} meshes, {len(model.textures)} textures, "
           f"{len(model.clips)} animations"]
    for m in model.meshes:
        kind = "skin" if m.skinned else ("rigid on a bone" if m.bone >= 0 else "rigid")
        out.append(f"  {m.name}: {len(m.pos)} vertices, {len(m.tris)} triangles, {kind}, LOD {m.lod}, "
                   f"texture {model.textures[m.texture].name if m.texture >= 0 else '-'}")
    for c in model.clips:
        out.append(f"  animation {c.name}: {c.length:.2f} s")
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    model = from_igb(Path(sys.argv[1]).read_bytes(), Path(sys.argv[1]).name)
    print("\n".join(describe(model)))
    if len(sys.argv) > 3 and sys.argv[2] == "--obj":
        write_obj(model, Path(sys.argv[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
