bl_info = {
    "name": "Mega-Poly Live Link",
    "author": "mega-poly",
    "version": (2, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > Mega-Poly",
    "description": "Sculpt trillions of polygons: Blender edits a <=1M-poly window, mega-poly is the backend",
    "category": "3D View",
}

import select
import socket
import struct
import time
import threading
import queue

import bpy
import numpy as np
from mathutils import Matrix

WIN = "MegaPoly Window"
PRE = "MegaPoly Preview"
_awaiting = 0.0
_sent_view = None
_prev_view = None
_auto_t = 0.0
_last_edit = 0.0
_pv_sent = False
_hidden = []

_sock = None
_dirty = True
_win_dirty = False
_frame = None
_last_send = 0.0
_last_win = 0.0
_rx = bytearray()
_win_base = None


_txq = queue.Queue(maxsize=16)


_wd_lock = threading.Lock()
_wd_pend = {}


def _wd_merge(gen, idx, pos):
    with _wd_lock:
        old = _wd_pend.get(gen)
        if old is not None:
            idx = np.concatenate((old[0], idx))
            pos = np.concatenate((old[1], pos))
            rev = idx[::-1]
            _, first = np.unique(rev, return_index=True)
            keep = len(idx) - 1 - first
            keep.sort()
            idx = idx[keep]
            pos = pos[keep]
        _wd_pend[gen] = (idx, pos)


def _wd_flush():
    with _wd_lock:
        if not _wd_pend:
            return
        items = list(_wd_pend.items())
        _wd_pend.clear()
    s = _sock
    if s is None:
        return
    for gen, (idx, pos) in items:
        payload = (
            b"MPWD"
            + struct.pack("<II", len(idx), gen)
            + idx.astype("<u4").tobytes()
            + pos.astype("<f4").tobytes()
        )
        try:
            s.sendall(payload)
        except Exception:
            _disconnect()
            return


def _tx_loop():
    while True:
        try:
            data = _txq.get(timeout=0.01)
        except queue.Empty:
            data = None
        _wd_flush()
        if data is None:
            continue
        s = _sock
        if s is None:
            continue
        try:
            s.sendall(data)
        except Exception:
            _disconnect()


def _enqueue(data):
    try:
        _txq.put_nowait(data)
    except queue.Full:
        pass


threading.Thread(target=_tx_loop, daemon=True).start()


_vl = [False]
_win_meta = {"q": None, "b": None}


def _border_mask(quads, nv):
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    a = np.concatenate((q[:, 0], q[:, 1], q[:, 2], q[:, 3]))
    b = np.concatenate((q[:, 1], q[:, 2], q[:, 3], q[:, 0]))
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = lo * np.int64(nv) + hi
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    one = cnt[inv.ravel()] == 1
    m = np.zeros(nv, dtype=bool)
    m[a[one]] = True
    m[b[one]] = True
    return m
_err_t = 0.0


def _log_err(tag):
    global _err_t
    now = time.time()
    if now - _err_t > 2.0:
        _err_t = now
        import traceback
        print("[mega-poly] error in %s:\n%s" % (tag, traceback.format_exc()))


def _mp_to_bl(a):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 3)
    return np.ascontiguousarray(np.stack((a[:, 0], -a[:, 2], a[:, 1]), axis=1))


def _bl_to_mp(a):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 3)
    return np.ascontiguousarray(np.stack((a[:, 0], a[:, 2], -a[:, 1]), axis=1))


def _view_basis():
    wob = bpy.data.objects.get(WIN)
    if _vl[0] and wob is not None:
        cc = wob.get("mp_center")
        r = float(wob.get("mp_radius", 0.0))
        if cc is not None and r > 0.0:
            return (np.array([cc[0], cc[1], cc[2]], dtype=np.float64), r)
    if _frame is not None:
        fc, sc = _frame
        return (-np.asarray(fc, dtype=np.float64) * sc, float(sc))
    return None


def _view_space():
    try:
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == 'VIEW_3D':
                    return a.spaces.active
    except Exception:
        pass
    return None


def _view_apply(old, center, radius):
    global _sent_view
    _vl[0] = True
    sp = _view_space()
    if sp is not None:
        try:
            sp.clip_start = 1e-4
            sp.clip_end = 1000.0
        except Exception:
            pass
    r2 = float(radius)
    if old is None or r2 <= 0.0:
        return
    A, B = old
    c2 = np.array([center[0], center[1], center[2]], dtype=np.float64)
    k = B / r2
    off = (A - c2) / r2
    r3 = _view_r3()
    if r3 is not None:
        loc = np.array(r3.view_location, dtype=np.float64)
        lm = np.array([loc[0], loc[2], -loc[1]], dtype=np.float64)
        nl = off + lm * k
        r3.view_location = (float(nl[0]), float(-nl[2]), float(nl[1]))
        r3.view_distance = float(r3.view_distance) * k
    if _sent_view is not None:
        sv = np.asarray(_sent_view, dtype=np.float64)
        _sent_view = np.concatenate((off + sv[:3] * k, sv[3:]))


def _send_view(budget, want_pv, cur, basis):
    A, B = basis
    if _vl[0]:
        _enqueue(
            b"MPVL"
            + struct.pack("<II", budget, want_pv)
            + struct.pack("<6f", *[float(x) for x in cur])
            + struct.pack("<I", _win_gen)
        )
    else:
        v = np.concatenate((A + B * np.asarray(cur[:3], dtype=np.float64), np.asarray(cur[3:], dtype=np.float64)))
        _enqueue(b"MPVW" + struct.pack("<II", budget, want_pv) + struct.pack("<6f", *[float(x) for x in v]))


def _disconnect():
    global _sock
    if _sock is not None:
        try:
            _sock.close()
        except Exception:
            pass
    _sock = None


def _connect(port):
    global _sock, _dirty, _rx, _pv_sent, _sent_view, _awaiting
    _disconnect()
    _rx = bytearray()
    for p in range(port, port + 10):
        s = None
        try:
            s = socket.create_connection(("127.0.0.1", p), timeout=0.5)
            s.settimeout(0.5)
            hello = b""
            while len(hello) < 4:
                c = s.recv(4 - len(hello))
                if not c:
                    break
                hello += c
            if hello != b"MPHI":
                s.close()
                continue
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(30.0)
            _sock = s
            _dirty = True
            _pv_sent = False
            _sent_view = None
            _awaiting = 0.0
            _vl[0] = False
            return True
        except Exception:
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
    _sock = None
    return False


def _gather(context, evaluated):
    global _frame
    dg = context.evaluated_depsgraph_get()
    verts, sizes, idx = [], [], []
    off = 0
    for ob in context.view_layer.objects:
        if ob.type != 'MESH' or ob.name == WIN or ob.name == PRE or not (ob.select_get() or ob.name in _hidden):
            continue
        eo = None
        if evaluated and ob.name not in _hidden:
            eo = ob.evaluated_get(dg)
            me = eo.to_mesh()
        else:
            me = ob.data
        nv = len(me.vertices)
        npoly = len(me.polygons)
        if nv == 0 or npoly == 0:
            if eo is not None:
                eo.to_mesh_clear()
            continue
        co = np.empty(nv * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(nv, 3)
        m = np.array(ob.matrix_world, dtype=np.float32)
        co = co @ m[:3, :3].T + m[:3, 3]
        co = np.stack((co[:, 0], co[:, 2], -co[:, 1]), axis=1)
        nl = len(me.loops)
        lp = np.empty(nl, dtype=np.int32)
        me.loops.foreach_get("vertex_index", lp)
        sz = np.empty(npoly, dtype=np.int32)
        me.polygons.foreach_get("loop_total", sz)
        if eo is not None:
            eo.to_mesh_clear()
        verts.append(co)
        sizes.append(sz)
        idx.append(lp + off)
        off += nv
    if not verts:
        return None
    co = np.concatenate(verts)
    if _frame is None:
        mn = co.min(axis=0)
        mx = co.max(axis=0)
        center = (mn + mx) * 0.5
        rad = float(np.sqrt(((co - center) ** 2).sum(axis=1).max()))
        _frame = (center, 1.0 / max(rad, 1e-9))
    center, scale = _frame
    co = ((co - center) * scale).astype("<f4")
    sz = np.concatenate(sizes).astype("<u4")
    ix = np.concatenate(idx).astype("<u4")
    return (
        b"MPLK"
        + struct.pack("<II", len(co), len(sz))
        + co.tobytes()
        + struct.pack("<I", len(ix))
        + sz.tobytes()
        + ix.tobytes()
    )


def _send(context):
    global _last_send
    if _sock is None:
        return
    props = context.scene.mega_poly_link
    data = _gather(context, props.evaluated)
    if data is None:
        return
    try:
        _enqueue(data)
    except Exception:
        _disconnect()
    _last_send = time.time()


def _win_matrix(center, radius):
    if center is None or _frame is None:
        return Matrix.Identity(4)
    fc, sc = _frame
    s = float(radius) / sc
    sw = np.array(center, dtype=np.float64) / sc + np.array(fc, dtype=np.float64)
    return Matrix((
        (s, 0.0, 0.0, float(sw[0])),
        (0.0, s, 0.0, float(-sw[2])),
        (0.0, 0.0, s, float(sw[1])),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _hide_sources():
    ctx = bpy.context
    if not ctx.scene.mega_poly_link.hide_src:
        return
    for o in list(ctx.view_layer.objects):
        if o.type == 'MESH' and o.name != WIN and o.name != PRE and o.select_get():
            try:
                o.select_set(False)
                o.hide_set(True)
            except Exception:
                continue
            if o.name not in _hidden:
                _hidden.append(o.name)


def _apply_pin(me, mask, on):
    try:
        at = me.attributes.get(".sculpt_mask")
        if at is None:
            if not on:
                return
            at = me.attributes.new(".sculpt_mask", 'FLOAT', 'POINT')
        if on:
            vals = mask.astype(np.float32)
        else:
            vals = np.zeros(len(mask), dtype=np.float32)
        at.data.foreach_set("value", vals)
        me.update()
    except Exception:
        _log_err("pin-mask")


def _build_window(pos, quads, radius, center=None):
    global _win_base, _win_dirty, _awaiting
    pos = _mp_to_bl(pos)
    _old_basis = _view_basis()
    _ob0 = bpy.data.objects.get(WIN)
    _me0 = bpy.data.meshes.get(WIN)
    _q0 = _win_meta["q"]
    if (
        _ob0 is not None
        and _me0 is not None
        and _ob0.data is _me0
        and _q0 is not None
        and len(_me0.vertices) == len(pos)
        and len(_q0) == len(quads)
        and np.array_equal(_q0, quads)
    ):
        try:
            _me0.vertices.foreach_set("co", pos.ravel())
            _me0.update()
            _ob0["mp_radius"] = float(radius)
            if center is not None:
                _ob0["mp_center"] = [float(center[0]), float(center[1]), float(center[2])]
            _ob0.matrix_world = _win_matrix(center, radius)
            _win_base = pos.astype(np.float32).copy()
            _win_dirty = False
            _awaiting = 0.0
            return
        except Exception:
            _log_err("window-inplace")
    ctx = bpy.context
    ob = bpy.data.objects.get(WIN)
    was_sculpt = ob is not None and ob.mode == 'SCULPT'
    if ob is not None and ob.mode != 'OBJECT':
        try:
            ctx.view_layer.objects.active = ob
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass
    me = bpy.data.meshes.get(WIN)
    if me is None:
        me = bpy.data.meshes.new(WIN)
    if ob is None:
        ob = bpy.data.objects.new(WIN, me)
        ctx.scene.collection.objects.link(ob)
    else:
        ob.data = me
    me.clear_geometry()
    nq = len(quads) // 4
    try:
        me.vertices.add(len(pos))
        me.vertices.foreach_set("co", pos.ravel())
        me.loops.add(nq * 4)
        me.loops.foreach_set("vertex_index", quads.astype(np.int32))
        me.polygons.add(nq)
        me.polygons.foreach_set("loop_start", np.arange(0, nq * 4, 4, dtype=np.int32))
        me.polygons.foreach_set("loop_total", np.full(nq, 4, dtype=np.int32))
        me.update(calc_edges=False)
    except Exception:
        me.clear_geometry()
        me.from_pydata(pos.tolist(), [], quads.reshape(-1, 4).tolist())
        me.update()
    try:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    except Exception:
        pass
    ob["mp_radius"] = float(radius)
    if center is not None:
        ob["mp_center"] = [float(center[0]), float(center[1]), float(center[2])]
    ob.matrix_world = _win_matrix(center, radius)
    _win_base = pos.astype(np.float32).copy()
    _win_meta["q"] = quads.copy()
    _win_meta["b"] = _border_mask(quads, len(pos))
    _apply_pin(me, _win_meta["b"], bpy.context.scene.mega_poly_link.pin_border)
    _hide_sources()
    _win_dirty = False
    _awaiting = 0.0
    if was_sculpt:
        try:
            for o in ctx.view_layer.objects:
                o.select_set(False)
            ob.select_set(True)
            ctx.view_layer.objects.active = ob
            bpy.ops.object.mode_set(mode='SCULPT')
        except Exception:
            pass


def _build_preview(pos, quads, radius, center):
    pos = _mp_to_bl(pos)
    ctx = bpy.context
    me = bpy.data.meshes.get(PRE)
    if me is None:
        me = bpy.data.meshes.new(PRE)
    ob = bpy.data.objects.get(PRE)
    if ob is None:
        ob = bpy.data.objects.new(PRE, me)
        ctx.scene.collection.objects.link(ob)
    else:
        ob.data = me
    me.clear_geometry()
    nq = len(quads) // 4
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.ravel())
    me.loops.add(nq * 4)
    me.loops.foreach_set("vertex_index", quads.astype(np.int32))
    me.polygons.add(nq)
    me.polygons.foreach_set("loop_start", np.arange(0, nq * 4, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(nq, 4, dtype=np.int32))
    me.update(calc_edges=False)
    try:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    except Exception:
        pass
    ob.hide_select = True
    ob.matrix_world = _win_matrix(center, radius)
    if ctx.scene.mega_poly_link.hide_src:
        for o in list(ctx.view_layer.objects):
            if o.type == 'MESH' and o.name != WIN and o.name != PRE and o.select_get():
                o.select_set(False)
                o.hide_set(True)
                if o.name not in _hidden:
                    _hidden.append(o.name)


def _poll_rx():
    global _rx, _pv_sent, _sent_view, _awaiting, _win_gen
    if _sock is None:
        return
    try:
        while True:
            r, _, _ = select.select([_sock], [], [], 0)
            if not r:
                break
            chunk = _sock.recv(1 << 22)
            if not chunk:
                _disconnect()
                return
            _rx += chunk
    except Exception:
        _disconnect()
        return
    while len(_rx) >= 32:
        mg = bytes(_rx[0:4])
        if mg != b"MPWN" and mg != b"MPPV":
            _rx = bytearray()
            return
        nv, nq, rad, cx, cy, cz, gn = struct.unpack_from("<IIffffI", _rx, 4)
        need = 32 + nv * 12 + nq * 16
        if len(_rx) < need:
            break
        pos = np.frombuffer(bytes(_rx[32:32 + nv * 12]), dtype="<f4").reshape(nv, 3).copy()
        quads = np.frombuffer(bytes(_rx[32 + nv * 12:need]), dtype="<u4").copy()
        del _rx[:need]
        if mg == b"MPPV":
            wob0 = bpy.data.objects.get(WIN)
            if wob0 is not None and wob0.mode == 'SCULPT' and (_mouse_down or time.time() - _last_edit < 0.7):
                _sent_view = None
                _awaiting = 0.0
            else:
                _build_preview(pos, quads, rad, (cx, cy, cz))
                _pv_sent = True
        else:
            wob = bpy.data.objects.get(WIN)
            if wob is not None and wob.mode == 'SCULPT' and (_mouse_down or time.time() - _last_edit < 0.7):
                _sent_view = None
                _awaiting = 0.0
            else:
                _build_window(pos, quads, rad, (cx, cy, cz))
                _win_gen = gn


def _win_sync():
    global _win_dirty, _last_win
    _win_dirty = False
    _last_win = time.time()
    ob = bpy.data.objects.get(WIN)
    if ob is None or _win_base is None or _sock is None:
        return
    me = ob.data
    n = len(me.vertices)
    if n != len(_win_base):
        return
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    diff = np.any(co != _win_base, axis=1)
    _bm = _win_meta["b"]
    if _bm is not None and len(_bm) == n and bpy.context.scene.mega_poly_link.pin_border:
        diff &= ~_bm
    idx = np.nonzero(diff)[0].astype("<u4")
    if len(idx) == 0:
        return
    pos_mp = _bl_to_mp(co[idx])
    _win_base[idx] = co[idx]
    try:
        _wd_merge(_win_gen, idx, pos_mp)
    except Exception:
        _disconnect()


def _on_depsgraph(scene, depsgraph=None):
    global _dirty, _win_dirty, _last_edit
    if _sock is None:
        return
    if depsgraph is None:
        _dirty = True
        return
    for u in depsgraph.updates:
        i = u.id
        nm = getattr(i, "name", "")
        if nm == WIN:
            _win_dirty = True
            _last_edit = time.time()
        elif nm == PRE:
            continue
        elif isinstance(i, bpy.types.Mesh) or (isinstance(i, bpy.types.Object) and i.type == 'MESH'):
            _dirty = True


def _view_r3():
    try:
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == 'VIEW_3D':
                    r3 = a.spaces.active.region_3d
                    if r3 is not None:
                        return r3
    except Exception:
        pass
    return None


def _auto_window(ctx, props):
    global _awaiting, _sent_view, _prev_view, _auto_t
    if _sock is None or _frame is None or not props.auto_window:
        return
    now = time.time()
    if _awaiting and now - _awaiting < 3.0:
        return
    r3 = _view_r3()
    if r3 is None:
        return
    m = np.array(r3.view_matrix.inverted(), dtype=np.float64)
    basis = _view_basis()
    if basis is None:
        return
    eye = np.array([m[0, 3], m[2, 3], -m[1, 3]], dtype=np.float64)
    d = np.array([-m[0, 2], -m[2, 2], m[1, 2]], dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    cur = np.concatenate((eye, d))
    stable = _prev_view is not None and float(np.abs(cur - _prev_view).max()) < 1e-6
    _prev_view = cur
    if not stable:
        try:
            _send_view(0, 0, cur, basis)
        except Exception:
            _disconnect()
            return
    wob = bpy.data.objects.get(WIN)
    r = 0.0
    c = None
    if wob is not None:
        r = float(wob.get("mp_radius", 0.0))
        cc = wob.get("mp_center")
        if cc is not None:
            c = np.array([cc[0], cc[1], cc[2]], dtype=np.float64)
    if _sent_view is None or wob is None or c is None:
        changed = True
    else:
        cb = (c - basis[0]) / basis[1]
        r = r / basis[1]
        dist = max(float(np.linalg.norm(cb - eye)), 1e-9)
        moved = float(np.linalg.norm(eye - _sent_view[:3])) > 0.12 * dist
        turned = float(np.linalg.norm(d - _sent_view[3:])) * dist > 0.25 * max(r, 1e-9)
        changed = moved or turned
    if not changed:
        return
    if _mouse_down or now - _last_edit < 0.8 or now - _auto_t < 1.0:
        return
    if not stable and now - _auto_t < 0.8:
        return
    want_pv = 1 if (props.whole and not _pv_sent) else 0
    try:
        _win_sync()
        _send_view(props.budget, want_pv, cur, basis)
    except Exception:
        _disconnect()
        return
    _sent_view = cur
    _auto_t = now
    _awaiting = now


_sel_sig = None
_prev_mode = None
_win_gen = 0
_mouse_down = False
_watch_on = False


def _auto_sculpt(ctx):
    global _dirty, _sel_sig, _pv_sent, _sent_view, _awaiting, _prev_mode
    if _sock is None:
        return
    sel = tuple(sorted(
        o.name for o in ctx.view_layer.objects
        if o.type == 'MESH' and o.name != WIN and o.name != PRE and o.select_get()
    ))
    if sel != _sel_sig:
        _sel_sig = sel
        if sel:
            _dirty = True
            _pv_sent = False
            _sent_view = None
            _awaiting = 0.0
    ao = ctx.view_layer.objects.active
    entered = ctx.mode == 'SCULPT' and _prev_mode != 'SCULPT'
    _prev_mode = ctx.mode
    if entered and ao is not None and ao.name != WIN and ao.name != PRE:
        wob = bpy.data.objects.get(WIN)
        if wob is None:
            return
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
            for o in ctx.view_layer.objects:
                o.select_set(False)
            wob.select_set(True)
            ctx.view_layer.objects.active = wob
            bpy.ops.object.mode_set(mode='SCULPT')
        except Exception:
            pass


def _tick():
    global _dirty
    try:
        ctx = bpy.context
        props = ctx.scene.mega_poly_link
        _poll_rx()
        if _sock is not None:
            dtw = time.time() - _last_win
            wob = bpy.data.objects.get(WIN)
            if (_win_dirty and dtw > 0.02) or (wob is not None and wob.mode == 'SCULPT' and dtw > 0.25):
                _win_sync()
        if not _watch_on:
            try:
                win = ctx.window_manager.windows[0]
                area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
                with ctx.temp_override(window=win, area=area):
                    bpy.ops.megapoly.watch('INVOKE_DEFAULT')
            except Exception:
                pass
        _auto_sculpt(ctx)
        _auto_window(ctx, props)
        if _sock is not None and props.live and _dirty and time.time() - _last_send > 0.03:
            _dirty = False
            _send(ctx)
    except Exception:
        _log_err("tick")
    return 0.02


class MegaPolyLinkProps(bpy.types.PropertyGroup):
    port: bpy.props.IntProperty(name="Port", default=9876, min=1024, max=65535)
    live: bpy.props.BoolProperty(name="Live sync cage", default=True)
    evaluated: bpy.props.BoolProperty(
        name="Use evaluated mesh",
        description="Send the mesh after modifiers (off = send the base cage and let mega-poly subdivide it)",
        default=False,
    )
    whole: bpy.props.BoolProperty(
        name="Whole mesh preview",
        description="Also send a low-quality preview of the rest of the mesh next to the editable window",
        default=True,
    )
    auto_window: bpy.props.BoolProperty(
        name="Auto window (follows view)",
        description="Re-stream the editable ~1M-poly window under your view as you zoom and orbit, keeping all sculpt detail",
        default=True,
    )
    hide_src: bpy.props.BoolProperty(
        name="Hide source while previewing",
        description="Hide the selected source objects while the whole-mesh preview is shown",
        default=True,
    )
    pin_border: bpy.props.BoolProperty(
        name="Pin window border",
        description="Do not send edits of the outermost window vertices back, so the window never tears away from the surrounding mesh",
        default=True,
    )
    budget: bpy.props.IntProperty(
        name="Window polys",
        description="Approximate polygon budget of the sculpt window Blender sees",
        default=1000000,
        min=1000,
        max=2000000,
    )


class MEGAPOLY_OT_connect(bpy.types.Operator):
    bl_idname = "megapoly.connect"
    bl_label = "Connect"

    def execute(self, context):
        global _frame
        _frame = None
        if _connect(context.scene.mega_poly_link.port):
            _send(context)
            return {'FINISHED'}
        self.report({'ERROR'}, "Could not connect: start mega-poly first")
        return {'CANCELLED'}


class MEGAPOLY_OT_disconnect(bpy.types.Operator):
    bl_idname = "megapoly.disconnect"
    bl_label = "Disconnect"

    def execute(self, context):
        _disconnect()
        return {'FINISHED'}


class MEGAPOLY_OT_send(bpy.types.Operator):
    bl_idname = "megapoly.send"
    bl_label = "Send selected object"

    def execute(self, context):
        _send(context)
        return {'FINISHED'}


class MEGAPOLY_OT_reframe(bpy.types.Operator):
    bl_idname = "megapoly.reframe"
    bl_label = "Reset framing"

    def execute(self, context):
        global _frame
        _frame = None
        _send(context)
        return {'FINISHED'}


class MEGAPOLY_OT_grab(bpy.types.Operator):
    bl_idname = "megapoly.grab"
    bl_label = "Grab sculpt window"
    bl_description = "Hover the spot in mega-poly, then click: mega-poly streams a <=1M-poly window of that area"

    def execute(self, context):
        if _sock is None:
            self.report({'ERROR'}, "Not connected")
            return {'CANCELLED'}
        try:
            _win_sync()
            p = context.scene.mega_poly_link
            _enqueue(b"MPWR" + struct.pack("<II", p.budget, 1 if p.whole else 0))
        except Exception:
            _disconnect()
            return {'CANCELLED'}
        return {'FINISHED'}


class MEGAPOLY_OT_sculpt(bpy.types.Operator):
    bl_idname = "megapoly.sculpt"
    bl_label = "Sculpt window"

    def execute(self, context):
        ob = bpy.data.objects.get(WIN)
        if ob is None:
            self.report({'ERROR'}, "Grab a window first")
            return {'CANCELLED'}
        for o in context.view_layer.objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode='SCULPT')
        return {'FINISHED'}


class MEGAPOLY_OT_show_source(bpy.types.Operator):
    bl_idname = "megapoly.show_source"
    bl_label = "Show source, remove preview"

    def execute(self, context):
        global _hidden
        for n in _hidden:
            o = bpy.data.objects.get(n)
            if o is not None:
                o.hide_set(False)
        _hidden = []
        pv = bpy.data.objects.get(PRE)
        if pv is not None:
            bpy.data.objects.remove(pv, do_unlink=True)
        return {'FINISHED'}


class MEGAPOLY_OT_watch(bpy.types.Operator):
    bl_idname = "megapoly.watch"
    bl_label = "Mega-Poly input watcher"

    def invoke(self, context, event):
        global _watch_on
        _watch_on = True
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        global _mouse_down
        if event.type in {'LEFTMOUSE', 'RIGHTMOUSE', 'MIDDLEMOUSE'}:
            if event.value == 'PRESS':
                _mouse_down = True
            elif event.value == 'RELEASE':
                _mouse_down = False
        elif event.type == 'WINDOW_DEACTIVATE':
            _mouse_down = False
        return {'PASS_THROUGH'}

    def cancel(self, context):
        global _watch_on, _mouse_down
        _watch_on = False
        _mouse_down = False


class MEGAPOLY_PT_panel(bpy.types.Panel):
    bl_label = "Mega-Poly"
    bl_idname = "MEGAPOLY_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Mega-Poly"

    def draw(self, context):
        lay = self.layout
        props = context.scene.mega_poly_link
        lay.prop(props, "port")
        if _sock is None:
            lay.operator("megapoly.connect", icon='LINKED')
        else:
            lay.label(text="Connected", icon='CHECKMARK')
            lay.operator("megapoly.disconnect", icon='UNLINKED')
        lay.prop(props, "budget")
        lay.prop(props, "live")
        lay.prop(props, "evaluated")
        lay.prop(props, "whole")
        lay.prop(props, "auto_window")
        lay.prop(props, "hide_src")
        lay.prop(props, "pin_border")
        lay.operator("megapoly.grab", icon='RESTRICT_SELECT_OFF')
        lay.operator("megapoly.sculpt", icon='SCULPTMODE_HLT')
        lay.operator("megapoly.reframe", icon='FILE_REFRESH')
        lay.operator("megapoly.show_source", icon='HIDE_OFF')
        lay.operator("megapoly.send", icon='EXPORT')
        if _win_base is not None:
            lay.label(text="Window: %d verts" % len(_win_base))


_classes = (
    MegaPolyLinkProps,
    MEGAPOLY_OT_connect,
    MEGAPOLY_OT_disconnect,
    MEGAPOLY_OT_send,
    MEGAPOLY_OT_reframe,
    MEGAPOLY_OT_grab,
    MEGAPOLY_OT_sculpt,
    MEGAPOLY_OT_show_source,
    MEGAPOLY_OT_watch,
    MEGAPOLY_PT_panel,
)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.mega_poly_link = bpy.props.PointerProperty(type=MegaPolyLinkProps)
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
    bpy.app.timers.register(_tick, persistent=True)


def unregister():
    _disconnect()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
    del bpy.types.Scene.mega_poly_link
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
