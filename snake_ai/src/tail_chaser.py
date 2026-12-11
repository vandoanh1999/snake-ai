from collections import deque
from flask import Blueprint, request, jsonify

tail_bp = Blueprint("tail", __name__, url_prefix="/tail")
MOVES = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}


def _occ(gs):
    occ = set()
    for sn in gs["board"]["snakes"]:
        body = [(p["x"], p["y"]) for p in sn["body"]]
        occ.update(body)
        if len(body) >= 2 and body[-1] != body[-2]:
            occ.discard(body[-1])
    return occ


def _inside(p, W, H):
    return 0 <= p[0] < W and 0 <= p[1] < H


def _dist(start, goal, occ, W, H):
    if start == goal:
        return 0
    seen, q = {start}, deque([(start, 0)])
    while q:
        (x, y), d = q.popleft()
        for dx, dy in MOVES.values():
            n = (x + dx, y + dy)
            if n == goal:
                return d + 1
            if _inside(n, W, H) and n not in occ and n not in seen:
                seen.add(n)
                q.append((n, d + 1))
    return None


def _area(start, occ, W, H):
    seen, q = {start}, deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in MOVES.values():
            n = (x + dx, y + dy)
            if _inside(n, W, H) and n not in occ and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen)


@tail_bp.route("/", strict_slashes=False)
def info():
    return jsonify({"apiversion": "1", "author": "vandoanh1999", "color": "#00C2FF",
                    "head": "default", "tail": "default", "version": "tail-chaser-v1"})


@tail_bp.route("/start", methods=["POST"])
def start():
    return jsonify({})


@tail_bp.route("/end", methods=["POST"])
def end():
    return jsonify({})


@tail_bp.route("/move", methods=["POST"])
def move():
    gs = request.get_json(force=True)
    W, H = gs["board"]["width"], gs["board"]["height"]
    you = gs["you"]
    head = (you["head"]["x"], you["head"]["y"])
    tail = (you["body"][-1]["x"], you["body"][-1]["y"])
    occ = _occ(gs)
    best, best_key = None, None
    for name, (dx, dy) in MOVES.items():
        c = (head[0] + dx, head[1] + dy)
        if not _inside(c, W, H) or c in occ:
            continue
        d = _dist(c, tail, occ, W, H)
        key = (0, d) if d is not None else (1, -_area(c, occ, W, H))
        if best_key is None or key < best_key:
            best, best_key = name, key
    return jsonify({"move": best or "up", "shout": f"di duoi h={you['health']}"})
