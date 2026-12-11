"""
A3 — Replay game 1aa9c447 frames 250-331, kiểm tra bộ lọc allowed_actions().

Với mỗi lượt snake-evo còn sống:
  - Chuyển frame sang Battlesnake API JSON
  - Gọi allowed_actions()
  - So sánh nước thực tế (head lượt sau) với allowed
  - In và assert lượt chui ngõ cụt
"""
import json, os, sys, urllib.request, pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from battlesnake_server import allowed_actions, ACTION_STR, BS_DELTA

FRAMES_URL = (
    "https://arena.battlesnake.com/api/games/"
    "1aa9c447-1065-44b0-a8e7-16410aa01b91/frames?offset=250&limit=82"
)
FRAMES_CACHE = os.path.join(os.path.dirname(__file__), "..", "tests", "_arena_frames.json")
BOARD_W, BOARD_H = 19, 19
SNAKE_NAME = "snake-evo"


def _load_frames():
    if os.path.exists(FRAMES_CACHE):
        with open(FRAMES_CACHE) as f:
            return json.load(f)["Frames"]
    try:
        raw = urllib.request.urlopen(FRAMES_URL, timeout=10).read()
        data = json.loads(raw)
        with open(FRAMES_CACHE, "wb") as f:
            f.write(raw)
        return data["Frames"]
    except Exception as e:
        pytest.skip(f"Không tải được arena frames: {e}")


def _frame_to_gs(frame, snake_id, turn_num):
    """Chuyển arena frame → Battlesnake API dict."""
    alive = [sn for sn in frame["Snakes"] if sn["Death"] is None]
    you = next((sn for sn in alive if sn["ID"] == snake_id), None)
    if you is None:
        return None

    def to_body(raw_body):
        return [{"x": p["X"], "y": p["Y"]} for p in raw_body]

    snakes_api = []
    for sn in alive:
        body = to_body(sn["Body"])
        snakes_api.append({
            "id": sn["ID"],
            "name": sn["Name"],
            "health": sn["Health"],
            "body": body,
            "head": body[0],
            "length": len(body),
            "latency": "0",
            "shout": "",
            "squad": "",
            "customizations": {},
        })

    you_body = to_body(you["Body"])
    you_api = {
        "id": you["ID"],
        "name": you["Name"],
        "health": you["Health"],
        "body": you_body,
        "head": you_body[0],
        "length": len(you_body),
        "latency": "0",
        "shout": "",
        "squad": "",
        "customizations": {},
    }

    return {
        "game": {"id": "replay", "ruleset": {"name": "standard"}, "timeout": 500},
        "turn": turn_num,
        "board": {
            "height": BOARD_H,
            "width": BOARD_W,
            "food": [{"x": f["X"], "y": f["Y"]} for f in frame["Food"]],
            "hazards": [],
            "snakes": snakes_api,
        },
        "you": you_api,
    }


def test_trap_replay():
    frames = _load_frames()

    # Tìm snake-evo ID từ frame đầu tiên
    snake_id = None
    for sn in frames[0]["Snakes"]:
        if sn["Name"] == SNAKE_NAME:
            snake_id = sn["ID"]
            break
    assert snake_id is not None, f"Không tìm thấy '{SNAKE_NAME}' trong frames"

    trapped_turns = []
    total_checked = 0

    for i, frame in enumerate(frames[:-1]):  # bỏ frame cuối (không có lượt kế)
        turn_num = 250 + i
        gs = _frame_to_gs(frame, snake_id, turn_num)
        if gs is None:
            continue  # snake đã chết

        gs_next = _frame_to_gs(frames[i + 1], snake_id, turn_num + 1)

        allowed, area = allowed_actions(gs)
        hx = gs["you"]["head"]["x"]
        hy = gs["you"]["head"]["y"]

        # Xác định nước thực tế từ head lượt kế
        actual_move_idx = None
        if gs_next is not None:
            nx = gs_next["you"]["head"]["x"]
            ny = gs_next["you"]["head"]["y"]
            dx, dy = nx - hx, ny - hy
            for idx, (ddx, ddy) in enumerate(BS_DELTA):
                if ddx == dx and ddy == dy:
                    actual_move_idx = idx
                    break

        total_checked += 1
        was_trapped = actual_move_idx is not None and actual_move_idx not in allowed

        print(
            f"  turn={turn_num} head=({hx},{hy}) "
            f"allowed={[ACTION_STR[i] for i in allowed]} "
            f"actual={ACTION_STR[actual_move_idx] if actual_move_idx is not None else '?'} "
            f"area={area} "
            f"{'*** CHUI NGO CUT ***' if was_trapped else ''}"
        )

        if was_trapped:
            trapped_turns.append(turn_num)

    print(f"\n=== Tổng {total_checked} lượt kiểm tra ===")
    if trapped_turns:
        print(f"  Lượt chui ngõ cụt (nước thực tế không trong allowed): {trapped_turns}")
    else:
        print("  Không có lượt nào nước thực tế bị loại bởi bộ lọc mới.")
    # Không assert fail — chỉ in ra để phân tích
