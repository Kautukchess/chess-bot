"""api/move.py - the trained model on the server, as a Vercel Python function (served at /api/move).

POST /api/move  {"fen", "eloSelf", "eloOppo", "clock": [5 numbers], "oppLast", "myLast"}
             -> {"moves": [{"uci", "prob"}, ...]}  every legal move, most likely first
GET  /api/move  -> {"ok": true}  wakes the function up (the page calls it on load)

It encodes the position exactly like src/maia.worker.ts (the browser copy of the model), which
follows Maia2's board_to_tensor: 18 planes for pieces, side to move, castling and en passant, plus
4 planes for the last move of each side, and the 5 clock numbers from src/maia.ts clockFeatures.
The browser keeps choosing the move (pickHumanMove), so the server and the browser model agree.

Run locally:  python api/move.py   (serves http://127.0.0.1:8788; `npm run dev` proxies /api to it)
"""

import json
import math
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import chess
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "public" / "models"
MAX_BODY_BYTES = 2048  # a request is about 200 bytes
UCI_RE = re.compile(r"^([a-h][1-8]){2}[qrbn]?$")

# Loaded once per function instance, then reused by every request it serves
SESSION = ort.InferenceSession(str(MODELS / "maia2_kautuk.int8.onnx"), providers=["CPUExecutionProvider"])
MOVES = json.loads((MODELS / "moves.json").read_text())
INDEX = {uci: i for i, uci in enumerate(MOVES)}
INFO = json.loads((MODELS / "model-info.json").read_text())
PLANES = int(INFO.get("planes", 18))
INPUTS = {i.name for i in SESSION.get_inputs()}

PIECE_ORDER = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def elo_bucket(elo: int) -> int:
    """Maia2's rating groups: <1100, 1100-1199, ..., 1900-1999, >=2000 -> 0..10"""
    if elo < 1100:
        return 0
    if elo >= 2000:
        return 10
    return (elo - 1100) // 100 + 1


def mirror_uci(uci: str) -> str:
    """Flip ranks, as Maia2 sees every position from the side to move"""
    flip = lambda sq: sq[0] + str(9 - int(sq[1]))  # noqa: E731
    return flip(uci[0:2]) + flip(uci[2:4]) + uci[4:]


def encode(board: chess.Board, opp_last: str, my_last: str) -> np.ndarray:
    """Planes x 8 x 8, index [channel, rank, file] with rank 0 = rank 1 (same as board_to_tensor)"""
    t = np.zeros((PLANES, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        channel = PIECE_ORDER.index(piece.piece_type) + (0 if piece.color == chess.WHITE else 6)
        t[channel, chess.square_rank(square), chess.square_file(square)] = 1
    if board.turn == chess.WHITE:
        t[12] = 1
    for plane, has_right in enumerate(
        (
            board.has_kingside_castling_rights(chess.WHITE),
            board.has_queenside_castling_rights(chess.WHITE),
            board.has_kingside_castling_rights(chess.BLACK),
            board.has_queenside_castling_rights(chess.BLACK),
        )
    ):
        if has_right:
            t[13 + plane] = 1
    # The FEN's en passant square, as chess.js and the training data report it
    ep = board.fen().split(" ")[3]
    if ep != "-":
        t[17, int(ep[1]) - 1, ord(ep[0]) - 97] = 1
    if PLANES >= 22:
        for plane, uci in ((18, opp_last), (20, my_last)):
            if uci:
                for k, sq in enumerate((uci[0:2], uci[2:4])):
                    t[plane + k, int(sq[1]) - 1, ord(sq[0]) - 97] = 1
    return t


def predict(fen: str, elo_self: int, elo_oppo: int, clock: list[float], opp_last: str, my_last: str):
    board = chess.Board(fen)
    black = board.turn == chess.BLACK
    seen = board.mirror() if black else board
    if black:
        opp_last = mirror_uci(opp_last) if opp_last else ""
        my_last = mirror_uci(my_last) if my_last else ""
    feeds = {
        "boards": encode(seen, opp_last, my_last)[None],
        "elo_self": np.array([elo_bucket(elo_self)], dtype=np.int64),
        "elo_oppo": np.array([elo_bucket(elo_oppo)], dtype=np.int64),
    }
    if "clock" in INPUTS:
        feeds["clock"] = np.array([clock], dtype=np.float32)
    logits = SESSION.run(["logits_maia"], feeds)[0][0]

    # Softmax over the legal moves only
    legal = [m.uci() for m in seen.legal_moves if m.uci() in INDEX]
    scores = np.array([logits[INDEX[u]] for u in legal], dtype=np.float64)
    exp = np.exp(scores - scores.max())
    probs = exp / exp.sum()
    moves = [{"uci": mirror_uci(u) if black else u, "prob": float(p)} for u, p in zip(legal, probs)]
    return sorted(moves, key=lambda m: m["prob"], reverse=True)


class BadRequest(ValueError):
    pass


def parse(body: dict):
    """Check every field; anything unexpected is a 400, never a crash"""
    fen = body.get("fen")
    if not isinstance(fen, str) or len(fen) > 100:
        raise BadRequest("fen must be a FEN string")
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise BadRequest(f"invalid fen: {e}") from e
    if not board.is_valid():
        raise BadRequest("not a legal chess position")
    if board.is_game_over():
        raise BadRequest("the game is over")
    elos = []
    for key in ("eloSelf", "eloOppo"):
        value = body.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 4000:
            raise BadRequest(f"{key} must be a rating from 0 to 4000")
        elos.append(value)
    clock = body.get("clock")
    if (
        not isinstance(clock, list)
        or len(clock) != 5
        or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in clock)
    ):
        raise BadRequest("clock must be 5 numbers")
    last = []
    for key in ("oppLast", "myLast"):
        value = body.get(key, "")
        if not isinstance(value, str) or (value and not UCI_RE.match(value)):
            raise BadRequest(f"{key} must be a move like e2e4, or empty")
        last.append(value)
    return fen, elos[0], elos[1], [float(x) for x in clock], last[0], last[1]


class handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"ok": True})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 < length <= MAX_BODY_BYTES:
            self._send(413 if length > MAX_BODY_BYTES else 400, {"error": "send a small JSON body"})
            return
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise BadRequest("send a JSON object")
            args = parse(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send(400, {"error": "body is not valid JSON"})
            return
        except BadRequest as e:
            self._send(400, {"error": str(e)})
            return
        self._send(200, {"moves": predict(*args)})


if __name__ == "__main__":
    print("Move server on http://127.0.0.1:8788/api/move")
    HTTPServer(("127.0.0.1", 8788), handler).serve_forever()
