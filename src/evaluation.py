import csv
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import chess
import chess.engine


STOCKFISH_PATH = r"C:\stockfish\stockfish-windows-x86-64-avx2.exe"
FEN_FILE = "fens.txt"
OUT_CSV = "results.csv"

DEPTH = 3
SF_DEPTH = 12
MOVE_ORDERING = True
MATE_SCORE = 100000


PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

def evaluate_material(board: chess.Board) -> int:
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE

    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    if board.halfmove_clock >= 100:
        return 0

    score = 0
    for pt, val in PIECE_VALUES.items():
        score += val * (
            len(board.pieces(pt, chess.WHITE)) -
            len(board.pieces(pt, chess.BLACK))
        )

    return score

@dataclass
class Stats:
    nodes: int = 0

def ordered_moves(board: chess.Board):
    moves = list(board.legal_moves)

    def key(m: chess.Move) -> int:
        s = 0
        if board.is_capture(m):
            s += 10
        board.push(m)
        if board.is_check():
            s += 5
        board.pop()
        return s

    moves.sort(key=key, reverse=True)
    return moves

def minimax_value(board: chess.Board, depth: int, stats: Stats) -> int:
    stats.nodes += 1
    if depth == 0 or board.is_game_over():
        return evaluate_material(board)

    if board.turn == chess.WHITE:
        best = -10**9
        for move in board.legal_moves:
            board.push(move)
            val = minimax_value(board, depth - 1, stats)
            board.pop()
            if val > best:
                best = val
        return best
    else:
        best = 10**9
        for move in board.legal_moves:
            board.push(move)
            val = minimax_value(board, depth - 1, stats)
            board.pop()
            if val < best:
                best = val
        return best


def choose_move_minimax(board: chess.Board, depth: int) -> Tuple[Optional[chess.Move], int, int]:
    stats = Stats()
    best_move = None

    if board.turn == chess.WHITE:
        best_val = -10**9
        for move in board.legal_moves:
            board.push(move)
            val = minimax_value(board, depth - 1, stats)
            board.pop()
            if val > best_val:
                best_val = val
                best_move = move
    else:
        best_val = 10**9
        for move in board.legal_moves:
            board.push(move)
            val = minimax_value(board, depth - 1, stats)
            board.pop()
            if val < best_val:
                best_val = val
                best_move = move

    return best_move, best_val, stats.nodes

def alphabeta_value(board: chess.Board, depth: int, alpha: int, beta: int, stats: Stats) -> int:
    stats.nodes += 1
    if depth == 0 or board.is_game_over():
        return evaluate_material(board)

    moves = ordered_moves(board) if MOVE_ORDERING else list(board.legal_moves)

    if board.turn == chess.WHITE:
        value = -10**9
        for move in moves:
            board.push(move)
            value = max(value, alphabeta_value(board, depth - 1, alpha, beta, stats))
            board.pop()
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    else:
        value = 10**9
        for move in moves:
            board.push(move)
            value = min(value, alphabeta_value(board, depth - 1, alpha, beta, stats))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value


def choose_move_alphabeta(board: chess.Board, depth: int) -> Tuple[Optional[chess.Move], int, int]:
    stats = Stats()
    best_move = None
    moves = ordered_moves(board) if MOVE_ORDERING else list(board.legal_moves)

    if board.turn == chess.WHITE:
        best_val = -10**9
        alpha, beta = -10**9, 10**9
        for move in moves:
            board.push(move)
            val = alphabeta_value(board, depth - 1, alpha, beta, stats)
            board.pop()
            if val > best_val:
                best_val = val
                best_move = move
            alpha = max(alpha, best_val)
    else:
        best_val = 10**9
        alpha, beta = -10**9, 10**9
        for move in moves:
            board.push(move)
            val = alphabeta_value(board, depth - 1, alpha, beta, stats)
            board.pop()
            if val < best_val:
                best_val = val
                best_move = move
            beta = min(beta, best_val)

    return best_move, best_val, stats.nodes

def sf_best_move(engine: chess.engine.SimpleEngine, board: chess.Board, depth: int) -> Optional[chess.Move]:
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    pv = info.get("pv")
    if pv and len(pv) > 0:
        return pv[0]
    return None


def sf_cp_after_move(engine: chess.engine.SimpleEngine, board: chess.Board, move: chess.Move, depth: int):
    board.push(move)
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].pov(chess.WHITE)
    board.pop()

    if score.is_mate():
        return None, score.mate()
    return score.score(), None


def sf_current_eval(engine: chess.engine.SimpleEngine, board: chess.Board, depth: int):
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].pov(chess.WHITE)
    if score.is_mate():
        return None, score.mate()
    return score.score(), None


def centipawn_loss(best_cp: Optional[int], our_cp: Optional[int], side_to_move_is_white: bool) -> Optional[float]:
    if best_cp is None or our_cp is None:
        return None

    if side_to_move_is_white:
        loss = float(best_cp - our_cp)
    else:
        loss = float(our_cp - best_cp)

    return max(0.0, loss)

def load_fens(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]


def main():
    fens = load_fens(FEN_FILE)
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    try:
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow([
                "fen",
                "side_to_move",
                "mm_move", "mm_nodes", "mm_time_ms",
                "ab_move", "ab_nodes", "ab_time_ms",
                "sf_best_move",
                "sf_eval_cp", "sf_mate",
                "sf_best_after_cp", "sf_best_after_mate",
                "mm_after_cp", "mm_after_mate",
                "ab_after_cp", "ab_after_mate",
                "mm_loss_cp", "ab_loss_cp",
                "mm_matches_sf", "ab_matches_sf",
            ])

            for idx, fen in enumerate(fens, 1):
                try:
                    board = chess.Board(fen)
                except Exception as e:
                    print(f"[{idx}] BAD FEN: {e} | {fen}")
                    continue

                side = "white" if board.turn == chess.WHITE else "black"

                t0 = time.perf_counter()
                mm_move, mm_val, mm_nodes = choose_move_minimax(board, DEPTH)
                t1 = time.perf_counter()

                t2 = time.perf_counter()
                ab_move, ab_val, ab_nodes = choose_move_alphabeta(board, DEPTH)
                t3 = time.perf_counter()

                sf_cp, sf_mate = sf_current_eval(engine, board, SF_DEPTH)

                sf_best = sf_best_move(engine, board, SF_DEPTH)
                sf_best_uci = sf_best.uci() if sf_best else None

                sf_best_after_cp = None
                sf_best_after_mate = None
                if sf_best is not None:
                    sf_best_after_cp, sf_best_after_mate = sf_cp_after_move(engine, board, sf_best, SF_DEPTH)

                mm_after_cp = mm_after_mate = None
                ab_after_cp = ab_after_mate = None

                if mm_move is not None:
                    mm_after_cp, mm_after_mate = sf_cp_after_move(engine, board, mm_move, SF_DEPTH)

                if ab_move is not None:
                    ab_after_cp, ab_after_mate = sf_cp_after_move(engine, board, ab_move, SF_DEPTH)

                mm_loss = centipawn_loss(sf_best_after_cp, mm_after_cp, board.turn == chess.WHITE)
                ab_loss = centipawn_loss(sf_best_after_cp, ab_after_cp, board.turn == chess.WHITE)

                mm_uci = mm_move.uci() if mm_move else None
                ab_uci = ab_move.uci() if ab_move else None
                mm_matches = int(mm_uci == sf_best_uci) if (mm_uci and sf_best_uci) else 0
                ab_matches = int(ab_uci == sf_best_uci) if (ab_uci and sf_best_uci) else 0

                writer.writerow([
                    fen,
                    side,
                    mm_uci, mm_nodes, int((t1 - t0) * 1000),
                    ab_uci, ab_nodes, int((t3 - t2) * 1000),
                    sf_best_uci,
                    sf_cp, sf_mate,
                    sf_best_after_cp, sf_best_after_mate,
                    mm_after_cp, mm_after_mate,
                    ab_after_cp, ab_after_mate,
                    mm_loss, ab_loss,
                    mm_matches, ab_matches,
                ])

                if idx % 10 == 0:
                    print(f"Apstrādātas {idx}/{len(fens)}")

        print(f"Rezultāti tiek saglabāti failā: {OUT_CSV}")

    finally:
        engine.quit()


if __name__ == "__main__":
    main()
