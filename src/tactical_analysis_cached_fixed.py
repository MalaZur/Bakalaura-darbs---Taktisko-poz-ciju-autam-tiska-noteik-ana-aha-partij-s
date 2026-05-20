import csv
import time
from dataclasses import dataclass
from typing import Optional, List, Tuple

import chess
import chess.pgn
import chess.engine

from evaluation import (
    evaluate_material,
    alphabeta_value,
    ordered_moves,
    Stats,
    MATE_SCORE,
)


PGN_FILE = "pgn_files/10_games.pgn"
OUT_CSV = "results/tactical_positions_10.csv"

STOCKFISH_PATH = r"C:\stockfish\stockfish-windows-x86-64-avx2.exe"

AB_DEPTH_FOR_EVAL = 3
AB_DEPTH_LOW = 3
AB_DEPTH_HIGH = 4

BEST_DIFF_DEPTH = 3

PROGRESS_EVERY_PLY = 10

SF_DEPTH = 12

EVALUATION_CHANGE_THRESHOLD = 450
MINIMAX_INSTABILITY_THRESHOLD = 450
BEST_MOVE_DIFF_THRESHOLD = 400

SF_BEST_MOVE_DIFF_THRESHOLD = 250
SF_TACTICAL_EVAL_THRESHOLD = 400

MAX_GAMES = None


def safe_abs_diff(a: Optional[int], b: Optional[int]) -> Optional[int]:
    if a is None or b is None:
        return None
    return abs(a - b)


def side_name(turn: bool) -> str:
    return "white" if turn == chess.WHITE else "black"


def score_from_white_to_side(score_cp: int, side: bool) -> int:
    return score_cp if side == chess.WHITE else -score_cp


def alphabeta_eval(board: chess.Board, depth: int) -> Tuple[int, int]:
    board_copy = board.copy()
    stats = Stats()
    value = alphabeta_value(
        board_copy,
        depth,
        alpha=-10**9,
        beta=10**9,
        stats=stats
    )
    return value, stats.nodes


def alphabeta_top_moves(
    board: chess.Board,
    depth: int,
    top_n: int = 2
) -> List[Tuple[chess.Move, int, int]]:
    side_to_move = board.turn
    result = []

    moves = ordered_moves(board)

    for move in moves:
        board.push(move)
        stats = Stats()
        score_white = alphabeta_value(
            board,
            depth - 1,
            alpha=-10**9,
            beta=10**9,
            stats=stats
        )
        board.pop()

        score_side = score_from_white_to_side(score_white, side_to_move)
        result.append((move, score_white, score_side))

    result.sort(key=lambda x: x[2], reverse=True)
    return result[:top_n]


def calculate_best_move_difference(board: chess.Board, depth: int) -> Tuple[Optional[int], Optional[str], Optional[str]]:

    top_moves = alphabeta_top_moves(board, depth, top_n=2)

    if len(top_moves) < 2:
        return None, None, None

    best_move, _, best_score_side = top_moves[0]
    second_move, _, second_score_side = top_moves[1]

    diff = best_score_side - second_score_side

    return int(diff), best_move.uci(), second_move.uci()


def calculate_minimax_instability(
    board: chess.Board,
    low_depth: int,
    high_depth: int,
    cached_low_eval: Optional[int] = None,
    cached_high_eval: Optional[int] = None,
) -> Tuple[int, int, int]:

    if cached_low_eval is not None:
        eval_low = cached_low_eval
    else:
        eval_low, _ = alphabeta_eval(board, low_depth)

    if cached_high_eval is not None:
        eval_high = cached_high_eval
    else:
        eval_high, _ = alphabeta_eval(board, high_depth)

    return abs(eval_high - eval_low), eval_low, eval_high


def stockfish_score_to_cp(score: chess.engine.PovScore, side: bool) -> Tuple[Optional[int], Optional[int]]:
    pov = score.pov(side)

    if pov.is_mate():
        return None, pov.mate()

    return pov.score(), None


def verify_with_stockfish(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    depth: int
) -> dict:
    info_list = engine.analyse(
        board,
        chess.engine.Limit(depth=depth),
        multipv=2
    )

    if not isinstance(info_list, list):
        info_list = [info_list]

    side = board.turn

    best_info = info_list[0]
    best_pv = best_info.get("pv", [])
    best_move = best_pv[0] if best_pv else None
    best_cp, best_mate = stockfish_score_to_cp(best_info["score"], side)

    second_move = None
    second_cp = None
    second_mate = None

    if len(info_list) > 1:
        second_info = info_list[1]
        second_pv = second_info.get("pv", [])
        second_move = second_pv[0] if second_pv else None
        second_cp, second_mate = stockfish_score_to_cp(second_info["score"], side)

    best_second_diff = None
    if best_cp is not None and second_cp is not None:
        best_second_diff = best_cp - second_cp

    confirms = False
    reasons = []

    if best_mate is not None and best_mate > 0:
        confirms = True
        reasons.append("mate_found")

    if best_second_diff is not None and best_second_diff >= SF_BEST_MOVE_DIFF_THRESHOLD:
        confirms = True
        reasons.append("stockfish_best_second_diff")

    if best_cp is not None and abs(best_cp) >= SF_TACTICAL_EVAL_THRESHOLD:
        confirms = True
        reasons.append("large_stockfish_eval")

    return {
        "confirmed": confirms,
        "reason": ";".join(reasons),
        "sf_best_move": best_move.uci() if best_move else None,
        "sf_second_move": second_move.uci() if second_move else None,
        "sf_best_cp_side": best_cp,
        "sf_second_cp_side": second_cp,
        "sf_best_mate": best_mate,
        "sf_second_mate": second_mate,
        "sf_best_second_diff": best_second_diff,
    }


def triggered_criteria(
    evaluation_change: Optional[int],
    minimax_instability: Optional[int],
    best_move_diff: Optional[int]
) -> List[str]:
    triggered = []

    if evaluation_change is not None and evaluation_change >= EVALUATION_CHANGE_THRESHOLD:
        triggered.append("evaluation_change")

    if minimax_instability is not None and minimax_instability >= MINIMAX_INSTABILITY_THRESHOLD:
        triggered.append("minimax_instability")

    if best_move_diff is not None and best_move_diff >= BEST_MOVE_DIFF_THRESHOLD:
        triggered.append("best_move_difference")

    return triggered


def analyse_pgn():
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

    total_games = 0
    total_positions = 0
    total_candidates = 0
    total_confirmed = 0

    minimax_total_time = 0.0
    stockfish_total_time = 0.0

    start_time = time.perf_counter()

    try:
        with open(PGN_FILE, "r", encoding="utf-8") as pgn_file, \
             open(OUT_CSV, "w", newline="", encoding="utf-8") as out_file:

            writer = csv.writer(out_file)

            writer.writerow([
                "game_number",
                "white",
                "black",
                "result",
                "ply_number",
                "move_number",
                "player_move_san",
                "player_move_uci",
                "side_to_move_after",
                "fen",
                "eval_before_ab",
                "eval_after_ab",
                "evaluation_change",
                "minimax_eval_low",
                "minimax_eval_high",
                "minimax_instability",
                "ab_best_move",
                "ab_second_move",
                "best_move_difference",
                "triggered_criteria",
                "sf_confirmed",
                "sf_reason",
                "sf_best_move",
                "sf_second_move",
                "sf_best_cp_side",
                "sf_second_cp_side",
                "sf_best_mate",
                "sf_second_mate",
                "sf_best_second_diff",
            ])

            while True:
                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break

                total_games += 1

                if MAX_GAMES is not None and total_games > MAX_GAMES:
                    break

                headers = game.headers
                white = headers.get("White", "?")
                black = headers.get("Black", "?")
                result = headers.get("Result", "?")

                board = game.board()

                init_eval_start = time.perf_counter()
                cached_eval_before, _ = alphabeta_eval(board, AB_DEPTH_FOR_EVAL)
                minimax_total_time += time.perf_counter() - init_eval_start

                for ply_number, move in enumerate(game.mainline_moves(), start=1):
                    total_positions += 1

                    if PROGRESS_EVERY_PLY and ply_number % PROGRESS_EVERY_PLY == 0:
                        print(
                            f"Partija {total_games}, ply {ply_number}, "
                            f"kopējās pozīcijas={total_positions}, "
                            f"kandidāti={total_candidates}, "
                            f"apstiprināti={total_confirmed}",
                            flush=True
                        )

                    move_san = board.san(move)
                    move_uci = move.uci()

                    eval_before = cached_eval_before

                    board.push(move)

                    current_board = board.copy()
                    fen = current_board.fen()
                    move_number = current_board.fullmove_number
                    side_after = side_name(current_board.turn)

                    minimax_start = time.perf_counter()

                    eval_after, _ = alphabeta_eval(current_board, AB_DEPTH_FOR_EVAL)
                    evaluation_change = safe_abs_diff(eval_after, eval_before)

                    cached_eval_before = eval_after

                    cached_low_eval = eval_after if AB_DEPTH_LOW == AB_DEPTH_FOR_EVAL else None
                    cached_high_eval = eval_after if AB_DEPTH_HIGH == AB_DEPTH_FOR_EVAL else None

                    minimax_instability, eval_low, eval_high = calculate_minimax_instability(
                        current_board,
                        AB_DEPTH_LOW,
                        AB_DEPTH_HIGH,
                        cached_low_eval=cached_low_eval,
                        cached_high_eval=cached_high_eval,
                    )

                    pre_candidate = False

                    if evaluation_change is not None and evaluation_change >= EVALUATION_CHANGE_THRESHOLD:
                        pre_candidate = True

                    if minimax_instability is not None and minimax_instability >= MINIMAX_INSTABILITY_THRESHOLD:
                        pre_candidate = True

                    best_move_diff = None
                    ab_best = None
                    ab_second = None

                    if pre_candidate:
                        best_move_diff, ab_best, ab_second = calculate_best_move_difference(
                            current_board,
                            BEST_DIFF_DEPTH
                        )

                    minimax_total_time += time.perf_counter() - minimax_start

                    criteria = triggered_criteria(
                        evaluation_change,
                        minimax_instability,
                        best_move_diff
                    )

                    if not criteria:
                        continue

                    total_candidates += 1

                    stockfish_start = time.perf_counter()
                    
                    sf_result = verify_with_stockfish(
                        engine,
                        current_board,
                        SF_DEPTH
                    )
                    
                    stockfish_total_time += time.perf_counter() - stockfish_start

                    if sf_result["confirmed"]:
                        total_confirmed += 1

                    writer.writerow([
                        total_games,
                        white,
                        black,
                        result,
                        ply_number,
                        move_number,
                        move_san,
                        move_uci,
                        side_after,
                        fen,
                        eval_before,
                        eval_after,
                        evaluation_change,
                        eval_low,
                        eval_high,
                        minimax_instability,
                        ab_best,
                        ab_second,
                        best_move_diff,
                        ";".join(criteria),
                        int(sf_result["confirmed"]),
                        sf_result["reason"],
                        sf_result["sf_best_move"],
                        sf_result["sf_second_move"],
                        sf_result["sf_best_cp_side"],
                        sf_result["sf_second_cp_side"],
                        sf_result["sf_best_mate"],
                        sf_result["sf_second_mate"],
                        sf_result["sf_best_second_diff"],
                    ])

                print(
                    f"Apstrādāta partija {total_games}: "
                    f"pozīcijas={total_positions}, "
                    f"kandidāti={total_candidates}, "
                    f"apstiprināti={total_confirmed}"
                )

    finally:
        engine.quit()

    elapsed = time.perf_counter() - start_time

    print("\n===== ANALĪZE PABEIGTA =====")
    print(f"Partijas: {total_games}")
    print(f"Pozīcijas: {total_positions}")
    print(f"Kandidātpozīcijas: {total_candidates}")
    print(f"Apstiprinātas taktiskās pozīcijas: {total_confirmed}")
    
    print("\n===== LAIKA STATISTIKA =====")
    print(f"Kopējais analīzes laiks: {elapsed:.2f} s")
    print(f"Minimax / alpha-beta analīzes laiks: {minimax_total_time:.2f} s")
    print(f"Stockfish pārbaudes laiks: {stockfish_total_time:.2f} s")
    
    if total_positions > 0:
        print(f"Vidējais minimax / alpha-beta laiks uz pozīciju: {minimax_total_time / total_positions:.4f} s")
    
    if total_candidates > 0:
        print(f"Vidējais Stockfish laiks uz kandidātu: {stockfish_total_time / total_candidates:.4f} s")
    
    print(f"\nRezultāti saglabāti: {OUT_CSV}")


if __name__ == "__main__":
    analyse_pgn()