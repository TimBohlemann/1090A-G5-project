"""Game collection and move derivation for Group 5."""

import csv
import gzip
import hashlib
import io
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, deque
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from uuid import uuid4

import chess
import chess.pgn
import pyarrow as pa
import pyarrow.parquet as pq
import requests

__all__ = [
    "DATA_PROCESSED",
    "DATA_RAW",
    "FULL_DATA_PATH",
    "HISTORY_COLS",
    "OUTPUT_TABLES",
    "PROJECT_ROOT",
    "derive_dataset",
    "load_or_collect_games",
]

DERIVATION_RULES = {
    "blunder_loss_pawns": 2.0,
    "extreme_eval_pawns": 2.5,
    "numerical_to_losing_mate_min_eval_mover": -3.0,
    "winning_mate_to_losing_mate": "blunder",
    "same_winner_mate_to_mate": "nonblunder",
    "losing_mate_to_winning_mate": "nonblunder",
    "numerical_to_winning_mate": "nonblunder_if_before_known",
    "mate_to_numerical": "missing_not_yet_defined",
    "history_plies": 40,
    "history_starts_at_ply": 9,
    "history_first_fullmove": 6,
    "history_denominator": "finite_numerical_evaluations_only",
    "username_min_games": 100,
    "minimum_game_plies": 12,
    "date_end_exclusive_utc": "2026-10-01",
    "endgame_nonpawn_material_max": 26,
    "opening_through_move": 10,
    "unknown_account_status": "exclude",
    "first_own_move_time": "missing_for_both_players",
    "clock_array_unit": "centiseconds",
    "evaluation_array_unit": "centipawns",
    "clock_alignment": "JSON move-index prefix; PGN-only on disagreement",
    "berserk_initial_time": "half_base_except_60_plus_2_uses_60; increment_zero",
    "player_count_scope": "retained_games_after_validation_and_game_exclusions_or_pilot",
    "opening_book_pre_move": "known position with at least one reference continuation",
    "opening_book_terminal_positions": "recognized for distance; no continuation asserted",
    "opening_book_distance": "preceding plies since latest recognized position; resets on re-entry",
}

SCHEMA = pa.schema([
    ("game_id", pa.string()), ("opening_family", pa.string()),
    ("player_rating", pa.int32()), ("rating_difference", pa.int32()),
    ("player_category", pa.string()), ("player_game_count", pa.int64()),
    ("speed", pa.string()), ("initial_time_sec", pa.float64()),
    ("increment_sec", pa.float64()), ("has_increment", pa.bool_()),
    ("move_number", pa.int32()), ("ply", pa.int32()), ("player_color", pa.string()),
    ("eval_before", pa.float64()), ("eval_after", pa.float64()),
    ("eval_loss", pa.float64()), ("blunder", pa.bool_()), ("engine_depth", pa.int32()),
    ("move_time_sec", pa.float64()), ("move_time_pct_initial", pa.float64()),
    ("clock_before_sec", pa.float64()), ("clock_before_pct_initial", pa.float64()),
    ("clock_after_sec", pa.float64()), ("clock_after_pct_initial", pa.float64()),
    ("opponent_clock_before_sec", pa.float64()), ("clock_difference_pct_initial", pa.float64()),
    ("premove_proxy", pa.bool_()), ("mean_previous_3_own_move_times", pa.float64()),
    ("total_material", pa.int32()), ("material_balance", pa.int32()),
    ("game_phase", pa.string()), ("in_check", pa.bool_()),
    ("legal_move_count", pa.int32()), ("legal_capture_count", pa.int32()),
    ("legal_check_count", pa.int32()), ("piece_count", pa.int32()), ("pawn_count", pa.int32()),
    ("is_capture", pa.bool_()), ("piece_moved", pa.string()),
    ("gives_check", pa.bool_()), ("opponent_previous_move_was_capture", pa.bool_()),
    ("history_winning_share", pa.float64()), ("history_better_share", pa.float64()),
    ("history_equal_share", pa.float64()), ("history_worse_share", pa.float64()),
    ("history_losing_share", pa.float64()),
    ("in_opening_book_before", pa.bool_()), ("played_book_move", pa.bool_()),
    ("leaves_opening_book", pa.bool_()), ("plies_since_last_book_position", pa.int32()),
])
HISTORY_COLS = ["history_winning_share", "history_better_share", "history_equal_share", "history_worse_share", "history_losing_share"]
OPENING_BOOK = None
MATERIAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
FINISHED = {"mate", "resign", "stalemate", "timeout", "draw", "outoftime", "cheat", "unknownFinish", "insufficientMaterialClaim"}
CUTOFF = int(datetime.fromisoformat(DERIVATION_RULES["date_end_exclusive_utc"]).replace(tzinfo=timezone.utc).timestamp() * 1000)


def retry_delay(response, attempt):
    delay = max(60 if response.status_code == 429 else 0, 2 ** (attempt + 1))
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            delay = max(delay, float(retry_after))
        except ValueError:
            try:
                delay = max(delay, (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                pass
    return delay


PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
TARGET_GAMES = 500_000
SEED_PLAYERS = ["aerosol2505"]
START_DATE, END_DATE = "2025-01-01", "2026-01-01"  # End is exclusive; UTC.
PERF_TYPES = "blitz,rapid"
TIME_CONTROL = None  # Initial seconds, increment seconds. None keeps all controls.
MAX_GAMES_PER_PLAYER = 1_000  # Analyzed games returned by the API, not qualifying games.
MAX_NEW_PLAYERS_PER_RUN = 10_000  # Rerun to continue, or reduce for a small pilot.
DOWNLOAD_PAUSE_SECONDS = 1.0
MAX_ATTEMPTS = 5
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_FINAL = PROJECT_ROOT / "data" / "final"
OUTPUT_TABLES = PROJECT_ROOT / "outputs" / "tables"
DOWNLOAD_CONFIG = {"schema": 1, "start": START_DATE, "end": END_DATE,
                   "perfType": PERF_TYPES, "max": MAX_GAMES_PER_PLAYER,
                   "rated": True, "analysed": True, "clocks": True, "evals": True,
                   "moves": True, "pgnInJson": True, "opening": True}
COLLECTION_ID = hashlib.sha256(json.dumps(DOWNLOAD_CONFIG, sort_keys=True).encode()).hexdigest()[:12]
PLAYER_DIR = DATA_RAW / "multi_player" / COLLECTION_ID
CONTROL_TAG = "all_controls" if TIME_CONTROL is None else f"{TIME_CONTROL[0]}+{TIME_CONTROL[1]}"
FULL_DATA_PATH = DATA_FINAL / f"games_{COLLECTION_ID}_{CONTROL_TAG}.ndjson.gz"
SUMMARY_PATH = OUTPUT_TABLES / f"collection_{COLLECTION_ID}_{CONTROL_TAG}.json"
ERROR_PATH = OUTPUT_TABLES / f"download_errors_{COLLECTION_ID}.ndjson"


def normalize_username(username):
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_-]{2,30}", username):
        raise ValueError(f"Invalid Lichess username: {username!r}")
    return username

def utc_ms(date):
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp() * 1000)

def read_games(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def download_or_load_player_games(username, session):
    username = normalize_username(username)
    path = PLAYER_DIR / f"{username}.ndjson.gz"
    if path.exists():
        return path, "cached"

    params = {"since": utc_ms(START_DATE), "until": utc_ms(END_DATE) - 1,
              "max": MAX_GAMES_PER_PLAYER, "rated": "true", "perfType": PERF_TYPES,
              "analysed": "true", "moves": "true", "pgnInJson": "true",
              "opening": "true", "clocks": "true", "evals": "true",
              "ongoing": "false", "finished": "true", "sort": "dateDesc"}
    part = path.with_name(path.name + ".part")
    for attempt in range(MAX_ATTEMPTS):
        try:
            with session.get(f"https://lichess.org/api/games/user/{username}", params=params,
                             stream=True, timeout=(30, 300)) as response:
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    delay = retry_delay(response, attempt)
                    response.close()
                    if attempt == MAX_ATTEMPTS - 1:
                        # Even if this player fails, respect the pause before any next request.
                        if response.status_code == 429:
                            time.sleep(delay)
                        response.raise_for_status()
                    print(f"HTTP {response.status_code}: retrying {username} in {delay:.0f}s.")
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                with gzip.open(part, "wt", encoding="utf-8") as file:
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        game = json.loads(line)
                        if not isinstance(game, dict) or not game.get("id"):
                            raise ValueError("Export contains a record without a game ID.")
                        # Retain the entire original JSON record, including nested arrays and PGN.
                        file.write(json.dumps(game, ensure_ascii=False) + "\n")
            part.replace(path)
            time.sleep(DOWNLOAD_PAUSE_SECONDS)
            return path, "downloaded"
        except requests.HTTPError:
            raise
        except (requests.RequestException, ValueError) as error:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            print(f"Retrying {username}: {error}")
            time.sleep(min(60, 2 ** (attempt + 1)))
        finally:
            part.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {username}.")


def player_names(game):
    for color in ["white", "black"]:
        user = game.get("players", {}).get(color, {}).get("user", {})
        name = user.get("id") or user.get("name")
        if name and user.get("title") != "BOT":
            yield normalize_username(name)


def eligible_game(game):
    clock, players = game.get("clock", {}), game.get("players", {})
    analysis, clocks = game.get("analysis") or [], game.get("clocks") or []
    has_eval = any(isinstance(item, dict) and any(
        isinstance(item.get(key), (int, float)) for key in ["eval", "mate"]) for item in analysis)
    has_clock = any(isinstance(value, (int, float)) for value in clocks)
    is_bot = any(players.get(color, {}).get("user", {}).get("title") == "BOT"
                 for color in ["white", "black"])
    created = game.get("createdAt", -1)
    return (bool(game.get("id")) and game.get("rated") is True and game.get("variant") == "standard"
            and game.get("status") not in [None, "created", "started", "aborted", "noStart"]
            and utc_ms(START_DATE) <= created < utc_ms(END_DATE)
            and bool(game.get("moves")) and has_eval and has_clock and not is_bot
            and (TIME_CONTROL is None or (clock.get("initial"), clock.get("increment")) == TIME_CONTROL))


def collect_games():
    if TARGET_GAMES <= 0 or MAX_GAMES_PER_PLAYER <= 0 or MAX_NEW_PLAYERS_PER_RUN < 0:
        raise ValueError("Collection counts must be positive; the new-player limit may be zero.")
    if utc_ms(START_DATE) >= utc_ms(END_DATE):
        raise ValueError("START_DATE must precede END_DATE.")
    started = datetime.now(timezone.utc).isoformat()
    queue, queued, completed = deque(), set(), set()
    downloaded, errors, interrupted = 0, 0, False

    def enqueue(name):
        name = normalize_username(name)
        if name not in queued:
            queued.add(name)
            queue.append(name)

    for name in SEED_PLAYERS:
        enqueue(name)
    seed_path = PROJECT_ROOT / "seed_players.txt"
    if seed_path.exists():
        for line in seed_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                enqueue(line)

    index_path = FULL_DATA_PATH.with_name(FULL_DATA_PATH.name + ".index.part")
    index_path.unlink(missing_ok=True)
    db = sqlite3.connect(index_path)
    db.execute("CREATE TABLE games (id TEXT PRIMARY KEY, raw_json TEXT NOT NULL)")

    def integrate(path):
        with db:
            for game in read_games(path):
                for name in player_names(game):
                    enqueue(name)
                if eligible_game(game):
                    db.execute("INSERT OR IGNORE INTO games VALUES (?, ?)", (game["id"], json.dumps(game, ensure_ascii=False)))

    def count_games():
        return db.execute("SELECT COUNT(*) FROM games").fetchone()[0]

    try:
        cached_paths = sorted(PLAYER_DIR.glob("*.ndjson.gz"))
        for path in cached_paths:
            integrate(path)
            completed.add(path.name.removesuffix(".ndjson.gz"))
        print(f"Loaded {len(completed):,} cached players; {count_games():,} unique eligible games.")

        with requests.Session() as session:
            session.headers.update({"Accept": "application/x-ndjson", "User-Agent": "UnderPressureResearch/1.0"})
            try:
                while count_games() < TARGET_GAMES and queue and downloaded + errors < MAX_NEW_PLAYERS_PER_RUN:
                    username = queue.popleft()
                    if username in completed:
                        continue
                    try:
                        path, source = download_or_load_player_games(username, session)
                    except (requests.RequestException, ValueError) as error:
                        errors += 1
                        with ERROR_PATH.open("a", encoding="utf-8") as file:
                            file.write(json.dumps({"username": username, "time": datetime.now(timezone.utc).isoformat(), "error": str(error)}) + "\n")
                        print(f"Skipped {username}: {error}")
                        if isinstance(error, requests.HTTPError) and error.response.status_code in [401, 403, 429]:
                            print("Stopping this run after an access/rate-limit error. Rerun later.")
                            break
                        continue
                    integrate(path)
                    completed.add(username)
                    downloaded += source == "downloaded"
                    print(f"{username}: {source}; {count_games():,} / {TARGET_GAMES:,} unique eligible games.")
            except KeyboardInterrupt:
                interrupted = True
                print("Interrupted. Exporting completed player caches collected so far.")

        count = count_games()
        part = FULL_DATA_PATH.with_name(FULL_DATA_PATH.name + ".part")
        try:
            with gzip.open(part, "wt", encoding="utf-8") as file:
                for (record,) in db.execute("SELECT raw_json FROM games ORDER BY id"):
                    file.write(record + "\n")
            part.replace(FULL_DATA_PATH)
        finally:
            part.unlink(missing_ok=True)
        raw_size = sum(path.stat().st_size for path in PLAYER_DIR.glob("*.ndjson.gz"))
        summary = {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                   "download_config": DOWNLOAD_CONFIG, "time_control": TIME_CONTROL, "seed_players": SEED_PLAYERS,
                   "seed_file": seed_path.read_text(encoding="utf-8") if seed_path.exists() else None,
                   "target_games": TARGET_GAMES, "unique_eligible_games": count, "target_reached": count >= TARGET_GAMES,
                   "completed_player_exports": len(completed), "new_player_exports_this_run": downloaded,
                   "failed_players_this_run": errors, "interrupted": interrupted,
                   "remaining_unprocessed_players": sum(name not in completed for name in queue),
                   "raw_cache_mb_compressed": round(raw_size / 1_000_000, 2),
                   "combined_mb_compressed": round(FULL_DATA_PATH.stat().st_size / 1_000_000, 2),
                   "combined_file": str(FULL_DATA_PATH)}
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved {count:,} unique games ({summary['combined_mb_compressed']} MB compressed).")
        if count < TARGET_GAMES:
            print("Target not reached. Rerun to continue; add seed players if the opponent queue is exhausted.")
        return summary
    finally:
        db.close()
        index_path.unlink(missing_ok=True)


def load_or_collect_games(run_collection=False):
    """Prepare local paths, then collect games or reuse the existing export."""
    for directory in (DATA_RAW, DATA_PROCESSED, DATA_FINAL, OUTPUT_TABLES, PLAYER_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    (PLAYER_DIR / "download_config.json").write_text(
        json.dumps(DOWNLOAD_CONFIG, indent=2), encoding="utf-8"
    )
    print("Project root:", PROJECT_ROOT)
    print("Player cache:", PLAYER_DIR)
    print("Combined games:", FULL_DATA_PATH)

    if run_collection:
        return collect_games()
    if not FULL_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"No cached combined export at {FULL_DATA_PATH}. "
            "Set RUN_COLLECTION=True to collect, or supply the existing export."
        )
    if SUMMARY_PATH.is_file():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, value):
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)

def username(player):
    user = player.get("user") or {}
    value = user.get("id") or user.get("name")
    return value.lower() if isinstance(value, str) and re.fullmatch(r"[\w-]{2,30}", value, re.ASCII) else None

def basic_rejection(game):
    if not isinstance(game, dict) or not isinstance(game.get("id"), str):
        return "invalid_record"
    if game.get("rated") is not True:
        return "unrated"
    if game.get("variant") != "standard":
        return "nonstandard"
    if game.get("speed") not in {"blitz", "rapid"}:
        return "other_speed"
    if not finite(game.get("createdAt")) or game["createdAt"] >= CUTOFF:
        return "outside_date_scope"
    if game.get("status") not in FINISHED:
        return "unfinished"
    if game.get("initialFen") not in {None, "startpos", chess.STARTING_FEN}:
        return "nonstandard_start"
    players = game.get("players") or {}
    if not isinstance(players, dict):
        return "invalid_players"
    for color in ["white", "black"]:
        player = players.get(color) or {}
        if not isinstance(player, dict) or not isinstance(player.get("user") or {}, dict):
            return "invalid_player"
        if player.get("provisional") is True:
            return "provisional_rating"
        if (player.get("user") or {}).get("title") == "BOT" or "aiLevel" in player:
            return "bot"
        if not username(player) or not finite(player.get("rating")):
            return "missing_player_or_rating"
    moves = game.get("moves")
    if not isinstance(moves, str) or len(moves.split()) < DERIVATION_RULES["minimum_game_plies"]:
        return "short_or_missing_moves"
    clock = game.get("clock") or {}
    if not isinstance(clock, dict):
        return "invalid_time_control"
    if not finite(clock.get("initial")) or clock["initial"] <= 0 or not finite(clock.get("increment")) or clock["increment"] < 0:
        return "invalid_time_control"
    return None

def read_records(path):
    # Decode inside the handler so invalid UTF-8 is attributed to its input line.
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as file:
        for lineno, raw_line in enumerate(file, 1):
            if raw_line.strip():
                try:
                    yield lineno, json.loads(raw_line.decode("utf-8")), None
                except (json.JSONDecodeError, UnicodeDecodeError) as error:
                    yield lineno, None, str(error)

def input_files(paths, root):
    if not paths:
        paths = sorted((root / "data" / "final").glob("games_*.ndjson.gz"))
        if len(paths) != 1:
            raise ValueError("Specify INPUT_PATH explicitly: automatic selection requires exactly one games_*.ndjson.gz file.")
    files = set()
    for value in paths:
        path = Path(value).resolve()
        if path.is_dir():
            files.update(path.glob("*.ndjson"))
            files.update(path.glob("*.ndjson.gz"))
        elif path.is_file() and (path.name.endswith(".ndjson") or path.name.endswith(".ndjson.gz")):
            files.add(path)
        else:
            raise ValueError(f"Not an NDJSON file or player-cache directory: {path}")
    if not files:
        raise ValueError("No input NDJSON files found.")
    return sorted(files)



def index_games(db, paths, issues, stats):
    db.executescript("""
        CREATE TABLE seen (id TEXT PRIMARY KEY);
        CREATE TABLE games (id TEXT PRIMARY KEY, white TEXT, black TEXT, raw TEXT, prepared TEXT);
    """)
    for path in paths:
        print(f"Indexing {path}", flush=True)
        for lineno, game, error in read_records(path):
            stats["input_records"] += 1
            if error:
                stats["invalid_json"] += 1
                issues.write(json.dumps({"file": str(path), "line": lineno, "error": error}) + "\n")
                continue
            if isinstance(game, dict) and isinstance(game.get("id"), str):
                if db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (game["id"],)).rowcount == 0:
                    stats["duplicate_game_ids"] += 1
                    continue
            reason = basic_rejection(game)
            if reason:
                stats[f"excluded_{reason}"] += 1
                continue
            players = game["players"]
            db.execute("INSERT INTO games VALUES (?, ?, ?, ?, NULL)",
                       (game["id"], username(players["white"]), username(players["black"]), json.dumps(game)))
            if stats["input_records"] % 1000 == 0:
                db.commit()
        db.commit()
    stats["games_after_basic_cleanup"] = db.execute("SELECT COUNT(*) FROM games").fetchone()[0]

def fetch_profiles(session, names):
    for attempt in range(5):
        try:
            with session.post("https://lichess.org/api/users", data=",".join(names),
                              params={"profile": "false"}, headers={"Content-Type": "text/plain"},
                              timeout=(30, 90)) as response:
                if response.status_code == 429 or response.status_code >= 500:
                    delay = retry_delay(response, attempt)
                    response.close()
                    print(f"Account API HTTP {response.status_code}; waiting {delay:.0f}s.", flush=True)
                    time.sleep(delay)
                    if attempt == 4:
                        response.raise_for_status()
                    continue
                response.raise_for_status()
                profiles = response.json()
                if not isinstance(profiles, list):
                    raise ValueError("Account API did not return a list.")
                return {str(p["id"]).lower(): p for p in profiles if isinstance(p, dict) and p.get("id")}
        except requests.HTTPError:
            raise
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(min(60, 2 ** (attempt + 1)))
    raise RuntimeError("Account API retries exhausted.")

def status_cleanup(db, cache_path, offline, refresh, stats):
    names = [row[0] for row in db.execute("SELECT white FROM games UNION SELECT black FROM games ORDER BY 1")]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache_path)) as cache:
        cache.execute("CREATE TABLE IF NOT EXISTS profiles (id TEXT PRIMARY KEY, checked_utc TEXT, profile TEXT)")
        cached = {row[0]: (row[1], json.loads(row[2])) for row in cache.execute("SELECT id, checked_utc, profile FROM profiles")}
        needed = [name for name in names if refresh or name not in cached or cached[name][1] is None]
        if needed and not offline:
            with requests.Session() as session:
                session.headers.update({"User-Agent": "UnderPressureDataPreparation/1.0", "Accept": "application/json"})
                for start in range(0, len(needed), 200):
                    batch = needed[start:start + 200]
                    profiles = fetch_profiles(session, batch)
                    checked = utc_now()
                    with cache:
                        for name in batch:
                            profile = profiles.get(name)
                            cache.execute("INSERT OR REPLACE INTO profiles VALUES (?, ?, ?)", (name, checked, json.dumps(profile)))
                            cached[name] = (checked, profile)
                    print(f"Checked account status: {min(start + 200, len(needed)):,}/{len(needed):,}", flush=True)
                    # 200 users / 16s stays below the documented 8,000 users/10min cap.
                    if start + 200 < len(needed):
                        time.sleep(16)
        statuses = {name: cached.get(name, (None, None)) for name in names}
        dates = [date for date, profile in statuses.values() if profile is not None and date]
        status_report = {"players_needed": len(names), "unknown_players": sum(p is None for _, p in statuses.values()),
                         "earliest_check_utc": min(dates) if dates else None, "latest_check_utc": max(dates) if dates else None}
        db.execute("CREATE TABLE account_status (id TEXT PRIMARY KEY, present INTEGER, tos INTEGER)")
        db.executemany("INSERT INTO account_status VALUES (?, ?, ?)", [(name, int(profile is not None), int(bool(profile and profile.get("tosViolation")))) for name, (_, profile) in statuses.items()])
        bad_tos = "EXISTS (SELECT 1 FROM account_status s WHERE s.id IN (games.white,games.black) AND s.tos=1)"
        bad_unknown = "EXISTS (SELECT 1 FROM account_status s WHERE s.id IN (games.white,games.black) AND s.present=0)"
        for label, condition in [("tos_violation", bad_tos), ("unknown_account_status", bad_unknown)]:
            stats[f"excluded_{label}"] += db.execute(f"DELETE FROM games WHERE {condition}").rowcount
        db.commit()
        return status_report


def prepare_game(raw):
    g = json.loads(raw)
    if g.get("pgn") is not None and not isinstance(g["pgn"], str):
        raise ValueError("PGN must be a string.")
    pgn = chess.pgn.read_game(io.StringIO(g["pgn"])) if g.get("pgn") else None

    if g.get("pgn") and (pgn is None or pgn.errors):
        raise ValueError("Invalid PGN; cannot safely align moves and annotations.")

    nodes = list(pgn.mainline()) if pgn else []
    board = pgn.board() if pgn else chess.Board()

    if board.fen() != chess.STARTING_FEN:
        raise ValueError("Nonstandard start position.")

    moves = []
    for token in g["moves"].split():
        move = board.parse_san(token)
        if move == chess.Move.null():
            raise ValueError("Null move in played game.")
        moves.append(move.uci())
        board.push(move)

    if nodes and [node.move.uci() for node in nodes] != moves:
        raise ValueError("JSON move sequence differs from PGN mainline.")

    n = len(moves)
    if n < DERIVATION_RULES["minimum_game_plies"]:
        raise ValueError("Fewer than the required actual plies.")

    evals, depths, clocks = [None] * (n + 1), [None] * (n + 1), [None] * (n + 1)
    mate_scores = {}

    if pgn:
        for ply, node in enumerate([pgn, *nodes]):
            score = node.eval()
            if score is not None:
                cp = score.white().score()
                if cp is not None:
                    evals[ply] = cp / 100
                else:
                    mate_scores[ply] = score.white().mate()
            depths[ply] = node.eval_depth()
            if ply:
                clocks[ply] = node.clock()

    analysis = g.get("analysis") or []
    if not isinstance(analysis, list):
        raise ValueError("Analysis data must be an array.")
    if len(analysis) > n:
        raise ValueError("Analysis array longer than move list; alignment ambiguous.")

    for ply, item in enumerate(analysis, 1):
        if not isinstance(item, dict):
            continue
        mate = item.get("mate")
        if mate is not None:
            if not isinstance(mate, int) or isinstance(mate, bool):
                raise ValueError("Mate annotation must be an integer.")
            evals[ply] = None
            mate_scores[ply] = mate
        elif finite(item.get("eval")):
            if ply in mate_scores:
                raise ValueError("JSON and PGN disagree on numerical/mate evaluation.")
            evals[ply] = item["eval"] / 100

        depth = item.get("depth")
        if isinstance(depth, int) and not isinstance(depth, bool) and depth > 0:
            depths[ply] = depth

    # Align JSON clocks to actual played moves; ignore unused trailing readings.
    raw_clocks = g.get("clocks") or []
    if not isinstance(raw_clocks, list):
        raise ValueError("Clock data must be a Lichess JSON array.")

    pgn_clocks = [v if finite(v) and v >= 0 else None for v in clocks]
    json_clocks = [None] * (n + 1)

    for ply, value in enumerate(raw_clocks[:n], 1):
        if finite(value) and value >= 0:
            json_clocks[ply] = value / 100

    # PGN clocks are rounded to seconds; JSON clocks retain centiseconds.
    conflicts = sum(json_clocks[i] is not None and pgn_clocks[i] is not None and abs(json_clocks[i] - pgn_clocks[i]) > 0.51 for i in range(1, n + 1))
    extra = max(0, len(raw_clocks) - n)

    if conflicts:
        clocks = pgn_clocks
        clock_alignment = {"method": "pgn_on_disagreement", "extra_entries": extra, "ignored_tail_entries": 0, "pgn_conflicts": conflicts}
    else:
        clocks = [json_clocks[i] if json_clocks[i] is not None else pgn_clocks[i] for i in range(n + 1)]
        clock_alignment = {"method": "json_prefix_with_pgn_fallback" if any(v is not None for v in json_clocks) else "pgn_only",
            "extra_entries": extra, "ignored_tail_entries": extra,
            "pgn_conflicts": 0}

    if not any(v is not None for v in evals[1:]) and not mate_scores:
        raise ValueError("No usable numerical or mate evaluations.")

    mate_winners = {
        str(ply): 1 if mate > 0 else -1
        for ply, mate in mate_scores.items() if mate != 0
    }
    # Existing PGN nodes give exact boards; otherwise replay only when mate=0 occurs.
    zero_positions = {ply for ply, mate in mate_scores.items() if mate == 0}
    if zero_positions:
        zero_boards = {}
        if pgn:
            zero_boards = {ply: node.board() for ply, node in enumerate([pgn, *nodes])
                           if ply in zero_positions}
        else:
            replay = chess.Board()
            for ply, uci in enumerate(moves, 1):
                replay.push(chess.Move.from_uci(uci))
                if ply in zero_positions:
                    zero_boards[ply] = replay.copy(stack=False)
        for ply in zero_positions:
            terminal = zero_boards.get(ply)
            if terminal is None or not terminal.is_checkmate():
                raise ValueError("Mate-zero annotation does not describe checkmate.")
            mate_winners[str(ply)] = -1 if terminal.turn == chess.WHITE else 1

    if not any(v is not None for v in clocks[1:]):
        raise ValueError("No usable clock readings.")

    players = g["players"]
    names, ratings, initial, increments = {}, {}, {}, {}
    base, inc = g["clock"]["initial"], g["clock"]["increment"]

    for color in ["white", "black"]:
        player = players[color]
        names[color], ratings[color] = username(player), int(player["rating"])
        berserk = player.get("berserk") is True
        # Lichess Arena rules: half initial time and no increment; 1+2 -> 1+0.
        # https://lichess.org/tournament/help?system=arena
        initial[color] = (base if base == 60 and inc == 2 else base / 2) if berserk else base
        increments[color] = 0 if berserk else inc

    opening = (g.get("opening") or {}).get("name") or (pgn.headers.get("Opening") if pgn else None)

    return {
        "id": g["id"], "names": names, "ratings": ratings,
        "initial": initial, "increments": increments, "speed": g["speed"],
        "opening": opening, "moves": moves, "evals": evals,
        "depths": depths, "clocks": clocks,
        "mate_positions": sorted(mate_scores), "mate_winners": mate_winners,
        "clock_alignment": clock_alignment}

def try_prepare(item):
    game_id, raw = item
    try:
        return game_id, prepare_game(raw), None
    except ValueError as error:
        return game_id, None, f"{type(error).__name__}: {error}"

def validate_games(db, issues, stats):
    cursor = db.execute("SELECT id, raw FROM games ORDER BY id")

    while batch := cursor.fetchmany(200):
        for game_id, prepared, error in map(try_prepare, batch):
            if error:
                stats["excluded_invalid_or_unusable_game"] += 1
                issues.write(json.dumps({"game_id": game_id, "error": error}) + "\n")
            else:
                db.execute("UPDATE games SET prepared=?, raw=NULL WHERE id=?", (json.dumps(prepared), game_id))

        db.commit()
        stats["validation_attempts"] += len(batch)
        if stats["validation_attempts"] % 1000 == 0:
            print(f"Validated {stats['validation_attempts']:,} games.", flush=True)

    db.execute("DELETE FROM games WHERE prepared IS NULL")
    db.commit()


def opening_family(name):
    if not name or name == "?":
        return "Unknown"
    text = name.lower()
    for needle, family in [
        ("sicilian", "Sicilian Defense"), ("french defense", "French Defense"),
        ("caro-kann", "Caro-Kann Defense"), ("ruy lopez", "Ruy Lopez"),
        ("italian", "Italian Game"), ("scotch", "Scotch Game"),
        ("scandinavian", "Scandinavian Defense"), ("alekhine", "Alekhine Defense"),
        ("pirc", "Pirc Defense"), ("modern defense", "Modern Defense"),
        ("king's indian defense", "King's Indian Defense"), ("nimzo-indian", "Nimzo-Indian Defense"),
        ("queen's indian", "Queen's Indian Defense"), ("grünfeld", "Grunfeld Defense"),
        ("grunfeld", "Grunfeld Defense"), ("benoni", "Benoni Defense"),
        ("benko", "Benko Gambit"), ("dutch", "Dutch Defense"),
        ("queen's gambit", "Queen's Gambit"), ("slav", "Slav Defense"),
        ("london", "London System"), ("english opening", "English Opening"),
        ("réti", "Reti Opening"), ("reti opening", "Reti Opening"),
        ("king's gambit", "King's Gambit"), ("petrov", "Petrov Defense"),
        ("philidor", "Philidor Defense"), ("vienna", "Vienna Game")]:
        if needle in text:
            return family
    return name.split(":", 1)[0].strip()

def percent(value, initial):
    return 100 * value / initial if value is not None and initial is not None and initial > 0 else None

def blunder_label(before, after, before_mate=None, after_mate=None):
    """Scores and mate winners use the current mover's perspective."""
    if after_mate is not None:
        if before_mate is not None:
            return before_mate == 1 and after_mate == -1
        if before is None:
            return None
        return after_mate == -1 and before >= DERIVATION_RULES["numerical_to_losing_mate_min_eval_mover"]
    if before_mate is not None:
        if after is None:
            return None
        threshold = -DERIVATION_RULES["numerical_to_losing_mate_min_eval_mover"]
        return before_mate == 1 and after <= threshold

    if before is None or after is None:
        return None

    extreme = DERIVATION_RULES["extreme_eval_pawns"]
    same_extreme = ((before >= extreme and after >= extreme) or (before <= -extreme and after <= -extreme))
    return before - after >= DERIVATION_RULES["blunder_loss_pawns"] - 1e-9 and not same_extreme


def label_reason(before, after, before_mate, after_mate, ply):
    if after_mate is not None:
        if before_mate is not None:
            return "mate_to_mate"
        return "numerical_to_mate" if before is not None else "unknown_before"
    if before_mate is not None:
        return "mate_to_numerical" if after is not None else "unknown_after"
    if before is None or after is None:
        return "initial_position_unavailable" if ply == 1 and before is None else "unknown_evaluation"
    return "numerical_to_numerical"


def history_shares(history, sign, move_number):
    values = [sign * value for value in history if value is not None]
    if move_number < DERIVATION_RULES["history_first_fullmove"] or not values:
        return [None] * 5
    counts = [0] * 5
    for value in values:
        index = 0 if value >= 2.5 else 1 if value > 1 else 2 if value >= -1 else 3 if value > -2.5 else 4
        counts[index] += 1
    return [count / len(values) for count in counts]

def position_key(board):
    """Ignore move counters; retain turn, castling rights and LEGAL en-passant rights."""
    return " ".join(board.fen(en_passant="legal").split()[:4])

def load_opening_book(directory):
    """Replay every full reference line, indexing all prefixes AND terminal positions."""
    book, line_count = {}, 0
    for volume in "abcde":
        path = Path(directory) / f"{volume}.tsv"
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, delimiter="\t")
            if not {"eco", "name", "pgn"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Opening reference has invalid columns: {path}")
            for record in reader:
                game = chess.pgn.read_game(io.StringIO(record["pgn"]))
                if game is None or game.errors:
                    raise ValueError(f"Invalid reference line: {path}: {record.get('name')}")
                board = game.board()
                if board.fen() != chess.STARTING_FEN:
                    raise ValueError("Opening reference contains a nonstandard start.")
                count = 0
                for move in game.mainline_moves():
                    book.setdefault(position_key(board), set()).add(move.uci())
                    board.push(move)
                    count += 1
                if not count:
                    raise ValueError("Opening reference contains an empty line.")
                book.setdefault(position_key(board), set())  # Terminal positions also recognized.
                line_count += 1
    if not book or not line_count:
        raise ValueError("Opening reference is empty.")
    return book, line_count

def initialize_opening_book(directory):
    global OPENING_BOOK
    OPENING_BOOK, _ = load_opening_book(directory)

def prepare_opening_book(directory, offline=False, ref="master"):
    """Fetch one SHA-pinned reference snapshot once, then reuse validated local files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "reference.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("requested_ref") != ref and manifest.get("commit") != ref:
            raise ValueError("Cached opening reference uses a different ref. Choose a separate OPENING_BOOK_DIR.")
        for volume in "abcde":
            path = directory / f"{volume}.tsv"
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
            if digest != manifest.get("sha256", {}).get(path.name):
                raise ValueError(f"Missing or changed cached reference: {path}. Restore it or choose a new book directory.")
        return manifest, None
    if offline:
        raise ValueError("No validated opening-book cache. Run once online, or supply OPENING_BOOK_DIR with a saved reference.")
    # Resolve once, then use that SHA for ALL five files; never mix changing master files.
    with requests.Session() as session:
        session.headers.update({"User-Agent": "UnderPressureDataPreparation/1.1"})
        if re.fullmatch(r"[a-f0-9]{40}", ref):
            commit = ref
        else:
            response = session.get(
                f"https://api.github.com/repos/lichess-org/chess-openings/commits/{ref}",
                timeout=(30, 90),
            )
            response.raise_for_status()
            commit = response.json().get("sha", "")
        if not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError("GitHub did not supply a valid opening-reference commit.")
        hashes = {}
        for volume in "abcde":
            url = f"https://raw.githubusercontent.com/lichess-org/chess-openings/{commit}/{volume}.tsv"
            response = session.get(url, timeout=(30, 90))
            response.raise_for_status()
            data = response.content
            if len(data) < 20 or not data.lstrip(b"\xef\xbb\xbf").startswith(b"eco\tname\tpgn"):
                raise ValueError(f"Unexpected opening-reference response: {volume}.tsv")
            path = directory / f"{volume}.tsv"
            part = path.with_name(path.name + ".part")
            try:
                part.write_bytes(data)
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
            hashes[path.name] = hashlib.sha256(data).hexdigest()
    book, line_count = load_opening_book(directory)  # Validate before marking complete.
    manifest = {"source": "https://github.com/lichess-org/chess-openings", "license": "CC0-1.0",
                "requested_ref": ref, "commit": commit, "downloaded_utc": utc_now(), "sha256": hashes,
                "reference_lines": line_count, "positions": len(book),
                "positions_with_continuations": sum(bool(moves) for moves in book.values()),
                "matching": "board, side to move, castling rights, legal en passant; ignore move counters",
                "interpretation": "reference coverage proxy, not personal preparation or a complete theory database"}
    atomic_json(manifest_path, manifest)
    return manifest, book

def derive_game(task):
    g, counts = task
    if OPENING_BOOK is None:
        raise RuntimeError("Opening reference is not initialized; refusing to invent book indicators.")
    board = chess.Board()
    rows, stats = [], Counter()
    history = deque(maxlen=DERIVATION_RULES["history_plies"])
    recent = {"white": deque(maxlen=3), "black": deque(maxlen=3)}
    last_clock = dict(g["initial"])
    previous_capture = None
    family = opening_family(g["opening"])
    last_book_position_ply = None
    for ply, uci in enumerate(g["moves"], 1):
        move = chess.Move.from_uci(uci)
        key = position_key(board)
        continuations = OPENING_BOOK.get(key, set())
        if key in OPENING_BOOK:
            last_book_position_ply = ply - 1
        in_book = bool(continuations)
        played_book = uci in continuations
        plies_since_book = (ply - 1 - last_book_position_ply) if last_book_position_ply is not None else None
        color = "white" if board.turn == chess.WHITE else "black"
        opponent = "black" if color == "white" else "white"
        sign = 1 if color == "white" else -1
        name, rating = g["names"][color], g["ratings"][color]
        initial, inc = g["initial"][color], g["increments"][color]
        before_clock, after_clock = last_clock[color], g["clocks"][ply]
        opponent_clock = last_clock[opponent]
        used = None
        if ply > 2 and before_clock is not None and after_clock is not None:
            raw_used = before_clock + inc - after_clock
            if raw_used >= -0.011:
                used = round(max(0, raw_used), 6)
            else:
                stats["invalid_negative_move_time"] += 1
        if used is not None and before_clock is not None and used > before_clock + 0.011:
            stats["invalid_excess_move_time"] += 1
            used = None
        recent_valid = [v for v in recent[color] if v is not None]
        before = g["evals"][ply - 1]
        after = g["evals"][ply]
        before = sign * before if before is not None else None
        after = sign * after if after is not None else None
        mate_winners = g["mate_winners"]
        before_winner, after_winner = mate_winners.get(str(ply - 1)), mate_winners.get(str(ply))
        before_mate = sign * before_winner if before_winner is not None else None
        after_mate = sign * after_winner if after_winner is not None else None
        label = blunder_label(before, after, before_mate, after_mate)
        reason = label_reason(before, after, before_mate, after_mate, ply)
        legal = list(board.legal_moves)
        material_by_color = {c: sum(value * len(board.pieces(piece, c)) for piece, value in MATERIAL.items())
                             for c in [chess.WHITE, chess.BLACK]}
        total_material = sum(material_by_color.values())
        pawn_count = len(board.pieces(chess.PAWN, chess.WHITE)) + len(board.pieces(chess.PAWN, chess.BLACK))
        non_pawn = total_material - pawn_count
        phase = "endgame" if non_pawn <= DERIVATION_RULES["endgame_nonpawn_material_max"] else "opening" if board.fullmove_number <= DERIVATION_RULES["opening_through_move"] else "middlegame"
        capture = board.is_capture(move)
        check = board.gives_check(move)
        row = {
            "game_id": g["id"], "opening_family": family, "player_rating": rating,
            "rating_difference": rating - g["ratings"][opponent],
            "player_category": name if counts[color] >= DERIVATION_RULES["username_min_games"] else "Other", "player_game_count": counts[color],
            "speed": g["speed"], "initial_time_sec": initial, "increment_sec": inc, "has_increment": inc > 0,
            "move_number": board.fullmove_number, "ply": ply, "player_color": color,
            "eval_before": before, "eval_after": after,
            "eval_loss": round(before - after, 6) if before is not None and after is not None else None,
            "blunder": label, "engine_depth": g["depths"][ply - 1],
            "move_time_sec": used, "move_time_pct_initial": percent(used, initial),
            "clock_before_sec": before_clock, "clock_before_pct_initial": percent(before_clock, initial),
            "clock_after_sec": after_clock, "clock_after_pct_initial": percent(after_clock, initial),
            "opponent_clock_before_sec": opponent_clock,
            "clock_difference_pct_initial": percent(before_clock - opponent_clock, initial)
                if before_clock is not None and opponent_clock is not None else None,
            "premove_proxy": used == 0 if used is not None else None,
            "mean_previous_3_own_move_times": sum(recent_valid) / len(recent_valid) if recent_valid else None,
            "total_material": total_material,
            "material_balance": material_by_color[board.turn] - material_by_color[not board.turn],
            "game_phase": phase, "in_check": board.is_check(), "legal_move_count": len(legal),
            "legal_capture_count": sum(board.is_capture(option) for option in legal),
            "legal_check_count": sum(board.gives_check(option) for option in legal),
            "piece_count": len(board.piece_map()) - pawn_count - 2, "pawn_count": pawn_count,
            "is_capture": capture, "piece_moved": chess.piece_name(board.piece_type_at(move.from_square)),
            "gives_check": check, "opponent_previous_move_was_capture": previous_capture,
        }
        row.update(zip(HISTORY_COLS, history_shares(history, sign, board.fullmove_number)))
        row.update({"in_opening_book_before": in_book, "played_book_move": played_book,
                    "leaves_opening_book": in_book and not played_book,
                    "plies_since_last_book_position": plies_since_book})
        rows.append(row)
        stats[f"label_reason_{reason}"] += 1
        if label is None:
            stats[f"missing_label_reason_{reason}"] += 1
        elif after_mate is not None:
            stats["mate_transition_blunders" if label else "mate_transition_nonblunders"] += 1
        # Append AFTER deriving the row: current outcome never enters its history.
        if ply >= DERIVATION_RULES["history_starts_at_ply"]:
            history.append(g["evals"][ply])
        recent[color].append(used)
        last_clock[color] = after_clock  # Never bridge a missing own clock reading.
        previous_capture = capture
        board.push(move)
    stats["mate_positions"] += len(g["mate_positions"])
    alignment = g["clock_alignment"]
    stats["games_with_extra_clock_entries"] += int(alignment["extra_entries"] > 0)
    stats["extra_clock_entries_ignored"] += alignment["ignored_tail_entries"]
    stats["games_using_pgn_clock_fallback"] += int(alignment["method"] == "pgn_on_disagreement")
    stats["clock_readings_disagreeing_with_pgn"] += alignment["pgn_conflicts"]
    return rows, dict(stats)


def write_dataset(db, output, players_path, stats, run_id):
    db.executescript("""
        CREATE TABLE player_counts AS
        SELECT id, COUNT(DISTINCT game_id) AS n FROM (
            SELECT white AS id, id AS game_id FROM games
            UNION ALL SELECT black AS id, id AS game_id FROM games
        ) GROUP BY id;
        CREATE UNIQUE INDEX counts_id ON player_counts(id);
    """)
    player_schema = pa.schema([("game_id", pa.string()), ("player_color", pa.string()),
                              ("player_id", pa.string()), ("player_game_count", pa.int64()), ("player_category", pa.string())])
    metadata = {b"dataset_run_id": run_id.encode("ascii")}
    move_schema = SCHEMA.with_metadata(metadata)
    player_schema = player_schema.with_metadata(metadata)
    cursor = db.execute("""SELECT g.prepared, w.n, b.n FROM games g
                           JOIN player_counts w ON w.id=g.white JOIN player_counts b ON b.id=g.black ORDER BY g.id""")
    part, player_part = output.with_name(output.name + ".part"), players_path.with_name(players_path.name + ".part")
    nulls, buffer, player_buffer = Counter(), [], []
    try:
        with pq.ParquetWriter(part, move_schema, compression="zstd", use_dictionary=True) as writer, \
             pq.ParquetWriter(player_part, player_schema, compression="zstd", use_dictionary=True) as player_writer:
            while batch := cursor.fetchmany(200):
                tasks = [(json.loads(raw), {"white": white_n, "black": black_n}) for raw, white_n, black_n in batch]
                results = map(derive_game, tasks)
                for (g, counts), (rows, extra) in zip(tasks, results):
                    stats.update(extra)
                    stats["games_written"] += 1
                    stats["rows_written"] += len(rows)
                    for color in ["white", "black"]:
                        name = g["names"][color]
                        player_buffer.append({"game_id": g["id"], "player_color": color, "player_id": name,
                                              "player_game_count": counts[color],
                                              "player_category": name if counts[color] >= DERIVATION_RULES["username_min_games"] else "Other"})
                    for row in rows:
                        nulls.update(key for key, value in row.items() if value is None)
                        stats["labeled_moves"] += row["blunder"] is not None
                        stats["blunder_moves"] += row["blunder"] is True
                    buffer.extend(rows)
                    if len(buffer) >= 50_000:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                        buffer.clear()
                    if stats["games_written"] % 1000 == 0:
                        print(f"Derived {stats['games_written']:,} games / {stats['rows_written']:,} moves.", flush=True)
                player_writer.write_table(pa.Table.from_pylist(player_buffer, schema=player_schema))
                player_buffer.clear()
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
        # Each rename is atomic individually, not as a pair. Both schemas carry the
        # same run ID; analysis verifies them against the completed summary.
        player_part.replace(players_path)
        part.replace(output)
    finally:
        part.unlink(missing_ok=True)
        player_part.unlink(missing_ok=True)
    return {name: nulls[name] for name in SCHEMA.names}


def derive_dataset(project_root, input_path=None, output_path=None, report_path=None,
                   status_cache=None, opening_book_dir=None, opening_book_ref="master",
                   offline=False, refresh_status=False, max_games=None):
    """Clean games and derive the move dataset and player mapping."""
    if max_games is not None and max_games < 1:
        raise ValueError("MAX_GAMES must be positive or None.")
    if offline and refresh_status:
        raise ValueError("OFFLINE and REFRESH_STATUS cannot both be True.")
    root = Path(project_root).resolve()
    output = Path(output_path or root / "data/processed/moves.parquet").resolve()
    report = Path(report_path or root / "outputs/tables/move_dataset_summary.json").resolve()
    cache_path = Path(status_cache or root / "data/raw/player_status.sqlite3").resolve()
    if output.suffix != ".parquet":
        raise ValueError("Use a .parquet output path.")
    inputs = None if input_path is None else list(input_path) if isinstance(input_path, (list, tuple)) else [input_path]
    files = input_files(inputs, root)
    book_dir = Path(opening_book_dir or root / "data/raw/opening_book").resolve()
    global OPENING_BOOK
    book_manifest, new_book = prepare_opening_book(book_dir, offline, opening_book_ref)
    if new_book is None:
        initialize_opening_book(book_dir)
    else:
        OPENING_BOOK = new_book
    print(f"Opening reference: {len(OPENING_BOOK):,} positions, commit {book_manifest['commit'][:12]}.", flush=True)
    players_path = output.with_name(output.stem + "_players.parquet")
    issues_path = report.with_name(report.stem + "_issues.ndjson")
    for directory in [output.parent, report.parent]:
        directory.mkdir(parents=True, exist_ok=True)
    work = output.with_name(output.name + ".work.sqlite3")
    work.unlink(missing_ok=True)
    stats, started = Counter(), utc_now()
    run_id = uuid4().hex
    summary = {"started_utc": started, "dataset_run_id": run_id, "input_files": [str(p) for p in files], "pilot_max_games": max_games,
               "columns": SCHEMA.names, "column_count": len(SCHEMA), "opening_reference": book_manifest,
               "execution": "direct_notebook_kernel", "versions": {"python": sys.version.split()[0],
               "chess": chess.__version__, "pyarrow": pa.__version__, "requests": requests.__version__}}
    with closing(sqlite3.connect(work)) as db, issues_path.open("w", encoding="utf-8") as issues:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-64000")
        index_games(db, files, issues, stats)
        print(f"Basic cleanup retained {stats['games_after_basic_cleanup']:,} games.", flush=True)
        summary["account_status"] = status_cleanup(db, cache_path, offline, refresh_status, stats)
        validate_games(db, issues, stats)
        stats["games_after_full_cleanup"] = db.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        if not stats["games_after_full_cleanup"]:
            summary.update({"finished_utc": utc_now(), "status": "no_eligible_games", "counts": dict(stats)})
            atomic_json(report, summary)
            raise ValueError("No games survived cleanup. See the summary and issues log; existing Parquet outputs were not changed.")
        if max_games:
            db.execute("DELETE FROM games WHERE id NOT IN (SELECT id FROM games ORDER BY id LIMIT ?)", (max_games),)
            db.commit()
        print(f"Deriving {db.execute('SELECT COUNT(*) FROM games').fetchone()[0]:,} cleaned games.", flush=True)
        summary["missing_values"] = write_dataset(db, output, players_path, stats, run_id)
        summary.update({"finished_utc": utc_now(), "status": "complete", "counts": dict(stats),
                        "output": str(output), "player_mapping": str(players_path), "issues": str(issues_path),
                        "output_mb": round(output.stat().st_size / 1_000_000, 3),
                        "rules": {**DERIVATION_RULES,
                                  "first_ply_removal_stage": "final_analysis_cell_only",
                                  "unresolved_game_removal_stage": "final_analysis_cell_JSON_diagnostic",
                                  "engine_depth_removal_stage": "final_analysis_cell_only"}})
        atomic_json(report, summary)
    work.unlink(missing_ok=True)
    print(f"Saved {stats['rows_written']:,} rows and {len(SCHEMA)} columns to {output}", flush=True)
    print(f"Summary: {report}", flush=True)
    return summary
