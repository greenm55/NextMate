"""NexMate's Lichess Bot API adapter.

This module connects the existing homemade NexMate engine to Lichess.
It does not replace or modify the engine's move-selection logic.

Required:
    LICHESS_TOKEN: token for a dedicated Lichess BOT account with bot:play scope.

Optional:
    NEXMATE_MODEL_PATH: model checkpoint (default: models/nexmate-0.1.0.npz
                        when present, otherwise the existing net.npz)
    NEXMATE_DEPTH: search depth in plies (default: 4)
    NEXMATE_GAME_MODES: comma-separated rated and/or casual (default: both)
    NEXMATE_ALLOWED_CHALLENGERS: optional comma-separated challenger IDs
    NEXMATE_TARGET_BOTS: optional comma-separated Lichess bot usernames to challenge
    NEXMATE_OUTGOING_BASE_TIME: outgoing challenge base time in seconds (default: 180)
    NEXMATE_OUTGOING_INCREMENT: outgoing increment in seconds (default: 0)
    NEXMATE_OUTGOING_RATED: whether outgoing challenges are rated (default: false)
    NEXMATE_LOG_LEVEL: logging level (default: INFO)

The bot accepts standard-chess, real-time clock challenges in either enabled
game mode. It accepts base times of at least 3 minutes with any increment, or
at least 2 minutes with an increment of at least 1 second. There is no maximum
time control. It handles one game at a time, accepts eligible incoming challenges,
and can challenge a configured list of bots once each per process run.
"""

from __future__ import annotations

import getpass
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import chess
import requests

import engine
import net


BASE_URL = "https://lichess.org"
SCRIPT_DIR = Path(__file__).resolve().parent
MIN_BASE_TIME_SECONDS = 120
THREE_MINUTES_SECONDS = 180
USER_AGENT = "NexMate/0.1.0 (homemade Python chess engine)"
LOG_DIR = SCRIPT_DIR / "logs"


class LichessAPIError(RuntimeError):
    """Raised when Lichess returns an unsuccessful API response."""


def _parse_game_modes(raw: str | None) -> set[str]:
    """Parse enabled Lichess game modes; default to both rated and casual."""
    if raw is None or not raw.strip():
        return {"rated", "casual"}

    modes = {value.strip().lower() for value in raw.split(",") if value.strip()}
    invalid_modes = modes - {"rated", "casual"}
    if invalid_modes:
        invalid = ", ".join(sorted(invalid_modes))
        raise ValueError(
            f"Unsupported NEXMATE_GAME_MODES value(s): {invalid}. "
            "Use 'rated', 'casual', or 'rated,casual'."
        )
    if not modes:
        raise ValueError(
            "NEXMATE_GAME_MODES did not contain any valid modes. "
            "Use 'rated', 'casual', or 'rated,casual'."
        )
    return modes


def _accept_time_control(limit: int, increment: int) -> bool:
    """Accept >=3+0, or >=2+1; intentionally impose no upper time limit."""
    if limit < MIN_BASE_TIME_SECONDS or increment < 0:
        return False
    return limit >= THREE_MINUTES_SECONDS or increment >= 1


def _parse_target_bots(raw: str | None) -> list[str]:
    """Parse a comma-separated list of target bot usernames without duplicates."""
    if raw is None or not raw.strip():
        return []

    targets: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        username = item.strip()
        normalized = username.lower()
        if username and normalized not in seen:
            targets.append(username)
            seen.add(normalized)
    return targets


def _parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a conventional true/false environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"{name} must be true or false, not {raw!r}.")


def _parse_nonnegative_int_env(name: str, default: int) -> int:
    """Parse a nonnegative integer environment variable."""
    raw = os.getenv(name)
    try:
        value = default if raw is None or not raw.strip() else int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, not {raw!r}.") from exc
    if value < 0:
        raise ValueError(f"{name} cannot be negative.")
    return value


def challenge_rejection_reason(
    challenge: dict[str, Any],
    *,
    busy: bool,
    allowed_modes: set[str] | None = None,
    allowed_challengers: set[str] | None = None,
) -> str | None:
    """Return a reason when a challenge should not be accepted; otherwise None."""
    if busy:
        return "NexMate is already handling a game or accepted challenge"

    rated_value = challenge.get("rated")
    if not isinstance(rated_value, bool):
        return "challenge does not specify whether it is rated or casual"
    mode = "rated" if rated_value else "casual"
    if allowed_modes is not None and mode not in allowed_modes:
        return f"{mode} challenges are disabled"

    variant = challenge.get("variant") or {}
    variant_key = variant.get("key") if isinstance(variant, dict) else variant
    if variant_key != "standard":
        return "only standard chess is supported"

    time_control = challenge.get("timeControl") or {}
    if time_control.get("type") != "clock":
        return "only real-time clock games are supported"

    try:
        limit = int(time_control["limit"])
        increment = int(time_control["increment"])
    except (KeyError, TypeError, ValueError):
        return "challenge has an unsupported time control"

    if not _accept_time_control(limit, increment):
        return (
            "time control is too fast; requires at least 3+0, "
            "or at least 2+1"
        )

    challenger = challenge.get("challenger") or {}
    challenger_id = str(challenger.get("id", "")).lower()
    if allowed_challengers and challenger_id not in allowed_challengers:
        return "challenger is not on the allowlist"

    return None


def _decline_reason_key(reason: str) -> str:
    """Map LK0's rejection explanation to a Lichess-supported reason key."""
    lowered = reason.lower()

    if "time control is too fast" in lowered:
        return "tooFast"
    if "already handling" in lowered:
        return "later"
    if "time control" in lowered or "real-time clock" in lowered:
        return "timeControl"
    if "standard chess" in lowered:
        return "variant"
    if "rated challenges are disabled" in lowered:
        return "rated"
    if "casual challenges are disabled" in lowered:
        return "casual"
    return "generic"


def board_from_uci_moves(moves: str) -> chess.Board:
    """Rebuild a standard chess position from Lichess's space-separated UCI moves."""
    board = chess.Board()
    for token in moves.split():
        try:
            move = chess.Move.from_uci(token)
        except ValueError as exc:
            raise ValueError(f"Lichess supplied an invalid UCI move: {token!r}") from exc
        if move not in board.legal_moves:
            raise ValueError(f"Lichess supplied an illegal move in the game stream: {token!r}")
        board.push(move)
    return board


def _load_model_path() -> Path:
    raw = os.getenv("NEXMATE_MODEL_PATH")
    if raw:
        path = Path(raw).expanduser()
    else:
        versioned = SCRIPT_DIR / "models" / "nexmate-0.1.0.npz"
        path = versioned if versioned.is_file() else SCRIPT_DIR / "net.npz"
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve()


def _load_token() -> str:
    token = os.getenv("LICHESS_TOKEN", "").strip()
    if token:
        return token
    token = getpass.getpass("Paste the NexMate BOT API token (input hidden): ").strip()
    if not token:
        raise RuntimeError("No LICHESS_TOKEN was provided.")
    return token


class NexMateLichessBot:
    def __init__(self, token: str, model_path: Path, depth: int) -> None:
        if not token:
            raise ValueError("A Lichess API token is required.")
        if depth < 1:
            raise ValueError("NEXMATE_DEPTH must be at least 1.")
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {model_path}\n"
                "Set NEXMATE_MODEL_PATH to an existing .npz checkpoint."
            )

        self.token = token
        self.model_path = model_path
        self.depth = depth
        self.allowed_modes = _parse_game_modes(os.getenv("NEXMATE_GAME_MODES"))
        self.allowed_challengers = {
            value.strip().lower()
            for value in os.getenv("NEXMATE_ALLOWED_CHALLENGERS", "").split(",")
            if value.strip()
        }
        self.target_bots = _parse_target_bots(os.getenv("NEXMATE_TARGET_BOTS"))
        self.target_bot_index = 0
        self.outgoing_base_time = _parse_nonnegative_int_env(
            "NEXMATE_OUTGOING_BASE_TIME", 180
        )
        self.outgoing_increment = _parse_nonnegative_int_env(
            "NEXMATE_OUTGOING_INCREMENT", 0
        )
        self.outgoing_rated = _parse_bool_env("NEXMATE_OUTGOING_RATED", False)
        if not _accept_time_control(self.outgoing_base_time, self.outgoing_increment):
            raise ValueError(
                "Outgoing challenge time control must be at least 3+0, "
                "or at least 2+1, to match the incoming challenge policy."
            )
        if self.outgoing_increment > 60:
            raise ValueError("NEXMATE_OUTGOING_INCREMENT cannot exceed 60 seconds.")
        if self.outgoing_base_time > 10800:
            raise ValueError("NEXMATE_OUTGOING_BASE_TIME cannot exceed 10800 seconds (3 hours).")
        if self.outgoing_base_time % 60 != 0:
            raise ValueError(
                "NEXMATE_OUTGOING_BASE_TIME must be a multiple of 60 seconds "
                "for the selected real-time controls."
            )
        self.pending_outgoing_target: str | None = None
        self.pending_outgoing_deadline: float | None = None
        self.target_queue_finished = False
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": USER_AGENT,
        }
        self.username = ""
        self.user_id = ""
        self.model = None
        self.busy = False
        self.pending_challenge_id: str | None = None

    def _get_account(self) -> dict[str, Any]:
        response = requests.get(
            f"{BASE_URL}/api/account", headers=self.headers, timeout=(10, 30)
        )
        if response.status_code == 429:
            raise LichessAPIError("Lichess rate-limited the account check (HTTP 429). Wait one minute before retrying.")
        response.raise_for_status()
        return response.json()

    def _post(
        self,
        endpoint: str,
        data: dict[str, str] | None = None,
    ) -> requests.Response:
        # POSTs are made only after the preceding streaming response has closed.
        response = requests.post(
            f"{BASE_URL}{endpoint}",
            headers=self.headers,
            data=data,
            timeout=(10, 30),
        )
        if response.status_code == 429:
            raise LichessAPIError(
                "Lichess returned HTTP 429. The API guidance says to pause requests for a full minute."
            )
        response.raise_for_status()
        return response

    def startup(self) -> None:
        account = self._get_account()
        if account.get("title") != "BOT":
            raise RuntimeError(
                "This Lichess account is not a BOT account. Do not use a normal playing account. "
                "Create a fresh dedicated account, upgrade it through the official Bot API, "
                "and use a token with bot:play scope."
            )

        self.username = str(account.get("username", "NexMate"))
        self.user_id = str(account.get("id", "")).lower()
        if not self.user_id:
            raise RuntimeError("Lichess /api/account did not return an account ID.")

        self.target_bots = [
            username
            for username in self.target_bots
            if username.lower() not in {self.username.lower(), self.user_id}
        ]
        self.model = net.load(self.model_path)
        logging.info("Authenticated as BOT %s (%s).", self.username, self.user_id)
        logging.info("Loaded model checkpoint: %s", self.model_path.name)
        logging.info("Engine search depth: %d plies.", self.depth)
        logging.info(
            "Auto-accept policy: standard chess, modes %s; base time >= 3 minutes "
            "with any increment, or >= 2 minutes with at least 1 second increment; "
            "no maximum time control.",
            ", ".join(sorted(self.allowed_modes)),
        )
        if self.allowed_challengers:
            logging.info("Challenge allowlist: %s", ", ".join(sorted(self.allowed_challengers)))
        else:
            logging.info(
                "No challenger allowlist is set; any matching challenge in the enabled modes may be accepted."
            )
        if self.target_bots:
            logging.info(
                "Outgoing target queue: %s (%s+%s, %s). Each target is challenged once per run.",
                ", ".join(self.target_bots),
                self.outgoing_base_time,
                self.outgoing_increment,
                "rated" if self.outgoing_rated else "casual",
            )
        else:
            logging.info("No outgoing target bots configured.")

    def run(self) -> None:
        self.startup()
        logging.info("NexMate is listening for Lichess challenges. Press Ctrl+C to stop.")
        self._start_next_target_challenge()
        backoff = 5

        while True:
            action: tuple[str, Any] | None = None
            try:
                # Consume only one event, close this stream, then perform any API
                # action. This avoids leaving the account-event stream open while
                # accepting a challenge or streaming a game.
                with requests.get(
                    f"{BASE_URL}/api/stream/event",
                    headers=self.headers,
                    stream=True,
                    timeout=(15, None),
                ) as response:
                    if response.status_code == 429:
                        logging.warning("Lichess rate limit (429); pausing for 60 seconds.")
                        time.sleep(60)
                        continue
                    response.raise_for_status()
                    backoff = 5
                    for event in self._json_lines(response.iter_lines(decode_unicode=True, chunk_size=1)):
                        # Lichess sends blank keep-alive lines roughly every 7 seconds.
                        # Use them to check whether an outgoing challenge has expired.
                        if not event:
                            action = ("heartbeat", {})
                            break

                        event_type = event.get("type")
                        challenge = event.get("challenge") or {}
                        if event_type == "challenge":
                            if self._is_our_outgoing_challenge(challenge):
                                logging.debug("Observed our outgoing challenge event.")
                                continue
                            action = ("challenge", challenge)
                            break
                        if event_type == "gameStart":
                            game = event.get("game") or {}
                            game_id = str(game.get("gameId") or game.get("id", ""))
                            if game_id:
                                action = ("game", game_id)
                                break
                        if event_type in {"challengeCanceled", "challengeDeclined"}:
                            action = (event_type, challenge or event)
                            break
            except KeyboardInterrupt:
                logging.info("Stopping NexMate.")
                return
            except requests.RequestException as exc:
                logging.warning("Event stream disconnected: %s", exc)
            except (json.JSONDecodeError, ValueError) as exc:
                logging.warning("Could not process an event: %s", exc)

            if action is None:
                logging.info("Event stream ended; reconnecting in %d seconds.", backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue

            kind, payload = action
            if kind == "heartbeat":
                self._check_outgoing_challenge_timeout()
                continue
            if kind == "challenge":
                self._handle_challenge(payload)
                continue
            if kind in {"challengeCanceled", "challengeDeclined"}:
                self._handle_challenge_closed(kind, payload)
                continue

            game_id = payload
            if self.pending_outgoing_target is not None:
                if game_id == self.pending_challenge_id:
                    logging.info(
                        "Challenge to %s was accepted; starting game %s.",
                        self.pending_outgoing_target,
                        game_id,
                    )
                else:
                    logging.info("A game started while an outgoing challenge was pending.")
                self.pending_outgoing_target = None
                self.pending_outgoing_deadline = None
            self.pending_challenge_id = None
            self.busy = True
            try:
                self._play_game(game_id)
            finally:
                self.busy = False
            self._start_next_target_challenge()

    @staticmethod
    def _json_lines(lines: Iterable[str | bytes]) -> Iterable[dict[str, Any]]:
        for raw_line in lines:
            if raw_line is None or raw_line == b"" or raw_line == "":
                yield {}
                continue
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8", errors="replace")
            event = json.loads(raw_line)
            if isinstance(event, dict):
                yield event

    def _is_our_outgoing_challenge(self, challenge: dict[str, Any]) -> bool:
        """Identify the event for a challenge created by this account."""
        challenge_id = str(challenge.get("id", ""))
        challenger = challenge.get("challenger") or {}
        challenger_id = str(challenger.get("id", "")).lower()
        return bool(
            self.pending_outgoing_target
            and (
                challenge_id == self.pending_challenge_id
                or challenger_id == self.user_id
            )
        )

    def _start_next_target_challenge(self) -> None:
        """Challenge the next configured bot, one at a time, without spamming."""
        if self.busy or self.pending_outgoing_target is not None:
            return

        while self.target_bot_index < len(self.target_bots):
            target = self.target_bots[self.target_bot_index]
            self.target_bot_index += 1
            encoded_username = quote(target, safe="")
            logging.info(
                "Sending challenge %d/%d to %s (%s+%s, %s).",
                self.target_bot_index,
                len(self.target_bots),
                target,
                self.outgoing_base_time,
                self.outgoing_increment,
                "rated" if self.outgoing_rated else "casual",
            )

            try:
                response = self._post(
                    f"/api/challenge/{encoded_username}",
                    data={
                        "clock.limit": str(self.outgoing_base_time),
                        "clock.increment": str(self.outgoing_increment),
                        "rated": "true" if self.outgoing_rated else "false",
                        "variant": "standard",
                        "color": "random",
                    },
                )
                challenge_data = response.json()
                if not isinstance(challenge_data, dict):
                    raise LichessAPIError("Lichess returned an invalid challenge response.")
                challenge = challenge_data.get("challenge", challenge_data)
                challenge_id = str(challenge.get("id", "")) if isinstance(challenge, dict) else ""
                if not challenge_id:
                    raise LichessAPIError(
                        "Lichess created a challenge but did not return its challenge ID; "
                        "the target queue has been stopped to avoid duplicate invitations."
                    )

                self.pending_challenge_id = challenge_id
                self.pending_outgoing_target = target
                # Lichess expires ordinary real-time challenges after 20 seconds.
                # The extra 5 seconds allow the final status event to arrive.
                self.pending_outgoing_deadline = time.monotonic() + 25.0
                self.busy = True
                challenge_url = challenge.get("url") if isinstance(challenge, dict) else None
                if challenge_url:
                    logging.info("Challenge is pending: %s", challenge_url)
                else:
                    logging.info("Challenge %s is pending for %s.", challenge_id, target)
                return

            except LichessAPIError as exc:
                logging.warning("Could not create challenge for %s: %s", target, exc)
                if "429" in str(exc):
                    self.target_bot_index -= 1
                    logging.warning("Pausing for 60 seconds before retrying the same target.")
                    time.sleep(60)
                    continue
                # An unknown response may mean the server created the challenge.
                # Stop here rather than risk sending a duplicate invitation.
                if "did not return its challenge ID" in str(exc):
                    self.target_bot_index = len(self.target_bots)
                    self.target_queue_finished = True
                    self.busy = False
                    return
                continue
            except requests.HTTPError as exc:
                status_code = exc.response.status_code if exc.response is not None else None
                logging.warning(
                    "Lichess rejected the challenge to %s (HTTP %s): %s",
                    target,
                    status_code,
                    exc,
                )
                if status_code == 429:
                    self.target_bot_index -= 1
                    time.sleep(60)
                continue
            except requests.RequestException as exc:
                logging.warning(
                    "Network error while challenging %s: %s. Stopping the target queue "
                    "because the server may have received the request.",
                    target,
                    exc,
                )
                self.target_bot_index = len(self.target_bots)
                self.target_queue_finished = True
                self.busy = False
                return
            except (json.JSONDecodeError, ValueError) as exc:
                logging.warning("Invalid response while challenging %s: %s", target, exc)
                self.target_queue_finished = True
                self.target_bot_index = len(self.target_bots)
                self.busy = False
                return

        if self.target_bots and not self.target_queue_finished:
            self.target_queue_finished = True
            logging.info("Finished the configured target-bot queue. No more automatic challenges will be sent this run.")

    def _handle_challenge_closed(
        self,
        event_type: str,
        challenge: dict[str, Any],
    ) -> None:
        """Handle a canceled, declined, or expired outgoing challenge."""
        challenge_id = str(challenge.get("id", ""))
        if not challenge_id or challenge_id != self.pending_challenge_id:
            return

        target = self.pending_outgoing_target
        reason = challenge.get("declineReason") or challenge.get("declineReasonKey")
        if target:
            if event_type == "challengeDeclined":
                logging.info("%s declined LK0's challenge%s.", target, f": {reason}" if reason else "")
            else:
                logging.info("LK0's pending challenge to %s was canceled.", target)
            self.pending_challenge_id = None
            self.pending_outgoing_target = None
            self.pending_outgoing_deadline = None
            self.busy = False
            self._start_next_target_challenge()
            return

        logging.info("Pending incoming challenge %s was canceled or declined.", challenge_id)
        self.pending_challenge_id = None
        self.busy = False

    def _check_outgoing_challenge_timeout(self) -> None:
        """Advance the target queue if Lichess's 20-second challenge expired."""
        if (
            self.pending_outgoing_target is None
            or self.pending_challenge_id is None
            or self.pending_outgoing_deadline is None
            or time.monotonic() < self.pending_outgoing_deadline
        ):
            return

        target = self.pending_outgoing_target
        challenge_id = self.pending_challenge_id
        logging.info("No response from %s; the challenge has timed out.", target)
        try:
            self._post(f"/api/challenge/{challenge_id}/cancel")
        except (LichessAPIError, requests.RequestException) as exc:
            # The challenge may already have expired server-side; a 404 is expected.
            logging.debug("Challenge cleanup for %s returned: %s", challenge_id, exc)

        self.pending_challenge_id = None
        self.pending_outgoing_target = None
        self.pending_outgoing_deadline = None
        self.busy = False
        self._start_next_target_challenge()

    def _handle_challenge(self, challenge: dict[str, Any]) -> None:
        challenge_id = str(challenge.get("id", ""))
        if not challenge_id:
            logging.warning("Received a challenge event without an ID.")
            return

        reason = challenge_rejection_reason(
            challenge,
            busy=self.busy,
            allowed_modes=self.allowed_modes,
            allowed_challengers=self.allowed_challengers or None,
        )
        if reason is not None:
            challenger = (challenge.get("challenger") or {}).get("name", "unknown")
            logging.info("Declining challenge from %s: %s", challenger, reason)
            decline_reason = _decline_reason_key(reason)
            try:
                self._post(
                    f"/api/challenge/{challenge_id}/decline",
                    data={"reason": decline_reason},
                )
            except LichessAPIError as exc:
                logging.warning("Could not decline challenge %s: %s", challenge_id, exc)
                time.sleep(60)
            except requests.RequestException as exc:
                logging.warning("Could not decline challenge %s: %s", challenge_id, exc)
            return

        challenger = (challenge.get("challenger") or {}).get("name", "unknown")
        control = challenge.get("timeControl") or {}
        mode = "rated" if challenge.get("rated") is True else "casual"
        logging.info(
            "Accepting %s challenge %s from %s (%s+%s).",
            mode,
            challenge_id,
            challenger,
            control.get("limit", "?"),
            control.get("increment", "?"),
        )
        try:
            self._post(f"/api/challenge/{challenge_id}/accept")
            self.busy = True
            self.pending_challenge_id = challenge_id
        except LichessAPIError as exc:
            logging.error("Could not accept challenge %s: %s", challenge_id, exc)
            time.sleep(60)
        except requests.RequestException as exc:
            logging.error("Could not accept challenge %s: %s", challenge_id, exc)

    def _play_game(self, game_id: str) -> None:
        logging.info("Game started: %s/%s", BASE_URL, game_id)
        bot_color: chess.Color | None = None
        players: dict[str, Any] = {}
        last_submitted_ply = -1
        backoff = 2

        while True:
            selected_state: dict[str, Any] | None = None
            board: chess.Board | None = None
            try:
                # The game stream remains open only while waiting for a state
                # update. It is closed before submitting a move.
                with requests.get(
                    f"{BASE_URL}/api/bot/game/stream/{game_id}",
                    headers=self.headers,
                    stream=True,
                    timeout=(15, None),
                ) as response:
                    if response.status_code == 429:
                        logging.warning("Game stream rate-limited; pausing for 60 seconds.")
                        time.sleep(60)
                        continue
                    response.raise_for_status()
                    backoff = 2

                    for event in self._json_lines(response.iter_lines(decode_unicode=True, chunk_size=1)):
                        event_type = event.get("type")
                        if event_type == "gameFull":
                            players = {
                                "white": event.get("white") or {},
                                "black": event.get("black") or {},
                            }
                            white_id = str(players["white"].get("id", "")).lower()
                            black_id = str(players["black"].get("id", "")).lower()
                            if white_id == self.user_id:
                                bot_color = chess.WHITE
                            elif black_id == self.user_id:
                                bot_color = chess.BLACK
                            else:
                                raise RuntimeError("NexMate's account ID was not found in gameFull.")
                            state = event.get("state") or {}
                        elif event_type == "gameState":
                            state = event
                        else:
                            continue

                        if state.get("status", "started") != "started":
                            selected_state = state
                            break

                        if bot_color is None:
                            continue
                        candidate_board = board_from_uci_moves(str(state.get("moves", "")))
                        if candidate_board.turn == bot_color and candidate_board.ply() != last_submitted_ply:
                            selected_state = state
                            board = candidate_board
                            break
                        # If it is the opponent's turn, keep this one game stream
                        # open until the opponent's move arrives.

                if selected_state is None:
                    logging.warning("Game stream ended without a usable state; reconnecting in %d seconds.", backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30)
                    continue

                if selected_state.get("status", "started") != "started":
                    self._record_result(game_id, players, bot_color, selected_state)
                    logging.info("Game finished (%s).", selected_state.get("status"))
                    return

                if board is None:
                    board = board_from_uci_moves(str(selected_state.get("moves", "")))
                if board.is_game_over(claim_draw=False):
                    continue

                move = engine.choose_move(board, self.model, depth=self.depth)
                if move is None:
                    logging.warning("Engine returned no move for a non-terminal position.")
                    continue
                if move not in board.legal_moves:
                    raise RuntimeError(f"Engine returned an illegal move: {move.uci()}")

                logging.info(
                    "NexMate (%s) plays %s at ply %d.",
                    "White" if bot_color else "Black",
                    move.uci(),
                    board.ply(),
                )
                self._post(f"/api/bot/game/{game_id}/move/{move.uci()}")
                last_submitted_ply = board.ply()

            except KeyboardInterrupt:
                logging.info("Interrupted while playing game %s; stopping client.", game_id)
                raise
            except LichessAPIError as exc:
                logging.warning("Game API rate limit: %s", exc)
                time.sleep(60)
            except requests.HTTPError as exc:
                status_code = exc.response.status_code if exc.response is not None else None
                logging.error("Lichess rejected a game request (HTTP %s): %s", status_code, exc)
                if status_code in {400, 401, 403, 404, 422}:
                    return
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
            except requests.RequestException as exc:
                logging.warning("Game API connection problem: %s", exc)
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
            except (json.JSONDecodeError, ValueError) as exc:
                logging.error("Invalid game-stream data: %s", exc)
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)

    def _record_result(
        self,
        game_id: str,
        players: dict[str, Any],
        bot_color: chess.Color | None,
        state: dict[str, Any],
    ) -> None:
        winner = state.get("winner")
        if winner is None:
            result = "draw"
        elif bot_color is None:
            result = "unknown"
        elif (winner == "white") == bot_color:
            result = "win"
        else:
            result = "loss"

        opponent = "unknown"
        if bot_color is not None:
            opponent_color = "black" if bot_color == chess.WHITE else "white"
            opponent = str((players.get(opponent_color) or {}).get("name", "unknown"))

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "game_id": game_id,
            "url": f"{BASE_URL}/{game_id}",
            "bot": self.username,
            "opponent": opponent,
            "bot_color": "white" if bot_color == chess.WHITE else "black" if bot_color == chess.BLACK else "unknown",
            "winner": winner,
            "result": result,
            "status": state.get("status"),
            "model": self.model_path.name,
            "depth": self.depth,
            "allowed_modes": sorted(self.allowed_modes),
        }

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / "lichess_games.jsonl"
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        logging.info("Recorded %s against %s in %s.", result, opponent, game_id)


def main() -> int:
    level_name = os.getenv("NEXMATE_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        token = _load_token()
        model_path = _load_model_path()
        depth = int(os.getenv("NEXMATE_DEPTH", str(engine.DEPTH)))
        bot = NexMateLichessBot(token, model_path, depth)
        bot.run()
        return 0
    except KeyboardInterrupt:
        logging.info("Stopped by user.")
        return 0
    except Exception as exc:
        logging.error("NexMate could not start: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())