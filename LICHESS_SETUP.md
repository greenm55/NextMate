# NexMate — Lichess setup

This integration calls the existing NexMate engine directly. It does not use
Stockfish or another chess engine. `python-chess` remains responsible for board
state and legal moves; `engine.choose_move()` remains responsible for choosing
NexMate's moves.

## 1. Create a dedicated Lichess BOT account

1. Have a parent or legal guardian authorize and assist with account setup
   wherever Lichess's age and digital-contract rules require it. Lichess's
   current Terms say users must be at least 15 and the legal age in their
   jurisdiction to enter a digital contract, or have parent/legal-guardian
   authorization. Do not bypass any required kid-account protections.
2. Register a fresh account for NexMate. `NexMate` is the preferred username
   if it is available; Lichess adds the `BOT` title after the account is upgraded.
3. Confirm the account, but **do not play any games with it before upgrading**.
4. Create a personal API token for that account with the `bot:play` scope:
   https://lichess.org/account/oauth/token/create?scopes[]=bot:play
5. Use the official Bot API account-upgrade operation at:
   https://lichess.org/api#tag/Bot/operation/botAccountUpgrade
6. The upgrade is irreversible. The account becomes a BOT account and can only
   play through the Bot API. Do not upgrade a personal account you use to play
   chess. The account must have no previously played games.

The bot checks `/api/account` at startup and refuses to run unless the account
has the `BOT` title.

## 2. Install dependencies

From the project directory, open the VS Code terminal and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the project already has a working virtual environment, activate that one and
install only the missing dependencies instead.

## 3. Run NexMate

With the dedicated BOT account token ready, run:

```bash
python lichess_bot.py
```

The program prompts for the token with hidden terminal input. Do not paste the
token into source code, screenshots, chat, or GitHub. You can also provide it
through the `LICHESS_TOKEN` environment variable in a private environment.

## 4. Challenge policy

The safe default is **casual** mode. NexMate accepts only:

- casual games;
- standard chess;
- real-time clock games;
- exactly 10+0 (600 seconds initial time, zero increment).

Other challenges are declined. For the first smoke test, restrict the bot to
only your own Lichess username (replace the placeholder):

```bash
NEXMATE_ALLOWED_CHALLENGERS="your-personal-username" python lichess_bot.py
```

Challenge NexMate once from your normal account, then play the human side
without an engine, opening book, analysis board, or other outside move help.
Stop NexMate with Ctrl+C after the test. Lichess advises bot developers to use
casual games while testing bot logic.

After confirming that the bot completes a casual game correctly, stop it with
Ctrl+C. When you are ready to opt into rated challenge games, use:

```bash
NEXMATE_RATED_GAMES=true python lichess_bot.py
```

Rated mode is an explicit opt-in; the default remains casual so a test run does
not accidentally affect NexMate's rating.

To change supported time controls, set
`NEXMATE_TIME_CONTROLS` to a comma-separated list in seconds, for example:

```bash
export NEXMATE_TIME_CONTROLS="600+0,600+5"
```

You can optionally restrict challengers by setting
`NEXMATE_ALLOWED_CHALLENGERS` to comma-separated Lichess usernames. If it is
unset, any challenger who meets the selected mode, standard-chess, and
time-control filters may be accepted. Use the allowlist for controlled tests;
remove it only when you're ready to accept genuine rated challenge games from
other opponents. Do not arrange repeated losses or collude to manipulate the
bot's rating.

The bot handles one game at a time. It does not join public matchmaking pools
or tournaments. It waits for incoming challenges.

## 5. Baseline model and version testing

Before the first deployment, create a frozen baseline checkpoint from your
local `net.npz`:

```bash
python save_checkpoint.py 0.1.0
```

This verifies the model file and copies it to
`models/nexmate-0.1.0.npz`. The normal training process writes `net.npz`; it
does not modify the frozen versioned checkpoint. If no versioned checkpoint
exists, `lichess_bot.py` temporarily falls back to `net.npz`.

To test another checkpoint, save it under a new versioned name, for example
`models/nexmate-0.2.0.npz`, then launch with:

```bash
NEXMATE_MODEL_PATH="models/nexmate-0.2.0.npz" python lichess_bot.py
```

Keep the search depth and time control fixed when comparing versions. Results
are appended to `logs/lichess_games.jsonl`, including the model filename and
search depth used for each game. The rating shown by Lichess belongs to the
BOT account and is shared across model versions, so the local game log is
important when comparing releases. Lichess uses Glicko-2, not Elo; the rating
is also provisional and can move substantially during its initial games.

## 6. Important fair-play notes

Lichess permits engine use in games played by a BOT account through the Bot
API. A person playing against a Lichess BOT account must not use an engine,
opening book, or other external move assistance on their own account. Use the
BOT API only for NexMate's moves; do not automate the Lichess website GUI.

Official references:

- Bot API: https://lichess.org/api#tag/Bot
- Fair Play: https://lichess.org/page/fair-play
- API usage tips and rate limits: https://lichess.org/page/api-tips

If Lichess returns HTTP 429, its API guidance says to wait a full minute before
making further requests.
