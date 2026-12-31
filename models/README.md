# NexMate model checkpoints

Run `python save_checkpoint.py 0.1.0` to verify the local `net.npz` and create
the frozen baseline checkpoint `nexmate-0.1.0.npz`.

The Lichess adapter prefers this versioned checkpoint. If it does not exist,
it falls back to the root `net.npz` so the project can be set up before the
first snapshot is created.

The normal training process continues to write `../net.npz`. It does not
overwrite versioned checkpoints. Keep versioned `.npz` files with their
matching code/version notes so results can be attributed to the right model.
