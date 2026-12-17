# Blind moving-object labelling kit

You are checking short clips from an event camera on a walking quadruped robot. Do not look at `key.json`.

Each `sheets/<id>.png` shows one 150 ms clip:
- Top row: 3 of the 10 input bins (10 ms each). Bottom row: the 5 target bins.
- Red = brightness increase (ON) events, blue = decrease (OFF) events. Last panel: the nearest RGB frame, if any.

For each id in `form.csv`, fill in `moving_object`:
- `yes`: something in the scene moves on its own or is thrown (a ball, a person, a door), visible in the target bins.
- `no`: only the static scene moving because the camera moves, or nothing.
- `unsure`: cannot tell.

Do not count a light that blinks without moving (flicker). Optionally give a box on the 160x120 event grid
(`x0,y0,x1,y1`) around the object in the target bins, and add notes.

Then run `python scripts/p6_imo_human_kit.py score`.
