# Architecture

How the system is put together, and why each choice was made. Read
[DIAGNOSIS.md](DIAGNOSIS.md) first if you want to know what it replaces.

---

## The shape of the problem

A camera watches a forecourt. Vehicles arrive, some get washed, some do not, and the
business needs to charge for the ones that did. Three things have to be true for that to
work:

1. A vehicle must be recognised as **one vehicle** for the whole of its visit. Count it
   twice and you invoice twice.
2. "Washed" must be decided on **evidence a person can check**, because a false positive
   charges a real customer for a service they did not get.
3. The price must come from **what was done**, not from how long the car sat in shot.

Everything below follows from those three.

---

## Pipeline

```
┌──────────┐   latest frame    ┌──────────────┐   detections   ┌──────────┐
│  camera  │ ────────────────► │  detector    │ ─────────────► │ tracker  │
│ (thread) │   newest wins     │  (downscaled)│   per cycle    │   (IoU)  │
└──────────┘                   └──────────────┘                └────┬─────┘
                                                                    │ tracks
                                                                    ▼
┌──────────┐    amount due   ┌───────────┐   verdict    ┌───────────────────┐
│ pricing  │ ◄────────────── │   jobs    │ ◄─────────── │ zones + evidence  │
│ catalogue│                 │   (state  │              │ dwell / activity /│
└──────────┘                 │  machine) │              │ appearance        │
                             └─────┬─────┘              └───────────────────┘
                                   │
                    ┌──────────────┴───────────────┐
                    ▼                              ▼
             ┌─────────────┐              ┌────────────────┐
             │  SQLite     │              │  web interface │
             │  + audit    │              │  (FastAPI)     │
             └─────────────┘              └────────────────┘
```

### Threads

Exactly two, plus whatever the web server runs.

| Thread | Does | Rate |
|---|---|---|
| `FrameGrabber` | Reads frames into a single-slot buffer | the camera's own rate |
| `Pipeline._run` | Detect, track, zones, job state machine | `detector.detect_fps` (default 6 Hz) |
| uvicorn workers | Serve the API and the MJPEG stream | per request |

Detection runs at its own rate, decoupled from the camera. A 30 fps camera and a 6 Hz
detector is normal: a car wash is not a race track, and inference is the expensive step.

**Annotation is not in the pipeline.** `render_frame()` is called by the streaming
endpoint, so a site with nobody looking at the browser pays nothing for drawing, and
overlays appear on every streamed frame rather than one in thirty.

### The single-slot frame buffer

```python
with self._lock:
    if self._latest is not None:
        self.stats.dropped += 1   # the previous frame was never consumed
    self._latest = frame
```

A new frame always replaces the old one. Dropping frames is the intended behaviour, not a
failure: when the consumer is busy, the right frame to process next is the newest one.
The original used a `maxsize=1` queue with `if not queue.full()`, which blocks the
*newest* frame and spins the producer at full speed — see DIAGNOSIS 4.2.

---

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `models.py` | Domain types: `BBox`, `Detection`, `Track`, `Job`, statuses | nothing but stdlib |
| `money.py` | Integer minor units, formatting, conversion | `currency` |
| `currency.py` | Currency definitions and the registry | nothing |
| `rates.py` | `RateProvider` protocol, static and cached providers | `models` |
| `config.py` | Settings: defaults, JSON file, env overrides | nothing |
| `storage.py` | SQLite schema, migrations, repository, audit trail | `models`, `money` |
| `pricing.py` | Service catalogue, the amount-due rule | `config`, `currency`, `money`, `rates` |
| `zones.py` | Normalised polygons, roles, point-in-polygon | `models` |
| `tracking.py` | IoU tracker with confirm/retire hysteresis | `models` |
| `wash.py` | Evidence gathering and the wash verdict | `config`, `models`, cv2 |
| `modeldl.py` | Verified model download | nothing but stdlib |
| `detection/` | `Detector` protocol, ONNX and motion backends | `models`, `modeldl` |
| `camera.py` | Source classification, capture thread, reconnection, network-camera discovery and address building | `config`, `models` |
| `plates.py` | `PlateReader` protocol, null and OCR backends | `models` |
| `render.py` | Drawing the operator's view | `models`, `zones` |
| `pipeline.py` | Orchestration and the job state machine | everything above |
| `api.py` | REST endpoints, MJPEG stream, static GUI | `pipeline` |
| `cli.py` | `carwash run`, `doctor`, `model`, `export` | `api`, `pipeline` |

The dependency graph is acyclic and points one way: domain → services → orchestration →
interface. `models.py` imports nothing but the standard library, which is why the rules
that decide money are directly unit-testable.

---

## Key decisions

### Wi-Fi is not a transport this code knows about

A Wi-Fi camera joins the network over its radio and then serves video at an `rtsp://` or
`http://` address, exactly as a wired one does. By the time a frame reaches OpenCV the
radio is long gone, so there is no Wi-Fi code path, and inventing one would be theatre.

What there is instead, in `camera.py`: `discover_network_cameras` (an ONVIF WS-Discovery
probe on the local network — stdlib sockets, no new dependency, replies parsed with a
regular expression rather than handed to an XML parser), `STREAM_TEMPLATES` (address
recipes per manufacturer, with the password percent-escaped, because camera passwords are
full of `@` and `/`), and a `connection` field recording whether the camera is USB, Wi-Fi
or wired. That field changes no behaviour — it changes the advice in the system check,
which is what an operator actually lacks when the forecourt camera drops.

Bluetooth is rejected at parse time with an explanation. It has no live-video profile in
current use and nowhere near the bandwidth; a camera advertising Bluetooth uses it to pair
and configure, after which the video comes over Wi-Fi. Accepting `bluetooth://` and failing
later with "could not open camera" would be exactly the quiet wrongness this rebuild
exists to remove.

### Why YOLOv10n on ONNX Runtime

| | YOLOv3 / OpenCV DNN | YOLOv10n / ONNX Runtime |
|---|---|---|
| Latency (i7-9750H, 640px) | 1730 ms | **33 ms** |
| Model size | 248 MB | **9.4 MB** |
| Post-processing | manual NMS | **none — NMS-free output** |
| Upstream status | abandoned | actively maintained |

The runtime is MIT-licensed and does not pull in PyTorch, which matters for a commercial
deployment. YOLOv10's `(1, N, 6)` output is `[x1, y1, x2, y2, score, class]`, already
sorted by score, so suppression disappears from the hot path entirely.

The decoder also understands YOLOv8 `(1, 4+C, N)` and YOLOv5 `(1, N, 5+C)` layouts,
detected from the tensor shape. Replacing the model should not require a code change.

### Why the detector is pluggable but never silently substituted

`backend="onnx"` means *ONNX or an error*. Only `backend="auto"` falls back to motion
detection, and when it does it logs a warning, `info.classifies_vehicles` goes `False`,
and the GUI shows a banner. The original degraded silently through a Haar branch that
could not load, and reported nothing wrong while detecting nothing at all.

### Why IoU tracking with hysteresis

Two gates, and both exist to protect an invoice:

* **Retire after `max_age_s`** (default 6 s, ≈36 missed cycles at 6 Hz). A vehicle
  occluded by staff keeps its identity. Without this, one dropped frame ends a visit and
  the next frame starts a second billable one.
* **Confirm after `min_hits` *and* `min_age_s`**. A one-frame false positive cannot open a
  job.

Association is greedy over IoU, with a centre-distance fallback scaled to the frame
diagonal for vehicles that moved far enough between cycles to lose overlap. No Kalman
filter and no appearance embedding: at 6 Hz on a fixed camera watching slow vehicles, IoU
is sufficient, and it adds no dependencies.

**Known limit.** There is no re-identification. A vehicle hidden for longer than
`max_age_s` and then reappearing becomes a new job. Raising `max_age_s` trades that
against how quickly a departure is noticed. For a site with heavy occlusion, see
[ROADMAP.md](ROADMAP.md).

### Why zones, in normalised coordinates

A wash bay is a fact about the site, and it is what makes "was this car washed?"
answerable at all. Polygons are stored as fractions of the frame, so a layout drawn
against a 1280×720 preview still means the same thing after the camera is replaced with a
1920×1080 one.

Membership is tested at the box's **bottom-centre** — the vehicle's ground contact point.
Under a mounted-camera perspective the centre of a bounding box rides upward as a vehicle
approaches the lens, so a car can appear to leave a zone it is still standing in. The
bottom edge stays on the ground.

### Why wash detection is evidence plus a human, not a classifier

Classifying "clean" versus "dirty" from a forecourt camera is unreliable: lighting, paint
colour, white balance and viewing angle all swamp the signal. A confidently wrong answer
here charges a real customer real money.

So three independent, cheap signals are gathered:

| Signal | What it means | Weakness |
|---|---|---|
| **Bay dwell** | The vehicle stood in a bay long enough | a car can simply park there |
| **Bay activity** | Staff and equipment moved around it | a busy neighbouring bay bleeds in |
| **Appearance change** | Wet paint is darker and more specular | lighting drift, angle change |

A wash is reported when at least `min_signals` of three pass (default 2), and **bay dwell
is a hard prerequisite** — a vehicle that never dwelt in a bay cannot have been washed,
whatever the other two say.

The verdict carries its reasoning:

```
3/3 signals passed, 2 required → washed
in wash bay 312s (threshold 120s)
bay activity 0.047 (threshold 0.020)
appearance changed 0.214 (threshold 0.080)
```

That text goes to the operator's review dialog. A confirmation step a person cannot reason
about is one they will rubber-stamp.

### Why money is an integer

`Money = int`, a count of **minor units**, with the exponent carried by the currency.
USD has 100 minor units to the major, **TZS has 1**, BHD has 1000. A system that assumes
"cents" and multiplies by 100 overcharges a Tanzanian customer a hundredfold.

Parsing goes through `Decimal`, never `float`. Totals are integer sums, so they reconcile
against a till exactly. The database column is `INTEGER`, and the currency code is stored
alongside every amount.

### Why two currency fields

```
price_currency   — the currency the service prices are written in
charge_currency  — the currency the customer is billed in
```

Leave them equal, which is the normal case: a Tanzanian site sets both to `TZS` and writes
shilling prices. Set them differently only to keep one price list and bill in another
currency, and then `RateProvider` supplies the conversion.

The multiplier is applied in the price currency and the result converted **once**.
Converting first and multiplying second rounds twice and can land a shilling off.

Rates come through a protocol, so the hand-typed board rate that ships by default can be
swapped for a central-bank feed without touching pricing. `CachedRateProvider` keeps
serving the last known rate when a feed goes down, because a failed sale is worse than a
slightly stale rate.

### Why SQLite, and how it is versioned

An embedded database with no server to administer is the right answer for a single-site
business, and it will still open in ten years. The things that were wrong before are
fixed:

* **One owner.** Only `storage.py` writes SQL.
* **`PRAGMA user_version` migrations**, applied in order inside a transaction. Opening a
  database written by a *newer* build fails loudly rather than corrupting it.
* **WAL journalling**, so the API reads while the pipeline writes.
* **Thread-local connections**, because `sqlite3` connections are not shareable.
* **Indices** on the columns the dashboard filters by.
* **An append-only `events` table.** Every status, price and payment change is recorded
  with who did it and when. A billing dispute is only resolvable if the history exists.

### Why a local web interface

FastAPI plus plain HTML, CSS and JavaScript — no npm, no build step, no framework.

* It runs on the office PC and is reachable from a tablet or a phone on the same network.
* MJPEG over HTTP needs no JavaScript, no WebRTC negotiation and no codec beyond JPEG,
  and degrades to a still image on a bad connection rather than failing.
* Every button is a documented REST call, so a till or a phone app can do the same things
  later without touching the GUI.
* In five years it will still start. That is the whole argument for having no build step.

---

## The job state machine

```
              track confirmed
                     │
                     ▼
                 ┌────────┐   enters a bay zone   ┌────────────┐
                 │PENDING │ ────────────────────► │ IN_SERVICE │
                 └───┬────┘                       └─────┬──────┘
                     │                                  │
                     │        track retired (gone > max_age_s)
                     ▼                                  ▼
            ┌──────────────┐                   ┌──────────────────┐
            │  COMPLETED   │ ◄──── not washed ─┤  wash verdict    │
            │  owes 0      │                   └────────┬─────────┘
            └──────────────┘                            │ washed
                     ▲                                  ▼
                     │                        ┌────────────────────┐
                     │   operator confirms    │  AWAITING_REVIEW   │
                     └──────────────────────  │  (if confirmation  │
                                              │   is required)     │
                                              └────────────────────┘
```

`CANCELLED` is reachable from anywhere, for a false detection or a staff vehicle.

Payment is a separate axis, so a job's progress and its money are never confused:

```
NOT_APPLICABLE  →  no service was rendered; nothing is owed
UNPAID          →  a service was rendered and is outstanding
PAID            →  collected
WAIVED          →  rendered deliberately free
```

An unserved customer is `NOT_APPLICABLE`, never `UNPAID`. They are not a debtor, and they
must not appear in an outstanding-balance figure.

Once a job reaches `PAID` or `WAIVED` its price is frozen: `confirm_wash` and
`update_job` refuse any change that would re-price it. The two axes are independent for
clarity, but they are not independent in the books — moving `amount_due` under a recorded
payment makes the day's total count cash that was never taken. Correcting a settled job is
a deliberate three-step sequence (reverse the payment, re-price, re-collect), each step in
the audit trail. Plate and note edits move no money and stay open.

### When the camera stops

Tracks are aged inside `tracker.update()`, which only runs when a new frame arrives, so a
feed that dies leaves its tracks frozen rather than retiring them. `camera.stall_timeout_s`
closes that hole: after that long without a new frame the pipeline retires every track and
finalises its jobs with `reason: "camera stopped responding"`.

Those jobs are forced to `AWAITING_REVIEW` whatever the verdict, which is the one place the
state machine ignores the evidence. The reason is that the evidence is known to be
truncated — a recording that stops mid-wash yields "not washed", and completing on that
inference writes the wash off at zero without anyone seeing it. A truncated visit is a
question for a person, not an answer.

### Which answer wins

```python
@property
def was_washed(self) -> bool:
    return self.wash_detected if self.wash_confirmed is None else self.wash_confirmed
```

One property, one precedence rule: a human decision always beats the detector's guess, and
pricing keys off this and nothing else. `wash_confirmed is None` means nobody has looked
yet, which is different from a person having said no — the database stores all three
states.

---

## Performance

Measured on the reference machine (Intel i7-9750H, 12 threads, macOS 15.7).

| Stage | Cost |
|---|---|
| Inference, 640×640, 1 thread group | 33 ms |
| Inference on a 1280×720 frame, downscaled first | ~40 ms |
| Letterbox + preprocess | ~4 ms |
| Tracking, zones, state machine | < 1 ms |
| Bay activity sample (rate-limited to 2 Hz) | ~3 ms |
| JPEG encode for the stream (960 px) | ~5 ms |

At the default 6 Hz the pipeline uses roughly 25% of one core. The remaining headroom is
deliberate: a forecourt PC also runs a till.

Things that are *not* done, each a fix for a specific original defect:

* The daily summary is cached and invalidated on write, not recomputed per frame.
* Detection runs on a downscaled copy, not the full frame.
* Per-visit state is released when a job finalises, not accumulated for the process
  lifetime.
* Drawing happens per stream client, not per processed frame.

---

## Testing strategy

The suite runs with no camera, no network and no model file. Fakes live in
`tests/conftest.py`:

* `ScriptedDetector` — returns a pre-programmed detection list per call.
* `DrivingDetector` — a vehicle that drives in, parks in the bay and leaves, optionally
  dropping frames to simulate occlusion.
* `FakeGrabber` — synthetic frames, duck-typed to exactly the surface the pipeline uses,
  which documents the real coupling.

Time is injected (`tracker.update(detections, now=...)`) rather than slept through, so
ageing and retirement are deterministic.

Tests that need the real model are marked `model` and skip when it is absent; the
`network` marker exists for the same reason. `tests/test_modeldl.py` runs a local HTTP
server that serves deliberately truncated and corrupt bodies — the regression test for the
defect that broke the original system.

---

## Extension points

Each of these is a protocol with a working default, so adding an implementation touches no
existing code:

| Protocol | Default | Swap in |
|---|---|---|
| `Detector` | `OnnxYoloDetector` | a different model, a cloud detector, a tuned local build |
| `RateProvider` | `StaticRateProvider` | a central-bank feed, a POS terminal's rate |
| `PlateReader` | `NullPlateReader` | `EasyOcrPlateReader`, or a commercial ANPR service |
| `Currency` registry | 19 built-ins | anything, from `pricing.custom_currencies` |

`Pipeline.on_job_change` is a plain callback, which is how the web layer gets updates
without the pipeline knowing a web layer exists.
