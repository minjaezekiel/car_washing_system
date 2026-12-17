# Diagnosis — why the original system did not work

Audit date: 2026-12-17. Audited commit: `19b07fd` ("functional system for car wash,
requires modification on the sensor"). Machine: macOS 15.7.9, Intel i7-9750H (12 threads).

Every item marked **[confirmed]** was reproduced on this machine, not inferred from reading.
The original files are preserved under [legacy/](../legacy/) for reference.

---

## 1. Root cause: the detector never detected anything

### 1.1 The YOLOv3 weights file is truncated **[confirmed]**

```
models/yolov3.weights   100,261,888 bytes
expected                248,007,048 bytes   (~40% of the file)
```

`cv2.dnn.readNet()` loads this file **without raising**. The network then produces
garbage:

```
layer 1  max class score 0.25   max objectness 0.50
layer 2  max class score 0.00   max objectness nan
layer 3  max class score 0.00   max objectness nan
```

Two of the three YOLO output heads return `NaN`. `NaN > 0.5` is `False` in IEEE-754, so
every detection was silently discarded. The system ran, printed no errors, showed a live
window, and recorded zero cars. This is the single reason it "did not work as it should".

### 1.2 Why the file was truncated — the real defect

`legacy/config.py:_download_model_files` fetched a 248 MB file like this:

```python
if not os.path.exists(file_path):
    urllib.request.urlretrieve(url, file_path)   # writes straight to the final path
```

Three compounding faults:

| Fault | Consequence |
|---|---|
| No size or checksum verification | A partial file is accepted as valid |
| Writes directly to the destination path, not to a temp file | An interrupted download leaves a corrupt file at the real path |
| The guard is `os.path.exists()` | The corrupt file now "exists", so it is **never retried** — the failure is permanent and silent |

`pjreddie.com` is frequently slow or unreachable, so a truncated download was the likely
outcome rather than an unlucky one. The exception handler only printed a message and moved
on, leaving the partial file in place.

**Fix:** [`carwash/modeldl.py`](../carwash/modeldl.py) downloads to a `.part` file, verifies
byte length *and* SHA-256, and only then `os.replace()`s into position (atomic on POSIX).
A file that fails verification is deleted and re-fetched instead of being trusted. Regression
tests in [`tests/test_modeldl.py`](../tests/test_modeldl.py) serve a deliberately truncated
body and a body with a wrong hash, and assert both are rejected with no corrupt file left behind.

### 1.3 YOLOv3 on CPU could never have kept up anyway **[confirmed]**

A single 416×416 forward pass costs **1.73 s** on this CPU. The capture loop targeted 30 FPS.
Even with intact weights the system would have been ~50× too slow, and `DETECTION_INTERVAL = 30`
(detect on 1 frame in 30) would not have closed that gap.

Measured replacement, same machine, 640×640:

| Model | Backend | Latency | Model size | Licence |
|---|---|---|---|---|
| YOLOv3 | OpenCV DNN | 1730 ms | 248 MB | — |
| YOLOv10n | ONNX Runtime | **33 ms** | **9.4 MB** | MIT (runtime) |

**52× faster, 26× smaller.** YOLOv10 is also NMS-free — it emits
`[x1, y1, x2, y2, score, class_id]` sorted by score, so the whole non-maximum-suppression
step disappears from the hot path. Verified end-to-end on a real photo: bus @ 0.94 and four
people, with correct boxes.

### 1.4 The Haar fallback could never load **[confirmed]**

```python
cascade_path = cv2.data.haarcascades + 'haarcascade_car.xml'
```

OpenCV has never shipped `haarcascade_car.xml`. `glob(cv2.data.haarcascades + '*car*')`
returns `[]`. So the `"haar"` branch was dead code, and any YOLO failure fell through to
`"motion"`.

### 1.5 Motion detection is the wrong tool for this job

Frame differencing cannot work for a car wash:

- **A parked car is invisible to it.** A car being washed is stationary, so it produces no
  frame difference and ceases to exist as far as the system is concerned.
- **Everything else is a car.** Staff, hoses, foam, shadows, and sunlight changes all exceed
  `MIN_CAR_AREA = 5000` and were recorded as vehicles.
- Frames were differenced 30 apart (~1.7 s), so the "motion" signal was enormous and smeared.

This is almost certainly what the commit message meant by "requires modification on the sensor".

---

## 2. Billing was incorrect by design

The brief is: *record car details and check whether the car is washed or not — if the car
receives a service it should pay a certain amount, or not.*

The implementation charged **purely for time in frame**:

```python
charge = base_charge + (duration - 5) * minute_rate      # $10 + $2.50/min
```

Nothing anywhere in the codebase models a *service*. Consequences:

- A customer who parks for 20 minutes and is **never washed** is billed **$47.50**.
- A fast, expensive premium job (8 min) is billed **$17.50**, less than a slow basic one.
- There is no notion of paid/unpaid, no refunds, no audit trail, no way to correct a mistake.

### 2.1 Duplicate billing from a single dropped frame **[confirmed by inspection]**

`process_frame` built `car_positions` from cars matched *in the current frame only*, then
immediately checked every session not in that list for checkout. A detector that missed a
car for one cycle — routine, especially under occlusion by staff — would:

1. fail to match the existing session,
2. create a **new** session and a **new** database row with a **new** entry time,
3. and, once the timeout elapsed, close the old session and bill it too.

One car, two invoices. There was no hysteresis anywhere: a single frame could both create
and destroy a billable record.

### 2.2 Money held as floating point

`charge_amount` was a `float` in SQLite and Python. `0.1 + 0.2 != 0.3`; totals drift over
thousands of transactions and cannot be reconciled against a till.

**Fix:** money is stored and summed as integer **minor units (cents)** throughout
([`carwash/money.py`](../carwash/money.py)), parsed from decimal strings via `Decimal`, and
formatted only at the display boundary. Exact by construction.

### 2.3 Identity matching was resolution-dependent and merged cars

```python
if abs(center_x - session_center_x) < 100 and abs(center_y - session_center_y) < 100:
```

A fixed 100-pixel gate on box centres: too loose at 1280×720 (two adjacent cars in a queue
merge into one session — the `break` takes the first match found, in dict order), and
meaningless if the camera resolution changes. Box *centres* also drift badly under
perspective as a vehicle approaches.

**Fix:** IoU-based tracking with confirm/retire hysteresis
([`carwash/tracking.py`](../carwash/tracking.py)), and zone tests against the box's
**bottom-centre** (the ground contact point), which is stable under perspective.

---

## 3. Structural defects

### 3.1 Three of the four modules were dead code **[confirmed]**

`car_wash_monitor.py` imports only `cv2`, `numpy`, and `sqlite3`. It **never imports
`config.py`**, and hardcodes its own copies of every setting:

```python
# config.py                        # car_wash_monitor.py
CONFIDENCE_THRESHOLD = 0.5         self.min_car_area = 5000
MIN_CAR_AREA = 5000                self.parking_timeout = 10
BASE_CHARGE = 10.00                self.base_charge = 10.00
```

Editing `config.py` changed nothing. `models.py` and `database.py` were never imported by
anything either.

### 3.2 `models.py` and `database.py` cannot even be imported **[confirmed]**

Both `import sqlalchemy`. SQLAlchemy is **not installed** and **not in `requirements.txt`**:

```
installed: numpy, opencv-python, pandas, pillow, python-dateutil, six
```

They would also fail on SQLAlchemy 2.x regardless, because
`from sqlalchemy.ext.declarative import declarative_base` moved to `sqlalchemy.orm`.

### 3.3 Two incompatible schemas over one database file **[confirmed]**

`data/car_wash.db` was created by SQLAlchemy with `entry_time DATETIME`:

```sql
CREATE TABLE car_records (id INTEGER NOT NULL, ..., entry_time DATETIME NOT NULL, ...)
```

while `car_wash_monitor.py` would create `entry_time TEXT NOT NULL` with
`id INTEGER PRIMARY KEY AUTOINCREMENT`. `CREATE TABLE IF NOT EXISTS` means whichever ran
first wins and the other silently operates on a shape it does not expect. There was no
schema version and no migration path.

### 3.4 Importing `config.py` triggers a 248 MB download

`config = Config()` at module scope → `__post_init__` → `_download_model_files()`. Merely
importing the config module performs blocking network I/O. Any test, any CLI `--help`, any
editor autocomplete would hang. This is very likely *why* nothing imports it.

### 3.5 Timestamps are naive local-time strings

`datetime.now()` with no timezone, formatted to `'%Y-%m-%d %H:%M:%S'` and parsed back.
Durations are computed from the *re-parsed strings*, so they quantise to whole seconds, and
an hour of billing is corrupted twice a year at daylight-saving boundaries. Clocks that step
backwards produce negative durations and negative charges.

**Fix:** all timestamps are timezone-aware UTC, stored as ISO-8601 with offset; local time is
a display concern only.

### 3.6 `timedelta.seconds` instead of `.total_seconds()`

```python
time_since_last_seen = (current_time - session['last_seen']).seconds
```

`.seconds` is the *intra-day remainder*, not the total. It discards whole days, and for a
negative timedelta (clock step, NTP correction) returns a number near 86400 — instantly
checking out every car on site.

### 3.7 The virtual environment is broken **[confirmed]**

`env/` was created at `/Users/kodeuni/Desktop/projects/car_washing_system` and the project has
since moved to `.../2025-2026/car_washing_system`. venvs are not relocatable:

```
$ env/bin/pip --version
bad interpreter: /Users/kodeuni/Desktop/projects/car_washing_system/env/bin/python3.13:
no such file or directory
```

Replaced with a fresh `.venv/`. The stale `env/` directory is safe for you to delete.

### 3.8 A 100 MB corrupt binary is committed to git

`models/yolov3.weights` is in the repository history. It inflates every clone, and because it
is the *truncated* copy, cloning the repo reproduces the bug. Model weights are build
artefacts: they belong in a verified-download step, not in version control.

---

## 4. Performance defects

### 4.1 A database query per rendered frame **[confirmed by inspection]**

`draw_detections()` — called on every displayed frame — calls `get_daily_summary()`, which
opens a new SQLite connection, runs a three-way aggregate over `car_records`, and closes it.
At 30 FPS that is **30 connections and 30 full-table aggregates per second**, purely to draw
one line of text.

**Fix:** the summary is cached in the pipeline and recomputed only when a write marks it dirty.

### 4.2 The capture thread busy-waits

```python
while self.is_running:
    ret, frame = self.camera.read()
    if not self.frame_queue.full():
        self.frame_queue.put(frame)
```

With `maxsize=1` and a consumer taking 1.7 s per detection, the queue is full essentially
always, so this loop spins at full speed reading and discarding frames, pinning a core.
It also *blocks the newest frame* rather than the oldest: the consumer gets whatever stale
frame happened to win the race.

**Fix:** a single-slot latest-frame buffer under a lock — a new frame always overwrites the
old, so the consumer is always handed the freshest frame, and the producer is paced by the
camera itself.

### 4.3 Detection ran at full frame resolution

1280×720 frames went straight into the network. Detecting on a 640-wide copy and scaling the
boxes back is ~4× less pixel work for no practical loss at car-wash distances.

### 4.4 Sessions were never freed

`self.parking_sessions` only ever grew — exited cars stayed in the dict for the life of the
process, and `draw_detections()` and `display_stats()` iterated *all* of them on every frame.
An unbounded leak in both memory and per-frame CPU.

### 4.5 Overlays appeared on 1 frame in 30

Detections were drawn only on frames that ran detection, so the operator saw 29 bare frames
then one with boxes — a flicker, and it looked broken.

**Fix:** cache the latest detections and draw them on every frame.

---

## 5. Missing functionality

| Required by the brief | Status in `19b07fd` |
|---|---|
| Scan for new cars via CCTV | Webcam index only — no RTSP/ONVIF, no video-file input |
| Record car details | `plate_number` is declared and **always `NULL`**; no OCR, no vehicle class |
| Check whether the car is washed | **Not implemented at all** — no concept of a service |
| Charge if a service was received | Charges by dwell time regardless of service |
| Usable by a non-technical operator | A raw OpenCV window; `q`/`s`/`d` keystrokes; `print()` to a terminal |

Also absent: any test (zero test files), any logging framework (`print` only), any health
check, and `warnings.filterwarnings('ignore')` at the top of the main module suppressing
diagnostics globally.

---

## 6. Defects found in the replacement during live verification

Both were found by running the finished system against real footage rather than by
reading it, which is why they are recorded here alongside the original's defects.

### 6.1 A stopped camera stranded a vehicle for ever **[confirmed]**

Tracks are only aged inside `tracker.update()`, which runs when a new frame arrives. When
the feed stopped, the processing loop took its "no new frame" branch and `continue`d
indefinitely, so a vehicle being tracked at that moment was never retired and its job was
never finalised, reviewed or billed. Observed directly: a demo clip reached its end while
a vehicle was in the bay, and the job stayed `in_service` with the vehicle reported "on
site" until the process was killed six minutes later.

This is the common site failure, not an edge case — an RTSP camera drops on a network
blip, a PSU faults, a recorder reboots overnight. The loss is silent: no error, no alert,
a job that quietly never bills.

**Fix.** `camera.stall_timeout_s` (default 20 s, `0` disables). When no new frame has
arrived for that long, the pipeline retires its tracks and finalises their jobs, recording
`reason: "camera stopped responding"`. Because the evidence is truncated, those jobs are
forced to `awaiting_review` regardless of the wash verdict — inferring "not washed" from
a recording that stops mid-wash writes the wash off at zero, which is the same silent
revenue loss in a different disguise. `/api/health` reports `ok: false` while stalled,
`/api/doctor` adds a `camera:frames` check, and the dashboard shows "no picture" with an
explanation. Tests: `tests/test_pipeline.py::TestCameraStall`.

### 6.2 Re-pricing a settled job overstated the day's takings **[confirmed]**

`confirm_wash` and `update_job` re-priced unconditionally. Changing the service on a job
already marked `paid` moved `amount_due` while `payment_status` stayed `paid`, so the
summary counted cash that was never collected. Reproduced over HTTP: a job paid at
TSh 30,000 was upgraded to `premium`, after which the day reported **billed TSh 52,500,
collected TSh 52,500, outstanding TSh 0** — overstating the till by TSh 22,500 and hiding
the balance the customer still owed.

**Fix.** A price-bearing change to a `paid` or `waived` job raises `PricingError` (HTTP
400) naming the next step. Settling up is a deliberate two-step — reverse the payment,
correct the price, take the new amount — each written to the audit trail. Plate and note
corrections move no money and stay allowed. The Records tab gained a **Reverse payment**
action so the route out exists in the interface, not just the API. Tests:
`tests/test_pipeline.py::TestSettledJobsCannotBeRepriced`,
`tests/test_api.py::TestSettledJobsOverHttp`.

---

## 7. Summary of fixes

| # | Defect | Fix | Where |
|---|---|---|---|
| 1.1–1.2 | Truncated weights accepted silently | SHA-256 + size verification, atomic replace, re-fetch on failure | `carwash/modeldl.py` |
| 1.3 | 1.73 s/frame | YOLOv10n on ONNX Runtime, 33 ms/frame | `carwash/detection/onnx_yolo.py` |
| 1.4–1.5 | Dead Haar branch, motion-only fallback | Explicit detector registry; MOG2 fallback that warns loudly | `carwash/detection/` |
| 2 | Time-based billing | Service catalogue + zone/evidence wash detection + staff confirmation | `carwash/pricing.py`, `carwash/wash.py` |
| 2.1 | Duplicate billing on a dropped frame | IoU tracking with confirm/retire hysteresis | `carwash/tracking.py` |
| 2.2 | Float money | Integer cents end to end | `carwash/money.py` |
| 2.3 | 100 px centre matching | IoU + normalised zones on bottom-centre | `carwash/tracking.py`, `carwash/zones.py` |
| 3.1–3.4 | Dead modules, unimportable deps, dual schema | One package, one schema with `user_version` migrations, no SQLAlchemy/pandas | `carwash/storage.py` |
| 3.5–3.6 | Naive local timestamps, `.seconds` | UTC-aware throughout, `total_seconds()` | `carwash/models.py` |
| 4.1 | Query per frame | Cached summary with dirty flag | `carwash/pipeline.py` |
| 4.2 | Busy-wait capture | Latest-frame slot under a lock | `carwash/camera.py` |
| 4.3–4.5 | Full-res detection, leaks, flicker | Downscaled detection, bounded state, cached overlays | `carwash/pipeline.py` |
| 5 | No CCTV, no plates, no wash check, no GUI | RTSP/file sources, pluggable plate reader, wash evaluator, web GUI | `carwash/camera.py`, `carwash/api.py`, `carwash/web/` |
| 6.1 | A stopped camera stranded a vehicle for ever | Stall timeout that finalises open jobs and forces review | `carwash/pipeline.py` |
| 6.2 | Re-pricing a paid job overstated takings | Price-bearing edits refused once settled; explicit reverse-payment step | `carwash/pipeline.py`, `carwash/web/app.js` |

Design rationale for the replacement is in [ARCHITECTURE.md](ARCHITECTURE.md); planned
follow-on work is in [ROADMAP.md](ROADMAP.md); day-to-day running is in
[OPERATIONS.md](OPERATIONS.md).
