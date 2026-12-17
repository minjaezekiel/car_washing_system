# Roadmap

What is done, what is deliberately not done, and what to build next. Written so that work
can be picked up later without re-deriving the reasoning.

Status as of 2026-12-17.

---

## Done

| Area | What was delivered |
|---|---|
| **Root cause** | SHA-256 + size verified model downloads, atomic replace, re-fetch on failure. Regression-tested against truncated and corrupt payloads. |
| **Detection** | YOLOv10n on ONNX Runtime, 33 ms/frame against 1730 ms. Three output layouts decoded. Non-finite output raises instead of being silently filtered. |
| **Tracking** | IoU association with confirm and retire hysteresis. One dropped frame no longer produces a duplicate invoice. |
| **Zones** | Normalised polygons with roles, tested at the vehicle's ground point. Drawable in the GUI. |
| **Wash detection** | Three-signal evidence model with a human confirmation step, and reasons recorded on every job. |
| **Billing** | Service catalogue, vehicle-class multipliers, integer minor units, no time-based charging. Prices freeze once payment is recorded, so the books cannot drift from the till. |
| **Currency** | 19 built-in currencies with correct ISO 4217 exponents, cash rounding, custom definitions, and a pluggable rate provider. |
| **Storage** | One owner, `user_version` migrations, WAL, indices, append-only audit trail, legacy importer. |
| **Camera** | USB, RTSP, HTTP and file sources. Newest-frame-wins buffer. Exponential-backoff reconnection. A stall timeout that closes out open jobs when the feed dies, instead of stranding them. |
| **GUI** | Local web interface: live view, review queue, records, CSV export, zone editor, money and camera setup, system check. |
| **Diagnosability** | `carwash doctor` and `/api/doctor` check every part that can fail silently. |
| **Tests** | 536 tests, 93% statement coverage, no camera/network/model required. |

---

## Deliberately not done

Each of these was considered and rejected for a stated reason. Revisit them when the
reason stops holding.

### Appearance-based clean/dirty classification

Rejected. Lighting, paint colour, white balance and viewing angle swamp the signal on a
forecourt camera, and a confidently wrong answer charges a real customer. The evidence
model plus a human click is more accurate and far cheaper to run.

Revisit if someone collects a few thousand labelled before/after pairs **from the actual
site**. A model trained elsewhere will not transfer.

### Automatic plate recognition by default

Rejected as a default, available as an option. Plates on a wide-angle forecourt camera are
small, angled, and frequently wet or covered in foam. `EasyOcrPlateReader` exists behind
`pip install carwash[ocr]`, but the default is to let staff type the plate — at a car wash
someone greets every car anyway, so it is both accurate and fast.

Revisit with a dedicated plate camera at bumper height, which is the only configuration
where this works reliably.

### A desktop GUI toolkit

Rejected. A local web app runs on the office PC, a tablet and a phone with one codebase,
has no toolkit to keep up with, and gives a REST API for free. Tkinter would look dated and
render video slowly; Qt is a heavy dependency with a licence to think about.

### Kalman filtering and appearance re-identification in the tracker

Rejected for now. At 6 Hz on a fixed camera watching vehicles that move slowly or not at
all, IoU association with hysteresis is sufficient, and it adds no dependencies. See the
first roadmap item below for when this changes.

### Cloud anything

Rejected. The system runs on the forecourt. No network dependency, no per-image API cost,
no customer images leaving the premises, and it keeps working when the internet does not.

---

## Next

Ordered by value for effort. Each item states the problem it solves, not just the feature.

### 1. Re-identification for heavily occluded sites — *medium effort*

**Problem.** A vehicle hidden for longer than `tracker.max_age_s` and then reappearing
becomes a second job. At a busy site where staff stand between the camera and the bay for
long stretches, raising the timeout is not enough: a genuine departure then takes too long
to register.

**Approach.** On retiring a track, keep a small appearance signature — a colour histogram
plus the box's aspect ratio — in a short-lived pool. When a new track confirms, compare it
against the pool and, on a strong match within a time window, resume the existing job
rather than opening a new one.

**Watch out for.** Two identical silver sedans. Require a time window *and* a spatial
constraint, and record the merge in the audit trail so an operator can undo it.

### 2. Authentication for the web interface — *small effort, blocks deployment*

**Problem.** The interface has no authentication. That is acceptable bound to
`127.0.0.1`; it is not acceptable the moment anyone wants it on a tablet, and it blocks
any multi-site deployment.

**Approach.** A signed-cookie session with a password set in configuration, and a
read-only role for staff who should see the queue but not alter prices or waive charges.
Keep it simple — this is one shop, not a SaaS tenant model.

### 3. Shift and staff reporting — *small effort*

**Problem.** The system knows who confirmed each wash and who took each payment, but
nothing surfaces it. The data is already in the `events` table.

**Approach.** A per-shift report: vehicles, washes, revenue, average bay time, and
confirmations by actor. Add a `GET /api/reports/shift` and a tab in the GUI.

### 4. Multiple cameras — *medium effort*

**Problem.** `Pipeline` assumes one camera. A site with an entry camera and a bay camera
cannot use both.

**Approach.** The pieces are nearly separable already: give each camera its own
`FrameGrabber`, tracker and zone map, and key jobs by `(camera, track_id)`. The hard part
is not the plumbing, it is deciding whether a vehicle seen by two cameras is one visit.
Start by treating cameras as independent sites that write to one database, and only add
cross-camera identity if a real site needs it.

### 5. A printable receipt — *small effort*

**Problem.** Staff currently read the amount off a screen.

**Approach.** An HTML receipt at `GET /api/jobs/{id}/receipt` sized for 80 mm thermal
paper, printed from the browser. No driver integration — browser print to the system
printer is enough and works with any till printer.

### 6. Packaged installers — *medium effort*

**Problem.** Installing this currently requires a terminal and a Python virtual
environment, which a forecourt owner should not have to do.

**Approach.** PyInstaller one-folder builds per platform, with the model fetched on first
run rather than bundled (it has its own licence). Ship a launcher that starts the server
and opens a browser.

**Watch out for.** OpenCV and ONNX Runtime both ship large native libraries; expect a
250–350 MB bundle and strip unused providers.

### 7. Timezone-aware day boundaries — *small effort*

**Problem.** `daily_summary` groups by UTC calendar day. For a site in UTC+3 that puts the
first three hours of local trading on the previous day's report.

**Approach.** Honour the existing `settings.timezone`: convert in the query rather than
storing local time. Storage stays UTC — that part is right and should not change.

### 8. Accounting export — *small effort*

**Problem.** CSV export is generic.

**Approach.** Add formats for whatever the business actually uses. Keep the exact integer
minor-unit column in every format; a rounded display string is not a reconcilable figure.

---

## Known limitations

Honest list. None of these is a bug; each is a consequence of a deliberate trade-off.

| Limitation | Consequence | Mitigation |
|---|---|---|
| No re-identification | A long occlusion splits one visit into two jobs | Raise `max_age_s`; roadmap item 1 |
| Wash detection is circumstantial | It cannot prove a wash happened | `require_confirmation` keeps a human in the loop |
| Motion fallback cannot classify | Every record needs review when it is active | The GUI shows a banner; install the model |
| One camera per process | A multi-angle site needs several processes | Roadmap item 4 |
| No authentication | Unsafe outside localhost or a trusted LAN | Roadmap item 2 |
| UTC day boundaries | Reports split the local trading day in non-UTC zones | Roadmap item 7 |
| Plates are manual by default | Staff type them | By design; OCR is an option |
| Model weights are AGPL-3.0 | Matters if you redistribute a modified system | The runtime is MIT; swap the weights if needed |

---

## Where things live

| Looking for | Go to |
|---|---|
| What was broken and why | [DIAGNOSIS.md](DIAGNOSIS.md) |
| How the system is built | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Running it day to day | [OPERATIONS.md](OPERATIONS.md) |
| The original code | [legacy/](../legacy/) — kept for reference, not imported |

## Working on this

```bash
pip install -e ".[dev]"
pytest -q                               # about two minutes
pytest -q -m "not model"                # skip tests needing the model file
pytest -q --cov=carwash --cov-report=term-missing
```

Before changing anything that touches money or vehicle identity, read the regression tests
first — `tests/test_modeldl.py`, `tests/test_tracking.py::TestRetireHysteresis` and
`tests/test_pricing.py::TestTheCentralRule` each pin down a specific defect from the
original, and each has a docstring saying which.
