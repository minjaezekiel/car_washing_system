# Car Wash Monitoring System

Watches a car wash forecourt through a camera, works out which vehicles were actually
washed, and charges for those — and only those.

```
        camera  ──►  detect vehicles  ──►  track each one  ──►  did it sit in
      (CCTV, USB,     (YOLOv10, 33ms)      (one car = one       the wash bay?
       or a file)                           record)             was work done?
                                                                      │
                     ┌────────────────────────────────────────────────┘
                     ▼
            staff confirm in one click  ──►  price from the service list  ──►  mark paid
                  (with the evidence)          (TZS, USD, anything)
```

Everything runs on one computer on site. No cloud service, no per-image fee, no customer
images leaving the premises, and it keeps working when the internet does not.

---

## What it does

### Watching

* **Any camera you can point at it.** A CCTV or Wi-Fi camera over RTSP, a USB or built-in
  camera, a phone running IP Webcam, or a recorded video file for demos and tuning. It
  will **find cameras on your network for you** (`carwash camera discover`) and **write
  their address** from the make, the IP and the login (`carwash camera url`) — including
  escaping the password, the detail that silently breaks hand-typed addresses.
* **Follows each vehicle** through its whole visit, so one car produces one record even
  when staff walk in front of the camera. Confirm/retire hysteresis in both directions: a
  flicker is never an arrival, and a dropped frame is never a departure.
* **Knows a bus from a motorcycle**, and prices accordingly, from the vehicle class the
  detector reported.

### Deciding and charging

* **Decides whether it was washed** from where the vehicle stood and what happened around
  it — three independent signals, two of which must agree, with bay dwell required — then
  shows a person the evidence and lets them confirm or reject in one click.
* **Charges for the service, not for the time.** A car that waits twenty minutes and is
  never touched owes nothing.
* **Bills in your currency** — Tanzanian shillings, dollars, anything — with each
  currency's correct number of decimal places, its customary cash rounding, and exact
  integer arithmetic throughout. Keep a price list in USD and bill in TZS at your own rate
  if you like.
* **Locks the price once money has changed hands.** A paid job cannot be quietly re-priced
  into a different number; the payment has to be reversed first, and that reversal is
  recorded. Takings reported yesterday still add up today.
* **Keeps a record** of every vehicle, every amount and every decision, with who made it
  and when, append-only, exportable as CSV.

### Not failing quietly

The version this replaced ran for months, showed a live video window, printed no errors
and recorded **zero cars**. Everything below exists because of that.

* **The model is verified, not assumed.** Size and SHA-256 checked before it is trusted; a
  half-finished download is deleted rather than kept, and a model that emits nonsense
  raises an error instead of finding nothing for ever.
* **No silent downgrade.** `onnx` means ONNX or an error. The motion fallback, when you
  ask for it, says in the interface that it cannot tell a car from a person.
* **A camera that freezes is an alarm, not a still life.** If the picture stops, the
  vehicles being watched are closed out and sent to *Needs review* marked *evidence
  incomplete*, rather than one car staying pinned to the forecourt all night.
* **Diagnostics that name the thing to go and check.** Tell it whether the camera is on
  Wi-Fi, a cable or USB and the system check sends you to the signal, the cable or the
  program holding the device — and warns about a camera that keeps reconnecting *before*
  it drops out overnight and leaves a shift unbilled.
* **One command to check it all.** `carwash doctor` inspects every part that can fail
  silently and says what to do about each failure.

### Running it

* **From a browser.** Live camera view, a queue of cars to confirm and collect, reports,
  and a setup screen. Nothing to learn beyond "Confirm wash" and "Mark paid".
* **On one computer on site**, on any machine from roughly 2018 onwards, using about a
  quarter of one core. No GPU.
* **Everything the interface does is a REST call**, documented at `/docs` while running,
  so a till or a phone app can do the same.


---

## Quick start

You need Python 3.11 or newer.

```bash
git clone <your-repository-url>
cd car_washing_system

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .

carwash model fetch                # downloads the 9.4 MB detection model
carwash doctor                     # checks everything is in place
carwash run --open                 # starts, and opens the interface
```

The interface appears at **http://127.0.0.1:8000**.

### Then do two things

**1. Point it at your camera.** Setup › Camera. Enter `0` for a built-in or USB camera, or
your CCTV camera's address:

```
rtsp://username:password@192.168.1.50:554/Streaming/Channels/102
```

A Wi-Fi camera and a wired one are the same thing here: both have an address like that.
If you do not know it, press **Find cameras on the network**, or build it from the make:

```bash
carwash camera discover
carwash camera url --brand hikvision --host 192.168.1.50 --username admin --password '…'
```

Bluetooth cannot carry video — it only pairs a camera, after which the picture comes over
Wi-Fi — so there is nothing to connect by Bluetooth, and saying so is more useful than
offering an option that cannot work.

**2. Draw the wash bay.** Setup › Wash bay areas. Click corners around the area where cars
are actually washed, then **Add area** and **Save areas**.

The second step is not optional. **A car is only ever counted as washed if it stays inside
a wash bay you have drawn.** Until one exists, nothing is billable, and the system check
will tell you so.

---

## Using it

### Live

The camera feed with boxes on the vehicles, and a queue beside it.

| Card | Means | You do |
|---|---|---|
| **on site** / **in wash bay** | A vehicle is being tracked right now | nothing |
| **confirm wash?** | It left, and looked washed | **Review** — check the before/after photos and the evidence, pick the service, confirm or reject |
| **unpaid** | Confirmed and priced | **Mark paid**, or **Waive** |

When you press Review you see the car as it arrived, as it left, and the system's
reasoning:

```
3/3 signals passed, 2 required → washed
in wash bay 312s (threshold 120s)
bay activity 0.047 (threshold 0.020)
appearance changed 0.214 (threshold 0.080)
```

You are the decision. The system only brings you the evidence.

### Records

Every vehicle, filterable by date, status, payment or plate. **Export CSV** for accounting.

Once a job is paid or waived its price is locked, so the day's total always matches the
till. To correct one, press **Reverse payment**, change it, then take payment again — all
three steps are recorded against the job.

### Setup

System check, prices and currency, camera, and wash bay areas.

---

## Setting your prices

Edit `data/settings.json` (created on first run):

```json
{
  "pricing": {
    "price_currency": "TZS",
    "charge_currency": "TZS",
    "default_service": "basic",
    "services": {
      "basic":   {"name": "Basic Wash",     "price": "8000",  "minutes": 15},
      "full":    {"name": "Full Wash",      "price": "20000", "minutes": 30},
      "premium": {"name": "Premium Detail", "price": "35000", "minutes": 60}
    },
    "vehicle_multipliers": {
      "car": "1.00", "van": "1.20", "truck": "1.30",
      "bus": "1.50", "motorcycle": "0.60"
    }
  }
}
```

Write prices as **strings in quotes**. A truck pays 1.3× and a motorcycle 0.6× the listed
price, automatically, from the vehicle the camera recognised.

### Currency

Nineteen currencies are built in, each with its correct number of decimal places — which
matters more than it sounds. **TZS, UGX, RWF and JPY have no minor unit at all**, so
`"8000"` is eight thousand shillings, not eighty. Tanzanian and Ugandan prices also round
to the nearest 100 by default, as they are quoted in practice.

To keep a price list in one currency and bill in another:

```json
{
  "pricing": {
    "price_currency": "USD",
    "charge_currency": "TZS",
    "exchange_rates": {"USD": "1", "TZS": "2600"}
  }
}
```

A `$25.00` wash then bills as `TSh 65,000`. Change the rate from Setup › Money. Records
already priced keep the amount and currency they were quoted at.

To use a currency that is not built in, or to change how one rounds, see
[docs/OPERATIONS.md](docs/OPERATIONS.md#money).

---

## When something looks wrong

```bash
carwash doctor
```

or open **Setup › System check**. It inspects every part that can fail quietly — the
detection model, the camera, the database, the zones, the price list — and tells you what
to do about each problem it finds.

This matters because of how the previous version of this system failed: it ran perfectly,
displayed a live video window, printed no errors, and recorded **zero cars**, for months.
The detection model file had been truncated by an interrupted download, and nothing
checked. Every model file is now verified by size and SHA-256 before it is trusted, and a
model that produces nonsense raises an error instead of quietly finding nothing.

| Symptom | Check |
|---|---|
| No vehicles detected | `carwash model verify`, then whether the system check says `onnx` or `motion` |
| One car recorded twice | Raise `tracker.max_age_s` — staff are probably blocking the view |
| Washes not detected | Read the reasons on the job; they name the failing signal and its threshold |
| Everything marked washed | Raise `wash.min_bay_seconds`, or `min_signals` to 3 |
| Camera will not connect | `carwash camera discover` to find it, then test the address in VLC or `ffprobe` |

Full troubleshooting is in [docs/OPERATIONS.md](docs/OPERATIONS.md#when-something-is-wrong).

---

## How it decides a car was washed

It does not try to tell a clean car from a dirty one. On a forecourt camera that is
unreliable — lighting, paint colour and viewing angle swamp the signal — and a confident
wrong answer charges a real customer for a service they did not get.

Instead it gathers three independent pieces of evidence:

| Signal | What it is |
|---|---|
| **Bay dwell** | The vehicle stood inside a wash bay long enough for a wash to happen |
| **Bay activity** | People and equipment moved around it while it was there |
| **Appearance change** | The car looks different leaving than arriving — wet paint is darker |

Two of the three must agree, and **bay dwell is required**: a car that never stopped in a
bay cannot have been washed, whatever else is true. Then a person confirms it.

That last step is on by default and should stay on until you have a run of real data
showing the automatic verdict matches what actually happened at your site.

---

## Command line

```
carwash run [--camera SRC] [--host H] [--port P] [--open]   start monitoring
carwash doctor                                               check everything
carwash model list | fetch | verify                          manage the model
carwash camera list | discover | makes | url                 find cameras
carwash export [--date YYYY-MM-DD] [-o FILE]                 export records
carwash config show | init | currencies                      settings
carwash import-legacy PATH                                   import old records
```

Any setting can be overridden without editing a file:

```bash
CARWASH_CAMERA_SOURCE="rtsp://cam/stream" CARWASH_SERVER_PORT=9000 carwash run
```

---

## For developers

```bash
pip install -e ".[dev]"
pytest -q                                   # 625 tests, about three minutes
pytest -q -m "not model"                    # skip tests needing the model file
pytest -q --cov=carwash --cov-report=term-missing
```

The suite runs with no camera, no network and no model file — synthetic frames and
scripted detectors throughout, with injected time so vehicle ageing is deterministic.

```
carwash/
  models.py       domain types; imports nothing but the standard library
  money.py        integer minor units, never floats
  currency.py     currency definitions and registry
  rates.py        exchange-rate providers (a protocol, with a static default)
  config.py       settings: defaults, JSON file, environment overrides
  storage.py      SQLite: schema, migrations, repository, audit trail
  pricing.py      service catalogue and the amount-due rule
  zones.py        site layout as normalised polygons
  tracking.py     IoU tracking with confirm/retire hysteresis
  wash.py         evidence gathering and the wash verdict
  modeldl.py      verified model downloads
  detection/      Detector protocol; ONNX and motion backends
  camera.py       USB, RTSP, HTTP and file sources; finding network
                  cameras and building their addresses
  plates.py       PlateReader protocol; manual by default
  render.py       drawing the operator's view
  pipeline.py     orchestration and the job state machine
  api.py          REST endpoints, MJPEG stream, static GUI
  web/            the interface: three files, no build step
tests/            625 tests, 93% coverage
docs/             diagnosis, architecture, operations, roadmap
legacy/           the original implementation, kept for reference
```

The API is documented interactively at `/docs` while the system is running. Everything the
GUI does is a REST call, so a till or a phone app can do the same.

### Documentation

| | |
|---|---|
| [docs/DIAGNOSIS.md](docs/DIAGNOSIS.md) | What was broken in the original, with measurements |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How this is built, and why each choice |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Installing, cameras, zones, money, troubleshooting |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What is done, what is deliberately not, what is next |

---

## Known limitations

Stated plainly, because knowing them is part of using the system well.

* **A long occlusion splits one visit into two records.** There is no re-identification
  yet; a vehicle hidden for longer than `tracker.max_age_s` and reappearing counts again.
* **Wash detection is circumstantial.** It cannot prove a wash happened, which is exactly
  why a person confirms it.
* **Plates are typed by staff** unless you install the optional OCR extra. Plate reading
  from a wide-angle forecourt camera is unreliable, and a wrong plate on an invoice is
  worse than a blank one.
* **No authentication.** Safe bound to `127.0.0.1`, as it is by default. Do not expose it
  to a network without putting authentication in front of it.
* **Reports use UTC days.** In a non-UTC timezone this splits the local trading day.
* **One camera per process.**

Each is tracked in [docs/ROADMAP.md](docs/ROADMAP.md#known-limitations) with what it would
take to fix.

---

## Requirements

* Python 3.11+
* Any machine from roughly 2018 onwards. The reference setup is an Intel i7-9750H, where
  detection takes 33 ms per frame and the system uses about a quarter of one core.
* No GPU needed.

## Licence

The code is MIT. The bundled detection model's weights are **AGPL-3.0** (Ultralytics) —
fine to run as-is, but check it against your situation if you redistribute a modified
system. ONNX Runtime itself is MIT. `carwash model list` prints the licence of each model.
