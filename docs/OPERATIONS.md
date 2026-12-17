# Operations

Running the system day to day: installing it, pointing it at a camera, setting it up for
a site, and working out what is wrong when something is.

---

## Install

```bash
cd car_washing_system
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
carwash model fetch                # ~9.4 MB, SHA-256 verified
carwash doctor                     # confirm everything is in place
carwash run --open
```

`carwash doctor` before `carwash run` is worth the ten seconds. It is the whole answer to
the failure mode that made the original system useless: everything appeared to work and
nothing was detected.

### Upgrading an existing installation

```bash
git pull
pip install -e .
carwash doctor          # migrations run automatically when the database is opened
```

Database migrations are applied in order inside a transaction on first open. Opening a
database written by a *newer* build is refused rather than risked.

### Importing the old records

```bash
carwash import-legacy data/car_wash.db
```

Old charges were time-based, so they are imported as unreviewed history: the amount is
preserved, `wash_confirmed` is left unset, and each row carries a note saying where it
came from. They will not silently contaminate your revenue figures as if they had been
verified.

---

## Connecting a camera

Set the source in **Setup › Camera**, or on the command line:

| Camera | Source value |
|---|---|
| Built-in or first USB camera | `0` |
| Second camera | `1`, `2`, … |
| CCTV over RTSP | `rtsp://user:password@192.168.1.50:554/Streaming/Channels/101` |
| MJPEG over HTTP | `http://192.168.1.50/video.mjpg` |
| A recorded clip (demos, tuning, tests) | `/path/to/clip.mp4` |

```bash
carwash run --camera "rtsp://admin:secret@192.168.1.50:554/Streaming/Channels/101"
```

### Wi-Fi, wired, USB — and not Bluetooth

A **Wi-Fi camera and a wired CCTV camera are the same thing here.** Both join the network
and serve video at an address; by the time a frame arrives, nothing can tell which one
travelled over a radio. So there is no Wi-Fi mode to switch on — there is an address to
find, and the system helps with that.

**Bluetooth cannot carry a camera feed.** It has no live-video profile in current use and
nowhere near the bandwidth. Where a camera offers Bluetooth — an action camera, a doorbell
during setup — it is used to pair and configure the device, after which the video comes
over Wi-Fi. A `bluetooth://` source is refused with that explanation rather than failing
later as a mysterious "could not open camera".

A spare Android phone on a charger, running the IP Webcam app, is a genuinely usable Wi-Fi
camera for a small forecourt: `http://phone-ip:8080/video`.

### Finding the address

```bash
carwash camera discover     # asks every camera on the network to answer (ONVIF)
carwash camera makes        # the address recipe for each common make
carwash camera url --brand hikvision --host 192.168.1.50 \
                   --username admin --password 'yourpassword'
carwash camera list         # what is configured, and what is plugged into this machine
```

The same two tools are in **Setup › Camera**: *Find cameras on the network*, and a box
that writes the address from the make, the IP address and the login — which also
percent-escapes the password, a detail that silently breaks hand-written addresses.

Recipes cover Hikvision/HiLook, Dahua/Amcrest/Lorex, Reolink, TP-Link Tapo, Axis, Foscam,
Uniview, generic ONVIF, generic RTSP, MJPEG, and the IP Webcam and DroidCam phone apps:

| Make | Typical path |
|---|---|
| Hikvision | `rtsp://user:pass@ip:554/Streaming/Channels/101` |
| Dahua | `rtsp://user:pass@ip:554/cam/realmonitor?channel=1&subtype=0` |
| Axis | `rtsp://user:pass@ip/axis-media/media.amp` |
| Reolink | `rtsp://user:pass@ip:554/h264Preview_01_main` |
| TP-Link Tapo | `rtsp://user:pass@ip:554/stream1` |
| ONVIF generic | `rtsp://user:pass@ip:554/onvif1` |

Discovery finding nothing is a normal result, not a fault: a camera will not answer if it
is on another subnet, on a guest network that blocks multicast, or does not speak ONVIF.
Its IP address is in your router's device list or its own phone app. Note also that a
camera's ONVIF address is not its video address — discovery reports the usual default,
which is a guess; the manual has the real one.

Test an address outside the system first — if VLC cannot open it, neither can this:

```bash
ffprobe "rtsp://user:pass@ip:554/path"
```

### Recording how the camera is attached

```json
{"camera": {"source": "rtsp://admin:secret@192.168.1.50:554/stream1",
            "connection": "wifi"}}
```

`connection` is optional (`auto`, `usb`, `wifi`, `ethernet`, `file`) and changes no
behaviour. What it changes is the advice: when the camera drops, the system check tells
you to look at the Wi-Fi signal or at the cable instead of guessing, and a camera that has
reconnected three times is flagged as a marginal link — the warning sign for a feed that
fails overnight and leaves a shift unbilled. A `connection` that contradicts its source,
such as `wifi` with a USB index, is refused on load, because that is almost always a
half-edited settings file.

### Notes that matter in practice

* **Use the sub-stream.** Many cameras serve a 4K main stream and a 704×576 sub-stream.
  Detection runs at 640 px anyway, so the sub-stream costs far less bandwidth and CPU for
  no loss. On Hikvision that is usually channel `102` rather than `101`.
* **TCP is requested automatically.** UDP is FFmpeg's default and loses packets under
  load, producing torn frames that a detector reads as motion.
* **A password with `@` or `:` in it must be percent-encoded** in the URL (`@` → `%40`).
* **Reconnection is automatic**, with exponential backoff from 2 s to 30 s. An unplugged
  camera does not stop the process; the GUI shows the camera as disconnected.

---

## Setting up a site

### 1. Draw the wash bay

**Setup › Wash bay areas.** Click corners around the bay on the still image, name it, pick
**Wash bay**, then **Add area** and **Save areas**.

This is the single most important step. **A vehicle is only ever counted as washed if it
dwells inside a wash bay zone.** With no bay defined, nothing is ever billable — the
system check reports this as a failure.

Area roles:

| Role | Use it for |
|---|---|
| **Wash bay** | Where vehicles are actually washed. Required. |
| **Entry lane** | Arrival area. Optional; useful for reporting. |
| **Exit lane** | Departure area. Optional. |
| **Ignore this area** | A public road, a neighbour's forecourt, a busy pavement in the corner of the frame. Detections here are discarded before they can become jobs. |

Draw the bay **generously around the ground the vehicle stands on**, not tightly around a
parked car. Membership is tested at the vehicle's wheels.

Coordinates are stored as fractions of the frame, so a layout survives a camera swap or a
resolution change.

### 2. Set the price list

Edit `data/settings.json`, or the defaults in `carwash/config.py` for a fresh install:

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

Prices are **decimal strings**, parsed exactly. Never write them as JSON numbers.

### 3. Tune the wash thresholds

Defaults suit a site where a wash takes a few minutes:

```json
{
  "wash": {
    "min_bay_seconds": 120,
    "min_activity_score": 0.02,
    "min_appearance_delta": 0.08,
    "min_signals": 2,
    "require_confirmation": true
  }
}
```

Run for a day with `require_confirmation: true`, then look at the recorded reasons on real
jobs and adjust. Each job stores exactly why it was judged as it was, which is what makes
tuning possible rather than guesswork.

**Leave `require_confirmation` on** unless you have a run of data showing the automatic
verdict matches reality at your site. A false positive bills a customer who was not served.

---

## Money

### Charging in a single currency

The normal case. Set both currency fields the same and write prices in that currency:

```json
{"pricing": {"price_currency": "TZS", "charge_currency": "TZS"}}
```

TZS, UGX, RWF and JPY have **no minor unit** — `"price": "25000"` is twenty-five thousand
shillings, stored as `25000`. TZS and UGX also round to the nearest 100 by default, since
that is how prices are quoted in practice.

### Keeping one price list, billing in another currency

```json
{
  "pricing": {
    "price_currency": "USD",
    "charge_currency": "TZS",
    "rate_base": "USD",
    "exchange_rates": {"USD": "1", "TZS": "2600"}
  }
}
```

A `$25.00` full wash bills as `TSh 65,000`. Change the rate from **Setup › Money** or
`PUT /api/rates`; it takes effect on the next quote.

**Jobs already priced keep the currency and amount they were priced in.** Repricing
history at a new rate would rewrite what customers were actually quoted.

### Adding a currency this build does not know

```json
{
  "pricing": {
    "price_currency": "XCW",
    "charge_currency": "XCW",
    "custom_currencies": {
      "XCW": {"name": "Wash Token", "symbol": "◆",
              "exponent": 0, "cash_rounding": 5}
    }
  }
}
```

The same block patches a built-in currency — to change only how TZS rounds, give
`{"TZS": {"cash_rounding": 500}}` and everything else about TZS is preserved.

### Changing how an existing currency rounds

`cash_rounding` is in minor units: `100` for TZS means the nearest 100 shillings, `500`
means the nearest 500. Use `1` to disable it.

### Correcting a price after payment has been taken

Once a job is marked **paid** or **waived**, its price is frozen: changing the service or
vehicle class is refused with *"already marked paid"*. This is on purpose. If the amount
moved while the payment stayed recorded, the day's total would count money that was never
collected and show nothing outstanding — the books would quietly stop matching the till.

To settle up, do it in three recorded steps:

1. **Records** → find the job → **Reverse payment**. It goes back to *unpaid*.
2. Correct the service, vehicle class or wash decision.
3. Take the new amount and mark it paid.

Every step is written to the job's history with who did it, so the correction is
auditable rather than invisible. Plate numbers and notes are not price-bearing and can be
fixed at any time.

---

## Daily use

The operator sees three tabs.

### Live

The camera with boxes drawn on it, and a queue down the right-hand side:

* **On site / in wash bay** — vehicles currently being tracked, with dwell times.
* **Confirm wash?** — a vehicle that left and looked washed. **Review** opens the arrival
  and departure snapshots, the evidence, and the plate field. One click confirms or
  rejects.
* **Unpaid** — confirmed and priced, waiting to be collected. **Mark paid** or **Waive**.

A banner appears for anything that needs attention: no camera, no wash bay defined, or
motion-only detection.

### Records

Every job, filterable by date, status, payment and plate. **Export CSV** for accounting —
the export carries the amount both as a display string and as an exact integer in minor
units, so a spreadsheet cannot round it.

### Setup

System check, money, camera and wash bay areas.

---

## When something is wrong

Start here, always:

```bash
carwash doctor
```

or open **Setup › System check**. It checks every part that can fail silently, and says
what to do about each one.

### Nothing is detected

1. **Check the model.** `carwash model verify`. A truncated or corrupt model loads without
   complaint and then detects nothing — the exact defect that broke the original system.
   `carwash model fetch` replaces it with a verified copy.
2. **Check the detector in use.** If the system check says `motion`, the real detector
   failed to load and you are running the fallback, which cannot tell a car from a person.
3. **Check the camera is actually delivering frames.** The Live tab shows captured fps.
4. **Check the vehicle is large enough in frame.** `detector.min_area_fraction` defaults to
   0.4% of the frame; a car parked far from the camera may fall below it.
5. **Lower the confidence threshold** to 0.25 and see whether detections appear.

### Vehicles are counted twice

A vehicle hidden for longer than `tracker.max_age_s` (default 6 s) and then reappearing
becomes a new job. Raise it:

```json
{"tracker": {"max_age_s": 12.0}}
```

The cost is that a genuine departure takes that much longer to register. If staff
regularly stand between the camera and the bay for long periods, move the camera before
raising this past about 15 s.

### Washes are not detected

Look at the reasons stored on the job — they name the failing signal and its threshold.

| Reason | Meaning | Fix |
|---|---|---|
| `only 45s in wash bay (needs 120s)` | Dwell too short, or the bay polygon is too small | Lower `min_bay_seconds`, or redraw the bay |
| `no bay activity measured` | The background model never warmed up, or the bay polygon is degenerate | Check the bay covers real ground area |
| `little bay activity 0.004` | Staff movement is below threshold | Lower `min_activity_score` to about 0.01 |
| `appearance barely changed` | Normal for a dark car, or a light wash | Leave it; two of three signals is enough |

### Everything is flagged as washed

Raise `min_bay_seconds`, or `min_signals` to 3. Check that a busy neighbouring bay is not
inside the polygon.

### The camera will not connect

```bash
ffprobe "rtsp://user:pass@ip:554/path"     # does anything else see it?
```

* Password special characters percent-encoded? `carwash camera url` does this for you.
* Camera reachable — `ping` the IP? Or `carwash camera discover` to see what answers.
* Some cameras cap concurrent RTSP clients; close the camera's own web viewer.
* Try the sub-stream path instead of the main stream.
* A USB camera can only be opened by one program at a time — close anything else using it.

### The Wi-Fi camera keeps dropping out

The system check reports `camera:link` once the camera has reconnected three times since
starting. The feed is working, so this is not a failure — it is the warning sign for a
feed that goes down at 2 a.m. and leaves a whole shift unbilled.

The fixes are physical: move the camera or the access point, add an access point, pick
2.4 GHz for range or 5 GHz for bandwidth, or run a cable to the forecourt. Nothing in the
software can rescue a marginal signal; it can only reconnect, which it already does.

Set `camera.connection` to `wifi` or `ethernet` so the advice points at the right thing.

### The picture has stopped ("no picture")

The camera is still connected but has stopped sending frames — a network blip, a camera
reboot, or a recorder that dropped the stream. The badge reads **no picture**, the Live
tab explains it, and `carwash doctor` reports a failing `camera:frames` check.

Any vehicle that was being watched when the picture stopped is closed and sent to **Needs
review**, marked *evidence incomplete — needs a human decision*. That is deliberate: the
recording stops mid-visit, so the system cannot honestly say whether the car was washed.
Decide those from what the staff remember and the entry snapshot.

Then check the camera's power and network and press **Start** again. If a feed is
legitimately intermittent and you would rather the system waited, raise
`camera.stall_timeout_s` in the settings file, or set it to `0` to switch the check off —
at the cost of jobs hanging open while the feed is down.

### The interface will not load

* Is `carwash run` still in the terminal, or did it exit with an error?
* Port already in use: `carwash run --port 8080`.
* From another device, bind to the network: `carwash run --host 0.0.0.0`, then browse to
  the PC's LAN address. **Only on a trusted network** — see Security below.

---

## Maintenance

### Snapshots

Two JPEG crops per visit, under `data/snapshots/YYYY-MM-DD/`. At a hundred vehicles a day
that is roughly 1–2 GB a year.

```bash
curl -X POST http://127.0.0.1:8000/api/control/prune
```

or from the GUI. Retention is `snapshot_retention_days`, default 30; `0` disables pruning.

### Backups

Back up the whole `data/` directory. With WAL journalling, copy it while the system is
stopped, or use SQLite's own backup:

```bash
sqlite3 data/carwash.db ".backup 'backup/carwash-$(date +%F).db'"
```

Back up `data/settings.json` and `data/zones.json` too. Redrawing a zone layout from
memory is tedious.

### Logs

```bash
carwash --log-level DEBUG run
```

`INFO` records every arrival, departure, verdict and amount. `DEBUG` adds per-frame
detail and is noisy.

---

## Security

**The interface has no authentication.** It is designed for `127.0.0.1` on an office PC,
which is the default bind address.

Before putting it on a network:

* Keep it on the shop's own LAN. Do not forward the port to the internet.
* If staff need it on a tablet, bind to `0.0.0.0` on a network only staff can reach, and
  put a reverse proxy with authentication in front of it.
* RTSP credentials sit in `data/settings.json` in plain text. Restrict the file:
  `chmod 600 data/settings.json`.
* The snapshot endpoint refuses any path outside the data directory, but the records
  themselves — plates, times, amounts — are customer data. Treat the machine accordingly.

Authentication is on the [roadmap](ROADMAP.md) and should be added before any
multi-site deployment.

---

## Command reference

```
carwash run [--camera SRC] [--host H] [--port P] [--open]
carwash doctor
carwash model list | fetch | verify [NAME]
carwash export [--date YYYY-MM-DD] [-o FILE]
carwash config show | init | currencies
carwash import-legacy PATH
carwash --version
```

Global: `-c/--config PATH`, `--log-level LEVEL`.

### Environment overrides

Any setting can be overridden without editing a file:

```bash
CARWASH_CAMERA_SOURCE="rtsp://cam/stream" \
CARWASH_SERVER_PORT=9000 \
CARWASH_PRICING_CHARGE_CURRENCY=TZS \
carwash run
```

The pattern is `CARWASH_<SECTION>_<FIELD>`, or `CARWASH_<FIELD>` for top-level settings.

---

## API

The GUI uses nothing the API does not expose. Interactive documentation is at
`http://127.0.0.1:8000/docs` while the system is running.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | Live state: camera, detector, vehicles, totals |
| GET | `/api/doctor` | Health of every subsystem, with remedies |
| GET | `/api/stream.mjpg` | Live annotated MJPEG stream |
| GET | `/api/snapshot.jpg` | One annotated still |
| GET | `/api/jobs` | List records (`day`, `status`, `payment`, `plate`) |
| GET | `/api/jobs/{id}` | One record plus its audit trail |
| POST | `/api/jobs/{id}/confirm` | Confirm or reject a wash, and price it |
| POST | `/api/jobs/{id}/payment` | Record payment, non-payment or a waiver |
| PATCH | `/api/jobs/{id}` | Correct plate, vehicle class, service or notes |
| POST | `/api/jobs/{id}/cancel` | Discard a record |
| GET | `/api/summary` | One day's figures |
| GET | `/api/revenue` | Per-day totals for a chart |
| GET | `/api/export.csv` | CSV export |
| GET | `/api/services` | Price list, priced for a vehicle class |
| GET/PUT | `/api/currencies`, `/api/currency` | Available and active billing currency |
| PUT | `/api/rates` | Update exchange rates |
| GET/PUT | `/api/zones` | Read and replace the zone layout |
| GET/PUT | `/api/cameras`, `/api/camera` | Probe for and switch camera |
| POST | `/api/control/{start,stop,prune}` | Control the pipeline |
