/* Car Wash Monitor - operator interface.
 *
 * Plain ES modules-free JavaScript against the documented REST API. No framework and no
 * build step, deliberately: the GUI must still start in five years without an npm
 * install, and a maintainer should be able to read the whole thing.
 *
 * Everything the operator can do here is also a REST call, so a till or a phone app can
 * do the same later without touching this file.
 */
'use strict';

const $  = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const STATE = {
  status: null,
  services: [],
  currencies: [],
  zones: [],
  draftPoints: [],
  reviewJobId: null,
  pollTimer: null,
};

const ZONE_COLOURS = { bay: '#3da9fc', entry: '#f0c419', exit: '#b07aff', ignore: '#6e7585' };

/* ---------------------------------------------------------------- helpers */

async function api(path, options) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body && body.detail) message = typeof body.detail === 'string'
        ? body.detail : JSON.stringify(body.detail);
    } catch (_) { /* not JSON; keep the status line */ }
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}

let toastTimer = null;
function toast(message, kind) {
  const node = $('toast');
  node.textContent = message;
  node.className = `toast show ${kind || ''}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.className = 'toast'; }, 3600);
}

function duration(seconds) {
  const total = Math.max(0, Math.round(seconds || 0));
  const minutes = Math.floor(total / 60);
  return minutes >= 60
    ? `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, '0')}m`
    : `${minutes}:${String(total % 60).padStart(2, '0')}`;
}

function clockTime(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

/* ---------------------------------------------------------------- tabs */

document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.remove('is-active'));
    document.querySelectorAll('.view').forEach((v) => v.classList.remove('is-active'));
    tab.classList.add('is-active');
    $(`view-${tab.dataset.view}`).classList.add('is-active');
    if (tab.dataset.view === 'jobs') loadJobs();
    if (tab.dataset.view === 'setup') {
      loadDoctor(); refreshZoneStill(); loadCameraMakes();
    }
  });
});

/* ---------------------------------------------------------------- live view */

function startStream() {
  const overlay = $('overlayToggle').checked ? '1' : '0';
  // The cache-buster matters: without it a browser will happily reuse a finished
  // multipart response and the feed appears frozen after a reconnect.
  $('videoFeed').src = `/api/stream.mjpg?overlay=${overlay}&t=${Date.now()}`;
}

$('overlayToggle').addEventListener('change', startStream);
$('videoFeed').addEventListener('load',  () => { $('videoEmpty').hidden = true; });
$('videoFeed').addEventListener('error', () => { $('videoEmpty').hidden = false; });

$('btnStartStop').addEventListener('click', async () => {
  const running = STATE.status && STATE.status.running;
  try {
    await api(`/api/control/${running ? 'stop' : 'start'}`, { method: 'POST' });
    toast(running ? 'Monitoring stopped' : 'Monitoring started', 'ok');
    if (!running) setTimeout(startStream, 600);
    refreshStatus();
  } catch (error) { toast(error.message, 'err'); }
});

function renderStatus(status) {
  STATE.status = status;
  $('siteName').textContent = status.site_name || 'Car Wash';

  const badge = $('liveBadge');
  const detector = status.detector;
  if (!status.running)                badge.dataset.state = 'off';
  else if (status.error)              badge.dataset.state = 'err';
  else if (!status.camera || !status.camera.open) badge.dataset.state = 'err';
  else if (status.camera.stalled)     badge.dataset.state = 'err';
  else                                badge.dataset.state = 'on';
  $('liveText').textContent = !status.running ? 'stopped'
    : status.camera && status.camera.stalled ? 'no picture'
    : (status.camera && status.camera.open ? 'live' : 'no camera');
  $('btnStartStop').textContent = status.running ? 'Stop' : 'Start';

  const summary = status.summary || {};
  $('statVehicles').textContent    = summary.total_vehicles ?? 0;
  $('statWashed').textContent      = summary.washed ?? 0;
  $('statBilled').textContent      = summary.billed_display ?? '—';
  $('statOutstanding').textContent = summary.outstanding_display ?? '—';

  const performance = status.performance || {};
  const camera = status.camera || {};
  $('videoMeta').textContent = [
    camera.resolution ? `${camera.resolution}` : null,
    camera.fps ? `${camera.fps} fps captured` : null,
    performance.detect_ms ? `${performance.detect_ms} ms per detection` : null,
    performance.loop_hz ? `${performance.loop_hz} checks/s` : null,
    detector ? `${detector.backend}${detector.model ? ' / ' + detector.model : ''}` : null,
  ].filter(Boolean).join('   ·   ');

  renderAlerts(status);
  renderQueue(status);
}

function renderAlerts(status) {
  const alerts = [];
  if (status.error) alerts.push(status.error);
  if (status.detector && status.detector.classifies_vehicles === false) {
    alerts.push(status.detector.notes || 'Motion detection only — records need review.');
  }
  if (status.camera && status.camera.open === false) {
    alerts.push(`Camera "${status.camera.source}" is not connected.`
      + (status.camera.error ? ` (${status.camera.error})` : ''));
  } else if (status.camera && status.camera.stalled) {
    // Connected but sending nothing: the failure that looks like everything working.
    alerts.push('The camera is connected but has stopped sending pictures. '
      + 'Any vehicle being watched has been closed and sent to Needs review. '
      + 'Check the camera power and network, then press Start again.');
  }
  if (!status.zones || !status.zones.some((z) => z.role === 'bay')) {
    alerts.push('No wash bay area is defined, so no wash can be detected. '
      + 'Set one up under Setup › Wash bay areas.');
  }
  const panel = $('alertPanel');
  const list = $('alerts');
  list.replaceChildren();
  alerts.forEach((text) => {
    const row = el('div', 'alert');
    row.append(el('span', '', '⚠'), el('span', '', text));
    list.append(row);
  });
  panel.hidden = alerts.length === 0;
}

function renderQueue(status) {
  const queue = $('queue');
  const cards = [];

  (status.active_vehicles || []).forEach((vehicle) => {
    const card = el('div', 'card');
    card.dataset.kind = vehicle.in_bay ? 'bay' : 'site';
    const top = el('div', 'card-top');
    top.append(
      el('span', 'card-id', `#${vehicle.job_id ?? vehicle.track_id}`),
      el('span', '', vehicle.label),
      el('span', 'card-tag', vehicle.in_bay ? 'in wash bay' : 'on site'),
    );
    card.append(top, el('div', 'card-meta',
      `${duration(vehicle.seconds_on_site)} on site`
      + (vehicle.in_bay ? ` · ${duration(vehicle.bay_seconds)} in bay` : '')));
    cards.push(card);
  });

  queue.replaceChildren(...cards);
  pendingReviews().then((jobs) => {
    jobs.forEach((job) => queue.append(reviewCard(job)));
    $('queueCount').textContent = cards.length + jobs.length;
    if (!queue.children.length) {
      queue.append(el('p', 'empty', 'No vehicles on site.'));
    }
  }).catch(() => { $('queueCount').textContent = cards.length; });
}

async function pendingReviews() {
  const [review, unpaid] = await Promise.all([
    api('/api/jobs?day=today&status=awaiting_review&limit=25'),
    api('/api/jobs?day=today&status=completed&payment=unpaid&limit=25'),
  ]);
  return [...review.jobs, ...unpaid.jobs];
}

function reviewCard(job) {
  const card = el('div', 'card');
  const needsReview = job.status === 'awaiting_review';
  card.dataset.kind = needsReview ? 'review' : 'unpaid';

  const top = el('div', 'card-top');
  top.append(
    el('span', 'card-id', `#${job.id}`),
    el('span', 'plate', job.plate_number || 'no plate'),
    el('span', 'card-tag', needsReview ? 'confirm wash?' : 'unpaid'),
  );

  const meta = el('div', 'card-meta');
  meta.append(
    `${job.vehicle_class} · ${duration(job.bay_seconds)} in bay · `,
    el('span', 'card-amount', job.amount_due_display),
  );
  card.append(top, meta);

  const actions = el('div', 'card-actions');
  if (needsReview) {
    const confirm = el('button', 'btn btn-primary btn-sm', 'Review');
    confirm.onclick = () => openReview(job.id);
    actions.append(confirm);
  } else {
    const paid = el('button', 'btn btn-primary btn-sm', 'Mark paid');
    paid.onclick = () => setPayment(job.id, 'paid', 'cash');
    const waive = el('button', 'btn btn-ghost btn-sm', 'Waive');
    waive.onclick = () => setPayment(job.id, 'waived', null);
    actions.append(paid, waive);
  }
  card.append(actions);
  return card;
}

/* ---------------------------------------------------------------- actions */

async function setPayment(jobId, status, method) {
  try {
    await api(`/api/jobs/${jobId}/payment`, {
      method: 'POST',
      body: JSON.stringify({ status, method }),
    });
    const said = { paid: `#${jobId} marked paid`, waived: `#${jobId} waived`,
                   unpaid: `#${jobId} is unpaid again — correct it, then take payment` };
    toast(said[status] || `#${jobId} updated`, 'ok');
    refreshStatus();
    loadJobs();
  } catch (error) { toast(error.message, 'err'); }
}

async function openReview(jobId) {
  try {
    const job = await api(`/api/jobs/${jobId}`);
    STATE.reviewJobId = jobId;
    $('dlgTitle').textContent = `Vehicle #${job.id} — ${job.vehicle_class}`;
    $('dlgPlate').value = job.plate_number || '';
    $('dlgNote').value = '';

    const shots = $('dlgShots');
    shots.replaceChildren();
    [['snapshot_entry', 'On arrival'], ['snapshot_exit', 'On leaving']]
      .forEach(([key, caption]) => {
        if (!job[key]) return;
        const figure = el('figure');
        const image = el('img');
        image.src = `/api/snapshots/${job[key]}`;
        image.alt = caption;
        figure.append(image, el('figcaption', '', caption));
        shots.append(figure);
      });

    const reasons = $('dlgReasons');
    reasons.replaceChildren(
      ...(job.wash_reasons || ['No evidence recorded.']).map((r) => el('li', '', r)));

    const select = $('dlgService');
    select.replaceChildren(...STATE.services.map((service) => {
      const option = el('option', '', `${service.name} — ${service.charge_display
        || service.price_display}`);
      option.value = service.code;
      return option;
    }));
    if (job.service_code) select.value = job.service_code;

    $('reviewDialog').showModal();
  } catch (error) { toast(error.message, 'err'); }
}

async function submitReview(washed) {
  const jobId = STATE.reviewJobId;
  if (!jobId) return;
  const plate = $('dlgPlate').value.trim();
  try {
    if (plate) {
      await api(`/api/jobs/${jobId}`, {
        method: 'PATCH',
        body: JSON.stringify({ plate_number: plate }),
      });
    }
    await api(`/api/jobs/${jobId}/confirm`, {
      method: 'POST',
      body: JSON.stringify({
        washed,
        service_code: washed ? $('dlgService').value : null,
        note: $('dlgNote').value.trim() || null,
      }),
    });
    $('reviewDialog').close();
    toast(washed ? `#${jobId} confirmed as washed` : `#${jobId} recorded as not washed`, 'ok');
    refreshStatus();
    loadJobs();
  } catch (error) {
    // The server refuses to re-price a job whose money is already counted. Say what to
    // do about it rather than showing the operator a bare rejection.
    if (/already marked (paid|waived)/.test(error.message)) {
      toast(`#${jobId} is already settled. To change the price, set its payment back `
        + 'to unpaid under Records, change it, then take payment again.', 'err');
    } else {
      toast(error.message, 'err');
    }
  }
}

$('dlgWashed').addEventListener('click', () => submitReview(true));
$('dlgNotWashed').addEventListener('click', () => submitReview(false));

/* ---------------------------------------------------------------- records */

function jobFilterQuery() {
  const params = new URLSearchParams();
  params.set('day', $('jobDate').value || 'today');
  if ($('jobStatus').value)  params.set('status', $('jobStatus').value);
  if ($('jobPayment').value) params.set('payment', $('jobPayment').value);
  if ($('jobPlate').value.trim()) params.set('plate', $('jobPlate').value.trim());
  return params.toString();
}

async function loadJobs() {
  try {
    const data = await api(`/api/jobs?${jobFilterQuery()}`);
    const body = $('jobRows');
    body.replaceChildren(...data.jobs.map(jobRow));
    $('jobsEmpty').hidden = data.jobs.length > 0;
  } catch (error) { toast(error.message, 'err'); }
}

function jobRow(job) {
  const row = el('tr');

  const washedBadge = el('span',
    `badge ${job.was_washed ? 'ok' : ''}`,
    job.was_washed ? 'washed' : 'not washed');
  if (job.wash_confirmed === null && job.status === 'awaiting_review') {
    washedBadge.className = 'badge warn';
    washedBadge.textContent = 'confirm?';
  }

  const paymentClass = { paid: 'ok', unpaid: 'danger', waived: 'info' }[job.payment_status] || '';
  const paymentText  = { not_applicable: 'no charge' }[job.payment_status] || job.payment_status;

  row.append(
    el('td', '', `#${job.id}`),
    el('td', 'plate', job.plate_number || '—'),
    el('td', '', job.vehicle_class),
    el('td', '', clockTime(job.entry_time)),
    el('td', 'num', duration(job.bay_seconds)),
  );
  const washedCell = el('td');
  washedCell.append(washedBadge);
  row.append(
    washedCell,
    el('td', '', job.service_code || '—'),
    el('td', 'num', job.amount_due_display),
  );
  const paymentCell = el('td');
  paymentCell.append(el('span', `badge ${paymentClass}`, paymentText));
  row.append(paymentCell);

  const actions = el('td');
  if (job.status === 'awaiting_review') {
    const review = el('button', 'btn btn-sm btn-primary', 'Review');
    review.onclick = () => openReview(job.id);
    actions.append(review);
  } else if (job.payment_status === 'unpaid') {
    const paid = el('button', 'btn btn-sm', 'Mark paid');
    paid.onclick = () => setPayment(job.id, 'paid', 'cash');
    actions.append(paid);
  } else if (job.payment_status === 'paid' || job.payment_status === 'waived') {
    // The way back out of a settled job: prices cannot change underneath money that
    // has already been counted, so reversing the payment is the first step.
    const reverse = el('button', 'btn btn-sm', 'Reverse payment');
    reverse.title = 'Put this job back to unpaid so its price can be corrected';
    reverse.onclick = () => {
      if (!confirm(`Put vehicle #${job.id} back to unpaid?\n\n`
        + 'Use this to correct a price or service after payment was recorded. '
        + 'It is written to the job history.')) return;
      setPayment(job.id, 'unpaid', null);
    };
    actions.append(reverse);
  }
  row.append(actions);
  return row;
}

['jobDate', 'jobStatus', 'jobPayment'].forEach((id) =>
  $(id).addEventListener('change', loadJobs));
let plateTimer = null;
$('jobPlate').addEventListener('input', () => {
  clearTimeout(plateTimer);
  plateTimer = setTimeout(loadJobs, 300);
});
$('btnExport').addEventListener('click', () => {
  window.location.href = `/api/export.csv?day=${$('jobDate').value || 'all'}`;
});

/* ---------------------------------------------------------------- setup: checks */

async function loadDoctor() {
  const container = $('doctor');
  container.replaceChildren(el('p', 'muted', 'Running checks…'));
  try {
    const data = await api('/api/doctor');
    container.replaceChildren(...data.checks.map((check) => {
      const row = el('div', `check ${check.ok ? 'ok' : 'bad'}`);
      const body = el('div');
      body.append(el('span', 'check-name', check.name), ' — ', check.detail);
      if (!check.ok && check.fix) {
        body.append(el('div', 'check-fix', `→ ${check.fix}`));
      }
      row.append(el('span', 'mark', check.ok ? '✓' : '✗'), body);
      return row;
    }));
  } catch (error) {
    container.replaceChildren(el('p', 'muted', error.message));
  }
}
$('btnDoctor').addEventListener('click', loadDoctor);

/* ---------------------------------------------------------------- setup: money */

async function loadMoney() {
  try {
    const [services, currencies] = await Promise.all([
      api('/api/services'), api('/api/currencies'),
    ]);
    STATE.services = services.services;
    STATE.currencies = currencies.currencies;

    const select = $('currencySelect');
    select.replaceChildren(...currencies.currencies.map((currency) => {
      const option = el('option', '', `${currency.code} — ${currency.name}`);
      option.value = currency.code;
      return option;
    }));
    select.value = services.charge_currency.code;

    const converting = services.converts;
    $('currencyHint').textContent = converting
      ? `Prices are written in ${services.price_currency.code} and converted for billing.`
      : `Prices are written and billed in ${services.charge_currency.code}.`;
    $('rateField').hidden = !converting;
    if (converting) {
      $('rateInput').value = services.exchange_rate || '';
      $('rateHint').textContent = `${services.charge_currency.code} per 1 `
        + `${services.price_currency.code}`
        + (services.exchange_rate_error ? ` — ${services.exchange_rate_error}` : '');
    }

    $('priceRows').replaceChildren(...services.services.map((service) => {
      const row = el('tr');
      row.append(
        el('td', '', service.name),
        el('td', '', service.charge_display || service.price_display),
      );
      return row;
    }));
  } catch (error) { toast(error.message, 'err'); }
}

$('currencySelect').addEventListener('change', async (event) => {
  try {
    await api('/api/currency', {
      method: 'PUT',
      body: JSON.stringify({ charge_currency: event.target.value }),
    });
    toast(`Now charging in ${event.target.value}`, 'ok');
    loadMoney();
    refreshStatus();
  } catch (error) { toast(error.message, 'err'); loadMoney(); }
});

$('btnSaveRate').addEventListener('click', async () => {
  const code = $('currencySelect').value;
  try {
    await api('/api/rates', {
      method: 'PUT',
      body: JSON.stringify({ rates: { [code]: $('rateInput').value.trim() } }),
    });
    toast('Exchange rate saved', 'ok');
    loadMoney();
  } catch (error) { toast(error.message, 'err'); }
});

/* ---------------------------------------------------------------- setup: camera */

$('btnSaveCamera').addEventListener('click', async () => {
  const source = $('cameraSource').value.trim();
  if (!source) { toast('Enter a camera source first', 'err'); return; }
  toast('Connecting…');
  try {
    await api('/api/camera', { method: 'PUT', body: JSON.stringify({ source }) });
    toast('Camera connected', 'ok');
    setTimeout(startStream, 800);
    refreshStatus();
  } catch (error) { toast(error.message, 'err'); }
});

$('btnProbe').addEventListener('click', async () => {
  const list = $('cameraList');
  list.replaceChildren(el('p', 'hint', 'Looking for cameras…'));
  try {
    const data = await api('/api/cameras');
    list.replaceChildren();
    if (!data.devices.length) {
      list.append(el('p', 'hint', 'No local cameras found. '
        + 'A CCTV camera needs its rtsp:// address.'));
      return;
    }
    data.devices.forEach((device) => {
      const button = el('button', 'btn btn-ghost btn-sm',
        `Camera ${device.spec} · ${device.resolution}`);
      button.onclick = () => { $('cameraSource').value = device.spec; };
      list.append(button);
    });
  } catch (error) { list.replaceChildren(el('p', 'hint', error.message)); }
});

/* A Wi-Fi camera is a network camera: it has an address, and the only hard parts are
   finding it and writing that address. These two buttons do both. */

let CAMERA_MAKES = [];

async function loadCameraMakes() {
  const select = $('camMake');
  if (select.options.length) return;
  try {
    const data = await api('/api/cameras/makes');
    CAMERA_MAKES = data.makes;
    data.makes.forEach((make) => {
      const option = document.createElement('option');
      option.value = make.brand;
      option.textContent = make.label;
      select.append(option);
    });
    showMakeNote();
  } catch { /* the builder is a convenience; an address can be typed by hand */ }
}

function showMakeNote() {
  const make = CAMERA_MAKES.find((m) => m.brand === $('camMake').value);
  $('camMakeNote').textContent = make
    ? [make.notes, `Looks like: ${make.example}`].filter(Boolean).join('  ')
    : '';
}

$('camMake').addEventListener('change', showMakeNote);

$('btnBuildUrl').addEventListener('click', async () => {
  const host = $('camHost').value.trim();
  if (!host) { toast("Enter the camera's address on your network", 'err'); return; }
  try {
    const data = await api('/api/cameras/url', {
      method: 'POST',
      body: JSON.stringify({
        brand: $('camMake').value,
        host,
        username: $('camUser').value,
        password: $('camPass').value,
      }),
    });
    $('cameraSource').value = data.source;
    toast('Address built — press Connect to use it', 'ok');
  } catch (error) { toast(error.message, 'err'); }
});

$('btnFindNetwork').addEventListener('click', async () => {
  const button = $('btnFindNetwork');
  const list = $('cameraList');
  button.disabled = true;
  $('findHint').textContent = 'Asking every camera on this network to answer…';
  list.replaceChildren();
  try {
    const data = await api('/api/cameras/discover?timeout=4');
    $('findHint').textContent = data.note;
    if (!data.found.length) {
      list.append(el('p', 'hint', "Nothing answered. Find the camera's address in your "
        + 'router or its own app, then build it below.'));
    }
    data.found.forEach((camera) => {
      const label = `${camera.name || camera.hardware || 'camera'} · ${camera.address}`;
      const choose = el('button', 'btn btn-ghost btn-sm', label);
      choose.title = `Tries ${camera.likely_source}. The manual has the exact address.`;
      choose.onclick = () => { $('cameraSource').value = camera.likely_source; };
      list.append(choose);
    });
  } catch (error) {
    $('findHint').textContent = '';
    list.replaceChildren(el('p', 'hint', error.message));
  } finally {
    button.disabled = false;
  }
});

/* ---------------------------------------------------------------- setup: zones */

function refreshZoneStill() {
  $('zoneStill').src = `/api/snapshot.jpg?overlay=0&t=${Date.now()}`;
}
$('btnRefreshStill').addEventListener('click', refreshZoneStill);
$('zoneStill').addEventListener('load', drawZoneCanvas);

function canvasSize() {
  const canvas = $('zoneCanvas');
  const image = $('zoneStill');
  // Match the backing store to the displayed size so clicks and drawing agree.
  canvas.width = image.clientWidth || 640;
  canvas.height = image.clientHeight || 360;
  return canvas;
}

function drawZoneCanvas() {
  const canvas = canvasSize();
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const drawPolygon = (points, colour, label) => {
    if (points.length < 2) return;
    ctx.beginPath();
    points.forEach(([x, y], index) => {
      const px = x * canvas.width, py = y * canvas.height;
      index === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fillStyle = colour + '33';
    ctx.fill();
    ctx.strokeStyle = colour;
    ctx.lineWidth = 2;
    ctx.stroke();
    if (label) {
      ctx.fillStyle = colour;
      ctx.font = '600 13px system-ui, sans-serif';
      ctx.fillText(label, points[0][0] * canvas.width + 4,
                          points[0][1] * canvas.height - 6);
    }
  };

  STATE.zones.forEach((zone) =>
    drawPolygon(zone.polygon, ZONE_COLOURS[zone.role] || '#888', zone.name));

  const draft = STATE.draftPoints;
  drawPolygon(draft, ZONE_COLOURS[$('zoneRole').value] || '#888', null);
  ctx.fillStyle = '#fff';
  draft.forEach(([x, y]) => {
    ctx.beginPath();
    ctx.arc(x * canvas.width, y * canvas.height, 4, 0, Math.PI * 2);
    ctx.fill();
  });
}

$('zoneCanvas').addEventListener('click', (event) => {
  const rect = event.currentTarget.getBoundingClientRect();
  // Stored normalised (0-1) so a layout survives a change of camera resolution.
  STATE.draftPoints.push([
    Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
    Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
  ]);
  $('btnAddZone').disabled = STATE.draftPoints.length < 3;
  $('btnUndoPoint').disabled = STATE.draftPoints.length === 0;
  drawZoneCanvas();
});

$('btnUndoPoint').addEventListener('click', () => {
  STATE.draftPoints.pop();
  $('btnAddZone').disabled = STATE.draftPoints.length < 3;
  $('btnUndoPoint').disabled = STATE.draftPoints.length === 0;
  drawZoneCanvas();
});

$('btnAddZone').addEventListener('click', () => {
  const name = $('zoneName').value.trim() || 'Area';
  if (STATE.zones.some((z) => z.name === name)) {
    toast('An area with that name already exists', 'err');
    return;
  }
  STATE.zones.push({ name, role: $('zoneRole').value, polygon: STATE.draftPoints.slice() });
  STATE.draftPoints = [];
  $('btnAddZone').disabled = true;
  $('btnUndoPoint').disabled = true;
  renderZoneList();
  drawZoneCanvas();
});

function renderZoneList() {
  const list = $('zoneList');
  list.replaceChildren(...STATE.zones.map((zone, index) => {
    const item = el('li');
    const swatch = el('span', 'swatch');
    swatch.style.background = ZONE_COLOURS[zone.role] || '#888';
    const remove = el('button', 'btn btn-ghost btn-sm rm', 'Remove');
    remove.onclick = () => {
      STATE.zones.splice(index, 1);
      renderZoneList();
      drawZoneCanvas();
    };
    item.append(swatch, el('span', '', `${zone.name} (${zone.role})`), remove);
    return item;
  }));
  $('zoneCount').textContent = STATE.zones.length;
  if (!STATE.zones.length) list.append(el('li', 'muted', 'No areas defined yet.'));
}

$('btnSaveZones').addEventListener('click', async () => {
  try {
    await api('/api/zones', {
      method: 'PUT',
      body: JSON.stringify({ zones: STATE.zones }),
    });
    toast('Areas saved', 'ok');
    refreshStatus();
  } catch (error) { toast(error.message, 'err'); }
});

async function loadZones() {
  try {
    const data = await api('/api/zones');
    STATE.zones = data.zones;
    renderZoneList();
    drawZoneCanvas();
  } catch (error) { toast(error.message, 'err'); }
}

window.addEventListener('resize', drawZoneCanvas);

/* ---------------------------------------------------------------- boot */

async function refreshStatus() {
  try {
    renderStatus(await api('/api/status'));
  } catch (error) {
    $('liveBadge').dataset.state = 'err';
    $('liveText').textContent = 'no connection';
  }
}

function boot() {
  $('jobDate').value = new Date().toISOString().slice(0, 10);
  startStream();
  refreshStatus();
  loadMoney();
  loadZones();
  loadDoctor();
  STATE.pollTimer = setInterval(refreshStatus, 2000);
}

document.addEventListener('visibilitychange', () => {
  // Stop polling a page nobody is looking at; a forecourt tablet is often left open.
  clearInterval(STATE.pollTimer);
  if (!document.hidden) {
    refreshStatus();
    STATE.pollTimer = setInterval(refreshStatus, 2000);
  }
});

boot();
