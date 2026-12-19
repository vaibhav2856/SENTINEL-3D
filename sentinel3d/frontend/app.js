(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const config = window.SENTINEL_CONFIG || {};
  const configuredApiBase = String(config.API_BASE_URL || '').trim().replace(/\/$/, '');
  let apiBase = (configuredApiBase || localStorage.getItem('sentinel_api_base') || '').replace(/\/$/, '');
  let sessionToken = '';
  let cameraStream = null;
  let frameTimer = null;
  let frameBusy = false;
  let statusTimer = null;
  let eventsTimer = null;
  let selectionTimer = null;
  let eventKeys = new Set();
  let firstEventLoad = true;
  let serialPort = null;
  let serialWriter = null;
  let serialReader = null;
  let serialReadTask = null;
  let serialRegistered = false;
  let lastSerialCommand = null;
  let toastTimer = null;
  let startRequestedAt = 0;
  let annotatedObjectUrl = null;

  function showToast(message) {
    const el = $('toast');
    el.textContent = message;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 3400);
  }

  function setConnection(online, text) {
    const badge = $('connectionBadge');
    badge.classList.toggle('online', Boolean(online));
    badge.classList.toggle('offline', !online);
    badge.innerHTML = `<i></i> ${escapeHtml(text || (online ? 'CLOUD CONNECTED' : 'CLOUD DISCONNECTED'))}`;
  }

  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (ch) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
  }

  function baseUrl() {
    return apiBase.replace(/\/$/, '');
  }

  function expireSession() {
    stopBrowserCapture();
    sessionToken = '';
    showLogin('Your sign-in session expired. Please sign in again.');
  }

  async function api(path, options = {}) {
    if (!baseUrl()) throw new Error('Enter your Vercel API gateway URL first.');
    const headers = new Headers(options.headers || {});
    if (sessionToken) headers.set('Authorization', `Bearer ${sessionToken}`);
    let body = options.body;
    if (body && typeof body === 'object' && !(body instanceof FormData) && !(body instanceof Blob) && !(body instanceof ArrayBuffer)) {
      headers.set('Content-Type', 'application/json');
      body = JSON.stringify(body);
    }
    const response = await fetch(`${baseUrl()}${path}`, {...options, headers, body});
    if (response.status === 401 && path !== '/api/auth/login') {
      expireSession();
      throw new Error('Sign-in session expired.');
    }
    const type = response.headers.get('content-type') || '';
    const result = type.includes('application/json') ? await response.json() : await response.text();
    if (!response.ok) throw new Error(result?.error || result?.message || result?.detail || `Request failed (${response.status})`);
    return result;
  }

  function showLogin(error = '') {
    $('loginError').textContent = error;
    $('loginLayer').classList.remove('hidden');
    $('appShell').classList.add('hidden');
  }

  function showApp() {
    $('loginLayer').classList.add('hidden');
    $('appShell').classList.remove('hidden');
  }

  async function login(event) {
    event.preventDefault();
    const url = $('apiBase').value.trim().replace(/\/$/, '');
    const password = $('accessPassword').value;
    if (!/^https?:\/\//i.test(url)) {
      $('loginError').textContent = 'Enter a valid Vercel gateway URL, including https://';
      return;
    }
    const button = $('loginForm').querySelector('button[type="submit"]');
    button.disabled = true;
    button.textContent = 'CONNECTING…';
    try {
      const response = await fetch(`${url}/api/auth/login`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({password})
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || data.detail || 'Could not sign in.');
      if (!data.token) throw new Error('The gateway did not return a session token. Check its environment variables and redeploy it.');
      apiBase = url;
      localStorage.setItem('sentinel_api_base', apiBase);
      sessionToken = data.token;
      $('accessPassword').value = '';
      showApp();
      setConnection(true, 'CLOUD CONNECTED');
      $('controlMessage').textContent = 'Secure gateway connected. Select your webcam and press Start Surveillance.';
      await loadCameraDevices();
      await refreshPeople();
      await pollStatus();
      beginPolling();
    } catch (error) {
      $('loginError').textContent = error.message;
      setConnection(false);
    } finally {
      button.disabled = false;
      button.innerHTML = 'CONNECT TO SENTINEL <span>→</span>';
    }
  }

  async function loadCameraDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((device) => device.kind === 'videoinput');
      const select = $('rgbDevice');
      const selected = select.value;
      select.innerHTML = '';
      if (!cams.length) {
        select.add(new Option('Default browser camera', ''));
        return;
      }
      cams.forEach((cam, index) => select.add(new Option(cam.label || `Camera ${index}`, cam.deviceId)));
      if ([...select.options].some((option) => option.value === selected)) select.value = selected;
    } catch (_) {
      // Device labels are hidden until camera permission is granted; start still works with the default camera.
    }
  }

  function readSettings() {
    const confidence = clampNumber($('confidence').value, 0.05, 0.99, 0.40);
    const matchThreshold = clampNumber($('matchThreshold').value, 0.1, 0.99, 0.42);
    const key = ($('saveKey').value.trim().slice(0, 1) || 's').toLowerCase();
    $('saveKey').value = key;
    $('saveKeyBadge').textContent = key.toUpperCase();
    $('confidenceValue').textContent = confidence.toFixed(2);
    $('thresholdValue').textContent = matchThreshold.toFixed(2);
    return {
      rgb_source: 'browser',
      model_name: $('modelName').value,
      yolo_backend: $('yoloBackend').value,
      confidence,
      match_threshold: matchThreshold,
      detect_animals: $('detectAnimals').checked,
      show_masks: $('showMasks').checked,
      analyse_all_feeds: $('allFeeds').checked,
      use_openvino_age_gender: $('ageGender').checked,
      save_key: key,
      voice_enabled: $('voiceEnabled').checked,
      voice_message: $('voiceMessage').value.trim() || 'Alert! Unknown person detected.'
    };
  }

  function clampNumber(value, min, max, fallback) {
    const number = Number(value);
    return Number.isFinite(number) ? Math.min(max, Math.max(min, number)) : fallback;
  }

  async function startSurveillance() {
    if (!sessionToken) return showLogin();
    if (cameraStream) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      showToast('Webcam capture requires a secure HTTPS page in a modern browser.');
      return;
    }
    const startButton = $('startButton');
    startButton.disabled = true;
    startButton.textContent = 'REQUESTING CAMERA…';
    $('controlMessage').textContent = 'Waiting for browser webcam permission…';
    try {
      const deviceId = $('rgbDevice').value;
      const video = {width: {ideal: 640}, height: {ideal: 480}, frameRate: {ideal: 8, max: 12}};
      if (deviceId) video.deviceId = {exact: deviceId};
      cameraStream = await navigator.mediaDevices.getUserMedia({video, audio: false});
      const videoEl = document.createElement('video');
      videoEl.id = 'captureVideo';
      videoEl.muted = true;
      videoEl.playsInline = true;
      videoEl.srcObject = cameraStream;
      videoEl.style.display = 'none';
      document.body.appendChild(videoEl);
      await videoEl.play();
      await loadCameraDevices();

      $('controlMessage').textContent = 'Starting cloud AI model on CPU. First startup may take several minutes while models download.';
      $('workspaceMessage').textContent = 'Cloud AI is loading. Webcam frames will begin processing as soon as the engine is ready.';
      startRequestedAt = Date.now();
      await api('/api/start', {method: 'POST', body: readSettings()});
      beginFrameUpload(videoEl);
      $('startButton').textContent = 'AI ENGINE STARTING…';
      $('stopButton').disabled = true;
      $('rgbState').textContent = 'CONNECTING';
      $('rgbEmpty').classList.add('hidden');
      updateStreamUrl();
      beginPolling();
    } catch (error) {
      stopBrowserCapture();
      $('controlMessage').textContent = error.message;
      $('workspaceMessage').textContent = error.message;
      showToast(error.message);
      startButton.disabled = false;
      startButton.textContent = '▶ START SURVEILLANCE';
    }
  }

  function updateStreamUrl() {
    // The gateway is a Vercel Function, so avoid a long-lived MJPEG response.
    // Each browser-frame POST returns one annotated JPEG for the dashboard.
    $('rgbState').textContent = 'WAITING FOR AI FRAME';
  }

  async function sendFrameToGateway(blob) {
    const response = await fetch(`${baseUrl()}/api/frame/rgb`, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${sessionToken}`,
        'Content-Type': 'image/jpeg'
      },
      body: blob
    });

    if (response.status === 401) {
      expireSession();
      throw new Error('Sign-in session expired.');
    }

    const contentType = response.headers.get('content-type') || '';
    if (!response.ok) {
      const payload = contentType.includes('application/json')
        ? await response.json().catch(() => ({}))
        : {error: await response.text().catch(() => '')};
      throw new Error(payload.error || payload.message || payload.detail || `Frame request failed (${response.status})`);
    }

    if (contentType.startsWith('image/')) {
      const annotatedBlob = await response.blob();
      const nextUrl = URL.createObjectURL(annotatedBlob);
      const image = $('rgbStream');
      const previousUrl = annotatedObjectUrl;
      image.onload = () => {
        if (previousUrl) URL.revokeObjectURL(previousUrl);
        image.onload = null;
      };
      image.onerror = () => {
        URL.revokeObjectURL(nextUrl);
        image.onerror = null;
      };
      annotatedObjectUrl = nextUrl;
      image.src = nextUrl;
      $('rgbEmpty').classList.add('hidden');
      $('rgbState').textContent = 'LIVE';
    } else if (contentType.includes('application/json')) {
      const payload = await response.json();
      if (payload.ok === false) throw new Error(payload.error || 'Frame was not processed.');
    }
  }

  function beginFrameUpload(videoEl) {
    stopFrameTimer();
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d', {alpha: false});
    frameTimer = setInterval(async () => {
      if (frameBusy || !videoEl.videoWidth || videoEl.readyState < 2 || !cameraStream) return;
      frameBusy = true;
      try {
        const scale = Math.min(1, 640 / videoEl.videoWidth);
        canvas.width = Math.round(videoEl.videoWidth * scale);
        canvas.height = Math.round(videoEl.videoHeight * scale);
        ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.72));
        if (blob) await sendFrameToGateway(blob);
      } catch (error) {
        const message = String(error.message);
        if (!message.includes('Start surveillance before sending') && !message.includes('Sign-in session expired')) {
          $('workspaceMessage').textContent = `Frame upload: ${message}`;
        }
      } finally {
        frameBusy = false;
      }
    }, 1600); // approximately 0.6 FPS to stay within shared-host API limits
  }

  function stopFrameTimer() {
    if (frameTimer) clearInterval(frameTimer);
    frameTimer = null;
    frameBusy = false;
  }

  function stopBrowserCapture() {
    stopFrameTimer();
    if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
    const video = $('captureVideo');
    if (video) video.remove();
    $('rgbStream').removeAttribute('src');
    if (annotatedObjectUrl) URL.revokeObjectURL(annotatedObjectUrl);
    annotatedObjectUrl = null;
    $('rgbEmpty').classList.remove('hidden');
    $('rgbState').textContent = 'STANDBY';
  }

  async function stopSurveillance() {
    stopBrowserCapture();
    try { await api('/api/stop', {method: 'POST'}); } catch (error) { showToast(error.message); }
    $('startButton').disabled = false;
    $('startButton').textContent = '▶ START SURVEILLANCE';
    $('stopButton').disabled = true;
    $('controlMessage').textContent = 'Surveillance stopped.';
    $('workspaceMessage').textContent = 'Surveillance stopped. Press Start Surveillance to resume.';
    $('rgbState').textContent = 'STANDBY';
    clearMetrics();
  }

  function beginPolling() {
    if (statusTimer) clearInterval(statusTimer);
    if (eventsTimer) clearInterval(eventsTimer);
    if (selectionTimer) clearInterval(selectionTimer);
    pollStatus();
    refreshEvents();
    refreshSelection();
    statusTimer = setInterval(pollStatus, 3000);
    eventsTimer = setInterval(refreshEvents, 8000);
    selectionTimer = setInterval(refreshSelection, 4000);
  }

  async function pollStatus() {
    try {
      const data = await api('/api/status');
      const running = Boolean(data.running);
      if (data.starting) {
        $('startButton').disabled = true;
        $('startButton').textContent = 'AI ENGINE STARTING…';
        $('controlMessage').textContent = 'Loading YOLO, InsightFace and age/gender models on CPU…';
        $('workspaceMessage').textContent = 'AI model loading on cloud CPU. Keep this page open while the engine starts.';
        setConnection(true, 'CLOUD CONNECTED');
      } else if (running) {
        $('startButton').disabled = true;
        $('startButton').textContent = '● SURVEILLANCE ACTIVE';
        $('stopButton').disabled = false;
        $('controlMessage').textContent = 'Surveillance is running on the cloud CPU.';
        $('workspaceMessage').textContent = 'Live browser webcam is being processed on the cloud. Click a person in the RGB feed to select them.';
        $('rgbState').textContent = 'LIVE';
        $('rgbEmpty').classList.add('hidden');
        setConnection(true, 'AI ENGINE ONLINE');
      } else if (data.start_error) {
        $('startButton').disabled = false;
        $('startButton').textContent = '▶ START SURVEILLANCE';
        $('stopButton').disabled = true;
        $('controlMessage').textContent = data.start_error;
        $('workspaceMessage').textContent = `AI startup failed: ${data.start_error}`;
        stopBrowserCapture();
        showToast(`AI startup failed: ${data.start_error}`);
      } else if (cameraStream && Date.now() - startRequestedAt > 600000) {
        // Allow up to ten minutes for first-time model downloads on a CPU instance.
        $('startButton').disabled = false;
        $('startButton').textContent = '▶ START SURVEILLANCE';
        $('stopButton').disabled = true;
        stopBrowserCapture();
        $('workspaceMessage').textContent = 'The backend is not starting. Check the cloud service logs and memory plan.';
      }
      if (data.metrics) updateMetrics(data.metrics);
      if (data.config?.model_name) $('systemModel').textContent = data.config.model_name;
    } catch (error) {
      setConnection(false);
      if (error.message !== 'Sign-in session expired.') $('controlMessage').textContent = error.message;
    }
  }

  function updateMetrics(metrics) {
    $('humansMetric').textContent = metrics.humans_in_view ?? 0;
    $('unknownMetric').textContent = metrics.unknown_persons ?? 0;
    $('animalsMetric').textContent = metrics.animals_in_view ?? 0;
    $('arduinoSent').textContent = metrics.arduino_sent ?? '0';
    if (!$('arduinoStatus').dataset.connected) $('arduinoReturned').textContent = metrics.arduino_returned ?? '—';
    const code = String(metrics.arduino_sent ?? '0');
    if (serialWriter && !serialRegistered) registerRemoteArduino();
    $('ledIndicator').className = `indicator ${code === '1' || code === '3' ? 'on' : 'off'}`;
    $('ledIndicator').textContent = `● GREEN LED (D9): ${code === '1' || code === '3' ? 'ON' : 'OFF'}`;
    $('buzzerIndicator').className = `indicator ${code === '2' || code === '3' ? 'alert' : 'off'}`;
    $('buzzerIndicator').textContent = `● BUZZER (D8): ${code === '2' || code === '3' ? 'ON' : 'OFF'}`;
    if (serialWriter && lastSerialCommand !== code) writeArduino(code);
  }

  function clearMetrics() {
    $('humansMetric').textContent = '0';
    $('unknownMetric').textContent = '0';
    $('animalsMetric').textContent = '0';
  }

  async function refreshSelection() {
    if (!sessionToken) return;
    try {
      const data = await api('/api/selected');
      renderSelection(data.selected);
    } catch (_) {}
  }

  function renderSelection(selected) {
    const pairs = [
      ['faceImage','facePlaceholder','face_b64'],
      ['bodyImage','bodyPlaceholder','body_b64'],
      ['segmentImage','segmentPlaceholder','segmented_b64']
    ];
    if (!selected) {
      pairs.forEach(([image, placeholder]) => { $(image).classList.add('hidden'); $(placeholder).classList.remove('hidden'); });
      $('detailName').textContent = '—'; $('detailBatch').textContent = '—'; $('detailStatus').textContent = '—';
      $('detailTrack').textContent = '—'; $('detailAge').textContent = '—'; $('detailGender').textContent = '—';
      $('detailConfidence').textContent = '—'; $('detailMatch').textContent = '—';
      $('saveImageButton').disabled = true; $('clearSelectionButton').disabled = true;
      return;
    }
    pairs.forEach(([image, placeholder, key]) => {
      if (selected[key]) { $(image).src = selected[key]; $(image).classList.remove('hidden'); $(placeholder).classList.add('hidden'); }
      else { $(image).classList.add('hidden'); $(placeholder).classList.remove('hidden'); }
    });
    $('detailName').textContent = selected.name || '—';
    $('detailBatch').textContent = selected.batch || '—';
    $('detailStatus').textContent = selected.status || '—';
    $('detailTrack').textContent = `${selected.track_id ?? '—'} · ${selected.camera || 'RGB'}`;
    $('detailAge').textContent = selected.age ?? '—';
    $('detailGender').textContent = selected.gender || '—';
    $('detailConfidence').textContent = selected.confidence || '—';
    $('detailMatch').textContent = selected.match_score || '—';
    $('saveImageButton').disabled = false; $('clearSelectionButton').disabled = false;
  }

  async function selectFromFrame(event) {
    const image = $('rgbStream');
    const rect = image.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    // The stream is letterboxed with object-fit:contain. Convert clicks against the
    // actual rendered image rectangle, not the full 16:9 camera panel.
    const sourceWidth = image.naturalWidth || 640;
    const sourceHeight = image.naturalHeight || 480;
    const sourceAspect = sourceWidth / sourceHeight;
    const boxAspect = rect.width / rect.height;
    let shownWidth, shownHeight, offsetX = 0, offsetY = 0;
    if (sourceAspect > boxAspect) {
      shownWidth = rect.width;
      shownHeight = shownWidth / sourceAspect;
      offsetY = (rect.height - shownHeight) / 2;
    } else {
      shownHeight = rect.height;
      shownWidth = shownHeight * sourceAspect;
      offsetX = (rect.width - shownWidth) / 2;
    }
    const normX = (event.clientX - rect.left - offsetX) / shownWidth;
    const normY = (event.clientY - rect.top - offsetY) / shownHeight;
    if (normX < 0 || normX > 1 || normY < 0 || normY > 1) return;
    try {
      const result = await api('/api/select', {method: 'POST', body: {camera: 'rgb', norm_x: normX, norm_y: normY}});
      if (result.ok && result.selected) { renderSelection(result.selected); $('workspaceMessage').textContent = `Selected ${result.selected.name}. Press S or use Save Image.`; }
      else showToast('No detected person at that location. Click inside a person box or mask.');
    } catch (error) { showToast(error.message); }
  }

  async function saveSelected() {
    try {
      const result = await api('/api/save_selected', {method: 'POST'});
      showToast(result.message || 'Selected person saved.');
      refreshEvents();
    } catch (error) { showToast(error.message); }
  }

  async function clearSelection() {
    try { await api('/api/clear_selection', {method: 'POST'}); renderSelection(null); } catch (error) { showToast(error.message); }
  }

  async function refreshPeople() {
    try {
      const data = await api('/api/people');
      const people = data.people || [];
      $('peopleCount').textContent = people.length;
      const list = $('peopleList');
      if (!people.length) { list.innerHTML = '<p class="tiny muted">No known people enrolled yet.</p>'; return; }
      list.innerHTML = people.map((person) => `<div class="people-record"><div><b>${escapeHtml(person.name)}</b><small>${escapeHtml(person.batch)} · ${person.reference_images} reference image(s)</small></div><button class="delete-person" data-delete-name="${escapeHtml(person.name)}" data-delete-batch="${escapeHtml(person.batch)}" title="Delete person">✕</button></div>`).join('');
    } catch (error) { $('personMessage').textContent = error.message; }
  }

  async function addPerson(event) {
    event.preventDefault();
    const files = $('personImages').files;
    if (!files.length) return;
    const form = new FormData();
    form.append('name', $('personName').value.trim());
    form.append('batch', $('personBatch').value.trim());
    [...files].forEach((file) => form.append('files', file, file.name));
    $('personMessage').textContent = 'Extracting reference face embeddings on the cloud CPU…';
    try {
      const result = await api('/api/people', {method: 'POST', body: form});
      $('personMessage').textContent = `${result.added || 0} reference image(s) enrolled. ${result.failures?.join(' ') || ''}`;
      $('personForm').reset();
      refreshPeople();
      showToast('Person database updated.');
    } catch (error) { $('personMessage').textContent = error.message; }
  }

  async function deletePerson(name, batch) {
    if (!confirm(`Delete ${name} (${batch}) from the known-person database?`)) return;
    try {
      await api('/api/people', {method: 'DELETE', body: {name, batch}});
      refreshPeople();
      showToast('Person removed from database.');
    } catch (error) { showToast(error.message); }
  }

  async function refreshEvents() {
    if (!sessionToken) return;
    try {
      const data = await api('/api/events?limit=50');
      const events = data.events || [];
      $('eventsBody').innerHTML = events.length ? events.map((event) => `<tr>${[
        event['Date and Time'], event.Event, event['Person Name'], event['Batch No.'], event.Species,
        event['Age Estimate'], event['Gender Estimate'], event['Arduino Value'], event['Saved File Path']
      ].map((value) => `<td>${escapeHtml(value || '—')}</td>`).join('')}</tr>`).join('') : '<tr><td colspan="9" class="empty-cell">No events recorded yet.</td></tr>';
      const current = new Set(events.map(eventKey));
      if (!firstEventLoad && $('voiceEnabled').checked) {
        const latest = events.filter((event) => !eventKeys.has(eventKey(event)) && String(event.Event || '').toLowerCase().includes('unknown person'));
        latest.reverse().forEach(() => speakAlert());
      }
      eventKeys = current;
      firstEventLoad = false;
    } catch (_) {}
  }

  function eventKey(event) { return `${event['Date and Time'] || ''}|${event.Event || ''}|${event['Track ID'] || ''}|${event.Camera || ''}`; }

  function speakAlert() {
    if (!('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const message = new SpeechSynthesisUtterance($('voiceMessage').value || 'Alert! Unknown person detected.');
    message.rate = 1;
    window.speechSynthesis.speak(message);
  }

  async function downloadCsv() {
    try {
      const response = await fetch(`${baseUrl()}/api/events/csv`, {headers: {'Authorization': `Bearer ${sessionToken}`}});
      if (!response.ok) throw new Error('Could not download event CSV.');
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a'); link.href = url; link.download = 'sentinel_events.csv'; link.click();
      URL.revokeObjectURL(url);
    } catch (error) { showToast(error.message); }
  }

  async function registerRemoteArduino() {
    if (!serialWriter || serialRegistered) return;
    try {
      await api('/api/arduino/feedback', {method: 'POST', body: {connected: true}});
      serialRegistered = true;
    } catch (_) {
      // The Arduino may be connected before surveillance starts; polling will retry later.
    }
  }

  async function connectArduino() {
    if (!('serial' in navigator)) {
      $('arduinoMessage').textContent = 'Web Serial is not available. Use Chrome or Edge on HTTPS on the computer connected to the Arduino.';
      showToast('Web Serial is not supported in this browser.');
      return;
    }
    try {
      // requestPort must be triggered directly by this button click.
      serialPort = await navigator.serial.requestPort();
      await serialPort.open({baudRate: 9600});
      serialWriter = serialPort.writable.getWriter();
      $('arduinoStatus').textContent = 'USB CONNECTED';
      $('arduinoStatus').dataset.connected = 'true';
      serialRegistered = false;
      await registerRemoteArduino();
      $('arduinoMessage').textContent = 'Arduino connected in your browser. Detection commands will be forwarded to the board.';
      $('connectArduino').textContent = '✓ ARDUINO CONNECTED';
      showToast('Arduino USB connection opened in this browser.');
      lastSerialCommand = null;
      if (serialPort.readable) serialReadTask = readArduinoLoop();
    } catch (error) {
      $('arduinoMessage').textContent = error.message;
      showToast(`Arduino connection: ${error.message}`);
    }
  }

  async function readArduinoLoop() {
    const decoder = new TextDecoder();
    let buffer = '';
    while (serialPort?.readable) {
      serialReader = serialPort.readable.getReader();
      try {
        while (true) {
          const {value, done} = await serialReader.read();
          if (done) break;
          buffer += decoder.decode(value, {stream: true});
          const lines = buffer.split(/\r?\n/);
          buffer = lines.pop() || '';
          for (const line of lines) {
            const valueText = line.trim();
            if (!valueText) continue;
            $('arduinoReturned').textContent = valueText;
            try { await api('/api/arduino/feedback', {method: 'POST', body: {value: valueText}}); } catch (_) {}
          }
        }
      } catch (error) {
        if (serialPort) $('arduinoMessage').textContent = `Serial read stopped: ${error.message}`;
      } finally {
        try { serialReader.releaseLock(); } catch (_) {}
        serialReader = null;
      }
    }
  }

  async function writeArduino(code) {
    if (!serialWriter || lastSerialCommand === code) return;
    try {
      await serialWriter.write(new TextEncoder().encode(`${code}\n`));
      lastSerialCommand = code;
      $('arduinoSent').textContent = code;
    } catch (error) { $('arduinoMessage').textContent = `Serial write failed: ${error.message}`; }
  }

  async function testArduino(code) {
    try {
      await api('/api/arduino/test', {method: 'POST', body: {code}});
      await writeArduino(code);
      showToast(`Arduino command ${code} sent.`);
      pollStatus();
    } catch (error) { showToast(error.message); }
  }

  async function disconnectArduino() {
    try {
      if (sessionToken && serialRegistered) await api('/api/arduino/feedback', {method: 'POST', body: {connected: false}});
      if (serialWriter) { await serialWriter.write(new TextEncoder().encode('0\n')); serialWriter.releaseLock(); }
      if (serialReader) { await serialReader.cancel(); }
      if (serialPort) await serialPort.close();
    } catch (_) {}
    serialPort = null; serialWriter = null; serialReader = null; serialReadTask = null; serialRegistered = false; lastSerialCommand = null;
    $('arduinoStatus').textContent = 'NOT CONNECTED';
    delete $('arduinoStatus').dataset.connected;
    $('connectArduino').textContent = '⌁ CONNECT ARDUINO (USB)';
    $('arduinoMessage').textContent = 'USB serial requires Chrome or Edge on HTTPS.';
  }

  async function signOut() {
    stopBrowserCapture();
    if (statusTimer) clearInterval(statusTimer);
    if (eventsTimer) clearInterval(eventsTimer);
    if (selectionTimer) clearInterval(selectionTimer);
    try { if (sessionToken) await api('/api/stop', {method: 'POST'}); } catch (_) {}
    await disconnectArduino();
    sessionToken = '';
    setConnection(false);
    showLogin();
  }

  function setUpEvents() {
    $('loginForm').addEventListener('submit', login);
    $('startButton').addEventListener('click', startSurveillance);
    $('stopButton').addEventListener('click', stopSurveillance);
    $('rgbStream').addEventListener('click', selectFromFrame);
    $('saveImageButton').addEventListener('click', saveSelected);
    $('clearSelectionButton').addEventListener('click', clearSelection);
    $('personForm').addEventListener('submit', addPerson);
    $('peopleList').addEventListener('click', (event) => {
      const button = event.target.closest('[data-delete-name]');
      if (button) deletePerson(button.dataset.deleteName, button.dataset.deleteBatch);
    });
    $('downloadCsv').addEventListener('click', downloadCsv);
    $('connectArduino').addEventListener('click', connectArduino);
    document.querySelectorAll('[data-arduino]').forEach((button) => button.addEventListener('click', () => testArduino(button.dataset.arduino)));
    $('signOutButton').addEventListener('click', signOut);
    $('settingsButton').addEventListener('click', () => {
      const nextUrl = prompt('Vercel API gateway URL', apiBase || 'https://your-gateway.vercel.app');
      if (nextUrl && /^https?:\/\//i.test(nextUrl.trim())) {
        apiBase = nextUrl.trim().replace(/\/$/, '');
        localStorage.setItem('sentinel_api_base', apiBase);
        showToast('Backend URL updated. Sign in again to reconnect.');
        signOut();
        $('apiBase').value = apiBase;
      }
    });
    $('confidence').addEventListener('input', () => $('confidenceValue').textContent = clampNumber($('confidence').value, .05, .99, .4).toFixed(2));
    $('matchThreshold').addEventListener('input', () => $('thresholdValue').textContent = clampNumber($('matchThreshold').value, .1, .99, .42).toFixed(2));
    $('saveKey').addEventListener('input', () => $('saveKeyBadge').textContent = ($('saveKey').value || 's').slice(0,1).toUpperCase());
    $('cameraLayout').addEventListener('change', (event) => { $('saveKeyBadge').textContent = $('saveKey').value.toUpperCase(); });
    document.addEventListener('keydown', (event) => {
      if (event.key.toLowerCase() === ($('saveKey').value || 's').toLowerCase() && !['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName) && cameraStream) {
        event.preventDefault(); saveSelected();
      }
    });
    window.addEventListener('beforeunload', () => { stopBrowserCapture(); });
  }

  function updateClock() {
    $('clock').textContent = new Date().toLocaleTimeString([], {hour12: false});
  }

  function init() {
    setUpEvents();
    updateClock();
    setInterval(updateClock, 1000);
    if (configuredApiBase) {
      apiBase = configuredApiBase;
      localStorage.setItem('sentinel_api_base', apiBase);
    }
    if (apiBase) $('apiBase').value = apiBase;
    setConnection(false);
    if ('serial' in navigator) $('arduinoMessage').textContent = 'Chrome / Edge Web Serial available. Connect this PC’s USB Arduino here.';
  }

  document.addEventListener('DOMContentLoaded', init);
})();
