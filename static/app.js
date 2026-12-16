'use strict';
const $ = (id) => document.getElementById(id);
const root = document.querySelector('main'),
  thread = $('thread'),
  settingsPanel = $('panel');
const setIcon = (el, id, label) => {
  el.querySelector('use').setAttribute('href', '#' + id);
  el.setAttribute('aria-label', label);
  el.title = label;
};
const key = Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) =>
  n.toString(16).padStart(2, '0'),
).join('');
const secure = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;
let ws,
  online = false,
  statusInfo = {},
  mode = '',
  busy = false,
  waiting = false,
  active = null,
  recorded = [],
  mic,
  context,
  analyser,
  worklet,
  source;
let micRequest = 0,
  playing = false,
  playAt = 0,
  nodes = new Set(),
  level = 0,
  activity = '',
  alertTimer,
  fallbackTimer,
  review = null;
let sessionHasHistory = false,
  suppressAudio = false,
  wake;
let arming = false,
  callAccepted = false,
  micMuted = false,
  preRoll = [],
  lastPong = 0,
  checkTimer;
function ping() {
  if (!online) {
    connect();
    return;
  }
  if (checkTimer) return;
  const current = ws;
  if (!send({ type: 'ping' })) return;
  checkTimer = setTimeout(() => {
    checkTimer = null;
    if (current === ws && Date.now() - lastPong > 10500) {
      finishMic(false);
      stopAudio();
      endBubble('Connection lost');
      online = false;
      render();
      current.close();
      connect();
    }
  }, 11000);
}
const send = (data) => {
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(typeof data === 'object' && !(data instanceof Int16Array) ? JSON.stringify(data) : data);
    return true;
  }
  return false;
};
const ready = () => online && statusInfo.ready;
const canCall = () => ready() && secure && statusInfo.live;
const canSetupTavily = () => location.protocol === 'https:' && statusInfo.tavily_setup === true;
const hasTavily = () => statusInfo.search_provider === 'tavily';
const stopSignal = () => {
  send({ type: 'stop' });
  stopAudio();
  endBubble('Stopped');
  render();
};
let preferredVoice = 'lessac',
  replyLanguage = 'auto',
  englishVoice = 'lessac',
  preview = null;
try {
  $('autoSearch').checked = localStorage.getItem('fish.autoSearch') !== 'false';
  preferredVoice = localStorage.getItem('fish.replyVoice') || preferredVoice;
  replyLanguage = localStorage.getItem('fish.language') || 'auto';
  englishVoice = localStorage.getItem('fish.englishVoice') || preferredVoice;
} catch {}
function populateVoices() {
  const voices = Object.entries(statusInfo.voices || {});
  const select = $('voice');
  const languages = Object.entries(statusInfo.languages || {});
  $('languageLink').hidden = $('languageSetting').hidden = !languages.length;
  if (languages.length) {
    if (!statusInfo.languages[replyLanguage]) replyLanguage = 'auto';
    if (!statusInfo.voices[englishVoice] || languageOf(englishVoice) !== 'en') englishVoice = 'lessac';
    $('languageTitle').textContent = 'Reply language · ' + languages.length + ' languages';
    for (const menu of [$('language'), $('languageMenu')]) {
      menu.replaceChildren(new Option('Auto · Follow conversation', 'auto'));
      const group = document.createElement('optgroup');
      group.label = languages.length + ' reply languages';
      for (const [code, info] of languages) group.append(new Option(info.name, code));
      menu.append(group);
    }
  }
  select.disabled = !voices.length;
  if (!voices.length) {
    select.replaceChildren(new Option(ready() ? 'Unavailable' : 'Loading…', ''));
    return;
  }
  const groups = new Map();
  for (const [id, label] of voices) {
    const engine = voiceEngine(id);
    if (!groups.has(engine)) {
      const group = document.createElement('optgroup');
      group.label = engine;
      groups.set(engine, group);
    }
    groups.get(engine).append(new Option(label, id));
  }
  select.replaceChildren(...groups.values());
  select.value = voices.some(([id]) => id === preferredVoice) ? preferredVoice : voices[0][0];
  showVoice();
}
function voiceEngine(id) {
  if (statusInfo.kokoro?.includes(id)) return 'Kokoro';
  return id.endsWith('-high') ? 'Piper High' : 'Piper';
}
function languageOf(voice) {
  return Object.entries(statusInfo.languages || {}).find(([, data]) => data.voice === voice)?.[0] || 'en';
}
function changeLanguage(code) {
  const selections = statusInfo.languages;
  if (!selections || (code !== 'auto' && !selections[code])) return;
  replyLanguage = code;
  $('voice').value = code === 'auto' || code === 'en' ? englishVoice : selections[code].voice;
  saveChoice();
}
function saveChoice() {
  stopPreview();
  $('voiceHint').hidden = true;
  preferredVoice = $('voice').value;
  if (languageOf(preferredVoice) === 'en') englishVoice = preferredVoice;
  try {
    localStorage.setItem('fish.replyVoice', preferredVoice);
    localStorage.setItem('fish.language', replyLanguage);
    localStorage.setItem('fish.englishVoice', englishVoice);
  } catch {}
  showVoice();
  configure();
}
$('language').onchange = $('languageMenu').onchange = (e) => changeLanguage(e.target.value);
function showSpeaker(speakingVoice) {
  const choices = statusInfo.languages || {};
  const autoVoice = replyLanguage === 'auto' && speakingVoice && choices[languageOf(speakingVoice)];
  $('languageLabel').textContent = autoVoice
    ? 'Auto · ' + autoVoice.name
    : choices[replyLanguage]?.name || 'Auto · ' + Object.keys(choices).length + ' languages';
  const voice = statusInfo.voices?.[autoVoice ? speakingVoice : $('voice').value];
  if (voice) $('voiceLink').querySelector('span').textContent = voice.split(' · ')[0];
}
function showVoice() {
  $('language').value = $('languageMenu').value = replyLanguage;
  showSpeaker();
  const id = $('voice').value;
  const voice = statusInfo.voices?.[id];
  if (!voice) return;
  $('engine').textContent =
    voiceEngine(id) + ' · ' + (voiceEngine(id) === 'Kokoro' ? '24' : '22.05') + ' kHz · DGX Spark';
}
const configure = () =>
  send({
    type: 'config',
    auto_search: statusInfo.auto_search === true && $('autoSearch').checked,
    think: $('reason').checked,
    prompt: $('prompt').value,
    speak: $('speech').checked,
    voice: $('voice').value || 'lessac',
    language: replyLanguage,
  });
const levels = document.querySelector('.levels');
for (let i = 0; i < 30; i++) levels.append(document.createElement('b'));
function notify(text, ms = 6500) {
  clearTimeout(alertTimer);
  $('alert').textContent = text;
  $('alert').hidden = !text;
  alertTimer = setTimeout(() => {
    $('alert').hidden = true;
  }, ms);
}
function render() {
  const live = mode === 'live',
    recording = mode === 'clip',
    callStatus = micMuted && !playing && !busy ? 'Mic muted' : activity || 'Listening';
  root.classList.toggle('ready', !!ready());
  root.classList.toggle('live', live);
  root.classList.toggle('recording', recording);
  root.classList.toggle('chat', !!thread.childElementCount);
  $('status').textContent = online ? (ready() ? 'DGX Spark' : 'DGX Spark · Starting up') : 'Reconnecting…';
  $('composer').hidden = !!mode;
  $('controls').hidden = !mode;
  $('cancel').hidden = live;
  $('micMute').hidden = !live;
  $('micMute').setAttribute('aria-pressed', String(micMuted));
  setIcon($('micMute'), micMuted ? 'micOff' : 'mic', micMuted ? 'Unmute microphone' : 'Mute microphone');
  $('orb').disabled = !ready();
  $('fresh').disabled = !thread.childElementCount && !mode;
  $('searchSetting').hidden = statusInfo.auto_search !== true;
  $('searchStatus').hidden = !ready() || $('searchSetting').hidden;
  $('searchStatus').textContent = !$('autoSearch').checked
    ? 'Search off'
    : hasTavily()
      ? 'Tavily'
      : 'Auto search';
  $('searchHelp').textContent = hasTavily()
    ? 'Sends queries to Tavily.'
    : 'Sends queries to Yahoo and Brave.';
  $('tavilyOpen').hidden = !canSetupTavily();
  $('tavilyOpen').querySelector('span').textContent = hasTavily() ? 'Tavily · Connected' : 'Connect Tavily';
  $('choices').hidden = !ready();
  $('headline').disabled = !ready() || !!mode || busy || playing;
  $('voiceLink').hidden = !ready() || $('voice').disabled;
  $('orb').setAttribute(
    'aria-label',
    mode || playing || busy
      ? 'Scatter particles'
      : secure
        ? canCall()
          ? 'Start voice chat'
          : 'Record voice message'
        : 'Upload an audio clip',
  );
  $('record').hidden = !secure || !statusInfo.live;
  $('record').disabled = !ready() || busy || playing;
  $('attach').hidden = !secure;
  $('attach').disabled = !ready() || busy || playing;
  $('preview').disabled = !online || $('voice').disabled || !!mode || arming || busy || playing;
  $('send').disabled = !ready();
  $('progress').hidden = !!ready() || !online || statusInfo.stage !== 'Downloading the model';
  $('progress').value = statusInfo.gb || 0;
  $('headline').textContent = !online
    ? 'Connecting…'
    : !ready()
      ? statusInfo.stage
      : live
        ? callStatus
        : recording
          ? 'Recording'
          : playing
            ? 'Speaking'
            : busy
              ? activity
              : !secure
                ? 'Upload an audio clip'
                : canCall()
                  ? 'Tap to talk'
                  : 'Send a voice message';
  $('caption').hidden = ready() && secure && !recording;
  $('caption').textContent = !online
    ? 'Checking your DGX Spark…'
    : !ready()
      ? !$('progress').hidden
        ? statusInfo.gb.toFixed(1) + ' of 72.4 GB on your DGX Spark'
        : 'Waiting for the DGX to finish setup.'
      : recording
        ? 'Tap the arrow to send.'
        : 'Use the private HTTPS link for the mic.';
  $('activity').textContent = live
    ? micMuted
      ? playing
        ? 'Speaking · Mic muted'
        : 'Mic muted'
      : callStatus
    : 'Recording';
  setIcon($('finish'), live ? 'callend' : 'up', live ? 'End call' : 'Send recording');
  setIcon(
    $('speaker'),
    $('speech').checked ? 'sound' : 'mute',
    $('speech').checked ? 'Mute replies' : 'Unmute replies',
  );
  if (busy || playing) setIcon($('send'), 'stop', busy ? 'Stop response' : 'Stop audio');
  else if (!secure) setIcon($('send'), 'upload', 'Upload audio');
  else if (canCall()) setIcon($('send'), 'wave', 'Start voice chat');
  else setIcon($('send'), 'mic', 'Record voice message');
  $('details').textContent =
    'Realtime1-Mini-Thinker · Q8_0 · DGX Spark. ' +
    (statusInfo.live ? 'Automatic turn detection.' : 'Voice calls starting up.') +
    ' 60-second clip limit.';
}
// The reader can leave the playback position without fighting auto-scroll.
let following = true,
  expectedScroll = 0,
  lastViewport = 0,
  lastHeight = 0,
  readingTop = 0,
  scrollFrame = 0,
  lastScrollTime = 0,
  focus = null;
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
function scroll() {
  if (!following || scrollFrame || !thread.childElementCount) return;
  scrollFrame = requestAnimationFrame((now) => {
    scrollFrame = 0;
    if (!following) return;
    const max = Math.max(0, thread.scrollHeight - thread.clientHeight);
    let target = max;
    if (focus?.spoken && focus.el.isConnected) {
      target = Math.min(max, Math.max(0, focus.el.offsetTop + focus.line - thread.clientHeight * 0.53));
    }
    const distance = target - thread.scrollTop;
    const elapsed = lastScrollTime ? now - lastScrollTime : 16;
    const settle = reduceMotion.matches || Math.abs(distance) < 5;
    lastScrollTime = settle ? 0 : now;
    thread.scrollTop = settle ? target : target - distance * Math.exp(-elapsed / 48);
    expectedScroll = thread.scrollTop;
    lastViewport = thread.clientWidth;
    lastHeight = thread.clientHeight;
    if (!settle) scroll();
  });
}
function follow(value) {
  if (following !== value) lastScrollTime = 0;
  following = value;
  root.classList.toggle('history', !value);
  thread.classList.toggle('reading', !value);
  $('latest').hidden = value;
  if (value) {
    expectedScroll = thread.scrollTop;
    scroll();
  } else readingTop = thread.scrollTop;
}
thread.addEventListener(
  'scroll',
  () => {
    // Window resizing and the onscreen keyboard can clamp the scroll position.
    if (settingsPanel.open || thread.clientWidth !== lastViewport || thread.clientHeight !== lastHeight) return;
    if (following && Math.abs(thread.scrollTop - expectedScroll) < 2) return;
    const gap = thread.scrollHeight - thread.clientHeight - thread.scrollTop;
    // Expanding the reading area can clamp scrollTop. Only a downward scroll
    // to the end (or an explicit tap on Latest) should leave history.
    if (following) {
      if (thread.scrollHeight > thread.clientHeight && gap > 12 && thread.scrollTop < expectedScroll - 2)
        follow(false);
    } else {
      if (thread.scrollTop > readingTop && gap < 4) follow(true);
      readingTop = thread.scrollTop;
    }
  },
  { passive: true },
);
// A short conversation may now fit completely, leaving no scroll event at the end.
thread.addEventListener('wheel', (e) => {
  if (!following && e.deltaY > 0 && thread.scrollHeight - thread.clientHeight - thread.scrollTop < 4)
    follow(true);
}, { passive: true });
$('latest').onclick = () => follow(true);
new ResizeObserver(() => {
  lastViewport = thread.clientWidth;
  lastHeight = thread.clientHeight;
  if (following) expectedScroll = thread.scrollTop;
  else readingTop = thread.scrollTop;
  if (focus?.turn) highlight(focus.turn, focus.offset, focus.spoken);
  scroll();
}).observe(thread);
// Keep the generated suffix out of the DOM, including the scrollable log and
// the accessibility tree. Only this function writes reply text into the page.
function reveal(m, through, spoken = false) {
  const end = Math.min(through, m.text.length);
  if (end <= m.shown) return;
  if (!m.shown) {
    m.el.classList.remove('loading');
    m.el.replaceChildren(m.copy);
    m.copy.append(document.createTextNode(''));
  }
  m.copy.firstChild.appendData(m.text.slice(m.shown, end));
  m.shown = end;
  highlight(m, end - 1, spoken);
}
// Locate the real wrapped line at a text offset, including after a viewport change.
function highlight(m, offset, spoken = false) {
  if (!m?.shown || !m.el.isConnected) return;
  const range = document.createRange();
  let pos = Math.max(0, Math.min(m.shown - 1, offset));
  while (pos && /\s/.test(m.text[pos])) pos--;
  range.setStart(m.copy.firstChild, pos);
  range.setEnd(m.copy.firstChild, pos + 1);
  const rect = range.getBoundingClientRect();
  if (!rect.height) return;
  const line = Math.round(rect.top + rect.height / 2 - m.copy.getBoundingClientRect().top);
  if (focus?.el !== m.el) {
    focus?.el.classList.remove('current');
    m.el.classList.add('current');
  }
  m.copy.style.setProperty('--line-y', line + 'px');
  focus = { el: m.el, line, offset: pos, spoken, turn: m };
  scroll();
}
function releaseLine() {
  showSpeaker();
  if (focus) focus.spoken = false;
  scroll();
}
function elem(tag, cls, txt) {
  const el = document.createElement(tag);
  el.className = cls;
  if (txt) el.textContent = txt;
  return el;
}
function button(id, label) {
  const el = elem('button', '');
  el.innerHTML = '<svg><use/></svg>';
  setIcon(el, id, label);
  return el;
}
function showSources({ query, queries, results, reused, provider }) {
  $('sourceHeading').textContent = reused ? 'Earlier web sources' : 'Web sources';
  $('sourceProvider').textContent =
    provider === 'tavily' ? 'Via Tavily' : provider === 'searxng' ? 'Via SearXNG' : '';
  $('sourceProvider').hidden = !$('sourceProvider').textContent;
  $('sourceQuery').textContent = (queries?.length ? queries : [query])
    .filter(Boolean)
    .map((term) => '“' + term + '”')
    .join('\n');
  const list = $('sourceList');
  list.replaceChildren();
  for (const result of results) {
    let url;
    try {
      url = new URL(result.url);
    } catch {
      continue;
    }
    if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password) continue;
    const link = elem('a', '');
    link.href = url.href;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.referrerPolicy = 'no-referrer';
    const site = elem('small', '', url.hostname.replace(/^www\./, ''));
    const stamp = result.published;
    if (/^\d{4}-\d{2}-\d{2}$/.test(stamp)) {
      const date = elem('time', '', stamp);
      date.dateTime = stamp;
      site.append(' · ', date);
    }
    link.append(site, elem('span', '', result.title));
    list.append(link);
  }
  $('sourcePanel').showModal();
}
$('closeSources').onclick = () => $('sourcePanel').close();
function endBubble(note, meta) {
  if (!active) return;
  const m = active;
  // Server completion can precede audible playback by several sentences.
  if (meta && playing) {
    m.done = meta;
    return;
  }
  if (meta) reveal(m, m.text.length); // Text-only or failed speech.
  else m.text = m.text.slice(0, m.shown); // Drop the unheard part on cancellation.
  active = null;
  busy = false;
  waiting = false;
  if (!m.text) {
    m.el.remove();
    if (note) {
      if (!m.input.isConnected) thread.append(m.input);
      m.input.append(elem('div', 'meta', note));
    }
  } else {
    const row = elem('div', 'meta');
    if (m.sounds.length) {
      const btn = button('play', 'Replay reply');
      btn.append(document.createTextNode('Replay'));
      btn.onclick = () => replay(m.sounds, m.rate, m);
      row.append(btn);
    }
    if (m.sources) {
      const n = m.sources.results.length;
      const btn = button('globe', 'View web sources');
      btn.className = 'sources';
      btn.append(document.createTextNode(n + (n === 1 ? ' source' : ' sources')));
      btn.onclick = () => showSources(m.sources);
      row.append(btn);
    }
    if (meta?.limited) row.append(elem('span', '', 'Limit reached'));
    if (note) row.append(elem('span', '', note));
    m.el.append(row);
  }
  activity = playing ? 'Speaking' : 'Listening';
  render();
  if (!playing) highlight(m, m.shown);
  scroll();
}
function begin(e) {
  stopAudio();
  endBubble('Interrupted');
  if (document.hidden) {
    send({ type: 'stop' });
    return;
  }
  busy = waiting = true;
  suppressAudio = false;
  focus?.el.classList.remove('current');
  focus = null;
  follow(true);
  const bubble = elem('div', 'bubble user', e.text);
  if (e.seconds) {
    const clip = review;
    review = null;
    if (clip) {
      const play = button('play', 'Replay voice message');
      play.className = 'clip';
      play.append(document.createTextNode('Play my message'));
      play.onclick = () => replay([clip], 16000);
      bubble.append(play);
    }
  }
  const reply = elem(
    'div',
    'bubble fish loading',
    e.seconds && !$('reason').checked ? 'Listening…' : 'Thinking…',
  );
  if (bubble.hasChildNodes()) thread.append(bubble);
  thread.append(reply);
  const copy = elem('div', 'lyrics');
  copy.dir = 'auto';
  active = {
    el: reply,
    copy,
    input: bubble,
    text: '',
    shown: 0,
    audioEnd: 0,
    sounds: [],
    cues: [],
    voice: e.voice,
    rate: e.sample_rate || 22050,
  };
  activity = 'Thinking';
  render();
  scroll();
}
function onMessage(data) {
  if (data instanceof ArrayBuffer) {
    if (active && !suppressAudio && $('speech').checked) {
      const pcm = new Int16Array(data);
      const cue = active.cue || { start: active.audioEnd, end: active.text.length };
      active.cue = null;
      active.audioEnd = cue.end;
      schedule(pcm, active.rate, active, cue);
    }
    return;
  }
  const e = JSON.parse(data);
  switch (e.type) {
    case 'connected':
      online = true;
      lastPong = Date.now();
      statusInfo = e;
      populateVoices();
      configure();
      openSearchLink();
      if (sessionHasHistory && !e.remembered) {
        thread.append(elem('p', 'note', 'Reconnected · Starting a new conversation.'));
        sessionHasHistory = false;
      }
      break;
    case 'searching':
      if (active && waiting) {
        activity = e.reading ? 'Reading sources' : e.round > 1 ? 'Searching deeper' : 'Searching';
        active.el.textContent = e.reading ? 'Reading ' + e.query + '…' : activity + ' for “' + e.query + '”…';
        scroll();
      }
      break;
    case 'sources':
      if (active && waiting) {
        active.sources = e;
        activity = e.reused ? 'Reviewing earlier results' : 'Reading results';
        active.el.textContent = activity + '…';
        scroll();
      }
      break;
    case 'begin':
      begin(e);
      break;
    case 'pong':
      clearTimeout(checkTimer);
      checkTimer = null;
      lastPong = Date.now();
      return;
    case 'listening':
      if (mode !== 'live') return;
      callAccepted = true;
      for (const buf of preRoll) send(buf);
      preRoll = [];
      activity = 'Listening';
      break;
    case 'hearing':
      suppressAudio = true;
      stopAudio();
      endBubble('Interrupted');
      activity = 'Hearing you';
      break;
    case 'cue':
      if (active && !suppressAudio && $('speech').checked) active.cue = e;
      return;
    case 'speech_error':
      if (active) {
        active.cue = null;
        active.audioEnd = e.end ?? active.text.length;
        if (!playing) reveal(active, active.audioEnd);
      }
      notify('Couldn’t play this part of the reply. Try a different voice in Settings.');
      return;
    case 'delta':
      if (active && e.text) {
        active.text += e.text;
        if (waiting) {
          waiting = false;
          activity = 'Replying';
          active.el.textContent = 'Replying…';
          render();
        }
        if (suppressAudio || !$('speech').checked || statusInfo.voice === false || !context) {
          reveal(active, active.text.length);
        }
      }
      return;
    case 'done':
      sessionHasHistory = true;
      endBubble('', e);
      break;
    case 'error':
      review = null;
      stopAudio();
      endBubble('Couldn’t answer');
      notify(e.message);
      if (mode === 'live' && !e.search && !e.message.includes('hear')) finishMic(false);
      break;
    case 'stopped':
      if (active) stopAudio();
      endBubble('Stopped');
      break;
    default:
      return;
  }
  render();
}
function connect() {
  if (ws && ws.readyState < 2) return;
  const s = new WebSocket(
    (location.protocol === 'https:' ? 'wss:' : 'ws:') + '//' + location.host + '/chat?s=' + key,
  );
  ws = s;
  s.binaryType = 'arraybuffer';
  s.onmessage = (e) => {
    if (ws === s) onMessage(e.data);
  };
  s.onclose = () => {
    if (ws !== s) return;
    online = false;
    clearTimeout(checkTimer);
    checkTimer = null;
    finishMic(false);
    stopAudio();
    endBubble('Connection lost');
    render();
    clearTimeout(fallbackTimer);
    fallbackTimer = setTimeout(connect, 2800);
  };
}
setInterval(ping, 20000);
setInterval(async () => {
  if (online && (!statusInfo.ready || !statusInfo.live)) {
    try {
      const r = await fetch('/health', { cache: 'no-store' });
      if (r.ok) {
        statusInfo = await r.json();
        if ($('voice').disabled && statusInfo.voice) {
          populateVoices();
          configure();
        }
        render();
      }
    } catch {}
  }
}, 7000);
function unlock() {
  if (!context || context.state === 'closed') {
    const C = window.AudioContext || window.webkitAudioContext;
    context = new C();
    analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0.46;
    const silent = context.createBufferSource();
    silent.buffer = context.createBuffer(1, 1, context.sampleRate);
    silent.connect(context.destination);
    silent.start();
  }
  if (context.state !== 'running') context.resume().catch(() => {});
}
function stopAudio() {
  for (const node of nodes) {
    node.onended = null;
    try {
      node.stop();
      node.disconnect();
    } catch {}
  }
  nodes.clear();
  playAt = 0;
  if (playing) {
    playing = false;
    releaseLine();
    send({ type: 'playing', value: false });
    activity = busy ? 'Replying' : 'Listening';
  }
  render();
}
function switchToText() {
  stopAudio();
  if (!active) return;
  active.cue = null;
  reveal(active, active.text.length);
  if (active.done) endBubble('', active.done);
}
function audioNode(pcm, rate) {
  const buffer = context.createBuffer(1, pcm.length, rate);
  const ch = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const node = context.createBufferSource();
  node.buffer = buffer;
  node.connect(context.destination);
  node.connect(analyser);
  return node;
}
// Voice engines give phrase offsets in UTF-16, without per-word timestamps.
// Precompute boundaries once per phrase. Never split an emoji or combining mark.
function wordCues(turn, cue, buffer) {
  const text = turn.text.slice(cue.start, cue.end);
  const spans = [];
  if (Intl.Segmenter) {
    const lang = languageOf(cue.voice || turn.voice);
    const words = new Intl.Segmenter(lang, { granularity: 'word' });
    for (const { index, segment, isWordLike } of words.segment(text)) {
      if (isWordLike || /\p{Extended_Pictographic}/u.test(segment)) spans.push({ index, segment });
    }
    if (!spans.length) {
      const glyphs = new Intl.Segmenter(lang, { granularity: 'grapheme' });
      for (const { index, segment } of glyphs.segment(text)) {
        if (segment.trim()) spans.push({ index, segment });
      }
    }
  } else {
    for (const match of text.matchAll(/\p{Script=Han}\p{M}*|[^\s\p{Script=Han}]+/gu)) {
      spans.push({ index: match.index, segment: match[0] });
    }
  }
  // Ignore quiet lead-in and pauses when estimating how much speech has
  // played. Silent buffers fall back to their scheduled duration.
  const pcm = buffer.getChannelData(0);
  const step = Math.max(1, Math.round(buffer.sampleRate * 0.01));
  const voiced = [];
  for (let i = 0; i < pcm.length; i += step) {
    const end = Math.min(i + step, pcm.length);
    let energy = 0;
    for (let j = i; j < end; j++) energy += pcm[j] * pcm[j];
    if (energy > (end - i) * 0.000025) voiced.push(i / buffer.sampleRate);
  }
  let total = 0;
  for (const span of spans) {
    span.at = total;
    total += Math.sqrt(Array.from(span.segment).length);
  }
  return spans.map(({ at }, i) => ({
    time: voiced.length ? voiced[Math.floor((at / total) * voiced.length)] : (at / total) * buffer.duration,
    end: cue.start + (spans[i + 1]?.index ?? text.length),
  }));
}
function schedule(pcm, rate, turn, cue) {
  if (!context || !pcm.length) return;
  const node = audioNode(pcm, cue?.sample_rate || rate);
  if (context.state !== 'running') {
    context.resume().catch(() => {
      if (!nodes.has(node)) return;
      suppressAudio = true;
      switchToText();
      notify('Couldn’t resume audio. Tap the speaker to try again.');
    });
  }
  nodes.add(node);
  playAt = Math.max(playAt, context.currentTime + 0.025);
  node.turn = turn;
  node.cue = cue;
  node.words = cue ? wordCues(turn, cue, node.buffer) : [];
  node.nextWord = 0;
  node.begins = playAt;
  node.onended = () => {
    if (!nodes.delete(node)) return;
    node.disconnect();
    if (turn && turn === active) {
      // Only completed clips can be replayed. A stopped node never reaches here.
      turn.sounds.push(pcm);
      turn.cues.push(cue);
      reveal(turn, cue.end, true);
    }
    if (nodes.size) return;
    playing = false;
    releaseLine();
    send({ type: 'playing', value: false });
    if (turn && turn === active) {
      reveal(turn, turn.audioEnd);
      if (turn.done) endBubble('', turn.done);
    }
    activity = busy ? 'Replying' : 'Listening';
    render();
  };
  node.start(playAt);
  playAt += node.buffer.duration;
  if (!playing) {
    playing = true;
    if (turn) showSpeaker(cue?.voice || turn.voice);
    send({ type: 'playing', value: true });
    activity = 'Speaking';
    render();
  }
}
function replay(chunks, rate, turn) {
  unlock();
  if (busy) stopSignal();
  stopAudio();
  if (turn) follow(true);
  chunks.forEach((chunk, i) => schedule(chunk, rate, turn, turn?.cues[i]));
}
function capture(buf) {
  if (!mode) return;
  // Silence keeps turn detection running. Gate frames already queued by the worklet too.
  if (micMuted) buf.fill(0);
  let p = 0;
  for (let i = 0; i < buf.length; i++) p += buf[i] * buf[i];
  level = Math.min(1, Math.sqrt(p / buf.length) / 3800);
  if (mode === 'live') {
    if (!online || ws.bufferedAmount > 200000) {
      finishMic(false);
      notify('Slow connection. Start a new call when the connection improves.');
      return;
    }
    if (!callAccepted) {
      if (preRoll.length >= 100) {
        finishMic(false);
        notify('The call took too long to connect. Try again.');
        return;
      }
      preRoll.push(buf);
      return;
    }
    send(buf);
  } else {
    recorded.push(buf);
    $('activity').textContent = (recorded.length * 0.08).toFixed(1) + 's';
    if (recorded.length >= 750) finishMic(true);
  }
}
function toggleMicrophone() {
  if (mode !== 'live' || !mic || !worklet) return;
  micMuted = !micMuted;
  for (const track of mic.getAudioTracks()) track.enabled = !micMuted;
  worklet.port.postMessage({ muted: micMuted });
  if (micMuted) {
    level = 0;
    preRoll = [];
  }
  render();
}
async function startMic(live) {
  if (!ready() || mode || arming) return;
  if (!secure) {
    $('file').click();
    return;
  }
  if (live && !canCall()) live = false;
  unlock();
  stopAudio();
  if (busy) stopSignal();
  const ticket = ++micRequest;
  arming = true;
  try {
    notify('');
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (ticket !== micRequest || !online || document.hidden) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    mic = stream;
    await context.resume();
    if (!context._captureReady) {
      await context.audioWorklet.addModule('/static/mic.js');
      context._captureReady = true;
    }
    if (ticket !== micRequest) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    source = context.createMediaStreamSource(mic);
    worklet = new AudioWorkletNode(context, 'capture', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    recorded = [];
    preRoll = [];
    callAccepted = false;
    mode = live ? 'live' : 'clip';
    activity = live ? 'Connecting…' : 'Recording';
    if (live) send({ type: 'call' });
    worklet.port.onmessage = (e) => capture(e.data);
    source.connect(worklet);
    source.connect(analyser);
    worklet.connect(context.destination);
    stream.getAudioTracks()[0].onended = () => {
      if (mode) finishMic(false);
    };
    if (navigator.wakeLock)
      navigator.wakeLock
        .request('screen')
        .then((w) => {
          if (mode) wake = w;
          else w.release();
        })
        .catch(() => {});
    render();
  } catch (err) {
    if (ticket !== micRequest) return;
    finishMic(false);
    notify(
      err.name === 'NotAllowedError'
        ? 'Allow microphone access in your browser’s website settings and try again.'
        : 'Microphone unavailable. Try uploading an audio clip.',
    );
  } finally {
    if (ticket === micRequest) arming = false;
  }
}
function finishMic(commit) {
  ++micRequest;
  arming = false;
  micMuted = false;
  preRoll = [];
  callAccepted = false;
  const previous = mode;
  mode = '';
  activity = '';
  level = 0;
  if (worklet) worklet.port.onmessage = null;
  worklet?.disconnect();
  source?.disconnect();
  worklet = source = null;
  mic?.getTracks().forEach((t) => t.stop());
  mic = null;
  wake?.release().catch(() => {});
  wake = null;
  if (previous === 'live') {
    send({ type: 'hangup' });
    stopAudio();
    endBubble('Call ended');
  }
  if (previous === 'clip' && commit) {
    const pcm = new Int16Array(recorded.length * 1280);
    recorded.forEach((b, i) => pcm.set(b, i * 1280));
    sendClip(pcm);
  }
  recorded = [];
  render();
}
function sendClip(pcm) {
  if (pcm.length < 2400) {
    notify('Record a little more before sending.');
    return;
  }
  review = pcm;
  if (!send(pcm)) {
    review = null;
    notify('Reconnecting. Please send the recording again.');
  }
}
$('file').onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  if (file.size > 25000000) {
    notify('Choose a smaller audio file, up to 25 MB.');
    return;
  }
  try {
    unlock();
    notify('Decoding audio…');
    const audio = await context.decodeAudioData(await file.arrayBuffer());
    if (audio.duration > 60) {
      notify('Choose a clip up to 60 seconds long.');
      return;
    }
    const off = new OfflineAudioContext(1, Math.ceil(audio.duration * 16000), 16000);
    const src = off.createBufferSource();
    src.buffer = audio;
    src.connect(off.destination);
    src.start();
    const result = await off.startRendering();
    notify('');
    sendClip(
      Int16Array.from(result.getChannelData(0), (v) =>
        Math.max(-32768, Math.min(32767, Math.round(v * 32767))),
      ),
    );
  } catch {
    notify('Couldn’t read that audio. Try an M4A, WAV or MP3 file.');
  }
};
function startTalk() {
  if (ready() && !mode && !busy && !playing && !arming) startMic(canCall());
}
$('send').onclick = () => {
  if (busy || playing) {
    suppressAudio = true;
    stopSignal();
  } else startTalk();
};
$('headline').onclick = startTalk;
$('record').onclick = () => startMic(false);
$('attach').onclick = () => {
  unlock();
  $('file').click();
};
$('cancel').onclick = () => finishMic(false);
$('micMute').onclick = toggleMicrophone;
$('finish').onclick = () => finishMic(true);
let changingTavily = false;
function tavilyControls() {
  const removing = !$('tavilyConfirm').hidden;
  $('tavilyHeading').textContent = removing
    ? 'Disconnect Tavily?'
    : hasTavily()
      ? 'Tavily connected'
      : 'Connect Tavily';
  $('tavilyKey').disabled = changingTavily;
  $('saveTavily').disabled = changingTavily || !$('tavilyKey').value.trim();
  $('saveTavily').textContent =
    changingTavily && !removing ? 'Verifying…' : hasTavily() ? 'Verify and replace' : 'Verify and connect';
  $('disconnectTavily').hidden = !hasTavily();
  $('confirmDisconnect').textContent = changingTavily && removing ? 'Disconnecting…' : 'Disconnect';
  for (const id of ['tavilyOpen', 'disconnectTavily', 'keepTavily', 'confirmDisconnect']) {
    $(id).disabled = changingTavily;
  }
}
function tavilyView(removing) {
  $('tavilyKey').value = '';
  $('tavilyMessage').hidden = true;
  $('tavilyMessage').textContent = '';
  $('tavilyEditor').hidden = removing;
  $('tavilyConfirm').hidden = !removing;
  tavilyControls();
}
function openTavily() {
  if (!canSetupTavily() || changingTavily || $('tavilyPanel').open) return;
  stopPreview();
  tavilyView(false);
  $('tavilyPanel').showModal();
}
function openSearchLink() {
  if (location.hash !== '#search' || !canSetupTavily()) return;
  history.replaceState(history.state, '', location.pathname + location.search);
  openTavily();
}
async function changeTavily(removing) {
  if (!canSetupTavily() || changingTavily || !$('tavilyPanel').open) return;
  if (removing ? $('tavilyConfirm').hidden : $('saveTavily').disabled) return;
  changingTavily = true;
  $('tavilyMessage').hidden = true;
  let error = 'Couldn’t reach your DGX Spark. Check your connection and try again.';
  try {
    const request = fetch('/settings/tavily', {
      method: removing ? 'DELETE' : 'POST',
      mode: 'same-origin',
      redirect: 'error',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: removing ? undefined : JSON.stringify({ key: $('tavilyKey').value.trim() }),
    });
    $('tavilyKey').value = '';
    tavilyControls();
    const response = await request;
    const data = await response.json();
    if (!response.ok || data.search_provider !== (removing ? 'searxng' : 'tavily')) {
      error = data.message || 'Couldn’t update Tavily. Please try again.';
      return;
    }
    statusInfo.search_provider = data.search_provider;
    error = '';
    $('tavilyPanel').close();
    render();
    if (!$('panel').open) notify(removing ? 'Tavily disconnected.' : 'Tavily connected.');
  } catch {
    // Network and response details can contain secrets. Only show the safe message.
  } finally {
    changingTavily = false;
    $('tavilyKey').value = '';
    tavilyControls();
    if (error && $('tavilyPanel').open) {
      $('tavilyMessage').textContent = error;
      $('tavilyMessage').hidden = false;
    }
  }
}
$('tavilyOpen').onclick = openTavily;
$('closeTavily').onclick = () => $('tavilyPanel').close();
$('tavilyPanel').onclose = () => tavilyView(false);
$('tavilyKey').oninput = tavilyControls;
$('tavilyKey').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.isComposing) changeTavily(false);
};
$('saveTavily').onclick = () => changeTavily(false);
$('disconnectTavily').onclick = () => {
  tavilyView(true);
  $('keepTavily').focus();
};
$('keepTavily').onclick = () => {
  tavilyView(false);
  $('disconnectTavily').focus();
};
$('confirmDisconnect').onclick = () => changeTavily(true);
window.addEventListener('hashchange', openSearchLink);
$('autoSearch').onchange = () => {
  try {
    localStorage.setItem('fish.autoSearch', String($('autoSearch').checked));
  } catch {}
  configure();
  render();
};
window.addEventListener('storage', (e) => {
  if (e.key !== 'fish.autoSearch') return;
  $('autoSearch').checked = e.newValue !== 'false';
  configure();
  render();
});
$('speaker').onclick = () => {
  $('speech').checked = !$('speech').checked;
  toggleVoice();
};
function toggleVoice() {
  suppressAudio = !$('speech').checked;
  if (suppressAudio) switchToText();
  else unlock();
  configure();
  render();
}
$('speech').onchange = toggleVoice;
function previewState(icon, label) {
  setIcon($('preview'), icon, label === 'Preview' ? 'Preview voice' : label + ' voice preview');
  $('preview').querySelector('span').textContent = label;
}
function stopPreview() {
  if (!preview) return;
  preview.controller.abort();
  if (preview.node) {
    preview.node.onended = null;
    preview.node.stop();
    preview.node.disconnect();
  }
  preview = null;
  previewState('play', 'Preview');
}
$('voice').onchange = () => {
  if (replyLanguage !== 'auto') replyLanguage = languageOf($('voice').value);
  saveChoice();
};
$('preview').onclick = async () => {
  if (preview) return stopPreview();
  $('voiceHint').hidden = true;
  const request = { controller: new AbortController() };
  preview = request;
  previewState('stop', 'Cancel');
  try {
    unlock();
    const r = await fetch('/voice-preview/' + encodeURIComponent($('voice').value), {
      signal: request.controller.signal,
    });
    if (!r.ok) throw new Error('Preview unavailable');
    const pcm = new Int16Array(await r.arrayBuffer());
    if (preview !== request) return;
    const node = audioNode(pcm, Number(r.headers.get('X-Sample-Rate')) || 22050);
    request.node = node;
    node.onended = stopPreview;
    node.start();
    previewState('stop', 'Stop');
  } catch {
    if (preview !== request) return;
    stopPreview();
    $('voiceHint').textContent = 'Couldn’t play this preview. Try again.';
    $('voiceHint').hidden = false;
  }
};
function onBackdrop(event) {
  if (event.target !== settingsPanel) return false;
  const rect = settingsPanel.getBoundingClientRect();
  return event.clientX < rect.left || event.clientX > rect.right ||
    event.clientY < rect.top || event.clientY > rect.bottom;
}
let pressedOutside = false;
settingsPanel.addEventListener('pointerdown', (event) => {
  pressedOutside = event.button === 0 && onBackdrop(event);
});
settingsPanel.addEventListener('click', (event) => {
  if (pressedOutside && onBackdrop(event)) settingsPanel.close();
  pressedOutside = false;
});
$('voiceLink').onclick = $('settings').onclick = () => {
  $('voiceHint').hidden = true;
  pressedOutside = false;
  settingsPanel.showModal();
  $('settingsBody').scrollTop = 0;
};
$('dismiss').onclick = $('done').onclick = () => $('panel').close();
$('panel').onclose = () => {
  stopPreview();
  configure();
  render();
};
$('fresh').onclick = () => {
  if (thread.childElementCount || mode) $('clear').showModal();
};
$('keep').onclick = () => $('clear').close();
$('confirm').onclick = () => {
  $('clear').close();
  finishMic(false);
  stopAudio();
  endBubble();
  send({ type: 'reset' });
  $('sourceList').replaceChildren();
  $('sourceQuery').textContent = '';
  thread.replaceChildren();
  focus = null;
  follow(true);
  sessionHasHistory = false;
  review = null;
  notify('');
  render();
};
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopPreview();
    if (mode || mic || arming) finishMic(false);
    if (active) stopSignal();
    stopAudio();
    suppressAudio = true;
  } else ping();
});
window.addEventListener('pagehide', () => {
  $('tavilyKey').value = '';
  finishMic(false);
  stopAudio();
  endBubble('Stopped');
  ws?.close();
});
window.addEventListener('pageshow', connect);
window.addEventListener('online', ping);
function fitViewport() {
  const height = Math.round(window.visualViewport?.height || innerHeight);
  root.style.height = height + 'px';
  settingsPanel.style.setProperty('--viewport-height', height + 'px');
  root.classList.toggle('compact', height <= 550);
  scroll();
}
window.visualViewport?.addEventListener('resize', fitViewport);
fitViewport();
connect();
render();

// Evaluate the actual Web Audio playhead, including during queued playback.
function playbackLevel() {
  const playhead = context.getOutputTimestamp?.().contextTime || context.currentTime;
  for (const node of nodes) {
    const t = playhead - node.begins;
    if (t < 0 || t >= node.buffer.duration) continue;
    let current;
    while (node.words[node.nextWord]?.time <= t) current = node.words[node.nextWord++];
    if (current) {
      if (!node.announced) {
        showSpeaker(node.cue.voice || node.turn.voice);
        node.announced = true;
      }
      if (node.turn === active) reveal(node.turn, current.end, true);
      else highlight(node.turn, current.end - 1, true);
    }
    const samples = node.buffer.getChannelData(0),
      i = Math.floor(t * node.buffer.sampleRate);
    const end = Math.min(i + 400, samples.length);
    let energy = 0;
    for (let j = i; j < end; j++) energy += samples[j] * samples[j];
    return Math.min(1, Math.sqrt(energy / (end - i)) * 6);
  }
  return 0;
}

createOrb($('orb'), {
  activate: startTalk,
  motion: reduceMotion,
  levels,
  state() {
    const output = playing ? playbackLevel() : 0;
    return { mode, analyser, input: level, output, playing, thinking: busy && waiting };
  },
});
