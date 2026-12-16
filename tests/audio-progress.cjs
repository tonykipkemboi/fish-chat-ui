'use strict';
// node tests/audio-progress.cjs [chromium|webkit]
// Local mobile QA only. All network traffic is intercepted; simulated Web Audio
// lets us freeze playback before, between, and after PCM chunks independently
// of the network and animation clocks. No mic, disk credentials or external APIs.
const assert = require('node:assert/strict');
const path = require('node:path'),
  fs = require('node:fs');
const pw = require('playwright-core');
const artifacts = path.resolve(__dirname, '../output/playwright');
fs.mkdirSync(artifacts, { recursive: true });
const root = path.resolve(__dirname, '../static'),
  host = 'https://fish.example.test';
const types = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
};
const segments = [
  'The bright orange kayak bounced on the lake while the wind moved steadily over the tall reeds. ',
  'At sundown we paddled past an island covered with pine trees and followed a little bird across the bay. ',
  'The distant shore was covered in stars reflected in the water. A yellow lantern flashed from the dock. ',
  'The moment we reached the quiet path back through the pines, my sister turned and whispered watermelon.',
];
const expected = segments.join('');
function manualClock() {
  const sources = new Set();
  let now = 0;
  class AudioContext {
    constructor() {
      this.state = 'running';
      this.sampleRate = 48000;
      this.destination = {};
    }
    get currentTime() {
      return now;
    }
    resume() {
      return Promise.resolve();
    }
    createAnalyser() {
      return {
        context: this,
        getByteFrequencyData() {},
        getByteTimeDomainData(a) {
          a.fill(128);
        },
      };
    }
    createBuffer(count, n, sampleRate) {
      const samples = new Float32Array(n);
      return {
        length: n,
        sampleRate,
        duration: n / sampleRate,
        getChannelData() {
          return samples;
        },
      };
    }
    createBufferSource() {
      return {
        connect() {},
        disconnect() {},
        stop() {
          sources.delete(this);
        },
        start(at = now) {
          this.end = at + this.buffer.duration;
          sources.add(this);
        },
      };
    }
  }
  window.AudioContext = window.webkitAudioContext = AudioContext;
  window.clock = {
    tick(seconds) {
      now += seconds;
      for (const n of [...sources])
        if (n.end <= now) {
          sources.delete(n);
          n.onended?.();
        }
    },
    pending() {
      return [...sources].filter((n) => n.buffer.length > 1).length;
    },
  };
  if (navigator.mediaDevices)
    navigator.mediaDevices.getUserMedia = () => {
      throw Error('No microphone in test');
    };
}
async function test(engine) {
  const b = await pw[engine].launch({ executablePath: process.env[engine.toUpperCase() + '_PATH'] });
  const events = [],
    errors = [],
    measurements = [];
  try {
    const ctx = await b.newContext({
      ...pw.devices['iPhone 15 Pro Max'],
      viewport: { width: 393, height: 852 },
      deviceScaleFactor: 1,
      hasTouch: true,
      isMobile: true,
      serviceWorkers: 'block',
    });
    await ctx.route('**/*', (r) => {
      const u = new URL(r.request().url());
      const file = u.pathname === '/' ? 'index.html' : /^\/static\/([\w.-]+)$/.exec(u.pathname)?.[1];
      if (u.origin !== host || !file || !types[path.extname(file)] || !fs.existsSync(path.join(root, file))) {
        errors.push('unmapped request ' + u.pathname);
        return r.abort();
      }
      return r.fulfill({ contentType: types[path.extname(file)], path: path.join(root, file) });
    });
    await ctx.addInitScript(manualClock);
    const p = await ctx.newPage();
    p.on('pageerror', (e) => errors.push(e.message));
    p.setDefaultTimeout(4000);
    let ws,
      turn = 0;
    const emit = (event) => ws.send(JSON.stringify(event));
    await p.routeWebSocket('**/*', (socket) => {
      ws = socket;
      socket.onMessage((msg) => {
        if (typeof msg !== 'string') return;
        const event = JSON.parse(msg);
        events.push(event);
        if (event.type === 'ping') emit({ type: 'pong' });
      });
      emit({
        type: 'connected',
        ready: true,
        live: true,
        voice: true,
        languages: { en: { name: 'English', voice: 'lessac' } },
        voices: { lessac: 'Lessac · US' },
        stage: 'Ready',
      });
    });
    const settle = () => p.waitForTimeout(250);
    const tick = async (seconds) => {
      await p.evaluate((t) => window.clock.tick(t), seconds);
      await settle();
    };
    const shot = (tag) =>
      p.screenshot({ path: path.join(artifacts, 'audio-progress-' + engine + '-' + tag + '.png') });
    const current = () => p.locator('#thread .fish').nth(turn - 1);
    const state = async (label) => {
      const s = await current().evaluate((el) => {
        const log = el.closest('#thread'),
          lyrics = el.querySelector('.lyrics');
        return {
          text: lyrics?.textContent || '',
          dom: el.textContent,
          meta: !!el.querySelector('.meta'),
          height: log.scrollHeight,
          top: Math.round(log.scrollTop),
          gap: Math.round(log.scrollHeight - log.clientHeight - log.scrollTop),
          pending: window.clock.pending(),
          overflow: document.documentElement.scrollWidth - innerWidth,
        };
      });
      measurements.push([label, s.text.length, s.top, s.height, s.pending, s.meta]);
      assert.equal(s.overflow, 0, label + ' viewport overflow');
      assert.deepEqual(errors, [], label + ' page errors');
      return s;
    };
    const begin = async () => {
      turn++;
      emit({ type: 'begin', seconds: 2.4, text: '', voice: 'lessac', sample_rate: 22050 });
      await current().waitFor({ state: 'attached' });
    };
    const delta = (text) => emit({ type: 'delta', text });
    const all = () => {
      for (const s of segments) delta(s);
    };
    const done = () => emit({ type: 'done', first_ms: 145, limited: false });
    const pcm = Buffer.alloc(22050 * 2 * 3);
    // Simulate an initial 350 ms silence and a half-second pause in every phrase.
    for (let i = 0; i < pcm.length / 2; i++) {
      const t = i / 22050;
      if (t > 0.35 && (t < 1.2 || t >= 1.7))
        pcm.writeInt16LE(Math.round(5800 * Math.sin(t * 360 * Math.PI)), 2 * i);
    }
    const cue = (i) => {
      const start = segments.slice(0, i).join('').length;
      emit({ type: 'cue', start, end: start + segments[i].length, sample_rate: 22050, voice: 'lessac' });
      ws.send(pcm);
    };
    const queued = async (n) => p.waitForFunction((n) => window.clock.pending() === n, n);
    const speaker = async (enabled) => {
      if ((await p.locator('#speech').isChecked()) !== enabled) await p.locator('#speaker').tap();
      assert.equal(await p.locator('#speech').isChecked(), enabled);
    };
    await p.goto(host);
    await p.locator('main.ready').waitFor();
    await p.evaluate(() => document.fonts.ready);
    assert.equal(await p.title(), 'Fish Talk');
    await p.locator('#settings').tap();
    const instructions = await p.locator('#prompt').inputValue();
    assert(instructions.trim());
    assert.equal(events.find((e) => e.type === 'config').prompt, instructions);
    await p.locator('#settingsBody').evaluate((el) => { el.scrollTop = el.scrollHeight; });
    await p.touchscreen.tap(5, 360);
    await p.locator('#panel').waitFor({ state: 'hidden' });
    await speaker(false);
    await speaker(true); // real user gesture initializes the playback context
    await begin();
    await settle();
    const baseline = await state('begin');
    all();
    await settle();
    const pre = await state('network ahead');
    assert.equal(pre.text, '', 'Early deltas revealed before audio');
    assert(
      !pre.dom.includes('orange') && !pre.dom.includes('watermelon'),
      'Future answer in DOM before speech',
    );
    assert(pre.height <= baseline.height + 32, 'Future text inflated transcript scroll height');
    await shot('before');
    segments.forEach((_, i) => cue(i));
    done();
    await queued(4);
    await settle();
    const queuedState = await state('done before audio');
    assert(!queuedState.dom.includes('watermelon') && !queuedState.meta, 'Finished too early');
    await tick(0.2);
    assert.equal((await state('silent lead')).text, '');
    await tick(1.2);
    const partial = await state('first cue');
    assert(
      partial.text.length > 0 &&
        partial.text.length < segments[0].length &&
        expected.startsWith(partial.text),
      'First cue should reveal a prefix, not the whole phrase',
    );
    assert(!partial.dom.includes('sundown') && !partial.meta, 'Future content visible in first cue');
    await tick(0.2);
    assert.equal((await state('quiet pause')).text, partial.text, 'Words advancing during silence');
    await shot('partial');
    await tick(3);
    const next = await state('second cue');
    assert(
      next.text.length > segments[0].length &&
        next.text.length < segments.slice(0, 2).join('').length &&
        expected.startsWith(next.text),
      'Second phrase progress',
    );
    const thread = p.locator('#thread');
    await thread.evaluate((t) => {
      t.scrollTop = t.scrollHeight;
    });
    await settle();
    const scrolled = await state('scrolled to latest');
    assert.equal(scrolled.text, next.text, 'Scrolling revealed future text');
    assert(!scrolled.dom.includes('lantern'), 'Third cue must be absent even at the bottom');
    await tick(6);
    const last = await state('last cue');
    assert(
      last.text.length > segments.slice(0, 3).join('').length &&
        !last.dom.includes('watermelon') &&
        !last.meta,
      'Last words / meta appeared too early',
    );
    await tick(2.1);
    await current().locator('.meta').waitFor();
    await settle();
    const final = await state('finished');
    assert.equal(final.text, expected);
    assert.equal(final.pending, 0);
    assert(final.top > partial.top + 30 && final.gap < 40, 'Scroll should track revealed text and reach end');
    assert.deepEqual(
      events.filter((e) => e.type === 'playing').map((e) => e.value),
      [true, false],
    );
    await shot('finished');
    assert.equal(await thread.locator('.clip, use[href="#wave"]').count(), 0);
    assert.doesNotMatch(await thread.innerText(), /first word|\b\d+(?:\.\d+)?s\b/i);
    assert.equal(await thread.getByRole('button', { name: 'Replay reply' }).count(), 1);
    const height = (el) => el.clientHeight;
    const normal = await thread.evaluate(height);
    await thread.evaluate((el) => { el.scrollTop = 0; });
    await p.locator('#thread.reading').waitFor();
    await p.waitForFunction((h) => document.querySelector('#thread').clientHeight > h * 2, normal);
    await p.locator('#latest').tap();
    await p.waitForFunction((h) => {
      const t = document.querySelector('#thread');
      return t.clientHeight === h && t.scrollHeight - h - t.scrollTop < 5;
    }, normal);
    await speaker(false);
    await begin();
    delta(segments[0]);
    await settle();
    const silent = await state('speaker off');
    assert.equal(silent.text.trim(), segments[0].trim(), 'Speech-off replies must stream immediately');
    delta(segments.slice(1).join(''));
    done();
    await settle();
    assert.equal((await state('silent end')).text, expected);
    await speaker(true);
    await begin();
    all();
    cue(0);
    cue(1);
    await queued(2);
    await tick(1.1);
    const before = await state('speaking');
    assert(before.text.length > 0 && !before.dom.includes('sundown'));
    emit({ type: 'hearing' });
    await settle();
    await tick(20);
    const stopped = await state('interrupted');
    assert.equal(stopped.pending, 0);
    assert(
      !stopped.dom.includes('sundown') && !stopped.dom.includes('watermelon'),
      'Interruption exposed unspoken text',
    );
    assert.equal(stopped.text.trim(), before.text.trim(), 'Spoken prefix was lost or expanded');
    assert.equal(
      await current().locator('button[aria-label="Replay reply"]').count(),
      0,
      'Unheard audio should not remain replayable',
    );
    await shot('interrupted');
    await begin();
    delta('This response has no audio.');
    done();
    await settle();
    assert.equal((await state('no audio')).text, 'This response has no audio.');
    await begin();
    all();
    cue(0);
    await queued(1);
    await tick(3.2);
    const gap = await state('waiting for another audio chunk');
    assert.equal(gap.text.trim(), segments[0].trim(), 'Network pause should show only the finished phrase');
    assert.equal(gap.pending, 0);
    assert(
      !gap.meta && !gap.dom.includes('sundown'),
      'Pause between chunks revealed future words or finished early',
    );
    cue(1);
    cue(2);
    cue(3);
    done();
    await queued(3);
    await tick(1.4);
    const during = await state('speech resumed');
    assert(
      during.text.length > gap.text.length && !during.dom.includes('lantern'),
      'Lost cue progress after gap',
    );
    await speaker(false);
    await settle();
    const muted = await state('muted during playback');
    assert.equal(muted.text, expected, 'Muted reply should switch to text-only');
    assert.equal(muted.pending, 0);
    assert.deepEqual(errors, []);
    console.log('PASS', engine, JSON.stringify(measurements));
  } catch (e) {
    console.error(engine, JSON.stringify({ errors, measurements }));
    throw e;
  } finally {
    await b.close();
  }
}
(async () => {
  for (const engine of process.argv[2] ? [process.argv[2]] : ['chromium', 'webkit']) {
    try {
      await test(engine);
    } catch (e) {
      console.error(e);
      process.exitCode = 1;
    }
  }
})();
