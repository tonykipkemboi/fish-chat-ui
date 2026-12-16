'use strict';

// Keep positions in the 840 px canvas coordinate system. The browser stretches
// that canvas to the space available above the transcript.
function createOrb(button, { activate, motion, levels, state }) {
  const canvas = button.querySelector('canvas'),
    ctx = canvas.getContext('2d');
  const w = canvas.width,
    half = w / 2,
    tau = Math.PI * 2;
  const fingers = new Map();
  let ignoreClickUntil = 0;
  const locate = (e) => {
    const r = canvas.getBoundingClientRect();
    return [((e.clientX - r.left) * w) / r.width - half, ((e.clientY - r.top) * w) / r.height - half];
  };
  function move(e) {
    const p = fingers.get(e.pointerId);
    if (!p || p.up) return;
    if (Math.hypot(e.clientX - p.startX, e.clientY - p.startY) > 7) p.drag = true;
    [p.x, p.y] = locate(e);
  }
  function end(e) {
    const p = fingers.get(e.pointerId);
    if (!p || p.up) return;
    if (e.type === 'pointerup') move(e);
    const now = performance.now();
    p.up = now;
    if (e.type !== 'pointerup' || p.drag || now - p.since > 260) ignoreClickUntil = now + 600;
  }
  button.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || button.disabled) return;
    const now = performance.now();
    let multi = false;
    for (const p of fingers.values()) if (!p.up) multi = p.drag = true;
    if (!multi) ignoreClickUntil = 0;
    const [x, y] = locate(e);
    fingers.set(e.pointerId, { x, y, startX: e.clientX, startY: e.clientY, since: now, drag: multi, up: 0 });
    try {
      button.setPointerCapture(e.pointerId);
    } catch {}
    if (e.pointerType === 'touch' && !motion.matches) navigator.vibrate?.(8);
  });
  button.addEventListener('pointermove', move);
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) button.addEventListener(name, end);
  button.addEventListener('contextmenu', (e) => e.preventDefault());
  button.addEventListener('click', (e) => {
    if (e.detail && performance.now() < ignoreClickUntil) return;
    activate();
  });
  const clear = () => {
    fingers.clear();
    ignoreClickUntil = performance.now() + 400;
  };
  window.addEventListener('blur', clear);
  document.addEventListener('visibilitychange', clear);

  const bins = new Uint8Array(512);
  function frequencyBand(rate, low, high) {
    const a = Math.ceil((low * 1024) / rate),
      b = Math.min(bins.length, Math.ceil((high * 1024) / rate));
    let energy = 0;
    for (let i = a; i < b; i++) energy += bins[i] * bins[i];
    return Math.max(0, (Math.sqrt(energy / Math.max(1, b - a)) - 42) / 213);
  }
  // Use one contact field per finger. Brief taps still get a full impulse;
  // short trails fill in the gaps between touch events on fast swipes.
  function fields(ms, dt) {
    const points = [];
    for (const [id, p] of fingers) {
      const release = p.up ? Math.max(0, ms - Math.max(p.up, p.since + 70)) : 0;
      if (release > 95) {
        fingers.delete(id);
        continue;
      }
      const dx = p.x - (p.lastX ?? p.x),
        dy = p.y - (p.lastY ?? p.y);
      const strength = 1 - release / 95;
      const size = motion.matches ? 80 : 142 + 26 * Math.max(0, 1 - (ms - p.since) / 165);
      const n = Math.min(4, 1 + Math.floor(Math.hypot(dx, dy) / 60));
      for (let i = 0; i < n; i++)
        points.push({
          x: p.x - (dx * i) / n,
          y: p.y - (dy * i) / n,
          r: size,
          push: strength * (1 - (0.55 * i) / n),
          vx: Math.max(-900, Math.min(900, dx / dt)),
          vy: Math.max(-900, Math.min(900, dy / dt)),
        });
      p.lastX = p.x;
      p.lastY = p.y;
    }
    return points;
  }
  const dots = Array.from({ length: 14 }, (_, i) => {
    const dot = document.createElement('canvas');
    dot.width = dot.height = 20;
    const g = dot.getContext('2d');
    const grad = g.createRadialGradient(10, 10, 0, 10, 10, 10);
    const strength = (i + 1) / 14;
    for (const [r, a] of [
      [0, 1],
      [0.31, 0.98],
      [0.47, 0.69],
      [0.63, 0.12],
      [1, 0],
    ])
      grad.addColorStop(r, 'rgba(236,244,255,' + strength * a + ')');
    g.fillStyle = grad;
    g.fillRect(0, 0, 20, 20);
    return dot;
  });
  const rows = [];
  let count = 0;
  for (let i = 0; i < 92; i++) {
    const phi = ((i + 0.5) * Math.PI) / 92;
    const radius = Math.sin(phi),
      points = Math.round(radius * 205) + 3;
    const ring = [];
    for (let j = 0; j < points; j++) {
      const theta = (j * tau) / points;
      ring.push([Math.cos(theta), Math.sin(theta), theta, Math.sin(113 * theta + phi * 31), count++]);
    }
    rows.push({ phi, radius, y: Math.cos(phi), ring });
  }

  // Each dot has mass, a persistent displacement from its moving home on
  // the sphere, and a velocity. Damping lets it settle after the finger lifts.
  const dx = new Float32Array(count),
    dy = new Float32Array(count);
  const vx = new Float32Array(count),
    vy = new Float32Array(count);
  let previous = -Infinity,
    env = 0,
    phase = 0,
    bass = 0,
    mids = 0,
    highs = 0,
    settling = 0,
    drawn = false;
  function draw(ms) {
    requestAnimationFrame(draw);
    if (document.hidden || ms - previous < (fingers.size || settling > ms ? 15 : 31)) return;
    const dt = Math.min(1 / 30, Math.max(0.001, (ms - previous) * 0.001));
    previous = ms;
    const { mode, analyser, input, output, playing, thinking } = state(ms);
    const audio = !!(mode || playing);
    const signal = Math.max(input, output);
    const ease = (a, b) => a + (b - a) * (1 - Math.exp(-dt * (b > a ? 40 : 9)));
    env = ease(env, signal);
    if (audio && analyser) {
      analyser.getByteFrequencyData(bins);
      const rate = analyser.context.sampleRate;
      bass = ease(bass, frequencyBand(rate, 70, 300));
      mids = ease(mids, frequencyBand(rate, 300, 1550));
      highs = ease(highs, frequencyBand(rate, 1550, 6500));
    } else {
      bass = ease(bass, 0);
      mids = ease(mids, 0);
      highs = ease(highs, 0);
    }
    if (mode)
      for (let i = 0; i < 30; i++)
        levels.children[i].style.height =
          3 + env * (19 + 8 * Math.sin(i * 2.9 + ms * 0.007) + 8 * Math.sin(i * 0.48 - ms * 0.003)) + 'px';
    if (motion.matches && drawn && !fingers.size && ms > settling) return;
    drawn = true;
    const touch = fields(ms, dt);
    if (touch.length) settling = ms + 900;
    if (!motion.matches) phase += dt * (thinking ? 1.35 : 0.31 + env * 0.65);
    const t = phase,
      amp = motion.matches ? 0 : Math.min(1, env * 1.05 + 0.38 * bass);
    const brightSound = motion.matches ? 0 : Math.min(1, highs * 1.9),
      voice = motion.matches ? 0 : mids;
    const angle = -0.44 + 0.16 * Math.cos(t * 0.61),
      cr = Math.cos(angle),
      sr = Math.sin(angle);
    const tilt = 0.37 + 0.15 * Math.sin(t * 0.74),
      ct = Math.cos(tilt),
      st = Math.sin(tilt);
    const damping = Math.exp(-dt * 10);
    ctx.clearRect(0, 0, w, w);
    ctx.save();
    ctx.translate(half, half);
    ctx.globalCompositeOperation = 'lighter';
    for (const { phi, radius, y, ring } of rows) {
      const spin = t * 0.51 + 0.32 * Math.sin(3 * phi + t * 0.37),
        cs = Math.cos(spin),
        ss = Math.sin(spin);
      const swell = 9 * Math.cos(6 * phi + t);
      const pulse =
        amp * (26 + 23 * Math.sin(phi * 9 - ms * 0.007)) + voice * 24 * Math.cos(phi * 19 + ms * 0.009);
      for (const [c, s, theta, seed, i] of ring) {
        const u = c * cs - s * ss,
          v = s * cs + c * ss;
        const wave =
          0.62 * Math.sin(2 * theta + 4 * phi + t * 0.9) + 0.38 * Math.cos(3 * theta - 5 * phi + t * 1.5);
        const distance = 344 + swell + radius * wave * 22;
        const z = radius * v * distance,
          x = radius * u * distance;
        const h = y * distance + radius * (wave * 60 + 17 * Math.sin(theta + phi * 6 - t));
        const py = h * ct + z * st,
          depth = (z * ct - h * st) / 340;
        const bx = x * cr - py * sr,
          by = x * sr + py * cr;
        let px = bx + dx[i],
          py2 = by + dy[i];
        // Lows push the sphere outward, mids bend the ribbons, and
        // consonants excite small local disturbances between adjacent dots.
        const drive = pulse + seed * brightSound * 33 + amp * 18 * Math.cos(theta * 5 + phi * 3 - ms * 0.01);
        let ax = ((bx * drive) / 340 - dx[i]) * 126;
        let ay = ((by * drive) / 340 - dy[i]) * 126;
        for (let k = 0; k < touch.length; k++) {
          const p = touch[k],
            rx = px - p.x,
            ry = py2 - p.y,
            sq = rx * rx + ry * ry;
          if (sq >= p.r * p.r) continue;
          const dist = Math.sqrt(sq) + 0.1,
            near = 1 - dist / p.r;
          const push = near * near * p.push;
          const force = (push * (85000 + seed * 24000)) / dist;
          ax += force * (rx - 0.19 * ry) + push * p.vx * 12;
          ay += force * (ry + 0.19 * rx) + push * p.vy * 12;
        }
        vx[i] = (vx[i] + ax * dt) * damping;
        vy[i] = (vy[i] + ay * dt) * damping;
        dx[i] += vx[i] * dt;
        dy[i] += vy[i] * dt;
        px = bx + dx[i];
        py2 = by + dy[i];
        const light = 0.5 + 0.5 * Math.cos(13 * phi + 1.7 * u + 3 * v - t * 1.7 + 1.2 * wave);
        const band = 0.12 + 0.88 * light ** 1.65;
        const bright = Math.max(0, Math.min(1, depth + 0.3));
        const kinetic = Math.min(1, (Math.abs(dx[i]) + Math.abs(dy[i])) * 0.009);
        let opacity = Math.min(
          1,
          band * (0.17 + 0.94 * bright) + 0.12 * Math.exp(-depth * depth * 34) + kinetic * 0.34 + amp * 0.07,
        );
        // Feather the outermost airborne dots before they reach the square canvas edge.
        const edge = Math.max(Math.abs(px), Math.abs(py2));
        if (edge > half - 4) continue;
        if (edge > half - 32) opacity *= (half - 4 - edge) / 28;
        const size = (3.2 + 3.6 * bright + 1.9 * band) * (1 + amp * 0.12 + kinetic * 0.19);
        ctx.drawImage(dots[Math.floor(opacity * 13)], px - size / 2, py2 - size / 2, size, size);
      }
    }
    ctx.restore();
  }
  draw(performance.now());
}
