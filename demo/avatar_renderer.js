/**
 * Shared procedural glowing avatar renderer for SkelLift WebGPU showcases.
 * Zero external assets — renders purely from 17 COCO 2D keypoints.
 */

import { COCO_SKELETON_EDGES } from '../sdk/index.js';

export const AVATAR_STYLES = Object.freeze({
  cyber: { primary: '#38bdf8', secondary: '#2dd4bf', core: '#e0f2fe', grid: 'rgba(56,189,248,0.18)' },
  solar: { primary: '#fb923c', secondary: '#fde047', core: '#fff7ed', grid: 'rgba(251,146,60,0.18)' },
  constellation: { primary: '#c084fc', secondary: '#f472b6', core: '#fdf4ff', grid: 'rgba(192,132,252,0.18)' },
});

export function drawHoloFloor(ctx, w, h, col, t) {
  const fy = h * 0.84;
  ctx.save();
  ctx.strokeStyle = col;
  ctx.lineWidth = 1;
  for (let i = -8; i <= 8; i++) {
    ctx.beginPath();
    ctx.moveTo(w * 0.5 + i * w * 0.04, fy);
    ctx.lineTo(w * 0.5 + i * w * 0.14, h);
    ctx.stroke();
  }
  for (let r = 0; r < 6; r++) {
    const p = ((r / 6) + (t * 0.12) % (1 / 6));
    const y = fy + (h - fy) * p * p;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawLimb(ctx, ax, ay, bx, by, wStart, wEnd, col, glowCol) {
  const dx = bx - ax;
  const dy = by - ay;
  const len = Math.hypot(dx, dy);
  if (len < 2) return;
  const nx = -dy / len;
  const ny = dx / len;
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.fillStyle = col;
  ctx.shadowColor = glowCol;
  ctx.shadowBlur = 18;
  ctx.beginPath();
  ctx.moveTo(ax + nx * wStart, ay + ny * wStart);
  ctx.lineTo(bx + nx * wEnd, by + ny * wEnd);
  ctx.lineTo(bx - nx * wEnd, by - ny * wEnd);
  ctx.lineTo(ax - nx * wStart, ay - ny * wStart);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/**
 * Draw an articulated glowing avatar driven purely by 17 COCO keypoints.
 */
export function drawGlowAvatar(ctx, k, w, h, styleKey = 'cyber', t = 0, opts = {}) {
  if (!k || k.length < 17) return;
  const st = AVATAR_STYLES[styleKey] || AVATAR_STYLES.cyber;
  const alpha = opts.alpha ?? 1;
  const reflect = Boolean(opts.reflect);

  ctx.save();
  ctx.globalAlpha = alpha;
  if (reflect) {
    ctx.translate(0, h * 1.72);
    ctx.scale(1, -0.35);
  }

  const pt = (i) => (k[i] && k[i].score >= 0.22 ? { x: k[i].x * w, y: k[i].y * h } : null);
  const nose = pt(0);
  const lEar = pt(3);
  const rEar = pt(4);
  const lSh = pt(5);
  const rSh = pt(6);
  const lEl = pt(7);
  const rEl = pt(8);
  const lWr = pt(9);
  const rWr = pt(10);
  const lHip = pt(11);
  const rHip = pt(12);
  const lKn = pt(13);
  const rKn = pt(14);
  const lAn = pt(15);
  const rAn = pt(16);
  const scale = Math.min(w, h) / 700;

  if (styleKey === 'constellation') {
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = st.primary;
    ctx.lineWidth = 3 * scale;
    ctx.shadowColor = st.secondary;
    ctx.shadowBlur = 14;
    ctx.beginPath();
    for (const [a, b] of COCO_SKELETON_EDGES) {
      const pa = pt(a);
      const pb = pt(b);
      if (!pa || !pb) continue;
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
    }
    ctx.stroke();
    for (let i = 0; i < 17; i++) {
      const p = pt(i);
      if (!p) continue;
      ctx.fillStyle = st.core;
      ctx.beginPath();
      ctx.arc(p.x, p.y, (i === 0 ? 11 : 6) * scale, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    if (lSh && rSh && lHip && rHip) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      const grad = ctx.createLinearGradient(lSh.x, lSh.y, lHip.x, lHip.y);
      grad.addColorStop(0, st.primary);
      grad.addColorStop(1, st.secondary);
      ctx.fillStyle = grad;
      ctx.globalAlpha = alpha * 0.48;
      ctx.beginPath();
      ctx.moveTo(lSh.x, lSh.y);
      ctx.lineTo(rSh.x, rSh.y);
      ctx.lineTo(rHip.x, rHip.y);
      ctx.lineTo(lHip.x, lHip.y);
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = alpha * 0.95;
      ctx.strokeStyle = st.core;
      ctx.lineWidth = 2 * scale;
      ctx.stroke();

      const cx = (lSh.x + rSh.x + lHip.x + rHip.x) * 0.25;
      const cy = (lSh.y + rSh.y + lHip.y + rHip.y) * 0.25;
      const pulse = 1 + Math.sin(t * 4) * 0.14;
      const cg = ctx.createRadialGradient(cx, cy, 2, cx, cy, 28 * scale * pulse);
      cg.addColorStop(0, '#ffffff');
      cg.addColorStop(0.4, st.secondary);
      cg.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = cg;
      ctx.beginPath();
      ctx.arc(cx, cy, 28 * scale * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    } else if (lSh && rSh) {
      // Seated fallback torso bar when hips are out of frame
      drawLimb(ctx, lSh.x, lSh.y, rSh.x, rSh.y, 12 * scale, 12 * scale, st.primary, st.secondary);
    }

    const pairs = [
      [lSh, lEl, 15, 11], [lEl, lWr, 11, 7],
      [rSh, rEl, 15, 11], [rEl, rWr, 11, 7],
      [lHip, lKn, 19, 13], [lKn, lAn, 13, 9],
      [rHip, rKn, 19, 13], [rKn, rAn, 13, 9],
    ];
    for (const [a, b, ws, we] of pairs) {
      if (a && b) drawLimb(ctx, a.x, a.y, b.x, b.y, ws * scale, we * scale, st.primary, st.secondary);
    }
    for (const p of [lSh, rSh, lEl, rEl, lWr, rWr, lHip, rHip, lKn, rKn, lAn, rAn]) {
      if (!p) continue;
      ctx.fillStyle = st.core;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5.5 * scale, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  if (nose) {
    const earW = (lEar && rEar) ? Math.hypot(rEar.x - lEar.x, rEar.y - lEar.y) : 82 * scale;
    const hr = Math.max(24 * scale, earW * 0.56);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = st.primary;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
    ctx.shadowColor = st.secondary;
    ctx.shadowBlur = 22;
    ctx.lineWidth = 3 * scale;
    ctx.beginPath();
    ctx.arc(nose.x, nose.y - hr * 0.1, hr, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const blink = Math.sin(t * 0.8) > 0.985 ? 0.12 : 1;
    ctx.fillStyle = st.core;
    ctx.fillRect(nose.x - hr * 0.56, nose.y - hr * 0.2, hr * 1.12, hr * 0.26 * blink);
    ctx.restore();
  }
  ctx.restore();
}
