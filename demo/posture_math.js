// KineFlow Posture Studio — pure biomechanics & report generator (zero dependencies)

export const COCO_SKELETON = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function getPt(kpts, idx, imgW, imgH, confThr) {
  if (!kpts || kpts.length < (idx + 1) * 3) return null;
  const x = kpts[idx * 3];
  const y = kpts[idx * 3 + 1];
  const s = kpts[idx * 3 + 2];
  if (!Number.isFinite(x) || !Number.isFinite(y) || s < confThr) return null;
  return { x: x * imgW, y: y * imgH, nx: x, ny: y, s };
}

function midpoint(a, b) {
  if (!a || !b) return null;
  return { x: 0.5 * (a.x + b.x), y: 0.5 * (a.y + b.y), s: Math.min(a.s, b.s) };
}

function horizAngleDeg(leftPt, rightPt) {
  // Signed angle from horizontal (-90..90 deg). Ensures vector points left->right in image X.
  const p1 = leftPt.x <= rightPt.x ? leftPt : rightPt;
  const p2 = leftPt.x <= rightPt.x ? rightPt : leftPt;
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  if (Math.hypot(dx, dy) < 1e-3) return 0;
  return (Math.atan2(dy, dx) * 180) / Math.PI;
}

function vertAngleDeg(lowerPt, upperPt) {
  // Angle of vector (lower -> upper) relative to straight up (0, -1).
  // Positive = upper leans right in image coordinates.
  const dx = upperPt.x - lowerPt.x;
  const dy = lowerPt.y - upperPt.y; // positive when upper is above lower
  if (Math.hypot(dx, dy) < 1e-3) return 0;
  return (Math.atan2(dx, dy) * 180) / Math.PI;
}

function interiorAngleDeg(a, b, c) {
  // Angle at vertex b formed by segments b->a and b->c, in [0, 180]
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const m1 = Math.hypot(v1x, v1y);
  const m2 = Math.hypot(v2x, v2y);
  if (m1 < 1e-3 || m2 < 1e-3) return null;
  const cosT = clamp((v1x * v2x + v1y * v2y) / (m1 * m2), -1, 1);
  return (Math.acos(cosT) * 180) / Math.PI;
}

function severityFromAbs(val, okMax, warnMax) {
  if (val == null) return 'na';
  const a = Math.abs(val);
  if (a <= okMax) return 'good';
  if (a <= warnMax) return 'warn';
  return 'bad';
}

function tiltSideLabel(signedDeg, leftLabel, rightLabel, okMax = 1.0) {
  // In screen coordinates (Y down): positive dy from screen-left -> screen-right means screen-right is lower.
  if (Math.abs(signedDeg) <= okMax) return 'ほぼ水平';
  return signedDeg > 0 ? rightLabel : leftLabel;
}

function leanSideLabel(signedDeg, leftLabel, rightLabel, okMax = 1.5) {
  if (Math.abs(signedDeg) <= okMax) return 'ほぼ垂直';
  return signedDeg > 0 ? rightLabel : leftLabel;
}

export function gradeFromScore(score) {
  if (score >= 92) return 'S';
  if (score >= 82) return 'A';
  if (score >= 70) return 'B';
  return 'C';
}

/**
 * Analyzes COCO-17 normalized keypoints in pixel space (aspect-ratio-exact).
 * @param {Float32Array|number[]} kpts 51-element [x, y, score] array in normalized [0,1] coords
 * @param {number} imgW image/video width in pixels
 * @param {number} imgH image/video height in pixels
 * @param {'front'|'side'} viewMode
 * @param {number} confThr minimum confidence threshold
 */
export function analyzePosture(kpts, imgW, imgH, viewMode = 'front', confThr = 0.30) {
  const w = Math.max(1, imgW || 1);
  const h = Math.max(1, imgH || 1);

  const nose = getPt(kpts, 0, w, h, confThr);
  const lEye = getPt(kpts, 1, w, h, confThr);
  const rEye = getPt(kpts, 2, w, h, confThr);
  const lEar = getPt(kpts, 3, w, h, confThr);
  const rEar = getPt(kpts, 4, w, h, confThr);
  const lSh = getPt(kpts, 5, w, h, confThr);
  const rSh = getPt(kpts, 6, w, h, confThr);
  const lHip = getPt(kpts, 11, w, h, confThr);
  const rHip = getPt(kpts, 12, w, h, confThr);
  const lKnee = getPt(kpts, 13, w, h, confThr);
  const rKnee = getPt(kpts, 14, w, h, confThr);
  const lAnk = getPt(kpts, 15, w, h, confThr);
  const rAnk = getPt(kpts, 16, w, h, confThr);

  const shMid = midpoint(lSh, rSh);
  const hipMid = midpoint(lHip, rHip);

  const leftKneeDeg = lHip && lKnee && lAnk ? interiorAngleDeg(lHip, lKnee, lAnk) : null;
  const rightKneeDeg = rHip && rKnee && rAnk ? interiorAngleDeg(rHip, rKnee, rAnk) : null;

  let shoulderTiltDeg = null;
  let pelvicTiltDeg = null;
  let headTiltDeg = null;
  let headOffsetPct = null;
  let trunkLeanDeg = null;
  let forwardHeadDeg = null;
  let activeSide = null;
  let plumbX = null;

  if (lSh && rSh) {
    shoulderTiltDeg = horizAngleDeg(lSh, rSh);
  }
  if (lHip && rHip) {
    pelvicTiltDeg = horizAngleDeg(lHip, rHip);
  }
  if (shMid && hipMid) {
    trunkLeanDeg = vertAngleDeg(hipMid, shMid);
  }

  if (viewMode === 'front') {
    if (lEye && rEye) {
      headTiltDeg = horizAngleDeg(lEye, rEye);
    } else if (lEar && rEar) {
      headTiltDeg = horizAngleDeg(lEar, rEar);
    }
    if (nose && lSh && rSh && shMid) {
      const sw = Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y);
      if (sw > 4) {
        headOffsetPct = ((nose.x - shMid.x) / sw) * 100;
      }
    }
    const ankMid = midpoint(lAnk, rAnk);
    plumbX = ankMid?.x ?? hipMid?.x ?? shMid?.x ?? null;
  } else {
    // Side view: auto-select higher-confidence profile side
    const leftIdxs = [3, 5, 11, 13, 15];
    const rightIdxs = [4, 6, 12, 14, 16];
    const sumConf = (idxs) => idxs.reduce((acc, idx) => acc + (kpts?.[idx * 3 + 2] ?? 0), 0);
    const useLeft = sumConf(leftIdxs) >= sumConf(rightIdxs);
    activeSide = useLeft ? 'left' : 'right';

    const sEar = useLeft ? lEar : rEar;
    const sSh = useLeft ? lSh : rSh;
    const sHip = useLeft ? lHip : rHip;
    const sAnk = useLeft ? lAnk : rAnk;

    if (sSh && sEar) {
      // unsigned forward-head inclination from vertical
      forwardHeadDeg = Math.abs(vertAngleDeg(sSh, sEar));
    }
    if (sHip && sSh) {
      trunkLeanDeg = Math.abs(vertAngleDeg(sHip, sSh));
    }
    plumbX = sAnk?.x ?? sHip?.x ?? sSh?.x ?? null;
  }

  // Weighted posture score over ONLY available metrics (fair for upper-body-only shots)
  const terms = [];
  const pushPenalty = (weight, excess, scale) => {
    terms.push({ weight, penalty: clamp((excess / scale) * 100, 0, 100) });
  };

  if (viewMode === 'front') {
    if (shoulderTiltDeg != null) {
      pushPenalty(1.4, Math.max(0, Math.abs(shoulderTiltDeg) - 0.8), 10.0);
    }
    if (pelvicTiltDeg != null) {
      pushPenalty(1.3, Math.max(0, Math.abs(pelvicTiltDeg) - 0.8), 10.0);
    }
    if (headTiltDeg != null) {
      pushPenalty(1.1, Math.max(0, Math.abs(headTiltDeg) - 1.0), 12.0);
    }
    if (headOffsetPct != null) {
      pushPenalty(0.9, Math.max(0, Math.abs(headOffsetPct) - 3.0), 25.0);
    }
    if (trunkLeanDeg != null) {
      pushPenalty(1.2, Math.max(0, Math.abs(trunkLeanDeg) - 1.0), 10.0);
    }
  } else {
    if (forwardHeadDeg != null) {
      pushPenalty(1.6, Math.max(0, forwardHeadDeg - 5.0), 30.0);
    }
    if (trunkLeanDeg != null) {
      pushPenalty(1.2, Math.max(0, trunkLeanDeg - 3.0), 20.0);
    }
  }

  for (const kd of [leftKneeDeg, rightKneeDeg]) {
    if (kd != null) {
      pushPenalty(0.7, Math.max(0, Math.abs(180 - kd) - 6.0), 28.0);
    }
  }

  let score = 0;
  let grade = '-';
  if (terms.length > 0) {
    const totalW = terms.reduce((a, t) => a + t.weight, 0);
    const avgPen = terms.reduce((a, t) => a + t.weight * t.penalty, 0) / totalW;
    score = Math.round(clamp(100 - avgPen, 0, 100));
    grade = gradeFromScore(score);
  }

  // Actionable Japanese observations sorted by severity
  const issues = [];
  if (viewMode === 'front') {
    if (shoulderTiltDeg != null && Math.abs(shoulderTiltDeg) > 2.0) {
      const side = shoulderTiltDeg > 0 ? '画面右側' : '画面左側';
      issues.push({
        sev: Math.abs(shoulderTiltDeg) / 2.0,
        text: `肩の高さに約 ${Math.abs(shoulderTiltDeg).toFixed(1)}° の左右差（${side}が下がり気味）が見られます。`,
      });
    }
    if (pelvicTiltDeg != null && Math.abs(pelvicTiltDeg) > 2.0) {
      const side = pelvicTiltDeg > 0 ? '画面右側' : '画面左側';
      issues.push({
        sev: Math.abs(pelvicTiltDeg) / 2.0,
        text: `骨盤ラインに約 ${Math.abs(pelvicTiltDeg).toFixed(1)}° の傾き（${side}が低い傾向）があります。`,
      });
    }
    if (headTiltDeg != null && Math.abs(headTiltDeg) > 2.5) {
      issues.push({
        sev: Math.abs(headTiltDeg) / 2.5,
        text: `頭部の左右傾きが約 ${Math.abs(headTiltDeg).toFixed(1)}° 観測されました。`,
      });
    }
    if (headOffsetPct != null && Math.abs(headOffsetPct) > 8.0) {
      const dir = headOffsetPct > 0 ? '右' : '左';
      issues.push({
        sev: Math.abs(headOffsetPct) / 8.0,
        text: `顔の中心が肩の中央より ${dir} に約 ${Math.abs(headOffsetPct).toFixed(0)}% シフトしています。`,
      });
    }
    if (trunkLeanDeg != null && Math.abs(trunkLeanDeg) > 2.5) {
      const dir = trunkLeanDeg > 0 ? '右' : '左';
      issues.push({
        sev: Math.abs(trunkLeanDeg) / 2.5,
        text: `体幹が垂直軸に対して ${dir} へ約 ${Math.abs(trunkLeanDeg).toFixed(1)}° 傾いています。`,
      });
    }
  } else {
    if (forwardHeadDeg != null && forwardHeadDeg > 10.0) {
      issues.push({
        sev: forwardHeadDeg / 10.0,
        text: `頭部前傾角が約 ${forwardHeadDeg.toFixed(1)}° 観測されました（耳・肩の水平オフセット指標）。`,
      });
    }
    if (trunkLeanDeg != null && trunkLeanDeg > 6.0) {
      issues.push({
        sev: trunkLeanDeg / 6.0,
        text: `体幹の前後傾斜角が約 ${trunkLeanDeg.toFixed(1)}° 観測されました。`,
      });
    }
  }

  const kneeDevL = leftKneeDeg != null ? Math.abs(180 - leftKneeDeg) : 0;
  const kneeDevR = rightKneeDeg != null ? Math.abs(180 - rightKneeDeg) : 0;
  const maxKneeDev = Math.max(kneeDevL, kneeDevR);
  if (maxKneeDev > 12.0) {
    issues.push({
      sev: maxKneeDev / 12.0,
      text: `膝関節角に約 ${maxKneeDev.toFixed(0)}° の屈曲が観測されました（伸展時 180° 基準）。`,
    });
  }

  issues.sort((a, b) => b.sev - a.sev);
  const advice = issues.length > 0
    ? issues.slice(0, 3).map((x) => x.text)
    : terms.length > 0
      ? ['主要アライメント指標は表示しきい値内です（幾何計測値）。']
      : ['人物の上半身または全身が画角に入る位置に立ってください。'];

  const status = {
    shoulderTilt: severityFromAbs(shoulderTiltDeg, 1.8, 4.0),
    pelvicTilt: severityFromAbs(pelvicTiltDeg, 1.8, 4.0),
    headTilt: severityFromAbs(headTiltDeg, 2.2, 5.0),
    headOffset: severityFromAbs(headOffsetPct, 6.0, 14.0),
    trunkLean: severityFromAbs(trunkLeanDeg, viewMode === 'front' ? 2.0 : 5.0, viewMode === 'front' ? 4.5 : 10.0),
    forwardHead: severityFromAbs(forwardHeadDeg, 8.0, 18.0),
    leftKnee: leftKneeDeg == null ? 'na' : severityFromAbs(180 - leftKneeDeg, 8.0, 18.0),
    rightKnee: rightKneeDeg == null ? 'na' : severityFromAbs(180 - rightKneeDeg, 8.0, 18.0),
  };

  const labels = {
    shoulderTilt: shoulderTiltDeg == null ? '-' : tiltSideLabel(shoulderTiltDeg, '左肩下がり', '右肩下がり'),
    pelvicTilt: pelvicTiltDeg == null ? '-' : tiltSideLabel(pelvicTiltDeg, '左下がり', '右下がり'),
    headTilt: headTiltDeg == null ? '-' : tiltSideLabel(headTiltDeg, '左傾き', '右傾き', 1.2),
    trunkLean: trunkLeanDeg == null
      ? '-'
      : viewMode === 'front'
        ? leanSideLabel(trunkLeanDeg, '左傾斜', '右傾斜')
        : (trunkLeanDeg <= 3 ? 'ほぼ垂直' : `傾斜 ${trunkLeanDeg.toFixed(1)}°`),
  };

  return {
    viewMode,
    activeSide,
    plumbX,
    shoulderTiltDeg,
    pelvicTiltDeg,
    headTiltDeg,
    headOffsetPct,
    trunkLeanDeg,
    forwardHeadDeg,
    leftKneeDeg,
    rightKneeDeg,
    score,
    grade,
    status,
    labels,
    advice,
    hasData: terms.length > 0,
  };
}

function absDiff(beforeVal, afterVal) {
  if (beforeVal == null || afterVal == null) return null;
  return Math.abs(afterVal) - Math.abs(beforeVal);
}

/**
 * Compares Before and After posture analyses.
 * Negative angle/offset deltas indicate improvement (closer to 0° / neutral).
 */
export function comparePostures(before, after) {
  if (!before?.hasData || !after?.hasData || before.viewMode !== after.viewMode) return null;
  return {
    scoreDelta: after.score - before.score,
    shoulderTiltDelta: absDiff(before.shoulderTiltDeg, after.shoulderTiltDeg),
    pelvicTiltDelta: absDiff(before.pelvicTiltDeg, after.pelvicTiltDeg),
    headTiltDelta: absDiff(before.headTiltDeg, after.headTiltDeg),
    headOffsetDelta: absDiff(before.headOffsetPct, after.headOffsetPct),
    trunkLeanDelta: absDiff(before.trunkLeanDeg, after.trunkLeanDeg),
    forwardHeadDelta: absDiff(before.forwardHeadDeg, after.forwardHeadDeg),
    leftKneeDelta: before.leftKneeDeg != null && after.leftKneeDeg != null
      ? Math.abs(180 - after.leftKneeDeg) - Math.abs(180 - before.leftKneeDeg)
      : null,
    rightKneeDelta: before.rightKneeDeg != null && after.rightKneeDeg != null
      ? Math.abs(180 - after.rightKneeDeg) - Math.abs(180 - before.rightKneeDeg)
      : null,
  };
}

const SEV_COLOR = {
  good: '#3fb950',
  warn: '#d29922',
  bad: '#f85149',
  na: '#8b949e',
};

function drawPill(ctx, text, x, y, borderColor = '#38bdf8') {
  ctx.save();
  ctx.font = 'bold 14px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  const padX = 8;
  const h = 24;
  const tw = ctx.measureText(text).width;
  const w = tw + padX * 2;
  const rx = clamp(x - w * 0.5, 4, ctx.canvas.width - w - 4);
  const ry = clamp(y - h * 0.5, 4, ctx.canvas.height - h - 4);

  ctx.fillStyle = 'rgba(13, 17, 23, 0.84)';
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  if (ctx.roundRect) {
    ctx.roundRect(rx, ry, w, h, 6);
  } else {
    ctx.rect(rx, ry, w, h);
  }
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f0f6fc';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, rx + padX, ry + h * 0.5 + 0.5);
  ctx.restore();
}

export function drawPostureOverlay(ctx, kpts, width, height, viewMode, analysis, opts = {}) {
  const confThr = opts.confThr ?? 0.30;
  const clear = opts.clear !== false;
  if (clear) {
    ctx.clearRect(0, 0, width, height);
  }
  if (!kpts) return;

  // Vertical plumb reference line
  if (analysis?.plumbX != null) {
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    ctx.moveTo(analysis.plumbX, 0);
    ctx.lineTo(analysis.plumbX, height);
    ctx.stroke();
    ctx.restore();
  }

  // Horizontal level guides for shoulder and pelvis (front mode)
  const lSh = getPt(kpts, 5, width, height, confThr);
  const rSh = getPt(kpts, 6, width, height, confThr);
  const lHip = getPt(kpts, 11, width, height, confThr);
  const rHip = getPt(kpts, 12, width, height, confThr);

  if (viewMode === 'front') {
    if (lSh && rSh) {
      const my = 0.5 * (lSh.y + rSh.y);
      ctx.save();
      ctx.strokeStyle = 'rgba(126, 231, 135, 0.45)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(Math.min(lSh.x, rSh.x) - 36, my);
      ctx.lineTo(Math.max(lSh.x, rSh.x) + 36, my);
      ctx.stroke();
      ctx.restore();
    }
    if (lHip && rHip) {
      const my = 0.5 * (lHip.y + rHip.y);
      ctx.save();
      ctx.strokeStyle = 'rgba(126, 231, 135, 0.45)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(Math.min(lHip.x, rHip.x) - 36, my);
      ctx.lineTo(Math.max(lHip.x, rHip.x) + 36, my);
      ctx.stroke();
      ctx.restore();
    }
  }

  // Skeleton links
  ctx.save();
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.90)';
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';
  for (const [a, b] of COCO_SKELETON) {
    const pa = getPt(kpts, a, width, height, confThr);
    const pb = getPt(kpts, b, width, height, confThr);
    if (!pa || !pb) continue;
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  }
  ctx.restore();

  // Keypoint markers
  for (let i = 0; i < 17; i++) {
    const p = getPt(kpts, i, width, height, confThr);
    if (!p) continue;
    const isCore = i === 5 || i === 6 || i === 11 || i === 12 || i === 3 || i === 4;
    ctx.save();
    ctx.fillStyle = p.s >= 0.55 ? '#2dd4bf' : '#fbbf24';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(p.x, p.y, isCore ? 6 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // On-canvas angle pills
  if (!analysis) return;
  if (viewMode === 'front') {
    if (lSh && rSh && analysis.shoulderTiltDeg != null) {
      drawPill(
        ctx,
        `肩 ${Math.abs(analysis.shoulderTiltDeg).toFixed(1)}°`,
        0.5 * (lSh.x + rSh.x),
        Math.min(lSh.y, rSh.y) - 24,
        SEV_COLOR[analysis.status.shoulderTilt]
      );
    }
    if (lHip && rHip && analysis.pelvicTiltDeg != null) {
      drawPill(
        ctx,
        `骨盤 ${Math.abs(analysis.pelvicTiltDeg).toFixed(1)}°`,
        0.5 * (lHip.x + rHip.x),
        Math.max(lHip.y, rHip.y) + 24,
        SEV_COLOR[analysis.status.pelvicTilt]
      );
    }
  } else {
    const earIdx = analysis.activeSide === 'right' ? 4 : 3;
    const shIdx = analysis.activeSide === 'right' ? 6 : 5;
    const ear = getPt(kpts, earIdx, width, height, confThr);
    const sh = getPt(kpts, shIdx, width, height, confThr);
    if (ear && sh && analysis.forwardHeadDeg != null) {
      ctx.save();
      ctx.strokeStyle = SEV_COLOR[analysis.status.forwardHead];
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(sh.x, sh.y);
      ctx.lineTo(ear.x, ear.y);
      ctx.stroke();
      ctx.restore();
      drawPill(
        ctx,
        `頭部前傾 ${analysis.forwardHeadDeg.toFixed(1)}°`,
        ear.x + 12,
        ear.y - 26,
        SEV_COLOR[analysis.status.forwardHead]
      );
    }
  }
}

function drawRoundedRect(ctx, x, y, w, h, r, fill, stroke) {
  ctx.save();
  ctx.beginPath();
  if (ctx.roundRect) {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.restore();
}

function fmtDeg(v, unit = '°') {
  return v == null ? '-' : `${Math.abs(v).toFixed(1)}${unit}`;
}

function fmtDelta(d, unit = '°') {
  if (d == null) return '-';
  const sign = d > 0 ? '+' : '';
  return `${sign}${d.toFixed(1)}${unit}`;
}

/**
 * Renders a 1200x1600 Japanese posture assessment sheet as a PNG data URL.
 */
export function renderReportPngDataUrl({
  studioName = 'KineFlow Posture Studio',
  clientName = '',
  dateStr = '',
  viewMode = 'front',
  beforeSnap = null,
  afterSnap = null,
}) {
  const W = 1200;
  const H = 1600;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');

  // Clean light report background (easy to read on mobile / print)
  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(0, 0, W, H);

  // Header band
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, W, 148);
  ctx.fillStyle = '#2dd4bf';
  ctx.fillRect(0, 144, W, 4);

  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 34px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  ctx.fillText(studioName || 'SkelLift Studio (SDK Demo)', 56, 62);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '20px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  const modeLabel = viewMode === 'front' ? '正面アライメント' : '側面アライメント';
  const clientPart = clientName ? `　|　お名前: ${clientName} 様` : '';
  ctx.fillText(`姿勢アライメント可視化レポート（${modeLabel}）${clientPart}`, 56, 108);

  // Privacy pill on header right
  drawRoundedRect(ctx, W - 360, 38, 304, 38, 19, 'rgba(45, 212, 191, 0.16)', '#2dd4bf');
  ctx.fillStyle = '#5eead4';
  ctx.font = 'bold 16px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('端末内処理・映像外部送信なし', W - 208, 63);
  ctx.textAlign = 'right';
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '18px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  ctx.fillText(dateStr || new Date().toLocaleString('ja-JP'), W - 56, 108);
  ctx.textAlign = 'left';

  // Snapshot images area
  const hasBoth = Boolean(beforeSnap && afterSnap);
  const active = afterSnap || beforeSnap;
  const imgAreaY = 180;
  const imgAreaH = 600;

  const drawSnapCard = (snap, title, badgeColor, x, y, cw, ch) => {
    drawRoundedRect(ctx, x, y, cw, ch, 16, '#ffffff', '#cbd5e1');
    drawRoundedRect(ctx, x + 20, y + 16, 144, 34, 8, badgeColor, null);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 18px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(title, x + 92, y + 39);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 22px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.fillText(`スコア ${snap.analysis.score}点 (${snap.analysis.grade})`, x + cw - 20, y + 40);
    ctx.textAlign = 'left';

    const boxX = x + 20;
    const boxY = y + 66;
    const boxW = cw - 40;
    const boxH = ch - 86;
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(boxX, boxY, boxW, boxH);

    if (snap.imageCanvas) {
      const iw = snap.imageCanvas.width;
      const ih = snap.imageCanvas.height;
      const scale = Math.min(boxW / Math.max(1, iw), boxH / Math.max(1, ih));
      const dw = iw * scale;
      const dh = ih * scale;
      const dx = boxX + (boxW - dw) * 0.5;
      const dy = boxY + (boxH - dh) * 0.5;
      ctx.drawImage(snap.imageCanvas, dx, dy, dw, dh);
    }
  };

  if (hasBoth) {
    drawSnapCard(beforeSnap, 'BEFORE', '#64748b', 56, imgAreaY, 528, imgAreaH);
    drawSnapCard(afterSnap, 'AFTER', '#0d9488', 616, imgAreaY, 528, imgAreaH);
  } else if (active) {
    const label = beforeSnap ? 'BEFORE' : 'CURRENT';
    drawSnapCard(active, label, '#0d9488', 180, imgAreaY, 840, imgAreaH);
  }

  // Overall Score summary bar
  const sumY = 810;
  drawRoundedRect(ctx, 56, sumY, W - 112, 118, 16, '#ffffff', '#cbd5e1');
  ctx.fillStyle = '#475569';
  ctx.font = 'bold 20px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  ctx.fillText('総合バランススコア', 88, sumY + 42);

  if (hasBoth) {
    const diff = afterSnap.analysis.score - beforeSnap.analysis.score;
    const diffColor = diff > 0 ? '#059669' : diff < 0 ? '#dc2626' : '#475569';
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 46px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.fillText(`${beforeSnap.analysis.score}点  →  ${afterSnap.analysis.score}点`, 88, sumY + 92);

    drawRoundedRect(ctx, W - 320, sumY + 26, 232, 66, 12, diff >= 0 ? '#ecfdf5' : '#fef2f2', diffColor);
    ctx.fillStyle = diffColor;
    ctx.font = 'bold 28px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`${diff >= 0 ? '+' : ''}${diff} 点 (${afterSnap.analysis.grade})`, W - 204, sumY + 69);
    ctx.textAlign = 'left';
  } else if (active) {
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 48px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.fillText(`${active.analysis.score}点 / 100点`, 88, sumY + 92);
    drawRoundedRect(ctx, W - 260, sumY + 26, 172, 66, 12, '#f0fdfa', '#0d9488');
    ctx.fillStyle = '#0f766e';
    ctx.font = 'bold 30px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`評価 ${active.analysis.grade}`, W - 174, sumY + 69);
    ctx.textAlign = 'left';
  }

  // Metrics comparison table
  const cmp = hasBoth ? comparePostures(beforeSnap.analysis, afterSnap.analysis) : null;
  const rows = viewMode === 'front'
    ? [
        ['肩の高さの左右差', beforeSnap?.analysis.shoulderTiltDeg, afterSnap?.analysis.shoulderTiltDeg, cmp?.shoulderTiltDelta, '°'],
        ['骨盤の左右傾き', beforeSnap?.analysis.pelvicTiltDeg, afterSnap?.analysis.pelvicTiltDeg, cmp?.pelvicTiltDelta, '°'],
        ['頭部の左右傾き', beforeSnap?.analysis.headTiltDeg, afterSnap?.analysis.headTiltDeg, cmp?.headTiltDelta, '°'],
        ['頭部の横シフト', beforeSnap?.analysis.headOffsetPct, afterSnap?.analysis.headOffsetPct, cmp?.headOffsetDelta, '%'],
        ['体幹の左右傾斜', beforeSnap?.analysis.trunkLeanDeg, afterSnap?.analysis.trunkLeanDeg, cmp?.trunkLeanDelta, '°'],
        ['左膝角度 (180°基準)', beforeSnap?.analysis.leftKneeDeg, afterSnap?.analysis.leftKneeDeg, cmp?.leftKneeDelta, '°'],
        ['右膝角度 (180°基準)', beforeSnap?.analysis.rightKneeDeg, afterSnap?.analysis.rightKneeDeg, cmp?.rightKneeDelta, '°'],
      ]
    : [
        ['頭部前傾角 (耳-肩)', beforeSnap?.analysis.forwardHeadDeg, afterSnap?.analysis.forwardHeadDeg, cmp?.forwardHeadDelta, '°'],
        ['体幹前後傾斜 (肩-腰)', beforeSnap?.analysis.trunkLeanDeg, afterSnap?.analysis.trunkLeanDeg, cmp?.trunkLeanDelta, '°'],
        ['左膝角度 (180°基準)', beforeSnap?.analysis.leftKneeDeg, afterSnap?.analysis.leftKneeDeg, cmp?.leftKneeDelta, '°'],
        ['右膝角度 (180°基準)', beforeSnap?.analysis.rightKneeDeg, afterSnap?.analysis.rightKneeDeg, cmp?.rightKneeDelta, '°'],
      ];

  const tblY = 958;
  const rowH = 44;
  const tblH = 54 + rows.length * rowH;
  drawRoundedRect(ctx, 56, tblY, W - 112, tblH, 16, '#ffffff', '#cbd5e1');

  // Table header
  ctx.fillStyle = '#f1f5f9';
  ctx.fillRect(57, tblY + 1, W - 114, 48);
  ctx.fillStyle = '#334155';
  ctx.font = 'bold 19px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  ctx.fillText('計測項目', 88, tblY + 32);
  ctx.textAlign = 'center';
  if (hasBoth) {
    ctx.fillText('Before', 610, tblY + 32);
    ctx.fillText('After', 810, tblY + 32);
    ctx.fillText('変化（−が縮小）', 1010, tblY + 32);
  } else {
    ctx.fillText('計測値', 910, tblY + 32);
  }
  ctx.textAlign = 'left';

  rows.forEach(([label, bVal, aVal, delta, unit], idx) => {
    const ry = tblY + 52 + idx * rowH;
    if (idx > 0) {
      ctx.strokeStyle = '#e2e8f0';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(76, ry - 4);
      ctx.lineTo(W - 76, ry - 4);
      ctx.stroke();
    }
    ctx.fillStyle = '#0f172a';
    ctx.font = '20px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.fillText(label, 88, ry + 26);

    ctx.textAlign = 'center';
    if (hasBoth) {
      ctx.fillStyle = '#475569';
      ctx.fillText(fmtDeg(bVal, unit), 610, ry + 26);
      ctx.fillStyle = '#0f172a';
      ctx.font = 'bold 20px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
      ctx.fillText(fmtDeg(aVal, unit), 810, ry + 26);
      ctx.fillStyle = delta == null ? '#94a3b8' : (delta < -0.2 ? '#059669' : delta > 0.2 ? '#dc2626' : '#475569');
      ctx.fillText(fmtDelta(delta, unit), 1010, ry + 26);
    } else {
      ctx.fillStyle = '#0f172a';
      ctx.font = 'bold 20px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
      ctx.fillText(fmtDeg(aVal ?? bVal, unit), 910, ry + 26);
    }
    ctx.textAlign = 'left';
  });

  // Advice box
  const advY = tblY + tblH + 26;
  const advH = Math.max(130, H - advY - 82);
  drawRoundedRect(ctx, 56, advY, W - 112, advH, 16, '#f0fdfa', '#99f6e4');
  ctx.fillStyle = '#0f766e';
  ctx.font = 'bold 20px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  ctx.fillText('計測コメント', 88, advY + 38);

  ctx.fillStyle = '#1e293b';
  ctx.font = '19px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  const advLines = [...(active?.analysis?.advice || [])];
  const a3 = afterSnap?.analysis3d || beforeSnap?.analysis3d;
  if (a3) {
    const parts3 = [];
    if (a3.forwardHead3dDeg != null) parts3.push(`頭部前傾 ${a3.forwardHead3dDeg.toFixed(1)}°`);
    if (a3.shoulderYawDeg != null) parts3.push(`肩回旋(Yaw) ${a3.shoulderYawDeg.toFixed(1)}°`);
    if (a3.trunkLean3dDeg != null) parts3.push(`体幹傾き ${a3.trunkLean3dDeg.toFixed(1)}°`);
    if (parts3.length) {
      advLines.push(`3D解析参考: ${parts3.join(' / ')}`);
    }
  }
  advLines.slice(0, 4).forEach((line, i) => {
    ctx.fillText(`・ ${line}`, 88, advY + 76 + i * 30);
  });

  // Footer
  ctx.fillStyle = '#64748b';
  ctx.font = '16px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('※ 本レポートは WebGPU 骨格座標の幾何計測デモ出力であり、医療診断・治療・健康助言を目的とするものではありません。 | Powered by SkelLift', W * 0.5, H - 36);
  ctx.textAlign = 'left';

  return canvas.toDataURL('image/png');
}

/**
 * Auto-detects 'front' vs 'side' view with hysteresis from 3D shoulder yaw (primary)
 * or 2D shoulder-width / torso-height ratio (fallback).
 */
export function detectViewMode(analysis3d, kpts2d, imgW, imgH, prevMode = 'front', confThr = 0.25) {
  const prev = prevMode === 'side' ? 'side' : 'front';
  if (analysis3d && Number.isFinite(analysis3d.shoulderYawDeg)) {
    // Fold yaw modulo 180° so horizontally mirrored front poses (~180°) still classify as 'front'.
    const rawAbsYaw = Math.abs(analysis3d.shoulderYawDeg) % 180;
    const absYaw = Math.min(rawAbsYaw, 180 - rawAbsYaw);
    let mode = prev;
    if (prev === 'front' && absYaw >= 45) mode = 'side';
    else if (prev === 'side' && absYaw <= 36) mode = 'front';
    return { mode, yawDeg: analysis3d.shoulderYawDeg, source: '3d' };
  }

  const w = Math.max(1, imgW || 1);
  const h = Math.max(1, imgH || 1);
  const lSh = getPt(kpts2d, 5, w, h, confThr);
  const rSh = getPt(kpts2d, 6, w, h, confThr);
  const lHip = getPt(kpts2d, 11, w, h, confThr);
  const rHip = getPt(kpts2d, 12, w, h, confThr);
  const shMid = midpoint(lSh, rSh);
  const hipMid = midpoint(lHip, rHip);
  if (lSh && rSh && shMid && hipMid) {
    const shW = Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y);
    const torsoH = Math.hypot(shMid.x - hipMid.x, shMid.y - hipMid.y);
    if (torsoH > 8) {
      const ratio = shW / torsoH;
      let mode = prev;
      if (prev === 'front' && ratio < 0.34) mode = 'side';
      else if (prev === 'side' && ratio >= 0.44) mode = 'front';
      return { mode, yawDeg: null, source: '2d' };
    }
  }
  return { mode: prev, yawDeg: null, source: 'hold' };
}

// ---------- KineLift-3D: view-invariant 3D biomechanics & interactive viewport ----------

function pt3(kpts3d, idx) {
  if (!kpts3d || kpts3d.length < (idx + 1) * 3) return null;
  const x = kpts3d[idx * 3];
  const y = kpts3d[idx * 3 + 1];
  const z = kpts3d[idx * 3 + 2];
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  return { x, y, z };
}

function mid3(a, b) {
  if (!a || !b) return null;
  return { x: 0.5 * (a.x + b.x), y: 0.5 * (a.y + b.y), z: 0.5 * (a.z + b.z) };
}

function sub3(a, b) {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function norm3(v) {
  return Math.hypot(v.x, v.y, v.z);
}

function angle3D(a, b, c) {
  const v1 = sub3(a, b);
  const v2 = sub3(c, b);
  const m1 = norm3(v1);
  const m2 = norm3(v2);
  if (m1 < 1e-4 || m2 < 1e-4) return null;
  const dot = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
  return (Math.acos(clamp(dot / (m1 * m2), -1, 1)) * 180) / Math.PI;
}

/**
 * Computes view-invariant 3D posture metrics from KineLift-3D output (meters rel. to sh_mid,
 * +X viewer-right, +Y up, +Z toward viewer).
 */
export function analyzePosture3D(kpts3d, kpts2d, confThr = 0.25) {
  if (!kpts3d || kpts3d.length < 51) return null;
  const isVis = (i) => !kpts2d || (kpts2d[i * 3 + 2] ?? 0) >= confThr;

  const lEar = pt3(kpts3d, 3);
  const rEar = pt3(kpts3d, 4);
  const lSh = pt3(kpts3d, 5);
  const rSh = pt3(kpts3d, 6);
  const lHip = pt3(kpts3d, 11);
  const rHip = pt3(kpts3d, 12);
  const lKnee = pt3(kpts3d, 13);
  const rKnee = pt3(kpts3d, 14);
  const lAnk = pt3(kpts3d, 15);
  const rAnk = pt3(kpts3d, 16);

  const shMid = mid3(lSh, rSh);
  const hipMid = mid3(lHip, rHip);
  const earMid = (isVis(3) && isVis(4)) ? mid3(lEar, rEar) : (isVis(3) ? lEar : (isVis(4) ? rEar : mid3(lEar, rEar)));

  let forwardHead3dDeg = null;
  if (shMid && earMid) {
    const v = sub3(earMid, shMid);
    const len = norm3(v);
    if (len > 0.03) {
      // Forward pitch angle in sagittal/3D plane (angle from +Y vertical using horizontal displacement)
      forwardHead3dDeg = (Math.atan2(Math.hypot(v.x, v.z), Math.max(1e-4, v.y)) * 180) / Math.PI;
    }
  }

  let shoulderYawDeg = null;
  let shoulderRoll3dDeg = null;
  if (lSh && rSh) {
    // Vector from viewer-right shoulder (6) to viewer-left shoulder (5)
    const sv = sub3(lSh, rSh);
    const horiz = Math.hypot(sv.x, sv.z);
    if (horiz > 0.05) {
      shoulderYawDeg = (Math.atan2(sv.z, sv.x) * 180) / Math.PI;
      shoulderRoll3dDeg = (Math.atan2(sv.y, horiz) * 180) / Math.PI;
    }
  }

  let trunkLean3dDeg = null;
  if (hipMid && shMid) {
    const tv = sub3(shMid, hipMid);
    const len = norm3(tv);
    if (len > 0.05) {
      trunkLean3dDeg = (Math.atan2(Math.hypot(tv.x, tv.z), Math.max(1e-4, tv.y)) * 180) / Math.PI;
    }
  }

  const leftKnee3dDeg = (isVis(11) && isVis(13) && isVis(15) && lHip && lKnee && lAnk)
    ? angle3D(lHip, lKnee, lAnk)
    : null;
  const rightKnee3dDeg = (isVis(12) && isVis(14) && isVis(16) && rHip && rKnee && rAnk)
    ? angle3D(rHip, rKnee, rAnk)
    : null;

  return {
    forwardHead3dDeg,
    shoulderYawDeg,
    shoulderRoll3dDeg,
    trunkLean3dDeg,
    leftKnee3dDeg,
    rightKnee3dDeg,
  };
}

const BONE_STYLE = [
  [5, 6, '#38bdf8'], [11, 12, '#38bdf8'], [5, 11, '#60a5fa'], [6, 12, '#60a5fa'],
  [5, 7, '#22d3ee'], [7, 9, '#22d3ee'],
  [6, 8, '#2dd4bf'], [8, 10, '#2dd4bf'],
  [11, 13, '#22d3ee'], [13, 15, '#22d3ee'],
  [12, 14, '#2dd4bf'], [14, 16, '#2dd4bf'],
  [0, 1, '#fbbf24'], [0, 2, '#fbbf24'], [1, 3, '#fbbf24'], [2, 4, '#fbbf24'],
];

/**
 * Draws an interactive perspective 3D skeleton viewport with floor grid & depth-sorted bones.
 */
export function drawSkeleton3D(ctx, kpts3d, kpts2d, width, height, camera = { yaw: 0.45, pitch: 0.18, zoom: 1.0 }, opts = {}) {
  ctx.clearRect(0, 0, width, height);
  // Subtle dark slate backdrop
  const bg = ctx.createLinearGradient(0, 0, 0, height);
  bg.addColorStop(0, '#020617');
  bg.addColorStop(1, '#0f172a');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  const yaw = camera.yaw ?? 0.45;
  const pitch = clamp(camera.pitch ?? 0.18, -1.1, 1.1);
  const zoom = clamp(camera.zoom ?? 1.0, 0.5, 2.5);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const camDist = 2.65 / zoom;
  const f = Math.min(width, height) * 0.92;
  const ox = width * 0.5;
  const oy = height * 0.34; // place shoulder root nicely in upper-middle so full body fits

  const project = (x, y, z) => {
    // Rotate world around Y (yaw) then X (pitch)
    const x1 = cy * x + sy * z;
    const z1 = -sy * x + cy * z;
    const y2 = cp * y - sp * z1;
    const z2 = sp * y + cp * z1;
    const depth = Math.max(0.4, camDist - z2);
    return { sx: ox + (x1 / depth) * f, sy: oy - (y2 / depth) * f, z: z2, depth };
  };

  // Floor grid at y = -1.25 m
  const floorY = -1.25;
  ctx.save();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
  ctx.lineWidth = 1;
  const gridHalf = 0.9;
  const step = 0.3;
  for (let g = -gridHalf; g <= gridHalf + 0.001; g += step) {
    const a = project(g, floorY, -gridHalf);
    const b = project(g, floorY, gridHalf);
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    ctx.stroke();

    const c = project(-gridHalf, floorY, g);
    const d = project(gridHalf, floorY, g);
    ctx.beginPath();
    ctx.moveTo(c.sx, c.sy);
    ctx.lineTo(d.sx, d.sy);
    ctx.stroke();
  }
  ctx.restore();

  // Origin axes (subtle XYZ triad on floor corner)
  const a0 = project(-0.8, floorY, -0.8);
  const axes = [
    { to: project(-0.55, floorY, -0.8), col: '#f87171', lbl: 'X' },
    { to: project(-0.8, floorY + 0.25, -0.8), col: '#4ade80', lbl: 'Y' },
    { to: project(-0.8, floorY, -0.55), col: '#60a5fa', lbl: 'Z' },
  ];
  ctx.save();
  ctx.font = 'bold 11px monospace';
  for (const ax of axes) {
    ctx.strokeStyle = ax.col;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(a0.sx, a0.sy);
    ctx.lineTo(ax.to.sx, ax.to.sy);
    ctx.stroke();
    ctx.fillStyle = ax.col;
    ctx.fillText(ax.lbl, ax.to.sx + 3, ax.to.sy + 3);
  }
  ctx.restore();

  if (!kpts3d || kpts3d.length < 51) {
    ctx.fillStyle = '#64748b';
    ctx.font = '13px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif';
    ctx.textAlign = 'center';
    const msg = opts.noModelMessage || 'カメラまたは画像を開始すると 3D 骨格を表示します';
    ctx.fillText(msg, width * 0.5, height * 0.52);
    ctx.textAlign = 'left';
    return;
  }

  const proj = [];
  for (let i = 0; i < 17; i++) {
    proj.push(project(kpts3d[i * 3], kpts3d[i * 3 + 1], kpts3d[i * 3 + 2]));
  }

  // Depth-sort bones back-to-front
  const bones = BONE_STYLE.map(([a, b, color]) => ({
    a,
    b,
    color,
    z: 0.5 * (proj[a].z + proj[b].z),
    vis: !kpts2d || ((kpts2d[a * 3 + 2] ?? 0) >= 0.25 && (kpts2d[b * 3 + 2] ?? 0) >= 0.25),
  })).sort((u, v) => u.z - v.z);

  ctx.save();
  ctx.lineCap = 'round';
  for (const bn of bones) {
    const p1 = proj[bn.a];
    const p2 = proj[bn.b];
    ctx.globalAlpha = bn.vis ? 0.96 : 0.35;
    ctx.strokeStyle = bn.color;
    ctx.lineWidth = bn.vis ? 4.2 : 2.5;
    if (!bn.vis) ctx.setLineDash([4, 4]);
    else ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(p1.sx, p1.sy);
    ctx.lineTo(p2.sx, p2.sy);
    ctx.stroke();
  }
  ctx.restore();

  // Depth-sort joints back-to-front
  const joints = Array.from({ length: 17 }, (_, i) => ({
    i,
    p: proj[i],
    vis: !kpts2d || (kpts2d[i * 3 + 2] ?? 0) >= 0.25,
  })).sort((u, v) => u.p.z - v.p.z);

  for (const jt of joints) {
    const r = jt.i === 0 ? 6.5 : ((jt.i === 5 || jt.i === 6 || jt.i === 11 || jt.i === 12) ? 5.2 : 4.0);
    ctx.save();
    ctx.globalAlpha = jt.vis ? 1.0 : 0.38;
    ctx.fillStyle = jt.i <= 4 ? '#fbbf24' : '#f8fafc';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(jt.p.sx, jt.p.sy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
}
