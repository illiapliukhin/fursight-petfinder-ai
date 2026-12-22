/**
 * FurSight — 100% Client-Side Photo Appeal Coach (HTML5 Canvas CV)
 * Zero server uploads, zero GPU cost, full privacy.
 */

export const SAMPLE_PHOTO_PRESETS = {
  dim: {
    src: "img/pets/coach_dim_shelter.jpg",
    label: "Dim Kennel Dog (Underexposed)",
  },
  flat: {
    src: "img/pets/coach_flat_cat.jpg",
    label: "Low-Contrast Indoor Cat",
  },
  good: {
    src: "img/pets/coach_bright_portrait.jpg",
    label: "Golden-Hour Shelter Portrait",
  },
};

export function loadPhotoIntoCanvas(canvas, src, maxDim = 800) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const iw = img.naturalWidth || img.width;
      const ih = img.naturalHeight || img.height;
      const scale = Math.min(1, maxDim / Math.max(iw, ih));
      canvas.width = Math.max(1, Math.round(iw * scale));
      canvas.height = Math.max(1, Math.round(ih * scale));
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(img);
    };
    img.onerror = (err) => reject(err);
    img.src = src;
  });
}

export function analyzeImageCanvas(canvas, pawLevers = {}) {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;

  const step = Math.max(1, Math.floor(Math.max(w, h) / 260));
  const sw = Math.floor(w / step);
  const sh = Math.floor(h / step);
  const gray = new Float32Array(sw * sh);

  let sumLum = 0, sumLumSq = 0, clippedDark = 0, clippedBright = 0, satSum = 0;

  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const idx = ((y * step) * w + (x * step)) * 4;
      const r = d[idx], g = d[idx + 1], b = d[idx + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[y * sw + x] = lum;
      sumLum += lum;
      sumLumSq += lum * lum;
      if (lum < 18) clippedDark++;
      if (lum > 242) clippedBright++;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      satSum += mx > 0 ? (mx - mn) / mx : 0;
    }
  }

  const n = sw * sh;
  const meanLum = sumLum / n;
  const stdLum = Math.sqrt(Math.max(0, sumLumSq / n - meanLum * meanLum));
  const darkFrac = clippedDark / n;
  const brightFrac = clippedBright / n;
  const meanSat = satSum / n;

  let lapSum = 0, lapSqSum = 0, lapCount = 0;
  let centerEnergy = 0, centerN = 0, borderEnergy = 0, borderN = 0;
  const cx0 = Math.floor(sw * 0.22), cx1 = Math.floor(sw * 0.78);
  const cy0 = Math.floor(sh * 0.20), cy1 = Math.floor(sh * 0.80);

  for (let y = 1; y < sh - 1; y++) {
    for (let x = 1; x < sw - 1; x++) {
      const c = gray[y * sw + x];
      const lap =
        gray[(y - 1) * sw + x] +
        gray[(y + 1) * sw + x] +
        gray[y * sw + (x - 1)] +
        gray[y * sw + (x + 1)] -
        4 * c;
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
      const e = Math.abs(lap);
      if (x >= cx0 && x <= cx1 && y >= cy0 && y <= cy1) {
        centerEnergy += e; centerN++;
      } else {
        borderEnergy += e; borderN++;
      }
    }
  }

  const lapMean = lapSum / Math.max(1, lapCount);
  const lapVar = Math.max(0, lapSqSum / Math.max(1, lapCount) - lapMean * lapMean);
  const centerAvg = centerEnergy / Math.max(1, centerN);
  const borderAvg = borderEnergy / Math.max(1, borderN);
  const focusRatio = centerAvg / Math.max(0.5, borderAvg);

  const sharpnessScore = Math.min(100, Math.round((Math.log1p(lapVar) / Math.log1p(650)) * 100));
  const exposureErr = Math.abs(meanLum - 128) / 128;
  const exposureScore = Math.max(0, Math.min(100, Math.round((1 - exposureErr * 1.25 - (darkFrac + brightFrac) * 0.8) * 100)));
  const contrastScore = Math.max(0, Math.min(100, Math.round((1 - Math.abs(stdLum - 56) / 60) * 100)));
  const focusScore = Math.max(0, Math.min(100, Math.round(((focusRatio - 0.65) / 1.15) * 100)));
  const clutterScore = Math.max(0, Math.min(100, Math.round(100 - Math.min(100, (borderAvg / 16) * 55))));

  const rawAppeal =
    0.30 * sharpnessScore +
    0.24 * exposureScore +
    0.18 * contrastScore +
    0.18 * focusScore +
    0.10 * clutterScore;

  const blurPenalty = sharpnessScore < 42 ? (pawLevers.Blur ?? -3.63) : 0;
  const infoPenalty = clutterScore < 45 ? (pawLevers.Info ?? -0.69) : 0;
  const focusBonus = focusScore >= 65 ? 2.4 : 0;
  const appealScore = Math.max(12, Math.min(98, Math.round(rawAppeal + blurPenalty + infoPenalty + focusBonus)));

  const advice = [];
  if (sharpnessScore < 48) {
    advice.push({
      severity: "high",
      metric: "Blur / Sharpness",
      detail: "Laplacian variance is low (" + Math.round(lapVar) + "). In the 9,912-photo Pawpularity dataset, blurry listings suffer a -3.63 pt engagement penalty. Click 1-Click Auto-Enhance for crisp eye & fur detail.",
    });
  }
  if (meanLum < 96) {
    advice.push({
      severity: "high",
      metric: "Underexposed Kennel Lighting",
      detail: "Mean luminance is " + Math.round(meanLum) + "/255 (dim indoor lighting). Auto-Enhance applies adaptive gamma shadow recovery and warm daylight white-balance.",
    });
  } else if (meanLum > 185 || brightFrac > 0.18) {
    advice.push({
      severity: "medium",
      metric: "Overexposed Highlights",
      detail: "Highlights are blown out (" + Math.round(brightFrac * 100) + "% clipped). Shoot in open shade rather than harsh noon glare.",
    });
  }
  if (stdLum < 38) {
    advice.push({
      severity: "medium",
      metric: "Flat Contrast",
      detail: "Dynamic contrast is low (σ=" + stdLum.toFixed(1) + "). Auto-Enhance expands midtone contrast so the pet pops naturally against shelter walls.",
    });
  }
  if (focusRatio < 1.05) {
    advice.push({
      severity: "medium",
      metric: "Subject Framing",
      detail: "Center-to-border detail ratio is " + focusRatio.toFixed(2) + "x. Crop closer so the pet's face fills the center third of the frame.",
    });
  }
  if (advice.length === 0) {
    advice.push({
      severity: "good",
      metric: "Adoption-Ready Portrait",
      detail: "Sharp focus, balanced warm daylight exposure, and clear center subject separation. Upload 4–5 shots of this quality to cut overlooked risk.",
    });
  }

  return {
    appealScore,
    subscores: { sharpness: sharpnessScore, exposure: exposureScore, contrast: contrastScore, focus: focusScore, clutter: clutterScore },
    raw: { meanLum: Math.round(meanLum), stdLum: Number(stdLum.toFixed(1)), lapVar: Math.round(lapVar), focusRatio: Number(focusRatio.toFixed(2)), meanSat: Number(meanSat.toFixed(2)) },
    advice,
  };
}

export function enhanceImageCanvas(srcCanvas, dstCanvas) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  dstCanvas.width = w;
  dstCanvas.height = h;
  const sCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
  const dCtx = dstCanvas.getContext("2d", { willReadFrequently: true });
  const srcData = sCtx.getImageData(0, 0, w, h);
  const d = srcData.data;

  const hist = new Uint32Array(256);
  let lumSum = 0;
  const totalPx = w * h;
  for (let i = 0; i < d.length; i += 4) {
    const lum = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
    hist[lum]++;
    lumSum += lum;
  }
  const meanLum = lumSum / Math.max(1, totalPx);

  let acc = 0, lo = 0, hi = 255;
  const loTarget = totalPx * 0.015;
  const hiTarget = totalPx * 0.985;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= loTarget && lo === 0) lo = i;
    if (acc >= hiTarget) { hi = i; break; }
  }
  const span = Math.max(36, hi - lo);
  const gamma = meanLum < 92 ? 0.72 : meanLum < 115 ? 0.76 : meanLum > 165 ? 1.12 : 0.94;
  const satBoost = meanLum < 105 ? 1.26 : 1.12;
  const warmR = meanLum < 105 ? 1.06 : 1.02;
  const warmB = meanLum < 105 ? 0.95 : 0.98;

  const lut = new Uint8ClampedArray(256);
  for (let i = 0; i < 256; i++) {
    const norm = Math.max(0, Math.min(1, (i - lo) / span));
    const lifted = Math.pow(norm, gamma);
    const sCurve = lifted < 0.5
      ? 0.5 * Math.pow(2 * lifted, 1.08)
      : 1 - 0.5 * Math.pow(2 * (1 - lifted), 1.08);
    lut[i] = Math.round(Math.max(0, Math.min(255, sCurve * 255)));
  }

  const out = new Uint8ClampedArray(d.length);
  for (let i = 0; i < d.length; i += 4) {
    let r = lut[d[i]] * warmR;
    let g = lut[d[i + 1]];
    let b = lut[d[i + 2]] * warmB;
    const avg = 0.299 * r + 0.587 * g + 0.114 * b;
    r = avg + (r - avg) * satBoost;
    g = avg + (g - avg) * satBoost;
    b = avg + (b - avg) * satBoost;
    out[i] = Math.max(0, Math.min(255, r));
    out[i + 1] = Math.max(0, Math.min(255, g));
    out[i + 2] = Math.max(0, Math.min(255, b));
    out[i + 3] = 255;
  }

  const sharp = new Uint8ClampedArray(out.length);
  const amt = 0.60;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const center = out[idx + c];
        const blur = (
          out[((y - 1) * w + x) * 4 + c] +
          out[((y + 1) * w + x) * 4 + c] +
          out[(y * w + (x - 1)) * 4 + c] +
          out[(y * w + (x + 1)) * 4 + c] +
          center * 2
        ) / 6;
        sharp[idx + c] = Math.max(0, Math.min(255, center + (center - blur) * amt));
      }
      sharp[idx + 3] = 255;
    }
  }
  for (let x = 0; x < w; x++) {
    for (const y of [0, h - 1]) {
      const idx = (y * w + x) * 4;
      sharp[idx] = out[idx]; sharp[idx + 1] = out[idx + 1]; sharp[idx + 2] = out[idx + 2]; sharp[idx + 3] = 255;
    }
  }
  for (let y = 0; y < h; y++) {
    for (const x of [0, w - 1]) {
      const idx = (y * w + x) * 4;
      sharp[idx] = out[idx]; sharp[idx + 1] = out[idx + 1]; sharp[idx + 2] = out[idx + 2]; sharp[idx + 3] = 255;
    }
  }

  dCtx.putImageData(new ImageData(sharp, w, h), 0, 0);
}
