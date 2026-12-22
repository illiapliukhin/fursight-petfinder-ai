import { predictOverlooked } from "./inference.js";
import {
  SAMPLE_PHOTO_PRESETS,
  loadPhotoIntoCanvas,
  analyzeImageCanvas,
  enhanceImageCanvas,
} from "./photo-coach.js";
import {
  recordHumanInteraction,
  getBoostLedger,
  checkRateLimit,
  recordVerifiedBoost,
  renderAdoptionCard,
} from "./anti-bot.js";

const SPONSOR_KEY = "fursight_simulated_sponsors_v1";

let model = null;
let catalog = [];
let scoredPets = [];
let activeSponsorPet = null;
let selectedTierRM = 15;
let selectedTierLabel = "Deworming & Vaccination";
const imgCache = new Map();

function loadSponsors() {
  try { return JSON.parse(localStorage.getItem(SPONSOR_KEY) || "[]"); } catch { return []; }
}
function saveSponsors(arr) {
  try { localStorage.setItem(SPONSOR_KEY, JSON.stringify(arr)); } catch {}
}

function preloadImage(src) {
  if (!src) return Promise.resolve(null);
  if (imgCache.has(src)) return imgCache.get(src);
  const p = new Promise((resolve) => {
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => resolve(im);
    im.onerror = () => resolve(null);
    im.src = src;
  });
  imgCache.set(src, p);
  return p;
}

function updateGlobalLedger() {
  const sponsors = loadSponsors();
  const totalRM = sponsors.reduce((s, x) => s + x.rm, 0);
  const boostLedger = getBoostLedger();
  const grandTotal = totalRM + (boostLedger.totalMatchedRM || 0);
  document.getElementById("ledger-summary").textContent = "Simulated Shelter Pool: RM " + grandTotal.toFixed(2);
  document.getElementById("kpi-funded").textContent = "RM " + totalRM.toFixed(0);
}

function initTabs() {
  const tabs = document.querySelectorAll(".nav-tab");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      recordHumanInteraction();
      tabs.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("panel-" + btn.dataset.tab).classList.add("active");
    });
  });
}

function renderFeed() {
  const sp = document.getElementById("filter-species").value;
  const tier = document.getElementById("filter-tier").value;
  const sort = document.getElementById("sort-by").value;
  const sponsors = loadSponsors();

  let list = scoredPets.filter((item) => {
    if (sp !== "all" && item.pet.species !== sp) return false;
    if (tier === "high" && item.pred.prob < 0.45) return false;
    if (tier === "med" && (item.pred.prob < 0.30 || item.pred.prob >= 0.45)) return false;
    if (tier === "low" && item.pred.prob >= 0.30) return false;
    return true;
  });

  if (sort === "risk") list.sort((a, b) => b.pred.prob - a.pred.prob);
  if (sort === "age") list.sort((a, b) => b.pet.age - a.pet.age);
  if (sort === "photos") list.sort((a, b) => a.pet.photoAmt - b.pet.photoAmt);

  document.getElementById("feed-showing").textContent = "Showing " + list.length + " of " + scoredPets.length + " profiles";
  const grid = document.getElementById("pet-grid");
  grid.innerHTML = "";

  for (const { pet, pred } of list) {
    const pct = Math.round(pred.prob * 100);
    const petFunded = sponsors.filter((s) => s.petId === pet.petId).reduce((a, b) => a + b.rm, 0);
    const ageStr = pet.age < 12 ? pet.age + " mo" : (pet.age / 12).toFixed(1) + " yr";
    const photoSrc = pet.photo || (pet.species === "Cat" ? "img/pets/cat_01.jpg" : "img/pets/dog_01.jpg");

    const card = document.createElement("article");
    card.className = "pet-card";
    card.innerHTML =
      '<div class="pet-photo-wrap">' +
        '<img src="' + escapeHtml(photoSrc) + '" alt="' + escapeHtml(pet.name + " - " + pet.breedName) + '" loading="lazy" />' +
        '<div class="pet-photo-scrim"></div>' +
        '<span class="pet-photo-badge ' + pred.tierClass + '">' + pct + '% risk</span>' +
        '<span class="pet-photo-species">' + escapeHtml(pet.species) + ' &middot; ' + escapeHtml(pet.stateName) + ' &middot; ' + pet.photoAmt + ' photo(s)</span>' +
      '</div>' +
      '<div class="pet-card-body">' +
        '<div>' +
          '<div class="pet-card-top" style="margin-bottom:6px;">' +
            '<div>' +
              '<h3 class="pet-name">' + escapeHtml(pet.name) + '</h3>' +
              '<div class="pet-meta">' + escapeHtml(pet.breedName) + ' &middot; ' + ageStr + ' &middot; ' + escapeHtml(pred.tier) + '</div>' +
            '</div>' +
          '</div>' +
          '<div class="risk-bar-wrap"><div class="risk-bar-fill" style="width:' + Math.min(100, pct) + '%; background:' + (pred.prob >= 0.45 ? "var(--accent)" : "var(--teal)") + '"></div></div>' +
          '<p class="pet-desc">' + escapeHtml(pet.description) + '</p>' +
        '</div>' +
        '<div>' +
          '<div class="drivers-list" style="margin-bottom:12px;">' +
            pred.drivers.map((d) => '<span class="driver-chip ' + (d.deltaPts > 0 ? "pos" : "neg") + '" title="' + escapeHtml(d.hint) + '">' + escapeHtml(d.label) + ' (' + (d.deltaPts > 0 ? "+" : "") + d.deltaPts + '%)</span>').join("") +
          '</div>' +
          '<div class="pet-card-footer">' +
            '<div class="pet-meta">' + (petFunded > 0 ? '<strong style="color:var(--teal);">RM ' + petFunded + ' funded (sim)</strong>' : "Needs care micro-grant") + '</div>' +
            '<button class="btn btn-accent btn-sponsor" data-id="' + escapeHtml(pet.petId) + '">Sponsor Care</button>' +
          '</div>' +
        '</div>' +
      '</div>';
    card.querySelector(".btn-sponsor").addEventListener("click", () => openSponsorModal(pet, pred));
    grid.appendChild(card);
  }
}

function openSponsorModal(pet, pred) {
  activeSponsorPet = pet;
  document.getElementById("sp-title").textContent = "Sponsor " + pet.name;
  document.getElementById("sp-pet-summary").textContent =
    pet.species + " · " + pet.breedName + " · " + pet.stateName + " · Overlooked Risk: " + Math.round(pred.prob * 100) + "% (" + pred.tier + ")";
  document.getElementById("modal-sponsor").classList.add("open");
}

function initSponsorModal() {
  const modal = document.getElementById("modal-sponsor");
  const close = () => modal.classList.remove("open");
  document.getElementById("sp-close").addEventListener("click", close);
  document.getElementById("sp-cancel").addEventListener("click", close);

  document.querySelectorAll(".tier-option").forEach((el) => {
    el.addEventListener("click", () => {
      document.querySelectorAll(".tier-option").forEach((x) => x.classList.remove("selected"));
      el.classList.add("selected");
      selectedTierRM = Number(el.dataset.rm);
      selectedTierLabel = el.dataset.label;
    });
  });

  document.getElementById("sp-confirm").addEventListener("click", () => {
    if (!activeSponsorPet) return;
    recordHumanInteraction();
    const sponsors = loadSponsors();
    sponsors.unshift({
      petId: activeSponsorPet.petId,
      petName: activeSponsorPet.name,
      rm: selectedTierRM,
      shelterNetRM: Math.round(selectedTierRM * 0.97 * 100) / 100,
      label: selectedTierLabel,
      ts: Date.now(),
    });
    saveSponsors(sponsors);
    updateGlobalLedger();
    renderFeed();
    close();
  });
}

function initCustomScorer() {
  const modal = document.getElementById("modal-scorer");
  const close = () => modal.classList.remove("open");
  document.getElementById("btn-open-scorer").addEventListener("click", () => {
    modal.classList.add("open");
    runCustomScore();
  });
  document.getElementById("sc-close").addEventListener("click", close);

  const buildPetFromForm = () => ({
    petId: "custom-" + Date.now(),
    name: document.getElementById("sc-name").value.trim() || "Unnamed Rescue",
    type: Number(document.getElementById("sc-type").value),
    species: Number(document.getElementById("sc-type").value) === 1 ? "Dog" : "Cat",
    age: Number(document.getElementById("sc-age").value || 0),
    breed1: Number(document.getElementById("sc-breed").value),
    breed2: 0,
    breedName: document.getElementById("sc-breed").selectedOptions[0].textContent,
    gender: 2,
    color1: 1,
    color2: 0,
    color3: 0,
    colorName: "Black",
    maturitySize: 2,
    furLength: 1,
    vaccinated: Number(document.getElementById("sc-vacc").value),
    dewormed: 1,
    sterilized: Number(document.getElementById("sc-ster").value),
    health: 1,
    quantity: 1,
    fee: Number(document.getElementById("sc-fee").value || 0),
    state: 41326,
    stateName: "Selangor",
    videoAmt: 0,
    photoAmt: Number(document.getElementById("sc-photos").value || 0),
    description: document.getElementById("sc-desc").value.trim(),
    photo: Number(document.getElementById("sc-type").value) === 1 ? "img/pets/dog_03.jpg" : "img/pets/cat_02.jpg",
  });

  function runCustomScore() {
    if (!model) return;
    const pet = buildPetFromForm();
    const t0 = performance.now();
    const pred = predictOverlooked(model, pet);
    const dt = (performance.now() - t0).toFixed(2);
    const pct = Math.round(pred.prob * 100);
    document.getElementById("sc-result").innerHTML =
      '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">' +
        '<div><strong>' + escapeHtml(pet.name) + '</strong> &middot; <span class="pet-meta">Scored locally in ' + dt + ' ms</span></div>' +
        '<span class="risk-badge ' + pred.tierClass + '">' + pct + '% Overlooked Risk</span>' +
      '</div>' +
      '<div class="pet-meta" style="margin-bottom:8px;">Tier: ' + pred.tier + ' &middot; Est. wait: ' + pred.waitHorizon + ' (LGB ' + (pred.pLgb * 100).toFixed(1) + '% / LR ' + (pred.pLr * 100).toFixed(1) + '%)</div>' +
      '<div class="drivers-list">' +
        pred.drivers.map((d) => '<span class="driver-chip ' + (d.deltaPts > 0 ? "pos" : "neg") + '">' + escapeHtml(d.label) + ' (' + (d.deltaPts > 0 ? "+" : "") + d.deltaPts + '%)</span>').join("") +
      '</div>';
  }

  document.getElementById("sc-run").addEventListener("click", runCustomScore);
  document.getElementById("sc-add-feed").addEventListener("click", () => {
    const pet = buildPetFromForm();
    const pred = predictOverlooked(model, pet);
    scoredPets.unshift({ pet, pred });
    renderFeed();
    populateBoosterSelect();
    document.getElementById("kpi-count").textContent = String(scoredPets.length);
    document.getElementById("kpi-critical").textContent = String(scoredPets.filter((x) => x.pred.prob >= 0.45).length);
    close();
  });
}

// === TAB 2: PHOTO APPEAL COACH WITH INTERACTIVE BEFORE/AFTER SLIDER ===
function initPhotoCoach() {
  const cOrig = document.getElementById("canvas-orig");
  const cEnh = document.getElementById("canvas-enh");
  const compareEl = document.getElementById("ba-compare");
  const sliderEl = document.getElementById("ba-slider");
  const afterLabel = document.getElementById("ba-after-label");

  const setSplit = (pct) => {
    const clamped = Math.max(0, Math.min(100, pct));
    compareEl.style.setProperty("--split", clamped + "%");
    sliderEl.value = String(Math.round(clamped));
  };

  sliderEl.addEventListener("input", () => setSplit(Number(sliderEl.value)));

  let dragging = false;
  const updateFromPointer = (clientX) => {
    const rect = compareEl.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setSplit(pct);
  };
  compareEl.addEventListener("pointerdown", (e) => {
    dragging = true;
    compareEl.setPointerCapture(e.pointerId);
    updateFromPointer(e.clientX);
  });
  compareEl.addEventListener("pointermove", (e) => {
    if (dragging) updateFromPointer(e.clientX);
  });
  compareEl.addEventListener("pointerup", () => { dragging = false; });
  compareEl.addEventListener("pointercancel", () => { dragging = false; });

  const renderDiagnostics = (res, prefix = "") => {
    document.getElementById("photo-score").textContent = prefix + res.appealScore + " / 100";
    const liftPct = Math.max(2, Math.round((res.appealScore - 35) * 0.22));
    document.getElementById("photo-risk-lift").textContent = "-" + Math.min(18, Math.max(3, liftPct)) + "% risk";

    const subs = [
      ["Sharpness (Laplacian var: " + res.raw.lapVar + ")", res.subscores.sharpness],
      ["Exposure (Mean lum: " + res.raw.meanLum + "/255)", res.subscores.exposure],
      ["Contrast (Std dev: " + res.raw.stdLum + ")", res.subscores.contrast],
      ["Center Subject Focus (" + res.raw.focusRatio + "x)", res.subscores.focus],
      ["Background Cleanliness", res.subscores.clutter],
    ];
    document.getElementById("photo-subscores").innerHTML = subs.map(([label, val]) =>
      '<div style="margin-bottom:8px;">' +
        '<div style="display:flex; justify-content:space-between; font-size:12.5px; margin-bottom:3px;"><span>' + label + '</span><strong class="mono">' + val + '/100</strong></div>' +
        '<div class="risk-bar-wrap" style="margin:0;"><div class="risk-bar-fill" style="width:' + val + '%; background:' + (val >= 65 ? "var(--teal)" : val >= 45 ? "#d97706" : "var(--accent)") + '"></div></div>' +
      '</div>'
    ).join("");

    document.getElementById("photo-advice").innerHTML = res.advice.map((a) =>
      '<div class="advice-item" style="margin-bottom:8px; padding:10px 12px; border-radius:8px; background:var(--surface-alt); border-left:3px solid ' + (a.severity === "high" ? "var(--accent)" : a.severity === "good" ? "var(--teal)" : "#d97706") + ';">' +
        '<strong style="font-size:13px;">' + escapeHtml(a.metric) + '</strong>' +
        '<div class="pet-meta" style="margin-top:3px;">' + escapeHtml(a.detail) + '</div>' +
      '</div>'
    ).join("");
  };

  const syncEnhCopy = () => {
    cEnh.width = cOrig.width;
    cEnh.height = cOrig.height;
    cEnh.getContext("2d").drawImage(cOrig, 0, 0);
  };

  const runPreset = async (key) => {
    const preset = SAMPLE_PHOTO_PRESETS[key] || SAMPLE_PHOTO_PRESETS.dim;
    document.querySelectorAll(".preset-btn").forEach((b) =>
      b.classList.toggle("active-preset", b.dataset.preset === key)
    );
    await loadPhotoIntoCanvas(cOrig, preset.src, 800);
    syncEnhCopy();
    afterLabel.textContent = "After (Click Auto-Enhance)";
    setSplit(100); // show full original until Auto-Enhance is clicked
    renderDiagnostics(analyzeImageCanvas(cOrig, model?.pawpularity?.levers));
  };

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => runPreset(btn.dataset.preset));
  });

  document.getElementById("photo-upload").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    loadPhotoIntoCanvas(cOrig, url, 800).then(() => {
      syncEnhCopy();
      afterLabel.textContent = "After (Click Auto-Enhance)";
      setSplit(100);
      renderDiagnostics(analyzeImageCanvas(cOrig, model?.pawpularity?.levers));
      URL.revokeObjectURL(url);
    });
  });

  document.getElementById("btn-enhance").addEventListener("click", () => {
    recordHumanInteraction();
    const before = analyzeImageCanvas(cOrig, model?.pawpularity?.levers);
    enhanceImageCanvas(cOrig, cEnh);
    const after = analyzeImageCanvas(cEnh, model?.pawpularity?.levers);
    afterLabel.textContent = "After (+" + Math.max(0, after.appealScore - before.appealScore) + " pts)";
    setSplit(50);
    renderDiagnostics(after, before.appealScore + " → ");
  });

  document.getElementById("btn-download-enh").addEventListener("click", () => {
    const a = document.createElement("a");
    a.download = "fursight-enhanced-pet.png";
    a.href = cEnh.toDataURL("image/png");
    a.click();
  });

  document.getElementById("btn-pro-sim").addEventListener("click", () => {
    recordHumanInteraction();
    document.getElementById("pro-status").innerHTML =
      '<strong style="color:var(--teal);">Simulated Pro Pass Unlocked (RM 12 -> 100% allocated to shelter care).</strong> Batch 20-photo studio polish &amp; print-ready posters enabled.';
  });

  // Load dim shelter dog preset immediately on boot
  runPreset("dim");
}

// === TAB 3: ADOPTION BOOSTER WITH REAL PET PHOTO ON 1080x1080 CARD ===
function populateBoosterSelect() {
  const sel = document.getElementById("booster-pet-select");
  sel.innerHTML = "";
  scoredPets.slice(0, 18).forEach(({ pet, pred }, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = pet.name + " (" + pet.species + ", " + Math.round(pred.prob * 100) + "% risk)";
    sel.appendChild(opt);
  });
}

function initBooster() {
  const sel = document.getElementById("booster-pet-select");
  const canvas = document.getElementById("canvas-card");

  const redraw = async () => {
    const item = scoredPets[Number(sel.value) || 0];
    if (!item) return;
    const im = await preloadImage(item.pet.photo);
    renderAdoptionCard(canvas, item.pet, item.pred, im);
    const rl = checkRateLimit(item.pet.petId);
    document.getElementById("boost-cap-status").textContent = rl.allowed
      ? "Daily cap: " + rl.remainingToday + " remaining"
      : rl.reason;
  };

  const renderLedger = () => {
    const ledger = getBoostLedger();
    const el = document.getElementById("boost-ledger-list");
    if (!ledger.boosts.length) {
      el.textContent = "No verified boosts yet in this session.";
      return;
    }
    el.innerHTML = ledger.boosts.slice(0, 6).map((b) =>
      '<div style="padding:6px 0; border-bottom:1px solid var(--border);">' +
        '<strong>' + escapeHtml(b.petName) + '</strong> &middot; +RM 1.50 matched &middot; ' +
        '<span class="mono">nonce=' + b.nonce + ' (' + b.elapsedMs + 'ms) hash=' + b.hashPrefix + '…</span>' +
      '</div>'
    ).join("");
  };

  sel.addEventListener("change", redraw);
  document.getElementById("btn-download-card").addEventListener("click", () => {
    const item = scoredPets[Number(sel.value) || 0];
    const a = document.createElement("a");
    a.download = "fursight-adoption-card-" + (item?.pet?.name || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-") + ".png";
    a.href = canvas.toDataURL("image/png");
    a.click();
  });

  document.getElementById("btn-verify-boost").addEventListener("click", async () => {
    const item = scoredPets[Number(sel.value) || 0];
    if (!item) return;
    const out = document.getElementById("pow-output");
    out.textContent = "Solving 12-bit SHA-256 Hashcash Proof-of-Work in browser...";
    const res = await recordVerifiedBoost(item.pet);
    if (!res.ok) {
      out.textContent = "BLOCKED BY ANTI-BOT GUARD: " + res.reason;
      return;
    }
    const e = res.entry;
    out.textContent =
      "VERIFIED HUMAN BOOST\n" +
      "Pet: " + e.petName + " (#" + e.petId + ")\n" +
      "SHA-256 Hash: " + e.hashPrefix + "... (12 leading zero bits)\n" +
      "Nonce: " + e.nonce + " | Solve time: " + e.elapsedMs + " ms | Interactions: " + e.interactionEvents + "\n" +
      "Matched Pool Credit: +RM 1.50 (Total Matched: RM " + res.ledger.totalMatchedRM.toFixed(2) + ")";
    updateGlobalLedger();
    renderLedger();
    redraw();
  });

  redraw();
  renderLedger();
}

// === TAB 4: UNIT ECONOMICS CALCULATOR ===
function initEconomicsCalculator() {
  const mauEl = document.getElementById("econ-mau");
  const convEl = document.getElementById("econ-conv");
  const avgEl = document.getElementById("econ-avg");
  const proEl = document.getElementById("econ-pro");

  const recompute = () => {
    const mau = Number(mauEl.value);
    const conv = Number(convEl.value) / 100;
    const avgRM = Number(avgEl.value);
    const proConv = Number(proEl.value) / 100;

    document.getElementById("econ-mau-val").textContent = mau.toLocaleString();
    document.getElementById("econ-conv-val").textContent = (conv * 100).toFixed(1) + "%";
    document.getElementById("econ-avg-val").textContent = "RM " + avgRM;
    document.getElementById("econ-pro-val").textContent = (proConv * 100).toFixed(1) + "%";

    const grossSponsorRM = mau * conv * avgRM;
    const grossProRM = mau * proConv * 12;
    const netShelterRM = grossSponsorRM * 0.97 + grossProRM * 0.97;
    const usdApprox = netShelterRM / 4.45;
    const costPer1k = 0.00;

    document.getElementById("econ-cost-per-1k").textContent = "$" + costPer1k.toFixed(2);
    document.getElementById("econ-net-rm").textContent = "RM " + Math.round(netShelterRM).toLocaleString();
    document.getElementById("econ-usd-equiv").textContent = "~$" + Math.round(usdApprox).toLocaleString() + " USD/mo to shelters (97% net)";
  };

  [mauEl, convEl, avgEl, proEl].forEach((el) => el.addEventListener("input", recompute));
  recompute();
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function boot() {
  initTabs();
  document.addEventListener("pointerdown", recordHumanInteraction, { passive: true });

  const [mRes, cRes] = await Promise.all([
    fetch("model/overlooked-model.json"),
    fetch("model/catalog.json"),
  ]);
  model = await mRes.json();
  catalog = await cRes.json();

  const t0 = performance.now();
  scoredPets = catalog.map((pet) => ({ pet, pred: predictOverlooked(model, pet) }));
  const elapsedMs = (performance.now() - t0).toFixed(1);

  document.getElementById("telemetry-model").textContent =
    "v2.0 LGB+LR+TFIDF Ready (62.0 KB · " + elapsedMs + " ms)";
  document.getElementById("kpi-count").textContent = String(scoredPets.length);
  document.getElementById("kpi-latency").textContent = "All " + scoredPets.length + " scored in " + elapsedMs + " ms locally";
  document.getElementById("kpi-critical").textContent = String(scoredPets.filter((x) => x.pred.prob >= 0.45).length);

  ["filter-species", "filter-tier", "sort-by"].forEach((id) =>
    document.getElementById(id).addEventListener("change", renderFeed)
  );

  updateGlobalLedger();
  renderFeed();
  initSponsorModal();
  initCustomScorer();
  initPhotoCoach();
  populateBoosterSelect();
  initBooster();
  initEconomicsCalculator();
}

boot().catch((err) => {
  console.error(err);
  document.getElementById("telemetry-model").textContent = "Model load error";
});
