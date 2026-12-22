import { predictOverlooked } from "./inference.js";
import { analyzeImageCanvas, enhanceImageCanvas, renderSampleShelterPhoto } from "./photo-coach.js";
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

function loadSponsors() {
  try { return JSON.parse(localStorage.getItem(SPONSOR_KEY) || "[]"); } catch { return []; }
}
function saveSponsors(arr) {
  try { localStorage.setItem(SPONSOR_KEY, JSON.stringify(arr)); } catch {}
}

function updateGlobalLedger() {
  const sponsors = loadSponsors();
  const totalRM = sponsors.reduce((s, x) => s + x.rm, 0);
  const boostLedger = getBoostLedger();
  const grandTotal = totalRM + (boostLedger.totalMatchedRM || 0);
  document.getElementById("ledger-summary").textContent = `Simulated Shelter Pool: RM ${grandTotal.toFixed(2)}`;
  document.getElementById("kpi-funded").textContent = `RM ${totalRM.toFixed(0)}`;
}

function initTabs() {
  const tabs = document.querySelectorAll(".nav-tab");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      recordHumanInteraction();
      tabs.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`panel-${btn.dataset.tab}`).classList.add("active");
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

  document.getElementById("feed-showing").textContent = `Showing ${list.length} of ${scoredPets.length} profiles`;
  const grid = document.getElementById("pet-grid");
  grid.innerHTML = "";

  for (const { pet, pred } of list) {
    const pct = Math.round(pred.prob * 100);
    const petFunded = sponsors.filter((s) => s.petId === pet.petId).reduce((a, b) => a + b.rm, 0);
    const ageStr = pet.age < 12 ? `${pet.age} mo` : `${(pet.age / 12).toFixed(1)} yr`;

    const card = document.createElement("article");
    card.className = "pet-card";
    card.innerHTML = `
      <div>
        <div class="pet-card-top">
          <div>
            <h3 class="pet-name">${escapeHtml(pet.name)}</h3>
            <div class="pet-meta">${escapeHtml(pet.species)} &middot; ${escapeHtml(pet.breedName)} &middot; ${ageStr} &middot; ${escapeHtml(pet.stateName)}</div>
          </div>
          <span class="risk-badge ${pred.tierClass}">${pct}% risk</span>
        </div>
        <div class="risk-bar-wrap"><div class="risk-bar-fill" style="width:${Math.min(100, pct)}%; background:${pred.prob >= 0.45 ? "var(--accent)" : "var(--teal)"}"></div></div>
        <div class="pet-meta" style="margin-bottom:8px;">${pred.tier} &middot; Est. wait: ${pred.waitHorizon} &middot; ${pet.photoAmt} photo(s)</div>
        <p class="pet-desc">${escapeHtml(pet.description)}</p>
      </div>
      <div>
        <div class="drivers-list" style="margin-bottom:12px;">
          ${pred.drivers.map((d) => `<span class="driver-chip ${d.deltaPts > 0 ? "pos" : "neg"}" title="${escapeHtml(d.hint)}">${escapeHtml(d.label)} (${d.deltaPts > 0 ? "+" : ""}${d.deltaPts}%)</span>`).join("")}
        </div>
        <div class="pet-card-footer">
          <div class="pet-meta">${petFunded > 0 ? `<strong style="color:var(--teal);">RM ${petFunded} funded (sim)</strong>` : "Needs care micro-grant"}</div>
          <button class="btn btn-accent btn-sponsor" data-id="${escapeHtml(pet.petId)}">Sponsor Care</button>
        </div>
      </div>
    `;
    card.querySelector(".btn-sponsor").addEventListener("click", () => openSponsorModal(pet, pred));
    grid.appendChild(card);
  }
}

function openSponsorModal(pet, pred) {
  activeSponsorPet = pet;
  document.getElementById("sp-title").textContent = `Sponsor ${pet.name}`;
  document.getElementById("sp-pet-summary").textContent =
    `${pet.species} · ${pet.breedName} · ${pet.stateName} · Overlooked Risk: ${Math.round(pred.prob * 100)}% (${pred.tier})`;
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
    photoAmt: Number(document.getElementById("sc-photos").value || 0),
    breed1: Number(document.getElementById("sc-breed").value),
    breed2: 0,
    breedName: Number(document.getElementById("sc-breed").value) === 307 ? "Mixed / Domestic" : "Recognized Breed",
    gender: 1,
    color1: 1, color2: 0, color3: 0,
    maturitySize: 2, furLength: 1,
    vaccinated: Number(document.getElementById("sc-vacc").value),
    dewormed: 1,
    sterilized: Number(document.getElementById("sc-ster").value),
    health: 1, quantity: 1,
    fee: Number(document.getElementById("sc-fee").value || 0),
    state: 41326, stateName: "Selangor",
    videoAmt: 0,
    description: document.getElementById("sc-desc").value.trim(),
  });

  const runCustomScore = () => {
    const pet = buildPetFromForm();
    const t0 = performance.now();
    const pred = predictOverlooked(model, pet);
    const dt = (performance.now() - t0).toFixed(2);
    document.getElementById("sc-result").innerHTML =
      `<strong>Overlooked Risk: ${(pred.prob * 100).toFixed(1)}% (${pred.tier})</strong> | Client inference: ${dt} ms<br/>` +
      `Drivers: ${pred.drivers.map((d) => `${d.label} (${d.deltaPts > 0 ? "+" : ""}${d.deltaPts}%)`).join(" · ") || "Balanced baseline"}`;
    return { pet, pred };
  };

  document.getElementById("sc-run").addEventListener("click", runCustomScore);
  document.getElementById("sc-add-feed").addEventListener("click", () => {
    const { pet, pred } = runCustomScore();
    scoredPets.unshift({ pet, pred });
    renderFeed();
    populateBoosterSelect();
    close();
  });
}

function initPhotoCoach() {
  const origCanvas = document.getElementById("canvas-orig");
  const enhCanvas = document.getElementById("canvas-enh");

  const runAnalysis = (canvasToAnalyze) => {
    const levers = model?.pawpularity?.levers || {};
    const res = analyzeImageCanvas(canvasToAnalyze, levers);
    document.getElementById("photo-score").textContent = `${res.appealScore} / 100`;

    // Counterfactual risk lift on a representative 1-photo adult mixed dog -> 5 crisp photos
    const sample1 = { type: 1, age: 18, breed1: 307, photoAmt: 1, sterilized: 2, vaccinated: 1, dewormed: 1, state: 41326, description: "Friendly rescue dog looking for a loving home." };
    const p1 = predictOverlooked(model, sample1).prob;
    const p5 = predictOverlooked(model, { ...sample1, photoAmt: 5 }).prob;
    const dropPts = Math.max(2, Math.round((p1 - p5) * 100));
    document.getElementById("photo-risk-lift").textContent = `-${dropPts}% risk`;

    const subEl = document.getElementById("photo-subscores");
    subEl.innerHTML = Object.entries(res.subscores)
      .map(([k, v]) => `
        <div class="subscore-row">
          <span class="subscore-label">${k[0].toUpperCase() + k.slice(1)}</span>
          <div class="subscore-bar"><div class="subscore-fill" style="width:${v}%; background:${v < 45 ? "var(--accent)" : "var(--teal)"}"></div></div>
          <span class="subscore-val">${v}/100</span>
        </div>`)
      .join("");

    document.getElementById("photo-advice").innerHTML = res.advice
      .map((a) => `<div class="advice-item ${a.severity}"><strong>${escapeHtml(a.metric)}:</strong> ${escapeHtml(a.detail)}</div>`)
      .join("");
  };

  const loadPreset = (preset) => {
    renderSampleShelterPhoto(origCanvas, preset);
    enhanceImageCanvas(origCanvas, enhCanvas);
    runAnalysis(origCanvas);
  };

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      recordHumanInteraction();
      loadPreset(btn.dataset.preset);
    });
  });

  document.getElementById("photo-upload").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const img = new Image();
    img.onload = () => {
      const maxDim = 720;
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      origCanvas.width = Math.round(img.width * scale);
      origCanvas.height = Math.round(img.height * scale);
      origCanvas.getContext("2d").drawImage(img, 0, 0, origCanvas.width, origCanvas.height);
      enhanceImageCanvas(origCanvas, enhCanvas);
      runAnalysis(origCanvas);
    };
    img.src = URL.createObjectURL(file);
  });

  document.getElementById("btn-enhance").addEventListener("click", () => {
    enhanceImageCanvas(origCanvas, enhCanvas);
    runAnalysis(enhCanvas);
  });

  document.getElementById("btn-download-enh").addEventListener("click", () => {
    const a = document.createElement("a");
    a.download = "fursight-enhanced-pet.png";
    a.href = enhCanvas.toDataURL("image/png");
    a.click();
  });

  document.getElementById("btn-pro-sim").addEventListener("click", () => {
    document.getElementById("pro-status").innerHTML =
      `<strong style="color:var(--teal);">Simulated Pro Pass Unlocked (RM 12 recorded):</strong> Batch studio polish &amp; watermark-free adoption posters enabled for this session.`;
  });

  loadPreset("kennel_dim");
}

function populateBoosterSelect() {
  const sel = document.getElementById("booster-pet-select");
  sel.innerHTML = scoredPets
    .slice(0, 20)
    .map((x, idx) => `<option value="${idx}">${escapeHtml(x.pet.name)} (${Math.round(x.pred.prob * 100)}% risk &middot; ${escapeHtml(x.pet.species)}, ${escapeHtml(x.pet.stateName)})</option>`)
    .join("");
  renderSelectedCard();
}

function renderSelectedCard() {
  const idx = Number(document.getElementById("booster-pet-select").value || 0);
  const item = scoredPets[idx];
  if (!item) return;
  renderAdoptionCard(document.getElementById("canvas-card"), item.pet, item.pred);
  updateBoostStatus(item.pet.petId);
}

function updateBoostStatus(petId) {
  const rl = checkRateLimit(petId);
  const statusEl = document.getElementById("boost-cap-status");
  statusEl.textContent = rl.allowed ? `Daily cap: ${rl.remainingToday} remaining` : rl.reason;

  const ledger = getBoostLedger();
  const listEl = document.getElementById("boost-ledger-list");
  if (!ledger.boosts.length) {
    listEl.textContent = "No verified boosts yet in this session.";
  } else {
    listEl.innerHTML = ledger.boosts
      .slice(0, 6)
      .map((b) => `<div style="padding:4px 0; border-bottom:1px solid var(--border);"><strong>${escapeHtml(b.petName)}</strong> &middot; PoW <code>${b.hashPrefix}...</code> (nonce ${b.nonce}, ${b.elapsedMs} ms) &middot; +RM 1.50 matched</div>`)
      .join("");
  }
}

function initBooster() {
  document.getElementById("booster-pet-select").addEventListener("change", renderSelectedCard);
  document.getElementById("btn-download-card").addEventListener("click", () => {
    const a = document.createElement("a");
    a.download = "fursight-adoption-card.png";
    a.href = document.getElementById("canvas-card").toDataURL("image/png");
    a.click();
  });

  document.getElementById("btn-verify-boost").addEventListener("click", async () => {
    const idx = Number(document.getElementById("booster-pet-select").value || 0);
    const item = scoredPets[idx];
    if (!item) return;
    const out = document.getElementById("pow-output");
    out.textContent = "Solving 12-bit SHA-256 Hashcash Proof-of-Work in browser...";
    const res = await recordVerifiedBoost(item.pet);
    if (!res.ok) {
      out.textContent = `Rate-limited: ${res.reason}`;
    } else {
      out.textContent = `VERIFIED BOOST | Pet: ${item.pet.name} | Nonce: ${res.entry.nonce} | SHA-256: ${res.entry.hashPrefix}... | Solve time: ${res.entry.elapsedMs} ms | Total matched pool: RM ${res.ledger.totalMatchedRM.toFixed(2)}`;
      updateGlobalLedger();
    }
    updateBoostStatus(item.pet.petId);
  });
}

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
    document.getElementById("econ-conv-val").textContent = `${(conv * 100).toFixed(1)}%`;
    document.getElementById("econ-avg-val").textContent = `RM ${avgRM}`;
    document.getElementById("econ-pro-val").textContent = `${(proConv * 100).toFixed(1)}%`;

    // Static edge hosting (Cloudflare Pages free tier handles unlimited static requests; ~100 KB initial bundle)
    // Optional lightweight Workers KV / receipt logging at high scale: ~$0.00 up to 50k MAU, ~$0.15-$0.35 / 1k MAU above
    const costPer1k = mau <= 50000 ? 0.0 : 0.18;
    const grossSponsorRM = mau * conv * avgRM;
    const grossProRM = mau * proConv * 12;
    const netShelterRM = (grossSponsorRM + grossProRM) * 0.97;
    const usdApprox = netShelterRM / 4.45;

    document.getElementById("econ-cost-per-1k").textContent = `$${costPer1k.toFixed(2)}`;
    document.getElementById("econ-net-rm").textContent = `RM ${Math.round(netShelterRM).toLocaleString()}`;
    document.getElementById("econ-usd-equiv").textContent = `~$${Math.round(usdApprox).toLocaleString()} USD/mo to shelters (97% net)`;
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
    `LightGBM+LR Ready (33.3 KB · ${elapsedMs} ms)`;
  document.getElementById("kpi-count").textContent = String(scoredPets.length);
  document.getElementById("kpi-latency").textContent = `All ${scoredPets.length} scored in ${elapsedMs} ms locally`;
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
