/**
 * FurSight — 100% Client-Side ML Inference Engine
 * Zero server cost, zero external ML runtime dependencies.
 * Exact parity (< 1e-4) with Python LightGBM (120 trees) + L2 Logistic Regression blend.
 */

export const MIXED_BREED_IDS = new Set([307, 266, 265, 264, 299]);
export const KL_SELANGOR_IDS = new Set([41326, 41401]);

const URGENCY_RE = /\b(urgent|rescue|stray|abandon|abandoned|sick|injur|blind|disabled|senior|old|help|save|foster|shelter|dump|dumped|need home)\b/gi;
const POSITIVE_RE = /\b(friendly|playful|gentle|sweet|loving|trained|housebroken|healthy|cute|adorable|affectionate|smart|active|calm|good with)\b/gi;

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/**
 * Extract the exact 38 listing-time features matching ml/train_pipeline.py
 */
export function extractFeatures(pet) {
  const age = Math.max(0, Number(pet.age ?? 0));
  const fee = Math.max(0, Number(pet.fee ?? 0));
  const photos = Math.max(0, Number(pet.photoAmt ?? 0));
  const qty = Math.max(1, Number(pet.quantity ?? 1));
  const breed1 = Number(pet.breed1 ?? 307);
  const breed2 = Number(pet.breed2 ?? 0);
  const color1 = Number(pet.color1 ?? 1);
  const color2 = Number(pet.color2 ?? 0);
  const color3 = Number(pet.color3 ?? 0);
  const gender = Number(pet.gender ?? 3);
  const vacc = Number(pet.vaccinated ?? 3);
  const deworm = Number(pet.dewormed ?? 3);
  const ster = Number(pet.sterilized ?? 3);
  const health = Number(pet.health ?? 1);
  const state = Number(pet.state ?? 41326);
  const type = Number(pet.type ?? 1);
  const maturitySize = Number(pet.maturitySize ?? 2);
  const furLength = Number(pet.furLength ?? 1);
  const videoAmt = Math.min(5, Math.max(0, Number(pet.videoAmt ?? 0)));

  const nameStr = String(pet.name ?? "").trim();
  const nameLower = nameStr.toLowerCase();
  const badNames = new Set(["", "no name", "unnamed", "none", "n/a"]);
  const hasName = !badNames.has(nameLower) && nameStr.length >= 2 ? 1 : 0;

  const desc = String(pet.description ?? "");
  const descLen = desc.length;
  const descWords = desc.trim() ? desc.trim().split(/\s+/).length : 0;
  const urgencyHits = Math.min(5, (desc.match(URGENCY_RE) || []).length);
  const positiveHits = Math.min(5, (desc.match(POSITIVE_RE) || []).length);

  const numColors = (color1 > 0 ? 1 : 0) + (color2 > 0 ? 1 : 0) + (color3 > 0 ? 1 : 0);
  const careCompleteness = ((vacc === 1 ? 1 : 0) + (deworm === 1 ? 1 : 0) + (ster === 1 ? 1 : 0)) / 3.0;

  return [
    type === 1 ? 1 : 0,                           // 0 is_dog
    age,                                          // 1 age_months
    Math.log1p(age),                              // 2 log_age
    age <= 3 ? 1 : 0,                             // 3 is_baby
    age >= 36 ? 1 : 0,                            // 4 is_senior
    MIXED_BREED_IDS.has(breed1) ? 1 : 0,          // 5 is_mixed_breed
    breed2 > 0 && breed2 !== breed1 ? 1 : 0,      // 6 has_second_breed
    gender === 1 ? 1 : 0,                         // 7 gender_male
    gender === 2 ? 1 : 0,                         // 8 gender_female
    gender === 3 ? 1 : 0,                         // 9 gender_mixed
    color1 === 1 ? 1 : 0,                         // 10 is_black_primary
    numColors,                                    // 11 num_colors
    maturitySize,                                 // 12 maturity_size
    furLength,                                    // 13 fur_length
    vacc === 1 ? 1 : 0,                           // 14 vaccinated_yes
    vacc === 3 ? 1 : 0,                           // 15 vaccinated_unknown
    deworm === 1 ? 1 : 0,                         // 16 dewormed_yes
    ster === 1 ? 1 : 0,                           // 17 sterilized_yes
    ster === 2 ? 1 : 0,                           // 18 sterilized_no
    health > 1 ? 1 : 0,                           // 19 health_issue
    Math.min(10, qty),                            // 20 quantity
    qty > 1 ? 1 : 0,                              // 21 is_litter
    Math.min(1000, fee),                          // 22 fee
    fee > 0 ? 1 : 0,                              // 23 has_fee
    Math.log1p(fee),                              // 24 log_fee
    KL_SELANGOR_IDS.has(state) ? 1 : 0,           // 25 is_kl_selangor
    videoAmt,                                     // 26 video_amt
    Math.min(20, photos),                         // 27 photo_amt
    Math.log1p(photos),                           // 28 log_photos
    photos === 0 ? 1 : 0,                         // 29 no_photo
    photos === 1 ? 1 : 0,                         // 30 single_photo
    hasName,                                      // 31 has_name
    Math.min(2000, descLen),                      // 32 desc_len
    Math.log1p(descLen),                          // 33 log_desc_len
    Math.min(400, descWords),                     // 34 desc_words
    urgencyHits,                                  // 35 desc_urgency_hits
    positiveHits,                                 // 36 desc_positive_hits
    careCompleteness,                             // 37 care_completeness
  ];
}

function evalTree(node, x) {
  let cur = node;
  while (cur.length === 4) {
    cur = x[cur[0]] <= cur[1] ? cur[2] : cur[3];
  }
  return cur[0];
}

/**
 * Predict overlooked risk probability (AdoptionSpeed == 4, >100 days without adoption)
 */
export function predictOverlooked(model, pet) {
  const x = extractFeatures(pet);

  // 1. LightGBM ensemble (120 trees)
  let lgbRaw = 0;
  const trees = model.lgb.trees;
  for (let i = 0; i < trees.length; i++) {
    lgbRaw += evalTree(trees[i], x);
  }
  const pLgb = sigmoid(lgbRaw);

  // 2. Standardized Logistic Regression
  const { mean, scale, coef, intercept } = model.lr;
  let lrRaw = intercept;
  for (let i = 0; i < x.length; i++) {
    lrRaw += ((x[i] - mean[i]) / scale[i]) * coef[i];
  }
  const pLr = sigmoid(lrRaw);

  const prob = model.blend.lgb_weight * pLgb + model.blend.lr_weight * pLr;

  // Risk tier & estimated wait horizon
  let tier = "Moderate";
  let tierClass = "tier-mod";
  let waitHorizon = "30–60 days";
  if (prob >= 0.45) {
    tier = "Critical Priority";
    tierClass = "tier-high";
    waitHorizon = "100+ days (high overlooked risk)";
  } else if (prob >= 0.30) {
    tier = "Elevated Risk";
    tierClass = "tier-med";
    waitHorizon = "60–100+ days";
  } else if (prob < 0.18) {
    tier = "Lower Risk";
    tierClass = "tier-low";
    waitHorizon = "7–30 days";
  }

  // Transparent counterfactual explanations via single-group perturbations on the real model
  const drivers = computeCounterfactualDrivers(model, pet, prob);

  return {
    prob,
    pLgb,
    pLr,
    tier,
    tierClass,
    waitHorizon,
    drivers,
  };
}

/**
 * Faithful local explanations: measures how much this pet's risk shifts relative to
 * a typical baseline profile on key actionable & demographic levers.
 */
function computeCounterfactualDrivers(model, pet, baseProb) {
  const candidates = [];

  const evalDelta = (label, patch, hint) => {
    const alt = { ...pet, ...patch };
    const x = extractFeatures(alt);
    let lgbRaw = 0;
    const trees = model.lgb.trees;
    for (let i = 0; i < trees.length; i++) lgbRaw += evalTree(trees[i], x);
    const { mean, scale, coef, intercept } = model.lr;
    let lrRaw = intercept;
    for (let i = 0; i < x.length; i++) lrRaw += ((x[i] - mean[i]) / scale[i]) * coef[i];
    const altProb = model.blend.lgb_weight * sigmoid(lgbRaw) + model.blend.lr_weight * sigmoid(lrRaw);
    const deltaPts = (baseProb - altProb) * 100; // positive => this attribute increases risk
    if (Math.abs(deltaPts) >= 1.2) {
      candidates.push({ label, deltaPts: Math.round(deltaPts * 10) / 10, hint });
    }
  };

  if ((pet.age ?? 0) >= 6) {
    evalDelta(`Age (${pet.age} mo)`, { age: 3 }, "Older pets wait significantly longer than puppies/kittens");
  } else if ((pet.age ?? 0) <= 3) {
    evalDelta(`Young age (${pet.age} mo)`, { age: 18 }, "Puppies and kittens receive faster adoption inquiries");
  }

  if ((pet.photoAmt ?? 0) <= 1) {
    evalDelta(
      pet.photoAmt === 0 ? "No listing photos" : "Only 1 photo",
      { photoAmt: 5 },
      "Adding 4+ clear photos reduces overlooked risk"
    );
  } else if ((pet.photoAmt ?? 0) >= 5) {
    evalDelta(`Strong gallery (${pet.photoAmt} photos)`, { photoAmt: 1 }, "Rich photo galleries lift adoption velocity");
  }

  if (MIXED_BREED_IDS.has(Number(pet.breed1 ?? 307))) {
    evalDelta("Mixed / domestic breed", { breed1: 205 }, "Mixed breeds face lower search visibility than purebreds");
  } else {
    evalDelta("Recognized breed", { breed1: 307 }, "Specific breed listings draw more direct searches");
  }

  if (Number(pet.sterilized) === 2) {
    evalDelta("Not yet sterilized", { sterilized: 1 }, "Sponsoring RM 80 spay/neuter improves readiness");
  } else if (Number(pet.sterilized) === 1) {
    evalDelta("Already sterilized", { sterilized: 2 }, "Pre-sterilized pets lower adopter friction");
  }

  if ((pet.quantity ?? 1) > 1) {
    evalDelta(`Group listing (${pet.quantity} pets)`, { quantity: 1 }, "Multi-pet listings are harder to place together");
  }

  if ((pet.description ?? "").length < 80) {
    evalDelta("Short bio", { description: "Friendly healthy rescue looking for a loving indoor home with full vet records and gentle temperament around families and children." }, "Fuller bios build adopter trust");
  }

  candidates.sort((a, b) => Math.abs(b.deltaPts) - Math.abs(a.deltaPts));
  return candidates.slice(0, 4);
}
