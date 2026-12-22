/**
 * FurSight v2.0 — 100% Client-Side ML Inference Engine
 * Zero server cost, zero external ML runtime dependencies.
 * Exact parity (< 1e-4) with Python LightGBM (160 trees) + L2 Logistic Regression + 600-term TF-IDF blend.
 */

export const MIXED_BREED_IDS = new Set([307, 266, 265, 264, 299]);
export const KL_SELANGOR_IDS = new Set([41326, 41401]);

const URGENCY_RE = /\b(urgent|rescue|stray|abandon|abandoned|sick|injur|blind|disabled|senior|old|help|save|foster|shelter|dump|dumped|need home)\b/gi;
const POSITIVE_RE = /\b(friendly|playful|gentle|sweet|loving|trained|housebroken|healthy|cute|adorable|affectionate|smart|active|calm|good with)\b/gi;
const CONTACT_RE = /(\b01\d[- ]?\d{6,8}\b|whatsapp|sms|call|contact|pm\b|email|@|facebook|fb\b)/i;
const GENERIC_NAME_RE = /^(no name|unnamed|none|n\/a|puppy|puppies|kitten|kittens|dog|cat|boy|girl|baby|babies|male|female|stray|\?+|-+)$/i;
const MALAY_RE = /\b(kucing|anjing|rumah|tolong|comel|manja|anak|jantan|betina|bela|cari|tuan)\b/gi;

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function computeTfidfLogit(description, tfidfModel) {
  if (!tfidfModel || !tfidfModel.vocab) return 0;
  const vocab = tfidfModel.vocab;
  const intercept = tfidfModel.intercept ?? 0;
  const tokens = String(description ?? "").toLowerCase().match(/\b[a-z]{2,}\b/g);
  if (!tokens || tokens.length === 0) return intercept;

  const counts = Object.create(null);
  let matched = 0;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (vocab[t]) {
      counts[t] = (counts[t] || 0) + 1;
      matched++;
    }
    if (i + 1 < tokens.length) {
      const bg = t + " " + tokens[i + 1];
      if (vocab[bg]) {
        counts[bg] = (counts[bg] || 0) + 1;
        matched++;
      }
    }
  }
  if (matched === 0) return intercept;

  let sqSum = 0;
  const vals = Object.create(null);
  for (const term in counts) {
    const idf = vocab[term][0];
    const v = (1 + Math.log(counts[term])) * idf;
    vals[term] = v;
    sqSum += v * v;
  }
  const norm = sqSum > 0 ? Math.sqrt(sqSum) : 1;
  let z = intercept;
  for (const term in vals) {
    z += (vals[term] / norm) * vocab[term][1];
  }
  return z;
}

export function extractFeatures(pet, tfidfModel) {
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
  const isDog = type === 1 ? 1 : 0;
  const maturitySize = Number(pet.maturitySize ?? 2);
  const furLength = Number(pet.furLength ?? 1);
  const videoAmt = Math.min(5, Math.max(0, Number(pet.videoAmt ?? 0)));

  const nameStr = String(pet.name ?? "").trim();
  const nameLower = nameStr.toLowerCase();
  const badNames = new Set(["", "no name", "unnamed", "none", "n/a"]);
  const hasName = !badNames.has(nameLower) && nameStr.length >= 2 ? 1 : 0;
  const genericName = nameStr.length < 2 || GENERIC_NAME_RE.test(nameStr) ? 1 : 0;
  const nameLen = Math.min(30, nameStr.length);

  const desc = String(pet.description ?? "");
  const descLen = desc.length;
  const descWords = desc.trim() ? desc.trim().split(/\s+/).length : 0;
  const urgencyHits = Math.min(5, (desc.match(URGENCY_RE) || []).length);
  const positiveHits = Math.min(5, (desc.match(POSITIVE_RE) || []).length);
  const descContact = CONTACT_RE.test(desc) ? 1 : 0;

  let exclam = 0, upper = 0, nonAscii = 0, digits = 0;
  for (let i = 0; i < desc.length; i++) {
    const ch = desc.charCodeAt(i);
    if (ch === 33) exclam++;
    else if (ch >= 65 && ch <= 90) upper++;
    else if (ch >= 48 && ch <= 57) digits++;
    if (ch > 127) nonAscii = 1;
  }
  const descExclam = Math.min(10, exclam);
  const descUpperRatio = upper / Math.max(1, descLen);
  const descMalay = Math.min(5, (desc.match(MALAY_RE) || []).length);
  const descDigits = Math.min(15, digits);

  const isMixed = MIXED_BREED_IDS.has(breed1) ? 1 : 0;
  const logAge = Math.log1p(age);
  const numColors = (color1 > 0 ? 1 : 0) + (color2 > 0 ? 1 : 0) + (color3 > 0 ? 1 : 0);
  const sterYes = ster === 1 ? 1 : 0;
  const careCompleteness = ((vacc === 1 ? 1 : 0) + (deworm === 1 ? 1 : 0) + sterYes) / 3.0;
  const textLogit = computeTfidfLogit(desc, tfidfModel);

  return [
    isDog,
    age,
    logAge,
    age <= 3 ? 1 : 0,
    age > 3 && age <= 12 ? 1 : 0,
    age >= 36 ? 1 : 0,
    isMixed,
    type === 1 && !isMixed && breed2 === 0 ? 1 : 0,
    type === 2 && !isMixed && breed2 === 0 ? 1 : 0,
    breed2 > 0 && breed2 !== breed1 ? 1 : 0,
    gender === 1 ? 1 : 0,
    gender === 2 ? 1 : 0,
    gender === 3 ? 1 : 0,
    color1 === 1 ? 1 : 0,
    color1 === 2 ? 1 : 0,
    color1 === 7 || color2 === 7 || color3 === 7 ? 1 : 0,
    numColors,
    maturitySize,
    furLength,
    vacc === 1 ? 1 : 0,
    vacc === 3 ? 1 : 0,
    deworm === 1 ? 1 : 0,
    sterYes,
    ster === 2 ? 1 : 0,
    ster === 3 ? 1 : 0,
    health > 1 ? 1 : 0,
    Math.min(10, qty),
    qty > 1 ? 1 : 0,
    Math.min(1000, fee),
    fee > 0 ? 1 : 0,
    Math.log1p(fee),
    KL_SELANGOR_IDS.has(state) ? 1 : 0,
    state === 41327 ? 1 : 0,
    state === 41336 ? 1 : 0,
    videoAmt,
    Math.min(20, photos),
    Math.log1p(photos),
    Math.min(10, photos / qty),
    photos === 0 ? 1 : 0,
    photos === 1 ? 1 : 0,
    hasName,
    genericName,
    nameLen,
    Math.min(2000, descLen),
    Math.log1p(descLen),
    Math.min(400, descWords),
    urgencyHits,
    positiveHits,
    descContact,
    descExclam,
    descUpperRatio,
    nonAscii,
    descMalay,
    descDigits,
    careCompleteness,
    logAge * isDog,
    logAge * isMixed,
    logAge * sterYes,
    isDog * (maturitySize >= 3 ? 1 : 0),
    textLogit,
  ];
}

function evalTree(node, x) {
  let cur = node;
  while (cur.length === 4) {
    cur = x[cur[0]] <= cur[1] ? cur[2] : cur[3];
  }
  return cur[0];
}

function scoreVector(model, x) {
  let lgbRaw = 0;
  const trees = model.lgb.trees;
  for (let i = 0; i < trees.length; i++) {
    lgbRaw += evalTree(trees[i], x);
  }
  const pLgb = sigmoid(lgbRaw);

  const { mean, scale, coef, intercept } = model.lr;
  let lrRaw = intercept;
  for (let i = 0; i < x.length; i++) {
    lrRaw += ((x[i] - mean[i]) / scale[i]) * coef[i];
  }
  const pLr = sigmoid(lrRaw);
  const prob = model.blend.lgb_weight * pLgb + model.blend.lr_weight * pLr;
  return { prob, pLgb, pLr };
}

export function predictOverlooked(model, pet) {
  const x = extractFeatures(pet, model.tfidf);
  const { prob, pLgb, pLr } = scoreVector(model, x);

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

  const drivers = computeCounterfactualDrivers(model, pet, prob);
  return { prob, pLgb, pLr, tier, tierClass, waitHorizon, drivers };
}

function computeCounterfactualDrivers(model, pet, baseProb) {
  const candidates = [];

  const evalDelta = (label, patch, hint) => {
    const alt = { ...pet, ...patch };
    const x = extractFeatures(alt, model.tfidf);
    const altProb = scoreVector(model, x).prob;
    const deltaPts = (baseProb - altProb) * 100;
    if (Math.abs(deltaPts) >= 1.2) {
      candidates.push({ label, deltaPts: Math.round(deltaPts * 10) / 10, hint });
    }
  };

  if ((pet.age ?? 0) >= 6) {
    evalDelta("Age (" + pet.age + " mo)", { age: 3 }, "Older pets wait significantly longer than puppies/kittens");
  } else if ((pet.age ?? 0) <= 3) {
    evalDelta("Young age (" + pet.age + " mo)", { age: 18 }, "Puppies and kittens receive faster adoption inquiries");
  }

  if ((pet.photoAmt ?? 0) <= 1) {
    evalDelta(
      pet.photoAmt === 0 ? "No listing photos" : "Only 1 photo",
      { photoAmt: 5 },
      "Adding 4+ clear photos reduces overlooked risk"
    );
  } else if ((pet.photoAmt ?? 0) >= 5) {
    evalDelta("Strong gallery (" + pet.photoAmt + " photos)", { photoAmt: 1 }, "Rich photo galleries lift adoption velocity");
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
    evalDelta("Group listing (" + pet.quantity + " pets)", { quantity: 1 }, "Multi-pet listings are harder to place together");
  }

  if ((pet.description ?? "").length < 80) {
    evalDelta("Short bio", { description: "Friendly healthy rescue looking for a loving indoor home with full vet records and gentle temperament around families and children." }, "Fuller bios build adopter trust");
  }

  candidates.sort((a, b) => Math.abs(b.deltaPts) - Math.abs(a.deltaPts));
  return candidates.slice(0, 4);
}
