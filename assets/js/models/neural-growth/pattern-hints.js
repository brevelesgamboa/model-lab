/*
 * SPDX-License-Identifier: Apache-2.0
 * Pure, non-blocking compatibility hints for Neural Growth patterns.
 * Evaluates base parameters only (never 60 Hz modulated frames).
 */

const PHASE_AUDIO_PRESETS = new Set(["kick", "prism", "full_kit"]);
const HIGH_WARP_PRESETS = new Set(["harmonic_pulse", "crystalline", "bio_storm"]);
const RESONANCE_KEYS = [
  "stateInertia",
  "phaseSwirl",
  "angleWave",
  "perceptionDrift",
  "harmonicWarp",
  "coherentNoise",
];

function num(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function resonanceIsInactive(parameters) {
  const mode = parameters?.resonanceMode || "off";
  if (mode !== "off") return false;
  return RESONANCE_KEYS.every((key) => Math.abs(num(parameters?.[key])) <= 1e-6);
}

function suggestedTemporalPairings(profile) {
  if (profile?.source === "unclassified" || profile?.form === "unknown") {
    return "breathing or gentle slider moves";
  }
  if (profile.warpTolerance === "delicate") return "breathing or liquid_drift";
  if (profile.form === "directional") return "breathing or gentle phaseSwirl";
  if (profile.form === "sparse") return "breathing or low phaseSwirl";
  if (profile.motion === "settled") return "breathing or liquid_drift";
  return "breathing, harmonic_pulse, or subtle resonance";
}

export function formatPatternTraitLine(profile) {
  if (!profile || profile.source === "unclassified" || profile.form === "unknown") {
    return "Rough guide: unclassified checkpoint. Often pairs well with: breathing or gentle slider moves.";
  }
  const formLabel =
    profile.form === "organic" ? "organic/isotropic" : profile.form;
  const colorLabel = String(profile.color || "unknown").replaceAll("_", " ");
  const parts = [
    formLabel,
    colorLabel,
    `${profile.warpTolerance} warp tolerance`,
    profile.motion,
  ];
  return `Rough guide: ${parts.join(", ")}. Often pairs well with: ${suggestedTemporalPairings(profile)}.`;
}

export function evaluatePatternHints(profile, parameters = {}) {
  const safeProfile = profile || UNCLASSIFIED_PROFILE_FALLBACK;
  const mode = parameters.resonanceMode || "off";
  const harmonicWarp = num(parameters.harmonicWarp);
  const perceptionDrift = num(parameters.perceptionDrift);
  const angleWave = num(parameters.angleWave);
  const coherentNoise = num(parameters.coherentNoise);
  const stateInertia = num(parameters.stateInertia);
  const echoDecay = num(parameters.echoDecay);
  const palette = parameters.palette || "native";
  const channelView = parameters.channelView || "phenotype";
  const audioPreset = parameters.audioPreset || "off";
  const coordinateTransform = parameters.coordinateTransform || "cartesian";
  const inactive = resonanceIsInactive(parameters);

  let temporal = null;
  if (
    safeProfile.warpTolerance === "delicate" &&
    (harmonicWarp >= 0.15 || HIGH_WARP_PRESETS.has(mode))
  ) {
    temporal = {
      compute: "gentle",
      tag: "heads-up",
      text: "Tends to wash out or clip under Harmonic Warp presets — try lowering Harmonic Warp below ~0.10 or trying breathing / liquid_drift.",
    };
  } else if (
    safeProfile.warpTolerance === "moderate" &&
    harmonicWarp >= 0.3
  ) {
    temporal = {
      compute: "gentle",
      tag: "heads-up",
      text: "Above ~0.30 Harmonic Warp, this pattern tends to soften or lose contrast — try lowering warp if detail fades.",
    };
  } else if (
    safeProfile.form === "directional" &&
    (Math.abs(perceptionDrift) >= 0.015 || angleWave >= 0.5)
  ) {
    temporal = {
      compute: "gentle",
      tag: "heads-up",
      text: "Strong drift or Angle Wave likely fights directional stripes/grids — try gentler values if edges break up.",
    };
  } else if (
    safeProfile.form === "sparse" &&
    (coherentNoise >= 0.08 || stateInertia >= 0.5)
  ) {
    temporal = {
      compute: "gentle",
      tag: "heads-up",
      text: "Higher noise or heavy inertia can soften sparse motifs — try lighter settings or gentle Phase Swirl.",
    };
  } else if (safeProfile.motion === "settled" && inactive) {
    temporal = {
      compute: "neutral",
      tag: "try",
      text: "Tends to settle quickly on its own — try breathing or liquid_drift if you want ongoing motion.",
    };
  } else if (safeProfile.source === "unclassified" && inactive) {
    temporal = {
      compute: "neutral",
      tag: "try",
      text: "Unclassified checkpoint — try breathing or small slider moves first to feel how it responds.",
    };
  }

  let audio = null;
  if (PHASE_AUDIO_PRESETS.has(audioPreset) && channelView !== "phenotype") {
    audio = {
      compute: "gentle",
      tag: "heads-up",
      text: "Hue shifts from this audio preset only appear in Phenotype view; ripples and echo still run.",
    };
  } else if (
    PHASE_AUDIO_PRESETS.has(audioPreset) &&
    palette === "native" &&
    (safeProfile.color === "neutral" ||
      (Number.isFinite(safeProfile.stats?.meanSat) &&
        safeProfile.stats.meanSat <= 0.14))
  ) {
    audio = {
      compute: "gentle",
      tag: "heads-up",
      text: "Hue shifts are likely subtle on low-saturation Native RGB — try Spectral, Thermal, or another palette if you want stronger color motion.",
    };
  } else if (
    audioPreset === "kick" &&
    safeProfile.motion === "settled" &&
    coordinateTransform === "cartesian" &&
    echoDecay < 0.1 &&
    inactive
  ) {
    audio = {
      compute: "neutral",
      tag: "try",
      text: "On a settled Cartesian field, Kick mainly shows brief ripples and echo — try liquid_drift or a non-Cartesian field for extra flow.",
    };
  }

  let display = null;
  if (
    palette === "native" &&
    safeProfile.color === "bright" &&
    harmonicWarp >= 0.15
  ) {
    display = {
      compute: "gentle",
      tag: "heads-up",
      text: "Already bright on Native RGB — stronger Harmonic Warp tends to flatten highlights; try lowering warp or testing Ocean/Thermal.",
    };
  }

  return {
    pattern: formatPatternTraitLine(safeProfile),
    temporal,
    audio,
    display,
  };
}

const UNCLASSIFIED_PROFILE_FALLBACK = {
  form: "unknown",
  color: "unknown",
  warpTolerance: "unknown",
  motion: "unknown",
  source: "unclassified",
  stats: null,
};
