import { sanitizeParameters } from "../core/model-contract.js";
import { hexToRgb } from "../core/utils.js";
import { detectCapabilities } from "../core/quality.js";
import { validateCheckpoint } from "./neural-growth/reference.js";
import { ELIGIBLE_TILE_MINIMUM } from "./neural-growth/vitality-probe.js";
import { TextureNcaRuntime, clampGeometryTwist } from "./neural-growth/runtime.js";
import { BRUSH_PATTERNS, normalizePatternScale } from "./neural-growth/brush-patterns.js";
import {
  PHOTO_GUIDE_INITIAL_ANCHOR,
  photoSourceSize,
} from "./neural-growth/photo-guide.js";
import {
  DEFAULT_PATTERN,
  PATTERNS,
  getPattern,
} from "./neural-growth/patterns.js";
import {
  AudioResponse,
  AUDIO_PRESETS,
  getAudioPresetProfile,
} from "./neural-growth/audio-response.js";
import {
  ResonanceConfig,
  RESONANCE_PRESETS,
} from "./neural-growth/resonance-config.js";
import { getPatternProfile } from "./neural-growth/pattern-profiles.js";
import { evaluatePatternHints } from "./neural-growth/pattern-hints.js";
import { VitalityWatchdog, RecoveryIntentMask, INTENT_SIZE, selectRecoverySeeds } from "./neural-growth/vitality-watchdog.js";

const STILL_PAN = Object.freeze([0, 0]);
const RESONANCE_SLIDER_KEYS = Object.freeze([
  "stateInertia",
  "phaseSwirl",
  "angleWave",
  "perceptionDrift",
  "harmonicWarp",
  "coherentNoise",
]);
const LEGACY_RESONANCE_KEY_MAP = Object.freeze({
  resonanceDrift: "perceptionDrift",
  resonanceNoise: "coherentNoise",
  resonanceWarp: "harmonicWarp",
  resonanceFeedback: "stateInertia",
  latentMomentum: "stateInertia",
});
const LEGACY_RESONANCE_MODE_MAP = Object.freeze({
  subtle: "breathing",
  full: "harmonic_pulse",
});
const VALID_RESONANCE_MODES = Object.freeze([
  "off",
  "breathing",
  "liquid_drift",
  "harmonic_pulse",
  "bio_storm",
  "crystalline",
  "custom",
]);
const GATED_LEGACY_KEYS = Object.freeze([
  "resonanceDrift",
  "resonanceFeedback",
  "resonanceNoise",
  "resonanceWarp",
]);
const GEOMETRY_KEYS = ["coordinateTransform", "rotation", "twist", "geometryStrength",
  "geometryCenterX", "geometryCenterY", "geometrySoftness", "foldCount", "topology"];
const geometryValues = (parameters = {}) => Object.fromEntries(GEOMETRY_KEYS.map((key) => [key, parameters[key] ?? null]));
const freezeSnapshot = (value) => {
  if (value && typeof value === "object") {
    Object.values(value).forEach(freezeSnapshot);
    Object.freeze(value);
  }
  return value;
};

async function loadCheckpoint(signal, pattern) {
  const response = await fetch(pattern.checkpointUrl, { signal });
  if (!response.ok)
    throw new Error(`Checkpoint request failed (${response.status}).`);
  return response.json();
}

function tileState(oldData, oldSize, newSize) {
  const CHANNELS = 12;
  const newData = new Uint8Array(newSize * newSize * CHANNELS);
  for (let y = 0; y < newSize; y += 1) {
    const srcY = y % oldSize;
    const destRow = y * newSize * CHANNELS;
    const srcRow = srcY * oldSize * CHANNELS;
    for (let x = 0; x < newSize; x += 1) {
      const srcX = x % oldSize;
      const srcOffset = srcRow + srcX * CHANNELS;
      const destOffset = destRow + x * CHANNELS;
      for (let c = 0; c < CHANNELS; c += 1) {
        newData[destOffset + c] = oldData[srcOffset + c];
      }
    }
  }
  return newData;
}

// App-owned clock, persistent GPU state. A redraw is never a simulation update.
export class NeuralGrowthModel {
  constructor({
    load = loadCheckpoint,
    createRuntime = (options) => new TextureNcaRuntime(options),
    capabilities = detectCapabilities(),
  } = {}) {
    this.id = "neural-growth";
    this.name = "Neural Growth";
    this.family = "TEXTURE NEURAL CELLULAR AUTOMATON";
    this.backend = "WEBGL2 NCA";
    this.description =
      "Learned local update rules grow original organic textures or a published reference across a persistent cellular grid. Choose a pattern and disturb the field to observe regeneration.";
    this.available = true;
    this.supportsModulation = true;
    this.supportsRandomize = false;
    this.statefulSimulation = true;
    this.captureCapabilities = {
      png: true,
      gif: false,
      highResolution: true,
      savedRun: true,
    };
    this._load = load;
    this._createRuntime = createRuntime;
    this._checkpoints = new Map();
    this._customPatterns = new Map();
    this._activePattern = null;
    this._requestedPattern = DEFAULT_PATTERN;
    this._loadingPattern = false;
    this._runtime = null;
    this._rewindRuntime = null;
    this._guidePhoto = null;
    this._guidePhotoInfo = null;
    this._needsRuntime = false;
    this._pending = null;
    this._abort = null;
    this._epoch = 0;
    this._disposed = false;
    this._clockRunning = false;
    this._lastTick = null;
    this._accumulator = 0;
    this._queuedDisturbances = [];
    this._vitalityWatchdog = new VitalityWatchdog();
    this._audioResponse = new AudioResponse({
      onRecoveryEvent: (event) =>
        this._vitalityWatchdog.handleRecoveryEvent(event),
    });
    this._recoveryIntent = new RecoveryIntentMask();
    this._vitalityActiveSeconds = 0;
    this._recoveryIndex = 0;
    this._rawStateView = false;
    this._diagnosticsBase = null;
    this._debugProbeAction = { status: "idle" };
    this._debugSporeAction = { status: "idle" };
    this._palettePhaseAccumulator = 0.0;
    this._lastPaletteTime = null;
    this._echoHoldDecay = 0.0;
    this._echoHoldRemaining = 0.0;
    this._echoDriftBoost = 0.0;
    this._echoChromaBoost = 0.0;
    this._zoomPulse = 0.0;
    this._lastEchoTime = null;
    this._lastAudioFrameTime = null;
    this._lastAudioPreset = "off";
    this._lastAudioBeat = null;
    this._audioEffectEvents = [];
    this._capabilities = capabilities;
    this._parameters = sanitizeParameters(this);
    this.lastError = null;
    this._failedConfiguration = null;
  }

  get effectiveZoom() {
    return Number(this._parameters.zoom) || 1;
  }

  get effectivePan() { return STILL_PAN; }

  _simulationSizeOptions() {
    const maxTex = this._capabilities?.maxTextureSize ?? 0;
    const options = [
      {
        value: 128,
        label: "128 × 128 · lighter",
        compute: "efficient",
        guidance: "Ultra-fast frame rate, suitable for low-power devices.",
      },
      {
        value: 256,
        label: "256 × 256 · more detail",
        compute: "neutral",
        guidance: "Standard balanced resolution for desktop GPUs.",
      },
    ];
    if (maxTex >= 12288) {
      options.push({
        value: 512,
        label: "512 × 512 · Ultra HD",
        compute: "demanding",
        guidance: "262,144 neural cells. High-density grid for dedicated GPUs.",
      });
    }
    if (maxTex >= 16384) {
      options.push({
        value: 1024,
        label: "1024 × 1024 · 1M Cells",
        compute: "demanding",
        guidance: "1,048,576 neural cells. Maximum resolution simulation grid.",
      });
    }
    return options;
  }

  get controls() {
    return this.controlsForParameters(this._parameters);
  }

  _getPattern(id) {
    return this._customPatterns.get(id) || getPattern(id);
  }

  registerCustomCheckpoint(record) {
    const raw = record?.checkpoint || record;
    const validated = validateCheckpoint(raw);
    const baseId = String(record?.id || validated.id);
    const patternId = baseId.startsWith("custom:")
      ? baseId
      : `custom:${baseId}`;
    const displayName = String(record?.name || validated.name).trim();
    const descriptor = Object.freeze({
      id: patternId,
      technicalId: validated.id,
      name: displayName,
      pack: "Custom Trainer",
      category: "custom",
      startup: validated.startup,
      checkpointData: validated,
      technicalInfo: Object.freeze({
        architecture:
          "12 state channels → 48 fixed-filter features → 96 ReLU units → 12 state deltas",
        inferenceFramework: "Native WebGL2 · quantized RGBA8",
        inferenceBackend: "WebGL2 required; half the cells update each step",
        browserInput: "Seeded update schedule; toroidal 128² or 256² grid",
        browserOutput:
          "RGB state projection; spectral palette is display-only",
        title: `${displayName} · Custom Trainer`,
        objective: record?.engine
          ? `Custom Texture NCA (${record.engine})`
          : "Imported Texture NCA checkpoint (latent-field-texture-nca-v1)",
        reference: "User-trained or imported Texture NCA checkpoint",
        license: "User-provided checkpoint",
      }),
    });
    this._customPatterns.set(patternId, descriptor);
    this._checkpoints.set(patternId, validated);
    if (this._activePattern === patternId) {
      this._needsRuntime = true;
    }
    return patternId;
  }

  removeCustomCheckpoint(id) {
    const baseId = String(id || "");
    const patternId = baseId.startsWith("custom:")
      ? baseId
      : `custom:${baseId}`;
    this._customPatterns.delete(patternId);
    this._checkpoints.delete(patternId);
    if (this._requestedPattern === patternId) {
      this.onParameterChange("pattern", DEFAULT_PATTERN);
    }
    if (this._parameters?.pattern === patternId) {
      this._parameters.pattern = DEFAULT_PATTERN;
    }
  }

  controlsForParameters() {
    const allPatterns = [...PATTERNS, ...this._customPatterns.values()];
    return [
      {
        key: "pattern",
        label: "PATTERN",
        type: "select",
        default: DEFAULT_PATTERN,
        options: allPatterns.map(({ id, name, pack }) => ({
          value: id,
          label: `${pack} · ${name}`,
        })),
        help: "Changing pattern loads its checkpoint and restarts once. Failed loads retain the current field; use Restart to retry.",
        getGuidance: (value, allParams) => {
          const pattern = allPatterns.find((entry) => entry.id === value);
          if (!pattern) return null;
          const profile = getPatternProfile(value);
          const traitLine = evaluatePatternHints(
            profile,
            allParams ?? this._parameters,
          ).pattern;
          const category = pattern.category;
          if (category === "custom") {
            return {
              compute: "balanced",
              tag: "custom nca",
              text: `User-trained or imported Texture NCA checkpoint. ${traitLine}`,
            };
          }
          if (category === "inception") {
            return {
              compute: "balanced",
              tag: "inception",
              text: `Deep feature activation. Excels with cellular Voronoi, kaleidoscopic petals, and subtle resonance. ${traitLine}`,
            };
          }
          if (category === "organic") {
            return {
              compute: "balanced",
              tag: "organic",
              text: `Quantization-trained organic structure. High self-repair stability under vortex and hyperbolic fields. ${traitLine}`,
            };
          }
          if (category === "texture") {
            return {
              compute: "balanced",
              tag: "vgg texture",
              text: `Pretrained VGG Gram texture. Responds smoothly to Voronoi islands, wave ribbons, and spiral geometry. ${traitLine}`,
            };
          }
          return {
            compute: "neutral",
            tag: "experimental",
            text: `Experimental checkpoint. Ideal for exploring perturbation resilience and boundary shear dynamics. ${traitLine}`,
          };
        },
      },
      {
        key: "seed",
        label: "SEED",
        type: "number",
        min: 0,
        max: 4294967295,
        step: 1,
        default: 1,
        help: "Changing the seed restarts the grid and its deterministic update schedule.",
      },
      {
        key: "growthSpeed",
        label: "GROWTH SPEED",
        type: "range",
        min: 0,
        max: 120,
        step: 1,
        default: 30,
        help: "Requested updates per second, limited to three per frame. Zero freezes growth; CLOCK pauses without resetting.",
        getGuidance: (value) => {
          const speed = Number(value) || 0;
          if (speed === 0) {
            return {
              compute: "neutral",
              tag: "paused",
              text: "Zero speed freezes growth; cells retain their current state.",
            };
          }
          if (speed <= 45) {
            return {
              compute: "balanced",
              tag: "recommended",
              text: "Recommended (30). Natural organic growth rate and stable pattern dynamics.",
            };
          }
          if (speed <= 80) {
            return {
              compute: "light",
              tag: "active",
              text: "Fast growth. Rapid cellular evolution and dynamic wave propagation.",
            };
          }
          return {
            compute: "moderate",
            tag: "rapid",
            text: "Accelerated update rate. Fast visual transitions.",
          };
        },
      },
      {
        key: "photoAnchor",
        label: "PHOTO ANCHOR",
        type: "range",
        min: 0, max: 1, step: 0.01, default: 0,
        format: "percent",
        help: "Softly restores the photo's form as the cells grow. Higher values retain more of the reference.",
      },
      {
        key: "photoAnchorMode",
        label: "ANCHOR MODE",
        type: "select",
        default: "color",
        segmented: true,
        options: [
          { value: "color", label: "Color + Form" },
          { value: "luminance", label: "Shading Only" },
        ],
        help: "Color + Form follows the photo's colors. Shading Only retains the checkpoint's palette.",
      },
      {
        key: "photoContourStrength",
        label: "CONTOUR FLOW",
        type: "range",
        min: 0, max: 1, step: 0.01, default: 0.65,
        format: "percent",
        modulation: false,
        help: "Guides directional growth along the photo's edges. Flat areas remain free to grow.",
      },
      {
        key: "simulationSize",
        label: "SIMULATION GRID",
        type: "select",
        default: 256,
        options: this._simulationSizeOptions(),
        help: "Changing grid size restarts the simulation. Viewport resolution does not change the grid.",
      },
      {
        key: "rotation",
        label: "ROTATION",
        type: "range",
        min: 0,
        max: 360,
        step: 1,
        default: 0,
        wrap: true,
        help: "Rotates directional perception filters in real time without resetting or losing field state.",
      },
      {
        key: "coordinateTransform",
        label: "COORDINATE GEOMETRY",
        type: "select",
        default: "cartesian",
        options: [
          {
            value: "cartesian",
            label: "Cartesian · Standard 2D",
            compute: "neutral",
            tag: "recommended",
            guidance: "Recommended. Standard 2D grid with stable pattern equilibrium.",
          },
          {
            value: "spiral",
            label: "Spiral · Logarithmic Swirl",
            compute: "balanced",
            tag: "swirl",
            guidance: "Logarithmic swirl. Best with subtle pitch (±15° to ±35°) for fluid rotation.",
          },
          {
            value: "vortex",
            label: "Vortex · Concentric Ring",
            compute: "balanced",
            tag: "orbital",
            guidance: "Concentric circular warp. Keeps cells revolving in smooth rings.",
          },
          {
            value: "wave",
            label: "Wave · Flowing Ribbons",
            compute: "balanced",
            tag: "undulating",
            guidance: "Sinusoidal vector field. Shapes cells into smoothly bending ribbons and flowing bands.",
          },
          {
            value: "saddle",
            label: "Saddle · Branching Streams",
            compute: "moderate",
            tag: "hyperbolic",
            guidance: "Hyperbolic vector field with pinched center, crossing streams, and 4-way branching arms.",
          },
          {
            value: "kaleidoscope",
            label: "Kaleidoscope · Radial Symmetry",
            compute: "balanced",
            tag: "petals",
            guidance: "N-fold radial reflection symmetry. Creates petal-like floral mandalas and radial structures.",
          },
          {
            value: "vortex_pair",
            label: "Vortex Pair · Dual Swirl",
            compute: "moderate",
            tag: "twin poles",
            guidance: "Dual vortex field. Pitch controls same vs opposite spin and strength ratio; Softness controls spacing.",
          },
          {
            value: "voronoi",
            label: "Cellular · Voronoi Islands",
            compute: "moderate",
            tag: "islands",
            guidance: "Multi-center cellular field. Twist shifts between circulating island whirlpools, dense nodules, and boundary stream networks.",
          },
          {
            value: "julia",
            label: "Julia · Complex Fractal",
            compute: "moderate",
            tag: "fractal",
            guidance: "Complex fractal coordinates. Creates dendritic fractal branches.",
          },
          {
            value: "dipole",
            label: "Dipole · Binary Vortex",
            compute: "moderate",
            tag: "bipolar",
            guidance: "Dual vortex field with opposing poles generating swirling cellular streams.",
          },
        ],
        help: "Transforms local perception vector fields: concentric rings, logarithmic spirals, sinusoidal waves, hyperbolic saddles, kaleidoscopic petals, dual vortices, or Voronoi cellular islands.",
      },
      {
        key: "twist",
        label: "SPIRAL PITCH / TWIST",
        type: "range",
        min: -90,
        max: 90,
        step: 1,
        default: 0,
        format: "degrees",
        help: "Pitch and angular twist in degrees for spiral and vortex geometries. Modulates inward/outward swirl.",
        getGuidance: (value, allParams) => {
          const transform =
            allParams?.coordinateTransform ??
            this._parameters?.coordinateTransform ??
            "cartesian";
          if (transform === "cartesian") {
            return {
              compute: "neutral",
              tag: "inactive",
              text: "Twist has no effect in Cartesian geometry. Switch to Spiral or Vortex.",
            };
          }
          if (transform === "wave") {
            const t = Math.abs(Number(value) || 0);
            if (t <= 5) {
              return {
                compute: "neutral",
                tag: "horizontal",
                text: "Parallel undulating bands with pure sinusoidal curvature.",
              };
            }
            return {
              compute: "gentle",
              tag: "skewed wave",
              text: "Diagonal wave propagation with sheared ribbon curvature.",
            };
          }
          if (transform === "saddle") {
            const t = Math.abs(Number(value) || 0);
            if (t <= 5) {
              return {
                compute: "neutral",
                tag: "orthogonal",
                text: "Orthogonal hyperbolic axes with 4 symmetrical branching arms.",
              };
            }
            return {
              compute: "moderate",
              tag: "spiral saddle",
              text: "Rotated hyperbolic arms with asymmetrical spiral shear.",
            };
          }
          if (transform === "kaleidoscope") {
            return {
              compute: "balanced",
              tag: "petal rotation",
              text: "Rotates the mirrored directional field. Folds controls the petal count.",
            };
          }
          if (transform === "vortex_pair") {
            const v = Number(value) || 0;
            if (v <= -20) {
              return {
                compute: "moderate",
                tag: "counter-spin",
                text: "Opposite spin (counter-rotating). Drives a central jet stream between poles.",
              };
            }
            if (v < 0) {
              return {
                compute: "moderate",
                tag: "spin transition",
                text: "Smoothly reverses the second vortex from co-rotation through stillness to counter-spin at -20 degrees.",
              };
            }
            if (v > 5) {
              return {
                compute: "moderate",
                tag: "co-rotating",
                text: "Same spin (co-rotating) with asymmetric strength ratio.",
              };
            }
            return {
              compute: "neutral",
              tag: "balanced pair",
              text: "Balanced twin vortices with equal co-rotating strengths.",
            };
          }
          if (transform === "voronoi") {
            const v = Number(value) || 0;
            if (v > 10) {
              return {
                compute: "moderate",
                tag: "island nodules",
                text: "Inward-converging flow forming dense, isolated cellular nodules.",
              };
            }
            if (v < -10) {
              return {
                compute: "moderate",
                tag: "capillary maze",
                text: "Flow directed along cell boundaries into an interconnected capillary network.",
              };
            }
            return {
              compute: "balanced",
              tag: "cellular eddies",
              text: "Balanced cellular whirlpools circulating inside organic island cells.",
            };
          }
          const t = Math.abs(Number(value) || 0);
          if (t <= 10) {
            return {
              compute: "neutral",
              tag: "gentle",
              text: "Subtle angular pitch. Preserves natural texture alignment.",
            };
          }
          if (t <= 45) {
            return {
              compute: "balanced",
              tag: "recommended",
              text: "Recommended (±15° to ±35° for spirals). Fluid rotational drift without shearing.",
            };
          }
          if (t <= 65) {
            return {
              compute: "moderate",
              tag: "vivid",
              text: "Pronounced swirl with strong rotational momentum.",
            };
          }
          return {
            compute: "high",
            tag: "high shear",
            text: "High angular shear near limits. May distort fine texture features.",
          };
        },
      },
      {
        key: "geometryStrength",
        label: "GEOMETRY STRENGTH",
        type: "range",
        min: 0,
        max: 1,
        step: 0.01,
        default: 1.0,
        format: "percent",
        help: "Blends between standard Cartesian baseline (0%) and curvilinear transform (100%).",
        getGuidance: (value, allParams) => {
          const transform =
            allParams?.coordinateTransform ??
            this._parameters?.coordinateTransform ??
            "cartesian";
          if (transform === "cartesian") {
            return {
              compute: "neutral",
              tag: "inactive",
              text: "Geometry strength has no effect in Cartesian geometry.",
            };
          }
          const v = Number(value) || 0;
          if (v <= 0.05) {
            return {
              compute: "neutral",
              tag: "subtle",
              text: "Cartesian baseline. Texture maintains standard grid equilibrium.",
            };
          }
          if (v <= 0.45) {
            return {
              compute: "gentle",
              tag: "balanced",
              text: "Gentle directional bias. Safe for delicate and high-frequency textures.",
            };
          }
          if (v <= 0.85) {
            return {
              compute: "balanced",
              tag: "orbital",
              text: "Rich curvilinear swirl while preserving structural pattern fidelity.",
            };
          }
          return {
            compute: "moderate",
            tag: "full warp",
            text: "Full curvilinear transformation. Dominant rotational field.",
          };
        },
      },
      {
        key: "geometryCenterX",
        label: "CENTER X",
        type: "range",
        min: -1,
        max: 1,
        step: 0.02,
        default: 0,
        help: "Horizontal offset of the geometry focal center (-1 = left, +1 = right).",
        getGuidance: (value, allParams) => {
          const transform =
            allParams?.coordinateTransform ??
            this._parameters?.coordinateTransform ??
            "cartesian";
          if (transform === "cartesian") {
            return {
              compute: "neutral",
              tag: "inactive",
              text: "Center offset has no effect in Cartesian geometry.",
            };
          }
          const v = Number(value) || 0;
          if (Math.abs(v) <= 0.05) {
            return {
              compute: "neutral",
              tag: "centered",
              text: "Focal center aligned at horizontal midpoint.",
            };
          }
          return {
            compute: "gentle",
            tag: v < 0 ? "left" : "right",
            text: `Offset ${Math.round(v * 100)}% from center.`,
          };
        },
      },
      {
        key: "geometryCenterY",
        label: "CENTER Y",
        type: "range",
        min: -1,
        max: 1,
        step: 0.02,
        default: 0,
        help: "Vertical offset of the geometry focal center (-1 = bottom, +1 = top).",
        getGuidance: (value, allParams) => {
          const transform =
            allParams?.coordinateTransform ??
            this._parameters?.coordinateTransform ??
            "cartesian";
          if (transform === "cartesian") {
            return {
              compute: "neutral",
              tag: "inactive",
              text: "Center offset has no effect in Cartesian geometry.",
            };
          }
          const v = Number(value) || 0;
          if (Math.abs(v) <= 0.05) {
            return {
              compute: "neutral",
              tag: "centered",
              text: "Focal center aligned at vertical midpoint.",
            };
          }
          return {
            compute: "gentle",
            tag: v < 0 ? "bottom" : "top",
            text: `Offset ${Math.round(v * 100)}% from center.`,
          };
        },
      },
      {
        key: "geometrySoftness",
        label: "FIELD SOFTNESS",
        type: "range",
        min: 0,
        max: 1,
        step: 0.02,
        default: 0.25,
        format: "percent",
        help: "Regularizes the center singularity and feathers edge falloff to prevent pattern tearing.",
        getGuidance: (value, allParams) => {
          const transform =
            allParams?.coordinateTransform ??
            this._parameters?.coordinateTransform ??
            "cartesian";
          if (transform === "cartesian") {
            return {
              compute: "neutral",
              tag: "inactive",
              text: "Field softness has no effect in Cartesian geometry.",
            };
          }
          if (transform === "voronoi") {
            const v = Number(value) || 0;
            if (v <= 0.2) {
              return {
                compute: "balanced",
                tag: "macro islands",
                text: "Broad macro islands with bold, distinct growth territories.",
              };
            }
            if (v <= 0.6) {
              return {
                compute: "balanced",
                tag: "organic cells",
                text: "Balanced cellular scale with organic, regularized boundary walls.",
              };
            }
            return {
              compute: "gentle",
              tag: "micro cells",
              text: "Fine micro-cellular clusters with feathered boundary corridors.",
            };
          }
          if (transform === "vortex_pair") {
            const v = Number(value) || 0;
            if (v <= 0.2) {
              return {
                compute: "moderate",
                tag: "tight poles",
                text: "Closely spaced vortex cores creating a concentrated dipole interaction.",
              };
            }
            if (v <= 0.6) {
              return {
                compute: "balanced",
                tag: "split pair",
                text: "Balanced separation with distinct twin circulation zones.",
              };
            }
            return {
              compute: "gentle",
              tag: "wide poles",
              text: "Wide pole separation spanning across canvas edges.",
            };
          }
          const v = Number(value) || 0;
          if (v <= 0.05) {
            return {
              compute: "moderate",
              tag: "sharp",
              text: "Sharp singularity. May cause center shearing on sensitive textures.",
            };
          }
          if (v <= 0.45) {
            return {
              compute: "neutral",
              tag: "regularized",
              text: "Smooth regularized core. Prevents center pinch while maintaining rotation.",
            };
          }
          return {
            compute: "gentle",
            tag: "feathered",
            text: "Feathered edge falloff. Smoothly transitions into undisturbed borders.",
          };
        },
      },
      {
        key: "foldCount",
        label: "KALEIDOSCOPE FOLDS",
        type: "range",
        min: 3,
        max: 12,
        step: 1,
        default: 6,
        format: "integer",
        modulation: false,
        help: "Number of rotational symmetry sectors (petals) when Coordinate Geometry is set to Kaleidoscope.",
        getGuidance: (value, allParams) => {
          const transform =
            allParams?.coordinateTransform ??
            this._parameters?.coordinateTransform ??
            "cartesian";
          const n = Math.round(Number(value) || 6);
          if (transform !== "kaleidoscope") {
            return {
              compute: "neutral",
              tag: "inactive",
              text: "Fold count is active when Coordinate Geometry is set to Kaleidoscope.",
            };
          }
          return {
            compute: "neutral",
            tag: `${n}-fold`,
            text: `${n} symmetrical reflection sectors across the coordinate circle.`,
          };
        },
      },
      {
        key: "resonanceMode",
        label: "RESONANCE MODE",
        type: "select",
        default: "off",
        options: [
          {
            value: "off",
            label: "Off · Clean",
            compute: "neutral",
            tag: "clean",
            guidance: "Standard inference loop with zero dithering or temporal perturbation.",
          },
          {
            value: "breathing",
            label: "Breathing · Slow Pulse",
            compute: "balanced",
            tag: "breathing",
            guidance: "Gentle inertia, hidden-pair swirl, and subtle wave motion for calm living pulses.",
          },
          {
            value: "liquid_drift",
            label: "Liquid Drift · Currents",
            compute: "balanced",
            tag: "liquid",
            guidance: "Strong seamless orientation waves and soft coherent drift currents across the torus.",
          },
          {
            value: "harmonic_pulse",
            label: "Harmonic Pulse · Fold",
            compute: "moderate",
            tag: "harmonic",
            guidance: "Hidden-layer sine folding with paired phase swirl for sculpted rhythmic harmonics.",
          },
          {
            value: "bio_storm",
            label: "Bio-Storm · Turbulent",
            compute: "moderate",
            tag: "storm",
            guidance: "High-energy orientation waves, brisk swirl, warp, and scrolling coherent turbulence.",
          },
          {
            value: "crystalline",
            label: "Crystalline · Facets",
            compute: "moderate",
            tag: "crystal",
            guidance: "High inertia, reverse phase swirl, and deep harmonic folding for slow faceted locking.",
          },
          {
            value: "custom",
            label: "Custom · User Defined",
            compute: "moderate",
            tag: "custom",
            guidance: "User-defined temporal inertia, swirl, wave, drift, warp, and noise values.",
          },
        ],
        help: "Temporal simulation presets. Changes only simulation sliders—leaves Echo, Geometry, and Palette untouched.",
        getGuidance: (value, allParams) => {
          const params = allParams ?? this._parameters;
          const profile = getPatternProfile(params?.pattern);
          const hint = evaluatePatternHints(profile, {
            ...params,
            resonanceMode: value,
          }).temporal;
          const opt = [
            { value: "off", compute: "neutral", tag: "clean", guidance: "Standard inference loop with zero dithering or temporal perturbation." },
            { value: "breathing", compute: "balanced", tag: "breathing", guidance: "Gentle inertia, hidden-pair swirl, and subtle wave motion for calm living pulses." },
            { value: "liquid_drift", compute: "balanced", tag: "liquid", guidance: "Strong seamless orientation waves and soft coherent drift currents across the torus." },
            { value: "harmonic_pulse", compute: "moderate", tag: "harmonic", guidance: "Hidden-layer sine folding with paired phase swirl for sculpted rhythmic harmonics." },
            { value: "bio_storm", compute: "moderate", tag: "storm", guidance: "High-energy orientation waves, brisk swirl, warp, and scrolling coherent turbulence." },
            { value: "crystalline", compute: "moderate", tag: "crystal", guidance: "High inertia, reverse phase swirl, and deep harmonic folding for slow faceted locking." },
            { value: "custom", compute: "moderate", tag: "custom", guidance: "User-defined temporal inertia, swirl, wave, drift, warp, and noise values." },
          ].find((entry) => entry.value === value);
          if (!opt) return hint;
          if (!hint) {
            return { compute: opt.compute, tag: opt.tag, text: opt.guidance };
          }
          return {
            compute: hint.compute,
            tag: hint.tag === "heads-up" ? `${opt.tag} · heads-up` : opt.tag,
            text: `${opt.guidance} ${hint.text}`,
          };
        },
      },
      {
        key: "stateInertia",
        label: "STATE INERTIA",
        type: "range",
        min: 0.0,
        max: 0.95,
        step: 0.01,
        default: 0.0,
        help: "Consolidated damping on hidden channels 4–11. Uses stochastic RGBA8 dithering while active so small values move smoothly.",
        getGuidance: (value) => {
          const m = Number(value) || 0;
          if (m <= 0.001) {
            return {
              compute: "neutral",
              tag: "instant",
              text: "Zero inertia. Hidden channels apply each update directly.",
            };
          }
          if (m <= 0.4) {
            return {
              compute: "balanced",
              tag: "moderate",
              text: "Smooth hidden-state damping that steadies evolving motifs.",
            };
          }
          return {
            compute: "gentle",
            tag: "heavy",
            text: "Heavy viscous damping. Hidden channels shift slowly into persistent waves.",
          };
        },
      },
      {
        key: "phaseSwirl",
        label: "PHASE SWIRL",
        type: "range",
        min: -0.12,
        max: 0.12,
        step: 0.005,
        default: 0.0,
        help: "Rotates hidden channel pairs (4,5), (6,7), (8,9), (10,11) each update for continuous oscillation and traveling waves.",
      },
      {
        key: "angleWave",
        label: "ANGLE WAVE",
        type: "range",
        min: 0.0,
        max: 1.2,
        step: 0.02,
        default: 0.0,
        help: "Seamless toroidal orientation wave added to local perception angles (mirrored in field advection echoes).",
      },
      {
        key: "perceptionDrift",
        label: "PERCEPTION DRIFT",
        type: "range",
        min: -0.2,
        max: 0.2,
        step: 0.005,
        default: 0.0,
        help: "Global angular drift rate accumulated per simulation step (smooth under modulation).",
      },
      {
        key: "harmonicWarp",
        label: "HARMONIC WARP",
        type: "range",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        default: 0.0,
        help: "Hidden-layer sine folding whose frequency ramps automatically from 1.5 to 2π without warping final RGB deltas.",
      },
      {
        key: "coherentNoise",
        label: "COHERENT NOISE",
        type: "range",
        min: 0.0,
        max: 0.35,
        step: 0.005,
        default: 0.0,
        help: "Zero-mean, 2-octave toroidal scrolling value noise injected strictly into hidden channels 4–11.",
      },
      {
        key: "audioPreset",
        label: "AUDIO PRESET",
        type: "select",
        default: "off",
        options: AUDIO_PRESETS.map(({ value, label }) => ({ value, label })),
        help: "Routes audio bands and display-only kick/band impulses (ripples, lingering echo trails, drift, chroma, zoom breath) without mutating cell state, base values, LFOs, or your own routes. Off removes only preset-owned routes.",
        getGuidance: (value, allParams) => {
          const params = allParams ?? this._parameters;
          return evaluatePatternHints(getPatternProfile(params?.pattern), {
            ...params,
            audioPreset: value,
          }).audio;
        },
      },
      {
        key: "automaticRecovery", label: "Automatic recovery", type: "toggle", default: false,
        help: "Monitoring is always active. Opt in to gentle recovery only after a learned healthy baseline and repeated collapse evidence. Erased areas remain protected; manual edits hold recovery for eight seconds.",
      },
      {
        key: "brushRadius",
        label: "BRUSH RADIUS",
        type: "range",
        min: 4,
        max: 256,
        step: 1,
        default: 16,
        modulation: false,
        help: "Interactive brush radius in grid cells.",
      },
      {
        key: "disturbanceMode",
        label: "DISTURBANCE MODE",
        type: "select",
        default: "erase",
        options: [
          {
            value: "erase",
            label: "Erase",
            compute: "light",
            tag: "clear",
            guidance: "Carves empty space. Small clearings heal; tap with Noise or Color to re-seed.",
          },
          {
            value: "noise",
            label: "Noise",
            compute: "balanced",
            tag: "re-seed",
            guidance: "Recommended for recovery. Injects organic entropy to sprout fresh growth.",
          },
          {
            value: "dye",
            label: "Color",
            compute: "neutral",
            tag: "color",
            guidance: "Injects vibrant pigment into cells while preserving hidden channels.",
          },
          {
            value: "invert",
            label: "Invert",
            compute: "neutral",
            tag: "invert",
            guidance: "Inverts cell polarity locally to generate high-contrast cellular blooms.",
          },
          {
            value: "rewind",
            label: "Rewind",
            compute: "balanced",
            tag: "restore",
            guidance: "Hold to restore earlier cell states. Current freeze boundaries and flow remain in place.",
          },
          {
            value: "infuse",
            label: "Infuse",
            compute: "balanced",
            tag: "detail",
            guidance: "Injects hidden-channel variation for cells to organically weave into new texture.",
          },
          {
            value: "freeze",
            label: "Freeze",
            compute: "neutral",
            tag: "barrier",
            guidance: "Locks cells in place with a frozen barrier protected from surrounding growth.",
          },
          {
            value: "thaw",
            label: "Unfreeze",
            compute: "neutral",
            tag: "release",
            guidance: "Unfreezes barriers, returning frozen cells back into active growth.",
          },
          {
            value: "groom",
            label: "Flow",
            compute: "neutral",
            tag: "flow",
            guidance: "Aligns directional perception filters along pointer brush drag angles.",
          },
        ],
        help: "Interactive brush: Erase, Noise, Color, Invert, Rewind, Infuse, Freeze, Unfreeze, or Flow.",
      },
      {
        key: "brushPattern", label: "BRUSH PATTERN", type: "select", default: "soft",
        options: BRUSH_PATTERNS, modulation: false,
        help: "Shape shared by painting, freeze barriers, flow and rewind.",
      },
      {
        key: "patternScale", label: "PATTERN SCALE", type: "range", default: 4,
        min: 1, max: 12, step: 1, modulation: false,
        help: "Number of repeats within the brush; dots and hatch stay anchored to the field.",
      },
      {
        key: "dyeColor",
        label: "BRUSH COLOR",
        type: "color",
        default: "#00f0ff",
        presets: [
          { label: "Cyan", value: "#00f0ff" },
          { label: "Magenta", value: "#ff00a0" },
          { label: "Gold", value: "#ffb800" },
          { label: "Lime", value: "#00ff66" },
          { label: "Violet", value: "#9d4edd" },
          { label: "White", value: "#ffffff" },
        ],
        help: "Color pigment for Color brush. Injects RGB states while preserving hidden channels.",
      },
      {
        key: "barrierOutline",
        label: "BARRIER OUTLINE",
        type: "select",
        default: "auto",
        options: [
          { value: "auto", label: "Auto · While Active" },
          { value: "always", label: "Always On" },
          { value: "off", label: "Off" },
        ],
        help: "Visibility of dashed inverted outlines along frozen barrier borders.",
      },
      {
        key: "barrierLock",
        label: "FREEZE LOCK",
        type: "select",
        default: "mask",
        options: [
          { value: "mask", label: "Mask · Protected" },
          { value: "draw", label: "Draw · Editable" },
        ],
        help: "Mask prevents brushes and growth from modifying frozen cells; Draw permits custom painting on frozen cells before unfreezing.",
      },
      {
        key: "topology",
        label: "GRID TOPOLOGY",
        type: "select",
        default: "square",
        options: [
          { value: "square", label: "Square · 8 Neighbors" },
          { value: "hexagonal", label: "Hexagonal · 6 Neighbors" },
        ],
        help: "Switches cell neighborhood geometry. Hexagonal topology introduces 6-fold radial symmetry.",
      },
      {
        key: "zoom",
        label: "ZOOM",
        type: "select",
        default: 1,
        options: [
          { value: 1, label: "1× · Full Field" },
          { value: 2, label: "2× · Cell Detail" },
          { value: 4, label: "4× · Pixel Grid" },
        ],
        help: "Inspects discrete cell states with nearest-neighbor magnification without altering simulation.",
      },
      {
        key: "palette",
        label: "DISPLAY PALETTE",
        type: "select",
        default: "native",
        options: [
          {
            value: "native",
            label: "Native RGB · Original Hue",
            compute: "neutral",
            tag: "original",
            guidance: "Learned checkpoint colors. Phase drift smoothly rotates hue wheel.",
          },
          {
            value: "spectral",
            label: "Spectral · Rainbow Prism",
            compute: "balanced",
            tag: "rainbow",
            guidance: "Balanced full-spectrum prism. Phase drift flows through all rainbow hues.",
          },
          {
            value: "thermal",
            label: "Thermal · Inferno Heat",
            compute: "balanced",
            tag: "inferno",
            guidance: "High-contrast heat gradient from deep violet through flame amber to white.",
          },
          {
            value: "neon",
            label: "Neon · Synthwave Glow",
            compute: "balanced",
            tag: "synthwave",
            guidance: "Vibrant retro-futurist glow through cyan, magenta, and electric violet.",
          },
          {
            value: "ocean",
            label: "Ocean · Bioluminescence",
            compute: "balanced",
            tag: "deep sea",
            guidance: "Abyssal marine depth through midnight blue, aqua, and emerald bioluminescence.",
          },
          {
            value: "verdant",
            label: "Verdant · Forest Flora",
            compute: "balanced",
            tag: "botanical",
            guidance: "Organic botanical flora through deep moss, jade, and golden pollen.",
          },
        ],
        help: "Display color mapping and cosine spectrum projection. Does not alter underlying cell state or update rules.",
        getGuidance: (value, allParams) => {
          const params = allParams ?? this._parameters;
          const opt = [
            { value: "native", compute: "neutral", tag: "original", guidance: "Learned checkpoint colors. Phase drift smoothly rotates hue wheel." },
            { value: "spectral", compute: "balanced", tag: "rainbow", guidance: "Balanced full-spectrum prism. Phase drift flows through all rainbow hues." },
            { value: "thermal", compute: "balanced", tag: "inferno", guidance: "High-contrast heat gradient from deep violet through flame amber to white." },
            { value: "neon", compute: "balanced", tag: "synthwave", guidance: "Vibrant retro-futurist glow through cyan, magenta, and electric violet." },
            { value: "ocean", compute: "balanced", tag: "deep sea", guidance: "Abyssal marine depth through midnight blue, aqua, and emerald bioluminescence." },
            { value: "verdant", compute: "balanced", tag: "botanical", guidance: "Organic botanical flora through deep moss, jade, and golden pollen." },
          ].find((entry) => entry.value === value);
          const hint = evaluatePatternHints(getPatternProfile(params?.pattern), {
            ...params,
            palette: value,
          }).display;
          if (!opt) return hint;
          if (!hint) return { compute: opt.compute, tag: opt.tag, text: opt.guidance };
          return {
            compute: hint.compute,
            tag: `${opt.tag} · heads-up`,
            text: `${opt.guidance} ${hint.text}`,
          };
        },
      },
      {
        key: "palettePhase",
        label: "PALETTE PHASE",
        type: "range",
        min: 0,
        max: 360,
        step: 1,
        default: 0,
        wrap: true,
        format: "degrees",
        help: "Manual phase offset in degrees across the color spectrum. Applies in Phenotype view; hue shift on Native RGB is subtle on low-saturation colors. Modulate via LFO or audio beat.",
        getGuidance: (value) => {
          const v = Math.round(Number(value) || 0) % 360;
          if (v === 0) {
            return {
              compute: "neutral",
              tag: "aligned",
              text: "Default palette phase alignment.",
            };
          }
          return {
            compute: "gentle",
            tag: `${v}° shift`,
            text: `Phase shifted ${v}° across the color spectrum.`,
          };
        },
      },
      {
        key: "paletteCycleSpeed",
        label: "PALETTE DRIFT SPEED",
        type: "range",
        min: 0,
        max: 1,
        step: 0.01,
        default: 0,
        format: "percent",
        help: "Speed of continuous automatic phase drift across palette colors. Zero holds phase stationary.",
        getGuidance: (value) => {
          const v = Number(value) || 0;
          if (v <= 0.001) {
            return {
              compute: "neutral",
              tag: "stationary",
              text: "Stationary palette. No automatic phase drift.",
            };
          }
          if (v <= 0.15) {
            return {
              compute: "balanced",
              tag: "slow drift",
              text: "Recommended. Slow, hypnotic color cycling that complements pattern evolution.",
            };
          }
          if (v <= 0.50) {
            return {
              compute: "gentle",
              tag: "flowing",
              text: "Gentle rhythmic color stream across cell boundaries.",
            };
          }
          return {
            compute: "moderate",
            tag: "rapid",
            text: "Accelerated psychedelic color cycling.",
          };
        },
      },
      {
        key: "channelView",
        label: "CHANNEL INSPECTOR",
        type: "select",
        default: "phenotype",
        options: [
          {
            value: "phenotype",
            label: "Phenotype · Native RGB",
            compute: "neutral",
            tag: "recommended",
            guidance: "Recommended. Visible surface texture rendered in full color.",
          },
          {
            value: "vitality",
            label: "Vitality · Cell Mask (α)",
            compute: "neutral",
            tag: "alpha mask",
            guidance: "Alpha mask channel. Shows living density and growth boundaries.",
          },
          {
            value: "fast_signals",
            label: "Hidden 1 · Fast Signals (Ch 4-6)",
            compute: "neutral",
            tag: "ch 4-6",
            guidance: "Internal hidden channels 4-6. Choose Phenotype to see the texture.",
          },
          {
            value: "memory_waves",
            label: "Hidden 2 · Memory Waves (Ch 8-10)",
            compute: "neutral",
            tag: "ch 8-10",
            guidance: "Internal hidden channels 8-10. Choose Phenotype to see the texture.",
          },
          {
            value: "energy_heat",
            label: "Energy · Metabolic Heatmap",
            compute: "balanced",
            tag: "heatmap",
            guidance: "Hidden-state magnitude heatmap showing overall network activation.",
          },
          {
            value: "xray",
            label: "Neural X-Ray · Phenotype + Glow",
            compute: "balanced",
            tag: "composite",
            guidance: "Composite view fusing surface colors with glowing hidden-state energy.",
          },
        ],
        help: "Inspects hidden biochemical and electrical memory channels operating beneath the living pattern.",
      },
      {
        key: "displayFilter",
        label: "DISPLAY FILTER",
        type: "select",
        default: "smooth",
        options: [
          {
            value: "smooth",
            label: "Smooth · Bicubic Catmull-Rom",
            compute: "neutral",
            guidance: "C1-continuous bicubic reconstruction. Cleaner edges and high-definition detail without blur.",
          },
          {
            value: "crisp",
            label: "Crisp · Pixel Grid",
            compute: "efficient",
            guidance: "Discrete nearest-neighbor cell squares.",
          },
        ],
        help: "Viewport rendering fidelity: Smooth bicubic Catmull-Rom reconstruction or crisp pixel grid.",
      },
      {
        key: "echoDecay",
        label: "TEMPORAL ECHO DECAY",
        type: "range",
        min: 0,
        max: 0.98,
        step: 0.02,
        default: 0.0,
        format: "percent",
        help: "Persistence of previous frames as fading impressions. 0% disables echoes; 75% creates fluid comet wakes; 95% gives long phosphor dreams.",
        getGuidance: (value) => {
          const v = Number(value) || 0;
          if (v <= 0.01) {
            return {
              compute: "neutral",
              tag: "disabled",
              text: "Instantaneous display. Zero temporal echo persistence.",
            };
          }
          if (v <= 0.40) {
            return {
              compute: "gentle",
              tag: "subtle wake",
              text: "Subtle motion trail behind moving fronts.",
            };
          }
          if (v <= 0.75) {
            return {
              compute: "balanced",
              tag: "comet wake",
              text: "Fluid luminous trails and drifting wake impressions.",
            };
          }
          return {
            compute: "moderate",
            tag: "phosphor dream",
            text: "Long-lasting phosphor persistence with slow dissolution.",
          };
        },
      },
      {
        key: "echoDrift",
        label: "TEMPORAL ECHO DRIFT",
        type: "range",
        min: -1,
        max: 1,
        step: 0.05,
        default: 0.25,
        help: "Drift velocity and direction of fading impressions along vector flow streamlines.",
        getGuidance: (value) => {
          const v = Number(value) || 0;
          if (Math.abs(v) <= 0.05) {
            return {
              compute: "neutral",
              tag: "stationary",
              text: "Impressions fade in place without spatial drift.",
            };
          }
          if (v > 0.05) {
            return {
              compute: "balanced",
              tag: "downstream",
              text: `Drifts downstream along flow streamlines (${Math.round(v * 100)}%).`,
            };
          }
          return {
            compute: "balanced",
            tag: "counter-stream",
            text: `Drifts upstream against flow currents (${Math.round(v * 100)}%).`,
          };
        },
      },
      {
        key: "echoMode",
        label: "ECHO FLOW DYNAMICS",
        type: "select",
        default: "field_advection",
        options: [
          {
            value: "field_advection",
            label: "Vector Flow · Advection",
            compute: "balanced",
            tag: "flow field",
            guidance: "Echoes advect along the active coordinate geometry currents (spirals, waves, saddles, Voronoi).",
          },
          {
            value: "radial_bloom",
            label: "Radial Bloom · Outward Expansion",
            compute: "gentle",
            tag: "radial",
            guidance: "Echoes expand radially outward from the focal center as they fade.",
          },
          {
            value: "linear_drift",
            label: "Directional · Lateral Stream",
            compute: "gentle",
            tag: "linear",
            guidance: "Echoes stream uniformly along the global perception rotation angle.",
          },
        ],
        help: "Determines the spatial trajectory that fading impressions follow across display frames.",
      },
      {
        key: "echoStyle",
        label: "ECHO BLEND STYLE",
        type: "select",
        default: "phosphor",
        options: [
          {
            value: "phosphor",
            label: "Phosphor · Luminous Hold",
            compute: "balanced",
            tag: "phosphor",
            guidance: "Maximum-intensity hold. Retains glowing highlights like classic CRT phosphors.",
          },
          {
            value: "mist",
            label: "Mist · Ethereal Smoke",
            compute: "gentle",
            tag: "diffuse",
            guidance: "Soft-light linear blending. Yields silky motion blur and ethereal smoke trails.",
          },
        ],
        help: "Blending operator used to combine current frames with fading historical impressions.",
      },
    ];
  }

  get ready() {
    return Boolean(
      this._runtime &&
      !this._loadingPattern &&
      !this._needsRuntime &&
      !this.lastError &&
      !this._disposed,
    );
  }
  get state() {
    return this.lastError ? "ERROR" : this.ready ? "READY" : "LOADING";
  }
  get activePattern() {
    return this._activePattern;
  }
  get parameters() {
    return this._parameters;
  }
  get guidePhoto() { return this._guidePhoto; }
  get guidePhotoInfo() { return this._guidePhotoInfo; }

  setGuidePhoto(imageSource) {
    const { width, height } = photoSourceSize(imageSource);
    const source = document.createElement("canvas");
    // Bound session memory while retaining enough detail for the largest grid.
    const scale = Math.min(1, 2048 / Math.max(width, height));
    source.width = Math.max(1, Math.round(width * scale));
    source.height = Math.max(1, Math.round(height * scale));
    const context = source.getContext("2d", { alpha: false });
    if (!context) throw new Error("Could not prepare the Photo Guide image.");
    context.drawImage(imageSource, 0, 0, source.width, source.height);
    const previous = this._guidePhoto;
    if (this._runtime && !this._needsRuntime) {
      this._runtime.seedFromPhoto(source, { mode: this._parameters.photoAnchorMode });
      this._runtime.applyPhotoContours(this._parameters.photoContourStrength);
    }
    this._guidePhoto = source;
    this._guidePhotoInfo = { width, height };
    if (previous) previous.width = previous.height = 1;
    this._parameters.photoAnchor = PHOTO_GUIDE_INITIAL_ANCHOR;
    this._afterPhotoEdit();
    return this._guidePhotoInfo;
  }

  seedGuidePhoto() {
    if (!this._guidePhoto || !this._runtime) return false;
    this._runtime.seedFromPhoto(this._guidePhoto, { mode: this._parameters.photoAnchorMode });
    this._runtime.applyPhotoContours(this._parameters.photoContourStrength);
    this._afterPhotoEdit();
    return true;
  }

  clearGuidePhoto() {
    this._runtime?.clearGuidePhoto();
    if (this._guidePhoto) this._guidePhoto.width = this._guidePhoto.height = 1;
    this._guidePhoto = null;
    this._guidePhotoInfo = null;
    this._parameters.photoAnchor = 0;
    this._afterPhotoEdit();
  }

  _afterPhotoEdit() {
    this.endRewind();
    this._queuedDisturbances = [];
    this.cancelAudio({ all: true, reason: "photo-guide-edited" });
    this._resetVitality();
    // A different photographic reference needs its own health baseline.
    this._vitalityWatchdog.baselines.clear();
    this._vitalityWatchdog.suspend();
    this._lastTick = null;
    this._accumulator = 0;
  }
  get technicalInfo() {
    return this._getPattern(this._activePattern || DEFAULT_PATTERN)
      .technicalInfo;
  }
  get capabilities() {
    return this._capabilities;
  }
  set capabilities(caps) {
    this._capabilities = caps;
  }
  get simulationSize() {
    return this._runtime?.size || this._parameters.simulationSize;
  }
  getStats() {
    return this._runtime?.getStats() || null;
  }
  isDormant() {
    return Boolean(this._runtime?.isDormant?.());
  }
  get hasActiveRipples() {
    if (!this._activeRipples || this._activeRipples.length === 0) return false;
    const now = performance.now();
    this._activeRipples = this._activeRipples.filter(
      (r) => now - r.startTime < r.duration * 1000,
    );
    return this._activeRipples.length > 0;
  }

  isDynamic(parameters) {
    return (
      !this.lastError &&
      !this._loadingPattern &&
      !this._disposed &&
      ((this._clockRunning && Number(parameters.growthSpeed) > 0) ||
        this.hasActiveRipples ||
        this._echoHoldDecay > 0.005 ||
        this._echoDriftBoost > 0.005 ||
        this._echoChromaBoost > 0.005 ||
        this._zoomPulse > 0.002 ||
        Math.abs(Number(parameters?.paletteCycleSpeed || 0)) > 0.001 ||
        Number(parameters?.echoDecay || 0) > 0.01)
    );
  }

  get isClockRunning() {
    return this._clockRunning;
  }

  setClockRunning(running) {
    if (!running) {
      this.cancelAudio({all: true, reason: "clock-paused"});
      this._vitalityWatchdog.suspend();
    }
    if (this._clockRunning !== Boolean(running)) {
      this._lastTick = null;
      this._accumulator = 0;
      this._clockRunning = Boolean(running);
    }
  }

  cancel() {
    this.endRewind();
    this._rawStateView = false;
    this._epoch += 1;
    this._abort?.abort();
    this._abort = null;
    this._loadingPattern = false;
    this._queuedDisturbances = [];
    this.cancelAudio();
    this.setClockRunning(false);
  }

  waitForIdle() {
    return this._pending || Promise.resolve();
  }

  parameterDefaultsForChange(key, value, parameters = this._parameters) {
    if (key === "pattern") {
      const startup = this._getPattern(value).startup;
      if (!startup) return null;
      return { seed: startup.seed };
    }
    if (key === "coordinateTransform") {
      if (value === "spiral") return { twist: 35 };
      if (
        value === "vortex" ||
        value === "wave" ||
        value === "saddle" ||
        value === "kaleidoscope" ||
        value === "vortex_pair" ||
        value === "voronoi" ||
        value === "julia" ||
        value === "dipole" ||
        value === "cartesian"
      ) {
        return { twist: 0 };
      }
    }
    if (key === "resonanceMode") {
      const preset = RESONANCE_PRESETS[value];
      if (preset && value !== "custom") {
        return {
          stateInertia: preset.stateInertia ?? 0.0,
          phaseSwirl: preset.phaseSwirl ?? 0.0,
          angleWave: preset.angleWave ?? 0.0,
          perceptionDrift: preset.perceptionDrift ?? 0.0,
          harmonicWarp: preset.harmonicWarp ?? 0.0,
          coherentNoise: preset.coherentNoise ?? 0.0,
        };
      }
    }
    if (RESONANCE_SLIDER_KEYS.includes(key)) {
      const mode = parameters?.resonanceMode ?? this._parameters?.resonanceMode ?? "off";
      const numeric = Number(value);
      const previous = Number(parameters?.[key] ?? this._parameters?.[key]);
      const shouldFlip =
        mode === "off"
          ? Number.isFinite(numeric) && Math.abs(numeric) > 1e-6
          : mode !== "custom" && Number.isFinite(numeric) && numeric !== previous;
      if (shouldFlip) return { resonanceMode: "custom" };
    }
    return null;
  }

  _getResonanceConfig(parameters = this._parameters) {
    const mode = parameters?.resonanceMode || "off";
    const preset = RESONANCE_PRESETS[mode];
    const read = (key) => {
      const raw = parameters?.[key] !== undefined
        ? Number(parameters[key])
        : (preset?.[key] ?? 0.0);
      return Number.isFinite(raw) ? raw : 0.0;
    };
    const stateInertia = read("stateInertia");
    const phaseSwirl = read("phaseSwirl");
    const angleWave = read("angleWave");
    const perceptionDrift = read("perceptionDrift");
    const harmonicWarp = read("harmonicWarp");
    const coherentNoise = read("coherentNoise");
    if (
      stateInertia <= 1e-6 &&
      Math.abs(phaseSwirl) <= 1e-6 &&
      angleWave <= 1e-6 &&
      Math.abs(perceptionDrift) <= 1e-6 &&
      harmonicWarp <= 1e-6 &&
      coherentNoise <= 1e-6
    ) {
      return new ResonanceConfig({ enabled: false });
    }
    return new ResonanceConfig({
      enabled: true,
      stateInertia,
      phaseSwirl,
      angleWave,
      perceptionDrift,
      harmonicWarp,
      coherentNoise,
    });
  }

  migrateStoredParameters(stored) {
    if (!stored || typeof stored !== "object") return stored;
    const next = { ...stored };
    // These keys never imply new routes or destinations. In particular the old
    // dynamic profile or retired audio destinations cannot opt a saved field into effects.
    for (const key of [
      "audioProfile",
      "beatShockwave",
      "shockwaveIntensity",
      "acousticInjection",
      "acousticThreshold",
      "acousticPosition",
      "cameraBreathing",
      "cameraReactivity",
      "audioRippleAmount",
      "audioSporeAmount",
    ])
      delete next[key];
    if (
      "audioPreset" in next &&
      !AUDIO_PRESETS.some(({ value }) => value === next.audioPreset)
    ) {
      delete next.audioPreset;
    }
    if (Object.hasOwn(LEGACY_RESONANCE_MODE_MAP, next.resonanceMode)) {
      next.resonanceMode = LEGACY_RESONANCE_MODE_MAP[next.resonanceMode];
    }
    const modeIsOff = next.resonanceMode === "off";
    const hasLegacyMomentum = Object.hasOwn(next, "latentMomentum");
    const legacyMomentumNum = hasLegacyMomentum ? Number(next.latentMomentum) : 0;
    const preserveMomentum =
      modeIsOff && Number.isFinite(legacyMomentumNum) && Math.abs(legacyMomentumNum) > 1e-6;

    if (modeIsOff) {
      for (const key of GATED_LEGACY_KEYS) {
        if (Object.hasOwn(next, key)) delete next[key];
      }
      if (preserveMomentum) {
        next.stateInertia = Math.max(0.0, Math.min(0.95, legacyMomentumNum));
        next.resonanceMode = "custom";
      } else {
        for (const key of RESONANCE_SLIDER_KEYS) {
          if (Object.hasOwn(next, key) && Number(next[key]) !== 0) {
            next[key] = 0;
          }
        }
      }
    } else {
      for (const [legacyKey, targetKey] of [
        ["resonanceDrift", "perceptionDrift"],
        ["resonanceNoise", "coherentNoise"],
        ["resonanceWarp", "harmonicWarp"],
      ]) {
        if (Object.hasOwn(next, legacyKey) && !Object.hasOwn(next, targetKey)) {
          next[targetKey] = next[legacyKey];
        }
      }
      if (
        !Object.hasOwn(next, "stateInertia") &&
        (Object.hasOwn(next, "resonanceFeedback") || hasLegacyMomentum)
      ) {
        const fb = Number(next.resonanceFeedback);
        const mom = Number(next.latentMomentum);
        next.stateInertia = Math.max(
          Number.isFinite(fb) ? fb : 0,
          Number.isFinite(mom) ? mom : 0,
        );
      }
    }
    for (const legacyKey of Object.keys(LEGACY_RESONANCE_KEY_MAP)) {
      delete next[legacyKey];
    }
    return next;
  }

  migrateAudioRoutes(matrix) {
    if (!matrix || typeof matrix !== "object") return matrix;
    const next = { ...matrix };
    const explicit = new Set(Object.keys(matrix));
    for (const [legacyKey, targetKey] of Object.entries(LEGACY_RESONANCE_KEY_MAP)) {
      if (!Object.hasOwn(next, legacyKey)) continue;
      const incoming = next[legacyKey];
      delete next[legacyKey];
      if (explicit.has(targetKey)) continue;
      const incomingActive = Boolean(incoming?.source && incoming.source !== "none");
      const currentActive = Boolean(
        next[targetKey]?.source && next[targetKey].source !== "none",
      );
      if (!Object.hasOwn(next, targetKey)) {
        next[targetKey] = incoming;
      } else if (
        targetKey === "stateInertia" &&
        incomingActive &&
        (legacyKey === "resonanceFeedback" || !currentActive)
      ) {
        next[targetKey] = incoming;
      }
    }
    return next;
  }

  migrateLfoRoutes(modulation) {
    if (!modulation || typeof modulation !== "object") return modulation;
    const next = { ...modulation };
    const explicit = new Set(Object.keys(modulation));
    for (const [legacyKey, targetKey] of Object.entries(LEGACY_RESONANCE_KEY_MAP)) {
      if (!Object.hasOwn(next, legacyKey)) continue;
      const incoming = next[legacyKey];
      delete next[legacyKey];
      if (explicit.has(targetKey)) continue;
      if (!Object.hasOwn(next, targetKey)) {
        next[targetKey] = incoming;
      } else if (
        targetKey === "stateInertia" &&
        !next[targetKey]?.enabled &&
        incoming?.enabled
      ) {
        next[targetKey] = incoming;
      }
    }
    return next;
  }

  normalizeStoredParameter(key, value) {
    if (key === "channelView") {
      const valid = [
        "phenotype",
        "vitality",
        "fast_signals",
        "memory_waves",
        "energy_heat",
        "xray",
      ];
      if (!valid.includes(value)) {
        return "phenotype";
      }
    }
    if (key === "simulationSize") {
      const num = Number(value);
      if (num === 1024) {
        if ((this._capabilities?.maxTextureSize ?? 0) < 16384) {
          return 256;
        }
        return 1024;
      }
      if (num === 512) {
        if ((this._capabilities?.maxTextureSize ?? 0) < 12288) {
          return 256;
        }
        return 512;
      }
      if (num === 128) return 128;
      return 256;
    }
    if (key === "patternScale") return normalizePatternScale(value);
    if (key === "displayFilter") {
      if (value === "crisp") return "crisp";
      return "smooth";
    }
    if (key === "brushRadius") {
      const num = Number(value);
      if (!Number.isFinite(num)) return 16;
      const maxSize = Math.floor(
        (this._runtime?.size || this._parameters?.simulationSize || 256) / 2,
      );
      return Math.max(4, Math.min(Math.min(256, maxSize), Math.round(num)));
    }
    if (key === "coordinateTransform") {
      const valid = [
        "cartesian",
        "spiral",
        "vortex",
        "wave",
        "saddle",
        "kaleidoscope",
        "vortex_pair",
        "voronoi",
        "julia",
        "dipole",
      ];
      if (valid.includes(value)) return value;
      return "cartesian";
    }
    if (key === "resonanceMode") {
      const mapped = LEGACY_RESONANCE_MODE_MAP[value] ?? value;
      if (VALID_RESONANCE_MODES.includes(mapped)) return mapped;
      return "off";
    }
    if (key === "stateInertia") {
      const num = Number(value);
      return Number.isFinite(num) ? Math.max(0.0, Math.min(0.95, num)) : 0.0;
    }
    if (key === "phaseSwirl") {
      const num = Number(value);
      return Number.isFinite(num) ? Math.max(-0.12, Math.min(0.12, num)) : 0.0;
    }
    if (key === "angleWave") {
      const num = Number(value);
      return Number.isFinite(num) ? Math.max(0.0, Math.min(1.2, num)) : 0.0;
    }
    if (key === "perceptionDrift") {
      const num = Number(value);
      return Number.isFinite(num) ? Math.max(-0.2, Math.min(0.2, num)) : 0.0;
    }
    if (key === "harmonicWarp") {
      const num = Number(value);
      return Number.isFinite(num) ? Math.max(0.0, Math.min(1.0, num)) : 0.0;
    }
    if (key === "coherentNoise") {
      const num = Number(value);
      return Number.isFinite(num) ? Math.max(0.0, Math.min(0.35, num)) : 0.0;
    }
    if (key === "geometryStrength") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return Math.max(0.0, Math.min(1.0, num));
      }
      return 1.0;
    }
    if (key === "geometryCenterX") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return Math.max(-1.0, Math.min(1.0, num));
      }
      return 0.0;
    }
    if (key === "geometryCenterY") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return Math.max(-1.0, Math.min(1.0, num));
      }
      return 0.0;
    }
    if (key === "geometrySoftness") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return Math.max(0.0, Math.min(1.0, num));
      }
      return 0.25;
    }
    if (key === "palette") {
      const valid = ["native", "spectral", "thermal", "neon", "ocean", "verdant"];
      if (valid.includes(value)) return value;
      return "native";
    }
    if (key === "palettePhase") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return ((num % 360) + 360) % 360;
      }
      return 0;
    }
    if (key === "paletteCycleSpeed") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return Math.max(0.0, Math.min(1.0, num));
      }
      return 0.0;
    }
    if (key === "echoDecay") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return Math.max(0.0, Math.min(0.98, num));
      }
      return 0.0;
    }
    if (key === "echoDrift") {
      const num = Number(value);
      if (Number.isFinite(num)) {
        return Math.max(-1.0, Math.min(1.0, num));
      }
      return 0.25;
    }
    if (key === "echoMode") {
      const valid = ["field_advection", "radial_bloom", "linear_drift"];
      if (valid.includes(value)) return value;
      return "field_advection";
    }
    if (key === "echoStyle") {
      const valid = ["phosphor", "mist"];
      if (valid.includes(value)) return value;
      return "phosphor";
    }
    if (key === "foldCount") {
      const num = Math.round(Number(value));
      if (Number.isFinite(num)) {
        return Math.max(3, Math.min(12, num));
      }
      return 6;
    }
    return value;
  }

  onParameterChange(key, value) {
    if (["photoAnchor", "photoContourStrength", "photoAnchorMode"].includes(key)) {
      value = sanitizeParameters(this, { [key]: value })[key];
      this.noteManualControlEdit();
      const changed = this._parameters[key] !== value;
      this._parameters[key] = value;
      if (key === "photoContourStrength" && changed && this._guidePhoto)
        this._runtime?.applyPhotoContours(value);
      return true;
    }
    if (
      key !== "automaticRecovery" &&
      (key !== "pattern" || value !== this._requestedPattern)
    )
      this.noteManualControlEdit();
    if (key === "automaticRecovery" && value !== true)
      this._cancelAutomaticRecovery();
    const previousValue = this._parameters?.[key];
    if (this._parameters && key in this._parameters) {
      this._parameters[key] = value;
    }
    if (
      key === "echoDecay" ||
      key === "echoDrift" ||
      key === "echoMode" ||
      key === "echoStyle" ||
      key === "foldCount" ||
      key === "palette" ||
      key === "palettePhase" ||
      key === "paletteCycleSpeed" ||
      key === "coordinateTransform" ||
      key === "geometryStrength" ||
      key === "geometryCenterX" ||
      key === "geometryCenterY" ||
      key === "geometrySoftness" ||
      key === "barrierLock" ||
      key === "automaticRecovery" ||
      key === "audioPreset" ||
      key === "channelView" ||
      key === "displayFilter" ||
      key === "brushRadius" ||
      key === "brushPattern" ||
      key === "patternScale" ||
      key === "resonanceMode" ||
      RESONANCE_SLIDER_KEYS.includes(key)
    ) {
      if (key === "resonanceMode") {
        const preset = RESONANCE_PRESETS[value];
        if (preset && value !== "custom") {
          for (const sliderKey of RESONANCE_SLIDER_KEYS) {
            this._parameters[sliderKey] = preset[sliderKey] ?? 0.0;
          }
        }
      } else if (RESONANCE_SLIDER_KEYS.includes(key)) {
        const mode = this._parameters.resonanceMode;
        const numeric = Number(value);
        if (
          mode === "off"
            ? Number.isFinite(numeric) && Math.abs(numeric) > 1e-6
            : mode !== "custom" && Number.isFinite(numeric) && numeric !== Number(previousValue)
        ) {
          this._parameters.resonanceMode = "custom";
        }
      }
      return true;
    }
    if (key !== "pattern" || value === this._requestedPattern) return false;
    this.cancelAudio({ all: true, reason: "pattern-change" });
    this._getPattern(value);
    this._requestedPattern = value;
    this._epoch += 1;
    this._abort?.abort();
    this._abort = null;
    this._loadingPattern = false;
    this._lastTick = null;
    this._accumulator = 0;
    return true;
  }

  render(canvas, parameters, timeSeconds, { advanceSimulation = false } = {}) {
    const sanitized = sanitizeParameters(this, parameters, { continuous: true });
    this.onParameterChange("pattern", sanitized.pattern);
    const epoch = this._epoch;
    const task = this._render(
      canvas,
      sanitized,
      timeSeconds,
      advanceSimulation,
      epoch,
    );
    this._pending = task;
    return task.finally(() => {
      if (this._pending === task) this._pending = null;
    });
  }

  async _render(canvas, parameters, timeSeconds, advance, epoch) {
    if (this._disposed) return null;
    const configuration = `${parameters.pattern}:${parameters.simulationSize}:${parameters.seed}`;
    let candidate = null;
    let runtimeOperation = false;
    try {
      if (this.lastError && configuration === this._failedConfiguration) {
        // Redraw the retained state after viewport resizing, if its context is
        // still usable. Never allocate or restart automatically after failure.
        if (this._runtime && !this._runtime.getStats().contextLost)
          this._runtime.draw(canvas, this._parameters.palette);
        return this._result();
      }
      const pattern = this._getPattern(parameters.pattern);
      let checkpoint =
        this._checkpoints.get(pattern.id) || pattern.checkpointData;
      if (!checkpoint) {
        const abort = new AbortController();
        this._abort = abort;
        this._loadingPattern = true;
        try {
          const raw = await this._load(abort.signal, pattern);
          if (epoch !== this._epoch || this._disposed) return null;
          checkpoint = validateCheckpoint(raw);
          if (checkpoint.id !== pattern.id)
            throw new Error("Checkpoint does not match the selected pattern.");
          this._checkpoints.set(pattern.id, checkpoint);
          if (this._checkpoints.size > 16) {
            const oldestKey = this._checkpoints.keys().next().value;
            this._checkpoints.delete(oldestKey);
          }
        } finally {
          if (this._abort === abort) {
            this._abort = null;
            this._loadingPattern = false;
          }
        }
      }
      if (epoch !== this._epoch || this._disposed) return null;
      if (Number.isFinite(timeSeconds)) {
        if (this._lastPaletteTime !== null) {
          const dt = Math.max(
            0,
            Math.min(0.1, timeSeconds - this._lastPaletteTime),
          );
          const driftSpeed = Number(parameters.paletteCycleSpeed || 0);
          if (Math.abs(driftSpeed) > 0.0001) {
            this._palettePhaseAccumulator =
              (this._palettePhaseAccumulator + dt * driftSpeed * Math.PI) % (Math.PI * 2);
          }
        }
        this._lastPaletteTime = timeSeconds;
      }
      const manualPhaseRad = ((Number(parameters.palettePhase || 0) % 360) * Math.PI) / 180;
      const effectivePhaseRad =
        (manualPhaseRad + (this._palettePhaseAccumulator || 0)) % (Math.PI * 2);

      if (
        !this._runtime ||
        this._activePattern !== pattern.id ||
        this._runtime.size !== parameters.simulationSize ||
        this._needsRuntime
      ) {
        // Build and draw privately before committing. Failed grid changes retain
        // the old state and displayed frame instead of repeatedly clearing them.
        candidate = this._createRuntime({
          model: checkpoint,
          size: parameters.simulationSize,
          seed: parameters.seed,
        });
        const isGridResize = Boolean(
          this._runtime &&
          this._activePattern === pattern.id &&
          this._runtime.size !== parameters.simulationSize &&
          !this._needsRuntime &&
          (this._runtime.steps || 0) > 0,
        );
        if (
          isGridResize && !this._guidePhoto &&
          typeof this._runtime.readState === "function" &&
          typeof candidate.writeState === "function"
        ) {
          try {
            const oldData = this._runtime.readState();
            if (oldData instanceof Uint8Array) {
              const tiledData = tileState(
                oldData,
                this._runtime.size,
                parameters.simulationSize,
              );
              candidate.writeState(tiledData);
              candidate.steps = this._runtime.steps;
            }
          } catch (_) {
            // Retain fresh seed state if state reading or writing throws
          }
        }
        if (this._guidePhoto) {
          candidate.seedFromPhoto(this._guidePhoto, { mode: parameters.photoAnchorMode });
          candidate.applyPhotoContours(parameters.photoContourStrength);
        }
        const preview = document.createElement("canvas");
        preview.width = canvas.width;
        preview.height = canvas.height;
        candidate.draw(preview, {
          palette: parameters.palette,
          palettePhase: effectivePhaseRad,
          zoom: parameters.zoom,
          displayFilter: parameters.displayFilter,
          channelView: parameters.channelView,
        });
        const preserveProtection = Boolean(
          this._runtime &&
          this._activePattern === pattern.id &&
          this._runtime.seed === parameters.seed &&
          !this._needsRuntime,
        );
        if (preserveProtection)
          this._recoveryIntent.resize(
            this._runtime.size,
            parameters.simulationSize,
          );
        this.endRewind();
        this._runtime?.dispose();
        this._runtime = candidate;
        if (!preserveProtection) this._recoveryIntent.clear();
        this._syncRecoveryProtection();
        this._vitalityActiveSeconds = 0;
        this._vitalityWatchdog.suspend();
        this.cancelAudio({all: true, reason: "runtime-replaced"});
        this._activePattern = pattern.id;
        this._needsRuntime = false;
        this._lastTick = null;
        this._accumulator = 0;
        candidate = null;
      } else if (this._runtime.seed !== parameters.seed) {
        runtimeOperation = true;
        this._runtime.restart(parameters.seed);
        this._resetVitality();
        this._lastTick = null;
        this._accumulator = 0;
      }
      if (this._parameters.simulationSize !== parameters.simulationSize) {
        this._lastTick = null;
        this._accumulator = 0;
      }
      if (this._guidePhoto && this._parameters.photoContourStrength !== parameters.photoContourStrength)
        this._runtime.applyPhotoContours(parameters.photoContourStrength);
      this._parameters = parameters;
      runtimeOperation = true;
      // Configure without GPU work or advancing the paused simulation.
      this._runtime.step(0, this._runtimeParameters(parameters));
      if (parameters.automaticRecovery !== true)
        this._cancelAutomaticRecovery();
      this.lastError = null;
      this._failedConfiguration = null;
      runtimeOperation = true;
      this._drainDisturbances();
      if (advance && this._clockRunning && Number.isFinite(timeSeconds)) {
        if (globalThis.document?.hidden)
          this.cancelAudio({ all: true, reason: "document-hidden" });
        if (this._lastTick !== null) {
          const delta = Math.max(0, timeSeconds - this._lastTick);
          const speed = Math.max(0, Number(parameters.growthSpeed) || 0);
          if (speed > 0) this._vitalityActiveSeconds += Math.min(0.25, delta);
          this._accumulator += delta * speed;
          const maxStepsPerFrame = 3;
          const count = Math.min(
            maxStepsPerFrame,
            Math.floor(this._accumulator + 1e-9),
          );
          if (count > 0) {
            this._advanceSimulation(count, performance.now(), parameters);
            this._accumulator -= count;
          }
          const excessWholeSteps = Math.floor(this._accumulator);
          if (excessWholeSteps > 0) {
            this._accumulator -= excessWholeSteps;
          }
          this._accumulator = Math.max(0, this._accumulator);
        }
        this._lastTick = timeSeconds;
        this._monitorVitality(performance.now());
      }
      const outlineMode = parameters.barrierOutline || "auto";
      const showBarrier =
        outlineMode === "always" ||
        (outlineMode === "auto" &&
          (parameters.disturbanceMode === "freeze" ||
            parameters.disturbanceMode === "thaw"));
      if (this._activeRipples?.length) {
        const now = performance.now();
        this._activeRipples = this._activeRipples.filter(
          (r) => now - r.startTime < r.duration * 1000,
        );
      }
      const effectiveZoom = Math.max(
        1,
        Math.min(8, (Number(parameters.zoom) || 1) * (1 + this._zoomPulse)),
      );
      const effectiveEchoDecay = Math.min(
        0.98,
        Math.max(Number(parameters.echoDecay) || 0, this._echoHoldDecay),
      );
      const effectiveEchoDrift = Math.max(
        -1.0,
        Math.min(1.0, (Number(parameters.echoDrift) || 0) + this._echoDriftBoost),
      );
      const effectiveEchoChroma = 0.05 + this._echoChromaBoost;
      let echoDeltaSeconds;
      if (effectiveEchoDecay > 0.001) {
        if (this._lastEchoTime === null || !Number.isFinite(timeSeconds)) {
          echoDeltaSeconds = 1 / 60;
        } else {
          echoDeltaSeconds = Math.max(
            0,
            Math.min(0.1, timeSeconds - this._lastEchoTime),
          );
        }
        if (Number.isFinite(timeSeconds)) this._lastEchoTime = timeSeconds;
      } else {
        this._lastEchoTime = null;
        echoDeltaSeconds = 1 / 60;
      }
      this._runtime.draw(canvas, {
        rawStateView: this._rawStateView,
        palette: parameters.palette,
        palettePhase: effectivePhaseRad,
        zoom: effectiveZoom,
        pan: this.effectivePan,
        displayFilter: parameters.displayFilter,
        showBarrier,
        ripples: this._activeRipples || [],
        channelView: parameters.channelView,
        echoDecay: effectiveEchoDecay,
        echoDrift: effectiveEchoDrift,
        echoChroma: effectiveEchoChroma,
        echoDeltaSeconds,
        echoMode: parameters.echoMode,
        echoStyle: parameters.echoStyle,
      });
      this._diagnosticsFrame = {
        timestamp: performance.now(),
        generation: this._runtime.generation,
        steps: this._runtime.steps,
        rawStateView: this._rawStateView,
      };
      return this._result();
    } catch (error) {
      candidate?.dispose();
      if (epoch !== this._epoch || this._disposed) return null;
      this._fail(error, configuration, { invalidateRuntime: runtimeOperation });
      return this._result();
    }
  }

  _fail(
    error,
    configuration = `${this._parameters.pattern}:${this._parameters.simulationSize}:${this._parameters.seed}`,
    { invalidateRuntime = true } = {},
  ) {
    this.cancelAudio({ all: true, reason: "runtime-error" });
    this.lastError = error instanceof Error ? error.message : String(error);
    this._failedConfiguration = configuration;
    this._needsRuntime ||= invalidateRuntime;
    this._lastTick = null;
    this._accumulator = 0;
  }

  _runRuntime(operation) {
    try {
      operation();
    } catch (error) {
      this._fail(error);
      throw error;
    }
  }

  _result() {
    const stats = this.getStats();
    return {
      backend: this.backend,
      status: this.lastError ? "error" : "ready",
      modelMetrics: {
        modelState: this.state,
        steps: stats?.steps || 0,
        gridSize: stats?.size || 0,
        textureBytes: stats?.resources.bytes || 0,
        pattern: this._activePattern,
      },
    };
  }

  _runtimeParameters(parameters = this._parameters) {
    return {
      rotation: (Number(parameters.rotation || 0) * Math.PI) / 180,
      topology: parameters.topology,
      coordinateTransform: parameters.coordinateTransform,
      twist: (Number(parameters.twist || 0) * Math.PI) / 180,
      geometryStrength: parameters.geometryStrength,
      geometryCenterX: parameters.geometryCenterX,
      geometryCenterY: parameters.geometryCenterY,
      geometrySoftness: parameters.geometrySoftness,
      resonance: this._getResonanceConfig(parameters),
      foldCount: parameters.foldCount,
      photoAnchor: parameters.photoAnchor,
      photoAnchorMode: parameters.photoAnchorMode,
    };
  }

  _advanceSimulation(count, timestamp, parameters = this._parameters) {
    const runtime = this._runtime;
    if (
      this._audioResponse.active.some(
        (spore) =>
          spore.generation !== null && spore.generation !== runtime.generation,
      )
    ) {
      this._audioResponse.cancel("recovery", "state-changed");
    }
    const options = this._runtimeParameters(parameters);
    for (let index = 0; index < count; index++) {
      if (!globalThis.document?.hidden)
        this._audioResponse.step(
          timestamp,
          runtime.size,
          (...args) => runtime.disturb(...args),
          hexToRgb(parameters.dyeColor || "#00f0ff"),
          { updates: 1, simulationSteps: runtime.steps },
        );
      runtime.step(1, options);
    }
  }

  step() {
    if (!this.ready) return;
    this._drainDisturbances();
    this._runRuntime(() => this._runtime.step(1, this._runtimeParameters()));
    this._lastTick = null;
    this._accumulator = 0;
  }

  restart() {
    this.endRewind();
    if (this.lastError) {
      // Explicit retry is the only way to repeat a failed configuration.
      this.lastError = null;
      this._failedConfiguration = null;
    } else {
      this._runRuntime(() => this._runtime?.restart(this._parameters.seed));
    }
    this._queuedDisturbances = [];
    this.cancelAudio({all: true, reason: "restart"});
    this._resetVitality();
    this._lastTick = null;
    this._accumulator = 0;
  }

  setGeometryCenter(cx, cy) {
    const normX = Math.max(-1.0, Math.min(1.0, Number(cx) || 0));
    const normY = Math.max(-1.0, Math.min(1.0, Number(cy) || 0));
    this.onParameterChange("geometryCenterX", Math.round(normX * 100) / 100);
    this.onParameterChange("geometryCenterY", Math.round(normY * 100) / 100);
  }

  resetGeometryCenter() {
    this.setGeometryCenter(0, 0);
  }

  queueDisturbance(
    x,
    y,
    radius = Number(this._parameters.brushRadius) ||
      Math.max(2, Math.round(this.simulationSize * 0.06)),
    mode = this._parameters.disturbanceMode || "erase",
    options = {},
  ) {
    if (!this.ready) return;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    this._audioResponse.interact(this._audioResponse.pointerDown, performance.now());
    const size = this.simulationSize;
    const clampedX = Math.max(0, Math.min(size - 1, Math.round(x)));
    const clampedY = Math.max(0, Math.min(size - 1, Math.round(y)));
    const clampedRadius = Math.max(
      1,
      Math.min(Math.floor(size / 2), Math.round(radius)),
    );
    const patternOptions = {
      brushPattern: options.brushPattern ?? this._parameters.brushPattern ?? "soft",
      patternScale: normalizePatternScale(options.patternScale ?? this._parameters.patternScale),
    };
    this._vitalityWatchdog.noteManualEdit(performance.now());
    if (!["freeze", "thaw", "groom", "rewind"].includes(mode)) {
      if (this._recoveryIntent.edit(clampedX, clampedY, clampedRadius, size, mode === "erase" || mode === "prune", patternOptions)) {
        this._syncRecoveryProtection();
      }
    }
    if (mode === "shockwave") {
      this.triggerRipple(clampedX, clampedY, clampedRadius);
    }
    if (this._queuedDisturbances.length >= 64) {
      this._queuedDisturbances.shift();
    }
    this._queuedDisturbances.push({
      ...patternOptions,
      timestamp: options.timestamp ?? performance.now(),
      lockBarrier: options.lockBarrier ?? (this._parameters.barrierLock || "mask") === "mask",
      x: clampedX,
      y: clampedY,
      radius: clampedRadius,
      mode,
      dyeColor: options.dyeColor || this._parameters.dyeColor || "#00f0ff",
      strokeAngle: options.strokeAngle || 0,
      watercolor: Boolean(options.watercolor),
      organicSprout: Boolean(options.organicSprout),
    });
  }

  queueDisturbanceStroke(
    x0,
    y0,
    x1,
    y1,
    radius = Number(this._parameters.brushRadius) ||
      Math.max(2, Math.round(this.simulationSize * 0.06)),
    mode = this._parameters.disturbanceMode || "erase",
    options = {},
  ) {
    if (!this.ready) return;
    const size = this.simulationSize;
    const wrappedDelta = (delta) => delta - Math.round(delta / size) * size;
    const wrap = (value) => ((Math.round(value) % size) + size) % size;
    const dx = wrappedDelta(x1 - x0);
    const dy = wrappedDelta(y1 - y0);
    const dist = Math.hypot(dx, dy);
    const strokeAngle = Math.atan2(dy, dx);
    const step = Math.max(1, radius * 0.5);
    const count = Math.min(32, Math.max(1, Math.ceil(dist / step)));
    for (let i = 0; i <= count; i += 1) {
      const t = count === 0 ? 0 : i / count;
      this.queueDisturbance(wrap(x0 + dx * t), wrap(y0 + dy * t), radius, mode, {
        ...options,
        strokeAngle: options.strokeAngle ?? strokeAngle,
      });
    }
  }

  _drainDisturbances() {
    if (!this._runtime || this._queuedDisturbances.length === 0) return false;
    let applied = false;
    while (this._queuedDisturbances.length > 0) {
      const {
        x,
        y,
        radius,
        mode,
        dyeColor,
        strokeAngle,
        watercolor,
        organicSprout,
        brushPattern,
        patternScale,
        timestamp,
        lockBarrier,
      } = this._queuedDisturbances.shift();
      try {
        const rgb = hexToRgb(dyeColor || this._parameters.dyeColor || "#00f0ff");
        if (mode && mode !== "erase") {
          const opts = {
            dyeColor: rgb,
            strokeAngle: strokeAngle || 0,
            lockBarrier,
            brushPattern,
            patternScale,
            timestamp,
          };
          let effectiveMode = mode;
          if (watercolor && mode === "dye") {
            effectiveMode = "kick_color";
            opts.strength = 0.85;
          } else if (organicSprout && (mode === "sprout" || mode === "noise")) {
            effectiveMode = "infuse";
            opts.strength = 1.0;
          } else if (mode === "shockwave") {
            opts.strength = 1.0;
          } else if (mode === "infuse") {
            opts.strength = 1.2;
          } else if (mode === "prune") {
            opts.strength = 0.85;
          }
          this._runtime.disturb(x, y, radius, effectiveMode, opts);
        } else {
          this._runtime.disturb(x, y, radius, "erase", { brushPattern, patternScale });
        }
        applied = true;
      } catch (_) {
        // Silently drop invalid coordinates
      }
    }
    return applied;
  }

  disturb(x, y, radius = Math.max(2, Math.round(this.simulationSize * 0.06))) {
    if (this.ready) {
      this.queueDisturbance(x, y, radius);
      this._drainDisturbances();
    }
  }

  clearBarrier() {
    if (this.ready) {
      this._vitalityWatchdog.noteManualEdit(performance.now());
      this._audioResponse.interact(this._audioResponse.pointerDown, performance.now());
      this._runRuntime(() => this._runtime?.clearBarrier());
    }
  }

  beginRewind(timestamp = performance.now()) {
    this.endRewind();
    if (!this.ready) return;
    this._rewindRuntime = this._runtime;
    this._runtime.beginRewind?.(timestamp);
  }

  endRewind() {
    this._rewindRuntime?.endRewind?.();
    this._rewindRuntime = null;
  }

  get isRewinding() {
    return this._rewindRuntime === this._runtime && Boolean(this._runtime?.historyPinned);
  }

  noteManualControlEdit() {
    this._vitalityWatchdog.noteManualEdit(performance.now());
    this._audioResponse.cancel("recovery", "manual-control-edit");
  }

  setDiagnosticsBaseParameters(parameters) {
    this._diagnosticsBase = geometryValues(parameters);
  }

  setRawStateView(enabled) {
    this._rawStateView = Boolean(enabled);
  }

  getVitalityFrameContext() {
    return this._diagnosticsFrame ? { ...this._diagnosticsFrame } : null;
  }

  setVitalityDisplayMetrics(sample) {
    if (sample?.modelId !== this.id) return;
    this._diagnosticsDisplay = { ...sample, metrics: { ...sample.metrics } };
  }

  _eligibleRecoverySeeds(probe) {
    if (
      this._seedCache?.probe === probe &&
      this._seedCache.revision === this._recoveryIntent.revision
    )
      return this._seedCache.tiles;
    const tiles = [];
    for (let tile = 0; tile < (probe?.eligible?.length || 0); tile++) {
      const x = ((tile % INTENT_SIZE) + 0.5) / INTENT_SIZE;
      const y = (Math.floor(tile / INTENT_SIZE) + 0.5) / INTENT_SIZE;
      if (
        probe.eligible[tile] >= ELIGIBLE_TILE_MINIMUM &&
        this._recoveryIntent.allows(x, y)
      )
        tiles.push(tile);
    }
    this._seedCache = { probe, revision: this._recoveryIntent.revision, tiles };
    return tiles;
  }

  _nativeProjectionReliable() {
    const phase =
      (Number(this._parameters.palettePhase || 0) * Math.PI) / 180 +
      this._palettePhaseAccumulator;
    return (
      (this._parameters.palette ?? "native") === "native" &&
      Math.abs(Math.sin(phase)) < 1e-5 &&
      Math.cos(phase) > 0 &&
      this._parameters.channelView === "phenotype"
    );
  }

  // Cached CPU state only. In particular, this getter must never call monitorVitality.
  getVitalityDiagnostics(now = performance.now()) {
    const runtime = this._runtime;
    const cached = runtime?.vitalityDiagnosticsProbe ?? runtime?.vitalityProbe;
    const probe = cached?.generation === runtime?.generation ? cached : null;
    const probeState = runtime?.vitalityProbeState || {};
    const recovery = this._audioResponse.getDiagnostics(
      now,
      this.simulationSize,
    );
    const decision = this._vitalityWatchdog.getDiagnostics(probe, {
      timestamp: now,
      checkpoint: this._activePattern,
      size: this.simulationSize,
      generation: runtime?.generation,
      enabled: this._parameters.automaticRecovery === true,
      nativeProjectionReliable: this._nativeProjectionReliable(),
      active:
        this._clockRunning &&
        Number(this._parameters.growthSpeed) > 0 &&
        !globalThis.document?.hidden,
      pointerDown: this._audioResponse.pointerDown,
      protectionRevision: this._recoveryIntent.signature,
      unavailable:
        !runtime || runtime.disposed || runtime.lost || probeState.unavailable,
      eligibleSeeds: probe ? this._eligibleRecoverySeeds(probe).length : null,
      recovering: recovery.activeSpores > 0,
    });
    const modulated = geometryValues(this._parameters);
    const applied = runtime ? geometryValues(runtime) : null;
    if (applied) {
      applied.rotation = ((runtime.rotation ?? 0) * 180) / Math.PI;
      applied.twist = ((runtime.twist ?? 0) * 180) / Math.PI;
    }
    const display = this._diagnosticsDisplay;
    const alignment = {
      generationMatches: Boolean(
        probe && display?.generation === probe.generation,
      ),
      timestampDeltaMs:
        probe && display ? display.timestamp - probe.timestamp : null,
      stepDelta: probe && display ? display.steps - probe.steps : null,
      displayFrameId: display?.frameId ?? null,
    };
    const aligned = Boolean(
      probe &&
      display &&
      !this._rawStateView &&
      !display.rawStateView &&
      alignment.generationMatches &&
      Math.abs(alignment.timestampDeltaMs) <= 1500 &&
      now - probe.timestamp <= 3000 &&
      now - display.timestamp <= 3000,
    );
    const discrepancy = aligned
      ? probe.rgbContrast > 0.01 && display.metrics.signalDeviation < 0.002
      : null;
    const rawProbe = probe
      ? Object.fromEntries(
          [
            "rgbContrast",
            "nativeContrast",
            "nativeBrightness",
            "nativeDelta",
            "rgbClipping",
            "nativeBlackCoverage",
            "nativeWhiteCoverage",
            "rgbEnergy",
            "rgbDelta",
            "hiddenEnergy",
            "hiddenDelta",
            "clipping",
            "coverage",
            "timestamp",
            "generation",
            "steps",
            "activeSeconds",
            "forced",
            "requestId",
          ].map((key) => [key, probe[key] ?? null]),
        )
      : null;
    if (rawProbe)
      Object.assign(rawProbe, {
        ageMs: Math.max(0, now - probe.timestamp),
        clippingPercent: probe.clipping * 100,
        eligibleCoveragePercent: probe.coverage * 100,
      });
    const geometry = {
      base: this._diagnosticsBase ? { ...this._diagnosticsBase } : modulated,
      modulated,
      applied,
      effectiveSpiralTwistDegrees:
        (clampGeometryTwist(
          this._parameters.coordinateTransform,
          (Number(this._parameters.twist || 0) * Math.PI) / 180,
        ) *
          180) /
        Math.PI,
      resonancePhase: runtime?.lastPerceptionPhase ?? 0,
    };
    const settings = Object.fromEntries(
      [
        "channelView",
        "palette",
        "palettePhase",
        "echoDecay",
        "echoDrift",
        "echoMode",
        "echoStyle",
        "displayFilter",
        "zoom",
      ].map((key) => [key, this._parameters[key]]),
    );
    return freezeSnapshot({
      ...decision,
      probe: rawProbe,
      probeError: probeState.error || null,
      recovery: {
        ...recovery,
        ...decision.recoveryTracking,
        seedTemplate: runtime?.recoverySeedInfo
          ? { ...runtime.recoverySeedInfo }
          : null,
        lastAdmittedAttempt: decision.lastAdmittedAttempt,
        attemptsRemaining: decision.attemptsRemaining,
      },
      geometry,
      display: {
        settings,
        rawStateView: this._rawStateView,
        cached: display
          ? { ...display, metrics: { ...display.metrics } }
          : null,
        alignment: aligned ? "aligned" : "unavailable-or-misaligned",
        alignmentDetails: alignment,
        discrepancy,
        discrepancyMeaning:
          "Heuristic: energetic raw RGB with a flat displayed viewport; camera and palette can also explain it.",
        upstreamNonfinite: "unavailable",
      },
      actions: {
        forceProbe: { ...this._debugProbeAction },
        testSpore: { ...this._debugSporeAction },
      },
      revision: JSON.stringify([
        probe?.timestamp,
        probe?.generation,
        this._vitalityWatchdog.assessment,
        this._vitalityWatchdog.recoveryRevision,
        this._audioResponse.revision,
        recovery.activeSpores,
        geometry,
        settings,
        this._rawStateView,
        display?.timestamp,
        aligned,
        decision.state,
        decision.activeBlockers,
        decision.attemptsRemaining,
        probeState.error,
        this._debugProbeAction,
        this._debugSporeAction,
      ]),
    });
  }

  forceVitalityProbe(now = performance.now()) {
    if (
      !this.ready ||
      !this._runtime?.monitorVitality ||
      this._runtime.lost ||
      this._runtime.disposed ||
      this._runtime.vitalityProbeState?.unavailable
    )
      return (this._debugProbeAction = {
        status: "rejected",
        reason: "probe-unavailable",
        timestamp: now,
      });
    if (this._runtime.vitalityProbeState?.pending)
      return { ...this._debugProbeAction };
    this._debugProbeAction = {
      status: "pending",
      timestamp: now,
      generation: this._runtime.generation,
    };
    this._runtime.monitorVitality(now, this._vitalityActiveSeconds, {
      force: true,
      pollOnly: true,
    });
    this.pollVitalityDiagnostics(now);
    return { ...this._debugProbeAction };
  }

  pollVitalityDiagnostics(now = performance.now()) {
    if (this._debugProbeAction.status !== "pending") return;
    const runtime = this._runtime;
    if (!runtime || runtime.generation !== this._debugProbeAction.generation) {
      this._debugProbeAction = {
        status: "rejected",
        reason: "generation-changed",
        timestamp: now,
      };
      return;
    }
    runtime.monitorVitality(now, this._vitalityActiveSeconds, {
      pollOnly: true,
    });
    const sample = runtime.vitalityForcedProbe;
    const state = runtime.vitalityProbeState || {};
    if (runtime.lost || runtime.disposed || state.unavailable)
      this._debugProbeAction = {
        status: "rejected",
        reason: "probe-unavailable",
        timestamp: now,
      };
    else if (
      sample?.forced &&
      sample.timestamp >= this._debugProbeAction.timestamp
    )
      this._debugProbeAction = {
        status: "complete",
        timestamp: sample.timestamp,
        requestId: sample.requestId,
      };
    else if (now - this._debugProbeAction.timestamp > 5000)
      this._debugProbeAction = {
        status: "rejected",
        reason: "probe-timeout",
        timestamp: now,
      };
  }

  testRecoverySpore(now = performance.now()) {
    const diagnostics = this.getVitalityDiagnostics(now);
    // Explicit test bypasses opt-in/baseline learning only; production protection,
    // manual yield, clock and admission limits still apply.
    const reason = [
      "probe-unavailable",
      "paused-or-stale",
      "manual-hold",
      "cooldown",
      "recovery-pending",
      "rate-cap",
      "protected-region",
      "no-eligible-seed",
    ].find((name) => diagnostics.activeBlockers.includes(name));
    const result = reason
      ? { status: "rejected", reason }
      : this._queueRecoverySpores(
          this._runtime.vitalityDiagnosticsProbe ?? this._runtime.vitalityProbe,
          now,
          { test: true },
        );
    this._debugSporeAction = { ...result, timestamp: now };
    return { ...this._debugSporeAction };
  }

  get vitalityDiagnosis() {
    return this._vitalityWatchdog.assessment.diagnosis ?? null;
  }

  get vitalityStatus() {
    return this._vitalityWatchdog.assessment.status;
  }

  _syncRecoveryProtection() {
    const runtime = this._runtime;
    if (runtime && !runtime.disposed && !runtime.lost && !runtime.gl?.isContextLost?.()) runtime.setProtectionMask?.(this._recoveryIntent.cells);
  }

  _resetVitality() {
    this._recoveryIntent.clear();
    this._syncRecoveryProtection();
    this._vitalityActiveSeconds = 0;
    this._vitalityWatchdog.noteManualEdit(performance.now());
  }

  clearRecoveryProtection() {
    this._recoveryIntent.clear();
    this._syncRecoveryProtection();
    this._vitalityWatchdog.noteManualEdit(performance.now());
    this._audioResponse.cancel("all", "protection-cleared");
  }

  _monitorVitality(timestamp) {
    const runtime = this._runtime;
    if (!this._clockRunning || !runtime || globalThis.document?.hidden) return;
    const probe = runtime.monitorVitality?.(
      timestamp,
      this._vitalityActiveSeconds,
    );
    if (!probe) return;
    const result = this._vitalityWatchdog.observe(probe, {
      checkpoint: this._activePattern,
      size: runtime.size,
      generation: runtime.generation,
      timestamp,
      enabled: this._parameters.automaticRecovery === true,
      nativeProjectionReliable: this._nativeProjectionReliable(),
      pointerDown: this._audioResponse.pointerDown,
      protectionRevision: this._recoveryIntent.signature,
      provenance: geometryValues(this._parameters),
    });
    if (result.seedEligible && !runtime.hasRecoverySeed)
      runtime.captureRecoverySeed?.(probe);
    if (!result.recover) return;
    this._queueRecoverySpores(probe, timestamp);
  }

  _queueRecoverySpores(probe, timestamp, { test = false } = {}) {
    if (this._vitalityWatchdog.pending)
      return { status: "rejected", reason: "recovery-pending" };
    const sequence = ++this._recoveryIndex;
    const tiles = selectRecoverySeeds(
      this._eligibleRecoverySeeds(probe),
      sequence * 397,
    );
    if (!tiles.length)
      return { status: "rejected", reason: "no-eligible-seed" };
    const runtime = this._runtime;
    const attemptId = `${runtime.generation}:${sequence}`;
    let admitted = 0;
    for (const tile of tiles) {
      const x = ((tile % INTENT_SIZE) + 0.5) / INTENT_SIZE;
      const y = (Math.floor(tile / INTENT_SIZE) + 0.5) / INTENT_SIZE;
      if (
        this._audioResponse.queueRecovery(timestamp, x, y, {
          test,
          attemptId,
          generation: runtime.generation,
        })
      )
        admitted++;
    }
    if (!admitted)
      return {
        status: "rejected",
        reason: this._audioResponse.lastRejectionReason || "no-eligible-seed",
      };
    this._vitalityWatchdog.admitRecovery(
      attemptId,
      timestamp,
      {
        checkpoint: this._activePattern,
        size: runtime.size,
        generation: runtime.generation,
        protectionRevision: this._recoveryIntent.signature,
        diagnosis: this._vitalityWatchdog.assessment.diagnosis,
        test,
      },
      probe,
    );
    return { status: "admitted", count: admitted, attemptId };
  }

  _resetAudioEffects() {
    this._echoHoldDecay = 0.0;
    this._echoHoldRemaining = 0.0;
    this._echoDriftBoost = 0.0;
    this._echoChromaBoost = 0.0;
    this._zoomPulse = 0.0;
    this._lastEchoTime = null;
    this._lastAudioFrameTime = null;
    this._lastAudioBeat = null;
  }

  cancelAudio({all = false, reason = "cancelled"} = {}) {
    this._audioResponse.cancel(all ? "all" : "audio", reason);
    if (all)
      this._vitalityWatchdog.finishRecovery(
        "cancelled",
        reason,
        performance.now(),
      );
    this._resetAudioEffects();
    this._activeRipples =
      this._activeRipples?.filter((r) => !r.automatic) || [];
  }

  _cancelAutomaticRecovery() {
    this._audioResponse.cancel("recovery", "recovery-off");
    if (this._vitalityWatchdog.pending && !this._vitalityWatchdog.pending.test)
      this._vitalityWatchdog.finishRecovery(
        "cancelled",
        "recovery-off",
        performance.now(),
      );
  }

  notePointerInteraction(down, timestamp = performance.now()) {
    this._audioResponse.interact(down, timestamp);
    this._vitalityWatchdog.noteManualEdit(timestamp);
  }

  getAudioEffectDiagnostics() {
    const activeAutoRipples =
      this._activeRipples?.filter((r) => r.automatic).length || 0;
    return {
      preset: this._lastAudioPreset,
      echoHoldDecay: this._echoHoldDecay,
      echoHoldRemainingMs: Math.max(0, this._echoHoldRemaining * 1000),
      echoDriftBoost: this._echoDriftBoost,
      echoChromaBoost: this._echoChromaBoost,
      zoomPulse: this._zoomPulse,
      activeAutoRipples,
      recentEffects: this._audioEffectEvents.map((event) => ({ ...event })),
    };
  }

  onAudioFrame(levels, timestamp, parameters, enabled = true, lastBeat = null) {
    if (!this.ready || !this._clockRunning) {
      this.cancelAudio({ all: true, reason: "context-inactive" });
      return;
    }
    if (!enabled) {
      this.cancelAudio();
      return;
    }
    const now = Number.isFinite(Number(timestamp))
      ? Number(timestamp)
      : performance.now();
    const dt =
      this._lastAudioFrameTime === null
        ? 0
        : Math.max(0, Math.min(0.1, (now - this._lastAudioFrameTime) / 1000));
    this._lastAudioFrameTime = now;

    if (this._echoHoldRemaining > 0) {
      this._echoHoldRemaining = Math.max(0, this._echoHoldRemaining - dt);
    } else if (this._echoHoldDecay > 0) {
      this._echoHoldDecay *= Math.exp(-dt / 0.12);
      if (this._echoHoldDecay < 0.005) this._echoHoldDecay = 0;
    }
    if (this._echoDriftBoost > 0) {
      this._echoDriftBoost *= Math.exp(-dt / 0.16);
      if (this._echoDriftBoost < 0.002) this._echoDriftBoost = 0;
    }
    if (this._echoChromaBoost > 0) {
      this._echoChromaBoost *= Math.exp(-dt / 0.14);
      if (this._echoChromaBoost < 0.002) this._echoChromaBoost = 0;
    }
    if (this._zoomPulse > 0) {
      this._zoomPulse *= Math.exp(-dt / 0.11);
      if (this._zoomPulse < 0.001) this._zoomPulse = 0;
    }

    const resolvedParams =
      typeof parameters === "function" ? parameters() : parameters;
    const presetId =
      resolvedParams?.audioPreset ?? this._parameters?.audioPreset ?? "off";
    const generation = Number.isFinite(Number(levels?.generation))
      ? Number(levels.generation)
      : 0;
    const beatId = Number.isFinite(Number(levels?.beatId))
      ? Number(levels.beatId)
      : null;

    if (presetId !== this._lastAudioPreset) {
      this._resetAudioEffects();
      this._activeRipples =
        this._activeRipples?.filter((r) => !r.automatic) || [];
      this._lastAudioPreset = presetId;
      this._lastAudioFrameTime = now;
      this._lastAudioBeat = beatId === null ? null : { generation, beatId };
    }

    const profile = getAudioPresetProfile(presetId);
    if (!profile) {
      if (beatId !== null) this._lastAudioBeat = { generation, beatId };
      return;
    }

    if (
      !levels?.hasSignal ||
      beatId === null ||
      !this._lastAudioBeat ||
      this._lastAudioBeat.generation !== generation
    ) {
      if (beatId !== null) this._lastAudioBeat = { generation, beatId };
      return;
    }

    const clamp01 = (value) =>
      Math.max(0, Math.min(1, Number.isFinite(Number(value)) ? Number(value) : 0));

    if (beatId > this._lastAudioBeat.beatId) {
      this._lastAudioBeat = { generation, beatId };
      const onset = Number(levels.onsetTimestamp);
      const fresh =
        Number.isFinite(onset) && now - onset <= 250 && now - onset >= -50;
      if (fresh && profile.kick) {
        const rawStrength =
          lastBeat?.beatId === beatId && Number.isFinite(Number(lastBeat.strength))
            ? Number(lastBeat.strength)
            : Math.max(Number(levels.beatStrength) || 0, Number(levels.kick) || 0);
        const strength = clamp01(rawStrength) || 0.7;
        const kick = profile.kick;
        let rippleAccepted = false;
        if (kick.ripple) {
          const size = this.simulationSize;
          const cx = (0.5 + 0.5 * (Number(resolvedParams?.geometryCenterX ?? this._parameters?.geometryCenterX) || 0)) * size;
          const cy = (0.5 + 0.5 * (Number(resolvedParams?.geometryCenterY ?? this._parameters?.geometryCenterY) || 0)) * size;
          rippleAccepted = this.triggerRipple(
            cx,
            cy,
            size * kick.ripple.radius,
            kick.ripple.amplitude * (0.65 + 0.35 * strength),
            { automatic: true, duration: kick.ripple.duration },
          );
        }
        if (kick.echoHoldDecay) {
          this._echoHoldDecay = Math.max(this._echoHoldDecay, kick.echoHoldDecay);
          this._echoHoldRemaining = Math.max(
            this._echoHoldRemaining,
            kick.echoHoldSeconds * (0.65 + 0.35 * strength),
          );
        }
        if (kick.driftBoost) {
          this._echoDriftBoost = Math.max(
            this._echoDriftBoost,
            kick.driftBoost * (0.6 + 0.4 * strength),
          );
        }
        if (kick.chromaBoost) {
          this._echoChromaBoost = Math.max(
            this._echoChromaBoost,
            kick.chromaBoost * (0.6 + 0.4 * strength),
          );
        }
        if (kick.zoomPulse) {
          this._zoomPulse = Math.max(
            this._zoomPulse,
            kick.zoomPulse * (0.5 + 0.5 * strength),
          );
        }
        this._audioEffectEvents.push({
          beatId,
          timestamp: now,
          preset: presetId,
          strength,
          rippleAccepted,
          echoHoldDecay: this._echoHoldDecay,
        });
        if (this._audioEffectEvents.length > 12) this._audioEffectEvents.shift();
      }
    }

    for (const band of ["low", "mid", "high"]) {
      const cfg = profile[band];
      if (!cfg) continue;
      const level = clamp01(levels[band]);
      if (level <= 0.01) continue;
      if (cfg.zoomPulse) {
        this._zoomPulse = Math.max(this._zoomPulse, cfg.zoomPulse * level);
      }
      if (cfg.driftBoost) {
        this._echoDriftBoost = Math.max(
          this._echoDriftBoost,
          cfg.driftBoost * level,
        );
      }
      if (cfg.chromaBoost) {
        this._echoChromaBoost = Math.max(
          this._echoChromaBoost,
          cfg.chromaBoost * level,
        );
      }
      if (cfg.echoFloorDecay && level > 0.12) {
        this._echoHoldDecay = Math.max(this._echoHoldDecay, cfg.echoFloorDecay);
        this._echoHoldRemaining = Math.max(
          this._echoHoldRemaining,
          cfg.echoHoldSeconds ?? 0.2,
        );
      }
    }
  }

  triggerRipple(
    x,
    y,
    customRadius = null,
    maxAmplitude = null,
    { automatic = false, duration = 0.55 } = {},
  ) {
    if (!this.ready) return false;
    const size = this.simulationSize;
    const coordinate = (value) =>
      Math.max(
        0,
        Math.min(
          size - 1,
          Math.round(
            Number.isFinite(Number(value)) && value !== null
              ? Number(value)
              : size / 2,
          ),
        ),
      );
    const radius =
      customRadius !== null && Number.isFinite(Number(customRadius))
        ? Math.max(0, Math.min(size / Math.sqrt(2), Number(customRadius)))
        : size / Math.sqrt(2);
    const amplitude =
      maxAmplitude !== null && Number.isFinite(Number(maxAmplitude))
        ? Math.max(0, Math.min(1.5, Number(maxAmplitude)))
        : Math.min(1.5, Math.max(0.8, radius * 0.015));
    this._activeRipples = this._activeRipples || [];
    // Automatic events never evict a manual ripple.
    if (this._activeRipples.length >= 4) {
      const audioIndex = this._activeRipples.findIndex((r) => r.automatic);
      if (automatic && audioIndex < 0) return false;
      this._activeRipples.splice(audioIndex >= 0 ? audioIndex : 0, 1);
    }
    const safeDuration = Number.isFinite(Number(duration))
      ? Math.max(0.15, Math.min(2.0, Number(duration)))
      : 0.55;
    this._activeRipples.push({
      x: coordinate(x),
      y: coordinate(y),
      radius,
      amplitude,
      automatic,
      startTime: performance.now(),
      duration: safeDuration,
    });
    return true;
  }

  renderSnapshot(canvas, options = {}) {
    this.cancelAudio({all: true, reason: "snapshot-export"});
    this._vitalityWatchdog.suspend();
    if (!this.ready)
      throw new Error(
        this.lastError || "Wait for Neural Growth to initialize.",
      );
    const manualPhaseRad =
      ((Number(this._parameters.palettePhase || 0) % 360) * Math.PI) / 180;
    const effectivePhaseRad =
      (manualPhaseRad + (this._palettePhaseAccumulator || 0)) % (Math.PI * 2);

    this._runRuntime(() =>
      this._runtime.draw(canvas, {
        rawStateView: false,
        palette: options.palette ?? this._parameters.palette,
        palettePhase:
          options.palettePhase !== undefined
            ? options.palettePhase
            : effectivePhaseRad,
        zoom: options.zoom ?? this.effectiveZoom,
        pan: options.pan ?? this.effectivePan,
        preserveEchoHistory: true,
        displayFilter: options.displayFilter ?? this._parameters.displayFilter,
        showBarrier: options.showBarrier ?? false,
        ripples: options.ripples ?? [],
        channelView: options.channelView ?? this._parameters.channelView,
        echoDecay: options.echoDecay ?? this._parameters.echoDecay,
        echoDrift: options.echoDrift ?? this._parameters.echoDrift,
        echoMode: options.echoMode ?? this._parameters.echoMode,
        echoStyle: options.echoStyle ?? this._parameters.echoStyle,
      }),
    );
  }

  dispose() {
    this.endRewind();
    this.cancel();
    this._disposed = true;
    this._runtime?.dispose();
    this._runtime = null;
    if (this._guidePhoto) this._guidePhoto.width = this._guidePhoto.height = 1;
    this._guidePhoto = null;
    this._guidePhotoInfo = null;
    this._checkpoints.clear();
    this._customPatterns.clear();
  }
}
