import { NeuronPreviewProvider } from "../models/neural-growth/neuron-preview-provider.js";
import { NeuralResynthesisModel } from "../models/neural-resynthesis.js";
import { createGpuModels } from "../models/gpu-fields.js";
import { FractalFunctionModel } from "../models/fractal-functions.js";
import { NeuralGrowthModel } from "../models/neural-growth.js";
import { CorticalTopographyModel } from "../models/cortical-topography.js";
import { CorticalDreamDomeModel } from "../models/cortical-dream-dome.js";
import { validateModelDefinition } from "./model-contract.js";

const MODEL_ALIASES = new Map([
  ["ghost-fractal", "folded-fractal"],
  ["solid-fractal", "folded-fractal"],
  ["recursive-geometry", "folded-fractal"],
]);

export class ModelRegistry {
  constructor() {
    this.neuronPreviews = new NeuronPreviewProvider();
    const neuralGrowth = new NeuralGrowthModel();
    this.models = [
      ...createGpuModels(),
      new FractalFunctionModel(),
      new NeuralResynthesisModel(),
      neuralGrowth,
      new CorticalTopographyModel(),
      new CorticalDreamDomeModel(),
    ];
    this.models.forEach(validateModelDefinition);
  }

  getAll() {
    return [...this.models];
  }

  get(modelId) {
    const resolvedId = MODEL_ALIASES.get(modelId) || modelId;
    return this.models.find((model) => model.id === resolvedId) || null;
  }

  getDefault() {
    return (
      this.get("folded-fractal") ||
      this.models.find((model) => model.available) ||
      null
    );
  }

  rendererSummary() {
    const accelerated = this.models.filter((model) =>
      /WEBGL|WEBGPU/.test(model.backend),
    );
    return accelerated.length
      ? `GPU CAPABLE · ${accelerated.length} ROUTES`
      : "CPU / CANVAS FALLBACK";
  }

  dispose() {
    this.neuronPreviews.dispose();
    this.models.forEach((model) => model.dispose?.());
  }
}
