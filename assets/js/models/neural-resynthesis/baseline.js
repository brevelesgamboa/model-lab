export const BASELINE_DEFAULTS = Object.freeze({
  passes: 4,
  modelResolution: 50,
  originalRescue: 25,
  priorPreset: "balanced",
  regionMode: "full-frame",
  cropX: 50,
  cropY: 50,
  inspectionView: "output",
  wipePosition: 50,
  hudOverlay: "off",
  viewportFps: 30,
});
export const clampNumber = (v, min, max, fallback = min) =>
  Number.isFinite(Number(v))
    ? Math.min(max, Math.max(min, Number(v)))
    : fallback;
export function normalizeBaselineParameters(p = {}) {
  const pick = (key, options) =>
    options.includes(p[key]) ? p[key] : BASELINE_DEFAULTS[key];
  return {
    passes: Math.round(clampNumber(p.passes, 1, 8, 4)),
    modelResolution: clampNumber(p.modelResolution, 25, 100, 50),
    originalRescue: clampNumber(p.originalRescue, 0, 100, 25),
    priorPreset: pick("priorPreset", [
      "balanced",
      "structure",
      "soft",
      "warm",
      "cool",
    ]),
    regionMode: pick("regionMode", ["full-frame", "focused-crop"]),
    cropX: clampNumber(p.cropX, 0, 100, 50),
    cropY: clampNumber(p.cropY, 0, 100, 50),
    inspectionView: pick("inspectionView", [
      "output",
      "wipe",
      "filmstrip",
      "delta",
      "conditioning",
    ]),
    wipePosition: clampNumber(p.wipePosition, 0, 100, 50),
    hudOverlay: pick("hudOverlay", ["off", "pre-pass", "post-pass"]),
    viewportFps: clampNumber(p.viewportFps, 0, 60, 30),
  };
}
export function resolveRenderSize(width, height, percent, maximum = 1024) {
  const scale = Math.min(
    clampNumber(percent, 25, 100, 50) / 100,
    maximum / Math.max(width, height),
  );
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}
export function resolveRegion(width, height, mode, x = 50, y = 50) {
  if (mode !== "focused-crop") return { x: 0, y: 0, width, height };
  const w = Math.max(1, Math.round(width * 0.6)),
    h = Math.max(1, Math.round(height * 0.6));
  return {
    x: Math.round(((width - w) * clampNumber(x, 0, 100, 50)) / 100),
    y: Math.round(((height - h) * clampNumber(y, 0, 100, 50)) / 100),
    width: w,
    height: h,
  };
}
export function createCanvas(width = 1, height = 1) {
  const canvas = globalThis.document?.createElement
    ? document.createElement("canvas")
    : new OffscreenCanvas(width, height);
  canvas.width = width;
  canvas.height = height;
  return canvas;
}
export function releaseCanvas(canvas) {
  if (canvas) {
    canvas.width = 1;
    canvas.height = 1;
  }
}
// Pre-pass is baked into the processing input; post-pass is display-only.
export function drawStudyHud(
  context,
  width,
  height,
  {
    pass = 0,
    total = 4,
    placement = "POST-PASS",
    state = "",
    backendLabel = "SHADER BASELINE",
    imageWidth = width,
    imageHeight = height,
  } = {},
) {
  const scale = Math.max(0.55, Math.min(1.5, width / 512));
  context.save();
  context.scale(scale, scale);
  context.fillStyle = "rgba(7,12,18,.86)";
  context.fillRect(9, 9, Math.min(width / scale - 18, 278), 53);
  context.fillStyle = "#d7f8ec";
  context.font = "11px monospace";
  context.textAlign = "left";
  context.fillText(`${backendLabel} · ${placement}`, 17, 27);
  context.fillText(
    `PASS ${pass}/${total} · ${imageWidth} × ${imageHeight}`,
    17,
    43,
  );
  if (state) context.fillText(state, 17, 57);
  context.restore();
}
const VERTEX = `#version 300 es
precision highp float;
out vec2 uv;
void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));uv=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;
const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D image;
uniform sampler2D original;
uniform vec2 texel;
uniform float rescue;
uniform float strength;
uniform int prior;
uniform int mode;
in vec2 uv;
out vec4 color;
vec3 px(vec2 d){return texture(image,uv+d*texel).rgb;}
float lum(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
vec3 blur(float r){return (4.*px(vec2(0))+px(vec2(r,0))+px(vec2(-r,0))+px(vec2(0,r))+px(vec2(0,-r)))/8.;}
float edge(){float tl=lum(px(vec2(-1,1))),tc=lum(px(vec2(0,1))),tr=lum(px(vec2(1,1)));
float ml=lum(px(vec2(-1,0))),mr=lum(px(vec2(1,0)));
float bl=lum(px(vec2(-1,-1))),bc=lum(px(vec2(0,-1))),br=lum(px(vec2(1,-1)));
return clamp(length(vec2(-tl-2.*ml-bl+tr+2.*mr+br,tl+2.*tc+tr-bl-2.*bc-br))*.6,0.,1.);}
void main(){vec3 c=px(vec2(0)),o=texture(original,uv).rgb;
if(mode==1){color=vec4(vec3(edge()),1);return;}
if(mode==2){color=vec4(c,1);return;}
if(mode==3){color=vec4(clamp(abs(c-o)*4.,0.,1.),1);return;}
vec3 fine=c-blur(1.),broad=blur(1.)-blur(4.);
float detail=prior==1?.9:(prior==2?-.18:.42);
vec3 v=c+fine*detail*strength+broad*.32*strength;
float l=lum(v);v=vec3(l)+(v-vec3(l))*(prior==2?.98:1.025);
v=(v-.5)*mix(1.,prior==2?.96:1.035,strength)+.5;
v+=fine*edge()*.15*strength;
if(prior==3)v*=mix(vec3(1),vec3(1.035,1,.965),strength);
if(prior==4)v*=mix(vec3(1),vec3(.97,1,1.035),strength);
color=vec4(mix(clamp(v,0.,1.),o,rescue),1);}`;
function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const reason = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader Baseline compilation failed: ${reason}`);
  }
  return shader;
}
export class ShaderBaselineEngine {
  constructor({ canvasFactory = createCanvas } = {}) {
    this.canvasFactory = canvasFactory;
    this.textures = [];
    this.targets = [];
  }
  initialize(source, { width, height, region }) {
    this.reference = this.canvasFactory(width, height);
    this.reference
      .getContext("2d")
      .drawImage(
        source,
        region.x,
        region.y,
        region.width,
        region.height,
        0,
        0,
        width,
        height,
      );
    this.canvas = this.canvasFactory(width, height);
    const gl = (this.gl = this.canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
    }));
    if (!gl)
      throw new Error("Shader Baseline requires WebGL2 graphics acceleration.");
    let vertex, fragment;
    try {
      vertex = compile(gl, gl.VERTEX_SHADER, VERTEX);
      fragment = compile(gl, gl.FRAGMENT_SHADER, FRAGMENT);
      this.program = gl.createProgram();
      gl.attachShader(this.program, vertex);
      gl.attachShader(this.program, fragment);
      gl.linkProgram(this.program);
      if (!gl.getProgramParameter(this.program, gl.LINK_STATUS))
        throw new Error(gl.getProgramInfoLog(this.program));
    } finally {
      if (vertex) gl.deleteShader(vertex);
      if (fragment) gl.deleteShader(fragment);
    }
    this.uniforms = Object.fromEntries(
      ["image", "original", "texel", "rescue", "strength", "prior", "mode"].map(
        (n) => [n, gl.getUniformLocation(this.program, n)],
      ),
    );
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.useProgram(this.program);
    gl.uniform1i(this.uniforms.image, 0);
    gl.uniform1i(this.uniforms.original, 1);
    gl.uniform2f(this.uniforms.texel, 1 / width, 1 / height);
    gl.viewport(0, 0, width, height);
    this.originalTexture = this.texture(this.reference);
    this.currentTexture = this.originalTexture;
    this.overlayTexture = this.texture();
    for (let i = 0; i < 2; i++) {
      const texture = this.texture(),
        framebuffer = gl.createFramebuffer();
      this.targets.push({ texture, framebuffer });
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        texture,
        0,
      );
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
        throw new Error("Shader framebuffer allocation failed.");
    }
    this.draw(this.originalTexture, null, 1);
    this.conditioning = this.capture();
  }
  texture(source) {
    const gl = this.gl,
      texture = gl.createTexture();
    this.textures.push(texture);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T])
      gl.texParameteri(gl.TEXTURE_2D, axis, gl.CLAMP_TO_EDGE);
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_2D, filter, gl.LINEAR);
    if (source) this.upload(texture, source);
    else
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        this.canvas.width,
        this.canvas.height,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        null,
      );
    return texture;
  }
  upload(texture, source) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  }
  draw(texture, framebuffer, mode, p = {}, pass = 1) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.originalTexture);
    gl.uniform1i(this.uniforms.mode, mode);
    gl.uniform1f(this.uniforms.strength, 0.7 / Math.sqrt(pass));
    gl.uniform1f(this.uniforms.rescue, (p.originalRescue ?? 25) / 100);
    gl.uniform1i(
      this.uniforms.prior,
      ["balanced", "structure", "soft", "warm", "cool"].indexOf(p.priorPreset),
    );
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  capture() {
    const canvas = this.canvasFactory(this.canvas.width, this.canvas.height);
    canvas.getContext("2d").drawImage(this.canvas, 0, 0);
    return canvas;
  }
  renderPass(p, pass) {
    let input = this.currentTexture;
    if (p.hudOverlay === "pre-pass") {
      this.draw(input, null, 2);
      const overlay = this.capture();
      drawStudyHud(overlay.getContext("2d"), overlay.width, overlay.height, {
        pass,
        total: p.passes,
        placement: "PRE-PASS",
      });
      this.gl.activeTexture(this.gl.TEXTURE0);
      this.upload(this.overlayTexture, overlay);
      releaseCanvas(overlay);
      input = this.overlayTexture;
    }
    const target = this.targets[(pass - 1) % 2];
    this.draw(input, target.framebuffer, 0, p, pass);
    this.currentTexture = target.texture;
    this.draw(this.currentTexture, null, 2);
    const frame = this.capture();
    this.draw(this.currentTexture, null, 3);
    const delta = this.capture();
    return { frame, delta };
  }
  dispose() {
    const gl = this.gl;
    if (gl) {
      for (const t of this.targets) gl.deleteFramebuffer(t.framebuffer);
      for (const t of this.textures) gl.deleteTexture(t);
      if (this.program) gl.deleteProgram(this.program);
      if (this.vao) gl.deleteVertexArray(this.vao);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    }
    releaseCanvas(this.canvas);
    this.gl = null;
    this.textures = [];
    this.targets = [];
  }
}
