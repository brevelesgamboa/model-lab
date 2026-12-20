# Neural Growth Roadmap

Development roadmap focusing on expanding Neural Growth into a high-fidelity, interactive, and audio-reactive cellular synthesis engine.

## Proposed laptop track — December 20, 2026

The handoff branch is available on the laptop. This track is a plan for future
feature work; its features have not been implemented. Use the bundled
checkpoints for small previews. JavaScript, UI, storage, import/export, and
compatibility work can be developed without training new weights. Neural
Growth previews still need WebGL2; the laptop does not need a training GPU.

### Suggested order

| Order | Feature | First deliverable | Acceptance check |
| --- | --- | --- | --- |
| 1 | Portable project files | Export and import a versioned project containing the selected checkpoint, seed, parameters, LFO/audio routes, thumbnail, and any required uploaded assets. Start with restoring the setup; describe that clearly in the UI. | Export on one browser and import into a fresh browser profile. The same controls and required assets load without training or relying on the old browser's storage. |
| 2 | Snapshot comparison | Pin a saved snapshot beside the current canvas, with a before/after slider and a single-click replacement of the reference. | The reference remains unchanged while the current model changes. Comparing snapshots creates no second live simulation and does not advance a paused field. |
| 3 | Saved Runs organization | Add editable names/notes, search, tags, and duplicate actions to Saved Runs. Reuse the existing pattern gallery rather than creating another pattern browser. | Names and tags survive reload; search and duplicate preserve the original record and its settings; deletion keeps the current confirmation behavior. |
| 4 | Laptop preview mode | Add an explicit low-power profile with a small preview, a 15/30 FPS cap, and background work paused when hidden. Keep simulation-grid changes an explicit user choice. | Navigation and screenshots preserve simulation state. The profile works with existing models at small sizes and reports measured performance without promising a dedicated GPU. |

Portable projects are the recommended starting point because they make future
moves between desktop and laptop reliable. Snapshot comparison is the next
creative feature: it helps judge palettes, geometry, photo anchors, and existing
trained patterns with little extra rendering cost.

### Implementation boundaries

- Saved Runs currently stores parameters, modulation, and a thumbnail in
  `assets/js/core/experiment-store.js`; CSV export lives in
  `assets/js/archive/archive-controller.js`. A complete, importable project
  bundle is a new feature.
- Treat setup restoration and exact simulation continuation as separate
  capabilities. Exact continuation would additionally need the grid, barriers,
  orientation, source photo, and relevant clock/history state serialized and
  restored. Label the first version accurately.
- Keep custom checkpoint validation through the existing Texture NCA contract.
  Validate imported project versions, size limits, parameters, and missing
  assets before replacing the current project.
- Use IndexedDB for larger image/checkpoint payloads instead of putting them
  into the current localStorage run list. Preserve existing saved records
  during migration.
- Keep new storage and import logic independently testable on CPU. Use browser
  smoke tests with bundled checkpoints for the visible flows.
- Gallery search/favorites, rewind and patterned brushes, photo seeding/anchors,
  the vitality HUD, Texture Trainer, and low/mid/high audio routing already
  exist. Reconcile the historical milestones below with current behavior
  before selecting another feature.

### Next-session starting point

1. Open `tools/offline-trainer/HANDOFF.md` for the restored branch and laptop
   verification notes.
2. Create a feature branch from the verified laptop baseline, keeping the
   trainer quality experiments available for the desktop.
3. Design the portable-project v1 schema and import preview first. Decide which
   assets are embedded and which are reported as missing before implementing
   the export/import controls.
4. After that feature passes its roundtrip checks, implement snapshot comparison.

Long texture-training runs, ROCm tuning, and the desktop's experimental
`/tmp/nca-tile-test/` checkpoints can wait until the desktop is available. They
are not prerequisites for this track.

## Completed Milestones

- Custom Model Library: Integrated 22 curated custom NCA models (25 Originals total, 91 patterns overall) across ambientCG, NASA, Wikimedia, and DTD sources.
- Startup and Noise Initialization: Added runtime support for Gaussian noise seeding (seedState: noise) on reset.
- Unified Pattern Gallery: Integrated gallery modal with instant search, tab filters, favorites bookmarking, recents strip, and citation info overlays.
- Provenance and Citations: Documented dataset origins and licenses in CITATIONS.md with verified SHA-256 asset checksums.
- Real-Time 3D Relief Shading: WebGL2 fragment shader surface normal shading with directional diffuse, specular gloss, and normal vector map inspection modes.
- High-Fidelity 256x256 Default Grid: Simulations default to 256x256 resolution and preserve the active grid size across pattern selections.
- Viewport Display Filtering: Configurable smooth bilinear interpolation versus crisp nearest-neighbor cell magnification.
- Light Angle and Relief Depth Modulation: Circularly wrapping directional light angle and relief depth controls wired for LFO and audio modulation.
- Phase 1 Coordinate Geometries and Vector Fields:
  - Concentric and Vortex Perception: Radial coordinate mapping producing centered mandala and eye-like concentric rings.
  - Log-Polar Spiral Perception: Conformal logarithmic spiral mapping where patterns swirl along exponential spiral rays with continuous spin.
  - Mathematical and Fractal Geometries: Integrated Apollonian Dipole and Julia Complex Dynamics ($z \leftarrow z^2 + c$) conformal vector fields.
  - Interactive Vector Pitch and Twist: Dedicated pitch control with audio and LFO modulation support for live swelling and swirling.
- Phase 2 Interactive Brush Toolkit:
  - Top Canvas Toolbar: Quick-access toolbar above the stage with Set A tools (Erase, Noise, Color, Ripple, Freeze, Unfreeze, Flow).
  - Color Infusion Brush: Direct RGB state infusion with preset pills, native color picker, and hex input.
  - Ripple Pulse Tool: Sinusoidal radial displacement wave rippling outward from pointer clicks and drags.
  - Freeze Barrier with Mask vs Draw Toggle: Inverted dashed perimeter outline for frozen barriers. Supports Mask mode (protected wall blocking growth and brushes) and Draw mode (editable canvas allowing drawing on frozen cells before unfreezing).
  - Directional Flow Grooming Brush: Dragging pointer combs local cell orientation angles along stroke velocity vectors.

## Phase 3: Audio-Visual Reactivity and Modulation

Transform Neural Growth into an expressive audio-reactive performance visualizer.

- Beat-Synced Shockwaves: Trigger non-destructive radial display ripples timed to detected audio kicks or interactive pointer drawing, with independent reach modes (Follow Brush, Whole Canvas default).
- Audio-Reactive Modulation Presets: Built-in presets (Subtle, Continuous, Dynamic) configuring speed, vector twist, relief depth, and 3D lighting routes, featuring dynamic audio activity energy scaling and instant synchronization.
- Full Custom Modulation Parity: Any preset configuration maps directly to gl-bench's parameter MOD panels, giving users full visibility and freedom to fine-tune depths, with automatic fallback to Custom mode when edited.
- Shockwave Stylization and Color: Configurable shockwave styles including chromatic aberration dispersion, luminous color glow rings matching active brush pigment, and harmonic multi-ring resonance wavefronts.
- Generative State Shockwaves (Cellular Infusion): Option for expanding shockwaves to write directly into simulation state buffers (inverting cell colors, infusing dye pigment rings, or seeding noise along the wavefront), stimulating live morphogenetic regeneration as the NCA heals and adapts to the pulse.
- Saved Run Enablement: Full experiment saving and archive restoration for Neural Growth configurations (pattern checkpoint, seed, parameters, modulation matrix, and thumbnail).

## Phase 4: Extended Visual Fidelity

Further explore high-density rendering and state introspection.

- 512x512 High-DPI Grid Option: Support higher resolution simulations for high-density desktop displays.
- Hidden Channel Inspector: False-color visualization modes displaying hidden memory channels (channels 3 to 11) to inspect electrical waves moving beneath the surface.

## Future Milestones: Shared Audio and Modulation Architecture

Shared engine enhancements benefiting all generative models across gl-bench:

- Audio Feature Extraction Rework: Multi-band frequency separation (sub-bass, mid, highs), adaptive energy normalization, and cleaner kick/transient separation in the shared rhythm controller.
- Modulation Panel UX Overhaul: Redesign parameter modulation popups with visual response curves, bidirectional bipolar depth controls, and streamlined routing.

