// Turns sprites, boxes and words into voxels. A voxel is ten floats, in the order the simulation shader reads them:
// x y z · size · r g b · birth (scene progress at which it appears, −1 = always) · group (see GROUP) · seed
export const STRIDE = 10;

/** Voxels of a group move together; the simulation shader gives each number its behaviour. */
export const GROUP = { none: 0, door: 1, queue: 2, finishes: 4, hops: 5 };

const FONT = '"Geist Variable","PingFang SC","Noto Sans SC","Microsoft YaHei",sans-serif';

/** `density` is how many voxels make one unit of length: 1 on phones, 2 on desktops. */
export function createModel(density) {
  const voxels = [];
  const put = (x, y, z, color, { birth = -1, group = GROUP.none, scale = 1 } = {}) =>
    voxels.push(x, y, z, (scale * 0.95) / density, ...color, birth, group, 0);

  /** Emits only the voxels of a w×h×d solid that touch the outside. `colorAt` returns a colour, or 0 for empty. */
  function shell(w, h, d, colorAt, emit) {
    const [W, H, D] = [w * density, h * density, d * density];
    const unit = (v) => Math.floor(v / density);
    const center = (v) => (v + 0.5) / density - 0.5;
    const at = (x, y, z) =>
      x < 0 || y < 0 || z < 0 || x >= W || y >= H || z >= D ? 0 : colorAt(unit(x), unit(y), unit(z));
    for (let x = 0; x < W; x++)
      for (let y = 0; y < H; y++)
        for (let z = 0; z < D; z++) {
          const color = at(x, y, z);
          if (!color) continue;
          const hidden = at(x - 1, y, z) && at(x + 1, y, z) && at(x, y - 1, z) && at(x, y + 1, z) && at(x, y, z - 1) && at(x, y, z + 1);
          if (!hidden) emit(center(x), center(y), center(z), color);
        }
  }

  return {
    voxels,
    shell: (x0, y0, z0, w, h, d, colorAt) => shell(w, h, d, colorAt, (x, y, z, c) => put(x0 + x, y0 + y, z0 + z, c)),

    /** A box with its corner at x0, y0, z0. `birthAt(x)` makes it grow from left to right. */
    box(x0, y0, z0, w, h, d, color, { birthAt, group } = {}) {
      shell(w, h, d, () => color, (x, y, z) =>
        put(x0 + x + 0.5, y0 + y + 0.5, z0 + z + 0.5, color, { birth: birthAt?.(x), group }));
    },

    /** Pixel art standing at cx, y0, cz: `pixel` units per pixel, `depth` thick. The face plate F is recessed. */
    sprite(art, cx, y0, cz, pixel, depth, colors, { scale = 1, birth, group } = {}) {
      const [w, h] = [art[0].length * pixel, art.length * pixel];
      const colorAt = (x, y, z) => {
        const slot = art[art.length - 1 - Math.floor(y / pixel)][Math.floor(x / pixel)];
        return slot === 'F' && (z > depth - 3 || z < 2) ? 0 : colors[slot];
      };
      shell(w, h, depth, colorAt, (x, y, z, color) =>
        put(cx + (x - w / 2 + 0.5) * scale, y0 + (y + 0.5) * scale, cz + (z - depth / 2 + 0.5) * scale, color, { birth, group, scale }));
    },

    /**
     * A word in the page's own font, drawn on a 2D canvas and read back pixel by pixel. `y0` is the baseline;
     * `maxWidth` shrinks it to fit.
     */
    word(text, x0, y0, z0, height, depth, color, { centered, accent, maxWidth = Infinity, birth, group } = {}) {
      const perUnit = density === 2 ? 2 : 1.5;
      let px = Math.round(height * perUnit);
      const canvas = document.createElement('canvas');
      const context = canvas.getContext('2d', { willReadFrequently: true });
      const fontAt = (size) => `600 ${size}px ${FONT}`;
      context.font = fontAt(px);
      px = Math.round(px * Math.min(1, (maxWidth * perUnit) / context.measureText(text).width));
      const font = fontAt(px);
      context.font = font;
      let width = 0;
      const glyphs = [...text].map((glyph) => {
        const x = width;
        width += context.measureText(glyph).width - px * 0.035;
        return { glyph, x };
      });
      canvas.width = Math.ceil(width + px * 0.2);
      canvas.height = Math.ceil(px * 1.3);
      context.font = font;
      for (const { glyph, x } of glyphs) context.fillText(glyph, x, px);

      const { data, width: W, height: H } = context.getImageData(0, 0, canvas.width, canvas.height);
      const filled = (x, y) => x >= 0 && y >= 0 && x < W && y < H && data[(y * W + x) * 4 + 3] > 118;
      const layers = Math.max(2, Math.round(depth * perUnit));
      const left = x0 - (centered ? width / perUnit / 2 : 0);
      const accentFrom = accent ? glyphs.at(-1).x : Infinity;
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) {
          if (!filled(x, y)) continue;
          const edge = !filled(x - 1, y) || !filled(x + 1, y) || !filled(x, y - 1) || !filled(x, y + 1);
          for (let z = edge ? 0 : layers - 1; z < layers; z++)
            put(left + (x + 0.5) / perUnit, y0 + (px - y + 0.5) / perUnit, z0 + (z + 0.5) / perUnit, x >= accentFrom ? accent : color, {
              birth,
              group,
              scale: density / perUnit,
            });
        }
    },
  };
}
