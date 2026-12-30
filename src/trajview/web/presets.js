// Visual presets (vmd.rc default and CPK), color tables, and species ordering.

const NUMERIC_FALLBACK_PALETTE = [
  "#ff922b", // 7 orange
  "#fcc419", // 8 amber
  "#94d82d", // 9 lime-green
  "#20c997", // 10 teal
  "#4dabf7", // 11 sky
  "#748ffc", // 12 indigo
  "#da77f2", // 13 violet
  "#ff8787", // 14 coral
  "#e9ecef", // 15 silver
  "#fab005", // 16 gold
];

const CPK_COLORS = {
  H: "#f1f3f5",
  HE: "#d9ffff",
  LI: "#cc80ff",
  BE: "#c2ff00",
  B: "#ffb5b5",
  C: "#868e96",
  N: "#3050f8",
  O: "#ff0d0d",
  F: "#90e050",
  NA: "#ab5cf2",
  MG: "#8aff00",
  AL: "#bfa6a6",
  SI: "#f0c8a0",
  P: "#ff8000",
  S: "#ffff30",
  CL: "#1ff01f",
  AR: "#80d1e3",
  K: "#8f40d4",
  CA: "#3dff00",
  TI: "#bfc2c7",
  FE: "#e06633",
  CO: "#f090a0",
  NI: "#50d050",
  CU: "#c88033",
  ZN: "#7d80b0",
  BR: "#a62929",
  I: "#940094",
};

const CPK_RADII_SCALE = {
  H: 0.72,
  C: 1.0,
  N: 0.96,
  O: 0.94,
  F: 0.9,
  P: 1.15,
  S: 1.15,
  CL: 1.1,
  SI: 1.2,
  NA: 1.25,
  K: 1.35,
  FE: 1.2,
  CU: 1.15,
  ZN: 1.15,
};

const VMDRC_COLORS = {
  "1": "#f5d000", // yellow
  "2": "#e03131", // red
  "3": "#228be6", // blue
  "4": "#f1f3f5", // white
  "5": "#2f9e44", // green
  "6": "#15aabf", // cyan
  B: "#f783ac",   // pink
  F: "#82c91e",   // lime
  M: "#9775fa",   // purple
  C: "#868e96",   // gray
};

export const PRESETS = {
  vmdrc: {
    id: "vmdrc",
    label: "vmd.rc",
    vdwRadius: 0.3,
    bondCutoff: 1.8,
    bondRadius: 0.1,
    showVdw: true,
    showBonds: true,
    colors: VMDRC_COLORS,
  },
  cpk: {
    id: "cpk",
    label: "CPK",
    vdwRadius: 0.42,
    bondCutoff: 1.8,
    bondRadius: 0.11,
    showVdw: true,
    showBonds: true,
    colors: CPK_COLORS,
  },
};

export function hexToRgb01(hex) {
  const clean = hex.startsWith("#") ? hex.slice(1) : hex;
  if (clean.length !== 6) {
    return [0.7, 0.75, 0.8];
  }
  const n = parseInt(clean, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function getPresetColor(presetId, species) {
  const preset = PRESETS[presetId] || PRESETS.vmdrc;
  const key = String(species).trim();
  const upper = key.toUpperCase();

  if (Object.prototype.hasOwnProperty.call(preset.colors, key)) {
    return preset.colors[key];
  }
  if (Object.prototype.hasOwnProperty.call(preset.colors, upper)) {
    return preset.colors[upper];
  }

  // Common chemical element fallback (CPK)
  if (Object.prototype.hasOwnProperty.call(CPK_COLORS, upper)) {
    return CPK_COLORS[upper];
  }

  // Numeric LAMMPS types 7, 8, ... get deterministic distinct colors
  if (/^\d+$/.test(key)) {
    const num = parseInt(key, 10);
    const idx = Math.max(0, num - 7) % NUMERIC_FALLBACK_PALETTE.length;
    return NUMERIC_FALLBACK_PALETTE[idx];
  }

  return NUMERIC_FALLBACK_PALETTE[hashString(key) % NUMERIC_FALLBACK_PALETTE.length];
}

export function getDefaultRadiusScale(presetId, species) {
  if (presetId === "cpk") {
    const upper = String(species).trim().toUpperCase();
    return CPK_RADII_SCALE[upper] ?? 1.0;
  }
  return 1.0;
}

/**
 * Sort numeric labels numerically (1, 2, 3, ..., 10) before alphabetic labels.
 * @param {Iterable<string>} labels
 * @returns {string[]}
 */
export function naturalSortSpecies(labels) {
  return Array.from(new Set(labels)).sort((a, b) => {
    const sa = String(a).trim();
    const sb = String(b).trim();
    const aNum = /^\d+$/.test(sa);
    const bNum = /^\d+$/.test(sb);
    if (aNum && bNum) {
      return parseInt(sa, 10) - parseInt(sb, 10);
    }
    if (aNum !== bNum) {
      return aNum ? -1 : 1;
    }
    return sa.localeCompare(sb, undefined, { numeric: true, sensitivity: "base" });
  });
}

export function createSpeciesConfigMap(speciesList, presetId = "vmdrc") {
  const map = new Map();
  for (const label of naturalSortSpecies(speciesList)) {
    const color = getPresetColor(presetId, label);
    map.set(label, {
      color,
      rgb: hexToRgb01(color),
      radiusScale: getDefaultRadiusScale(presetId, label),
      visible: true,
    });
  }
  return map;
}

export function applyPresetToSpeciesConfig(map, speciesList, presetId) {
  for (const label of naturalSortSpecies(speciesList)) {
    const prev = map.get(label);
    const color = getPresetColor(presetId, label);
    map.set(label, {
      color,
      rgb: hexToRgb01(color),
      radiusScale: getDefaultRadiusScale(presetId, label),
      visible: prev ? prev.visible : true,
    });
  }
  return map;
}

export function ensureSpeciesInConfig(map, speciesList, presetId) {
  let added = false;
  for (const label of speciesList) {
    if (!map.has(label)) {
      const color = getPresetColor(presetId, label);
      map.set(label, {
        color,
        rgb: hexToRgb01(color),
        radiusScale: getDefaultRadiusScale(presetId, label),
        visible: true,
      });
      added = true;
    }
  }
  return added;
}
