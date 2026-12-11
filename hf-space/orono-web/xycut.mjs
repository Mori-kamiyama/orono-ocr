/**
 * Weight-free recursive XY-cut reading order for Japanese vertical-rl and horizontal-tb pages.
 */

function bboxOf(line) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of line.quad) {
    if (x < x0) x0 = x;
    if (y < y0) y0 = y;
    if (x > x1) x1 = x;
    if (y > y1) y1 = y;
  }
  return { x0, y0, x1, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
}

function findLargestGap(items, axis) {
  const sorted = [...items].sort((a, b) => (axis === "x" ? a.box.x0 - b.box.x0 : a.box.y0 - b.box.y0));
  let maxEnd = axis === "x" ? sorted[0].box.x1 : sorted[0].box.y1;
  let bestGap = 0;
  let bestCut = -1;
  for (let i = 1; i < sorted.length; i++) {
    const start = axis === "x" ? sorted[i].box.x0 : sorted[i].box.y0;
    const end = axis === "x" ? sorted[i].box.x1 : sorted[i].box.y1;
    const gap = start - maxEnd;
    if (gap > bestGap) {
      bestGap = gap;
      bestCut = i;
    }
    if (end > maxEnd) maxEnd = end;
  }
  return { gap: bestGap, cut: bestCut, sorted };
}

/**
 * Sort detected lines into natural reading order (vertical-rl or horizontal-tb).
 * @param {Array<{id:string, quad:number[][], orientation:'vertical'|'horizontal'}>} lines
 * @returns {string[]} Ordered line IDs
 */
export function sortReadingOrder(lines) {
  if (!lines.length) return [];
  const items = lines.map((line) => ({ line, box: bboxOf(line) }));
  const verticalCount = items.filter((it) => it.line.orientation === "vertical").length;
  const pageVertical = verticalCount * 2 >= items.length;

  function recurse(group) {
    if (group.length <= 1) return group;
    const gx = findLargestGap(group, "x");
    const gy = findLargestGap(group, "y");

    // On vertical Japanese pages, split horizontal tiers (上段→下段) whenever a clean
    // full-width gutter separates bands before splitting vertical columns (右→左).
    const minSpanY = Math.min(...group.map((g) => g.box.y1 - g.box.y0));
    const minSpanX = Math.min(...group.map((g) => g.box.x1 - g.box.x0));
    const preferYSplit = pageVertical
      ? gy.cut > 0 && gy.gap > 0 && (gy.gap >= 0.1 * minSpanY || gx.cut <= 0)
      : gy.cut > 0 && gy.gap > 0 && (gy.gap / Math.max(1, minSpanY) >= gx.gap / Math.max(1, minSpanX) || gx.cut <= 0);

    if (preferYSplit) {
      const top = gy.sorted.slice(0, gy.cut);
      const bottom = gy.sorted.slice(gy.cut);
      return [...recurse(top), ...recurse(bottom)];
    }
    if (gx.cut > 0 && gx.gap > 0) {
      const left = gx.sorted.slice(0, gx.cut);
      const right = gx.sorted.slice(gx.cut);
      return pageVertical
        ? [...recurse(right), ...recurse(left)]
        : [...recurse(left), ...recurse(right)];
    }
    // Fallback deterministic geometric tie-break
    return [...group].sort((a, b) =>
      pageVertical ? b.box.cx - a.box.cx || a.box.cy - b.box.cy : a.box.cy - b.box.cy || a.box.cx - b.box.cx
    );
  }

  return recurse(items).map((it) => it.line.id);
}
