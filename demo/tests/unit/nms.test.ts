import { describe, expect, it } from 'vitest';
import { decode, iou, nms, softmax, type Box } from '../../src/lib/detect';

describe('iou', () => {
  it('is 1 for identical, 0 for disjoint and 1/3 for half-shifted boxes', () => {
    expect(iou([0, 0, 10, 10], [0, 0, 10, 10])).toBeCloseTo(1, 8);
    expect(iou([0, 0, 10, 10], [20, 20, 30, 30])).toBe(0);
    expect(iou([0, 0, 10, 10], [5, 0, 15, 10])).toBeCloseTo(1 / 3, 8);
  });
});

describe('nms', () => {
  const boxes: Box[] = [[0, 0, 10, 10], [1, 0, 11, 10], [20, 20, 30, 30]];

  it('suppresses the weaker of two overlapping boxes and sorts by score', () => {
    expect(nms(boxes, [0.6, 0.9, 0.7])).toEqual([1, 2]);
  });

  it('keeps a box whose IoU equals the threshold', () => {
    const pair: Box[] = [[0, 0, 10, 10], [0, 0, 10, 5]];
    expect(nms(pair, [0.9, 0.8], iou(pair[0]!, pair[1]!))).toEqual([0, 1]);
  });

  it('keeps input order on equal scores', () => {
    expect(nms(boxes, [0.5, 0.5, 0.5])).toEqual([0, 2]);
  });

  it('handles no boxes', () => {
    expect(nms([], [])).toEqual([]);
  });

  it('filtering after NMS equals filtering before it', () => {
    let seed = 7;
    const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
    const many: Box[] = Array.from({ length: 300 }, () => {
      const x = random() * 80, y = random() * 80;
      return [x, y, x + 5 + random() * 20, y + 5 + random() * 20];
    });
    const scores = many.map(random);
    const above = many.map((_, i) => i).filter((i) => scores[i]! >= 0.5);
    const before = nms(above.map((i) => many[i]!), above.map((i) => scores[i]!)).map((i) => above[i]);
    expect(nms(many, scores).filter((i) => scores[i]! >= 0.5)).toEqual(before);
  });
});

describe('decode', () => {
  // Two anchors with the same box but different best classes, plus a weak third one.
  const rows = [
    [100, 100, 300], [100, 100, 300], [40, 40, 20], [40, 40, 20],
    [0.9, 0.1, 0.04], [0.2, 0.8, 0.01],
  ];
  const output = Float32Array.from(rows.flat());
  const box = { scale: 2, left: 10, top: 20, newW: 620, newH: 600 };

  it('applies NMS per class, drops low scores and maps back to original pixels', () => {
    const found = decode(output, ['a', 'b'], box, 310, 300);
    expect(found.map((d) => d.className)).toEqual(['a', 'b']);
    expect(found[0]!.box).toEqual([35, 30, 55, 50]);
  });

  it('clips to the image', () => {
    expect(decode(output, ['a', 'b'], box, 40, 40)[0]!.box).toEqual([35, 30, 40, 40]);
  });
});

describe('softmax', () => {
  it('sums to 1 without overflowing', () => {
    expect(softmax([1000, 1000])).toEqual([0.5, 0.5]);
  });
});
