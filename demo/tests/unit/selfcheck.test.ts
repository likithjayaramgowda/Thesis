import { describe, expect, it } from 'vitest';
import { detectorScores, disagreement } from '../../src/worker/selfcheck';

class FakeTensor { constructor(_type: string, public data: Float32Array) {} }
const session = (value: (call: number) => number) => {
  let call = 0;
  return {
    inputNames: ['x'], outputNames: ['y'],
    run: async () => { const v = value(call++); return { y: { getData: async () => Float32Array.of(v), dispose() {} } }; },
  } as any;
};
const check = (tested: (call: number) => number) =>
  disagreement(FakeTensor as any, session(tested), session(() => 0.5), 4, (out) => out as Float32Array);

describe('WebGPU self-check', () => {
  it('passes equal outputs', async () => expect(await check(() => 0.5)).toBe(0));
  it('catches an error that appears only on a later run', async () => expect(await check((n) => (n === 4 ? 0.9 : 0.5))).toBeCloseTo(0.4));
  it('treats NaN as a failure', async () => expect(await check(() => NaN)).toBe(Infinity));
  it('compares only the class rows of the detector', () => {
    expect(Array.from(detectorScores(1)(Float32Array.of(9, 9, 9, 9, 0.5)))).toEqual([0.5]);
  });
});
