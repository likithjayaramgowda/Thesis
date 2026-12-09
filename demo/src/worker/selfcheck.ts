// Some WebGPU drivers return wrong numbers without raising an error, so WebGPU is compared with WebAssembly
// on the same inputs before it is used.
import type { InferenceSession, Tensor } from 'onnxruntime-web';
import { softmax } from '../lib/detect';

export const TOLERANCE = 0.02;
const ROUNDS = 8;

/** A deterministic textured test image in the range of a normalised input. */
function probe(size: number, seed: number): Float32Array {
  const data = new Float32Array(3 * size * size);
  let state = seed + 1;
  for (let i = 0; i < data.length; i++) {
    state = (state * 48271) % 2147483647;
    const stripes = Math.sin(((i % size) * (seed + 1)) / 17) * Math.cos(Math.floor(i / size) / 23);
    data[i] = 0.5 + 0.3 * stripes + 0.2 * (state / 2147483647 - 0.5);
  }
  return data;
}

/**
 * Largest difference between two sessions on the probe images. `scores` turns a raw output into probabilities.
 * The probes are run several times because a faulty driver may only fail now and then.
 */
export async function disagreement(
  TensorClass: typeof Tensor, tested: InferenceSession, reference: InferenceSession, size: number,
  scores: (output: Float32Array) => ArrayLike<number>,
): Promise<number> {
  const run = async (session: InferenceSession, data: Float32Array) => {
    const input = new TensorClass('float32', data.slice(), [1, 3, size, size]);
    const output = (await session.run({ [session.inputNames[0]!]: input }))[session.outputNames[0]!]!;
    const values = scores((await output.getData()) as Float32Array);
    output.dispose();
    return values;
  };
  const probes = [probe(size, 0), probe(size, 1)];
  const expected = [];
  for (const p of probes) expected.push(await run(reference, p));
  let worst = 0;
  for (let round = 0; round < ROUNDS; round++) {
    for (const [i, p] of probes.entries()) {
      const got = await run(tested, p);
      for (let k = 0; k < got.length; k++) {
        const diff = Math.abs(got[k]! - expected[i]![k]!);
        worst = Number.isNaN(diff) ? Infinity : Math.max(worst, diff);
      }
    }
  }
  return worst;
}

export const classifierScores = (output: Float32Array) => softmax(output);
/** The class score rows of a YOLOv8 output; the first four rows are box coordinates in pixels. */
export const detectorScores = (classes: number) => (output: Float32Array) =>
  output.subarray((4 * output.length) / (4 + classes));
