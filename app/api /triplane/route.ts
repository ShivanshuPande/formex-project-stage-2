

type Coordinate3D = [number, number, number];
type FeatureVector = Float32Array;

class TriplaneVolume {
  private readonly resolution: number;
  private readonly channels: number;
  private readonly XY: Float32Array;
  private readonly XZ: Float32Array;
  private readonly YZ: Float32Array;

  constructor(resolution: number = 256, channels: number = 32) {
    this.resolution = resolution;
    this.channels = channels;
    const planeSize = resolution * resolution * channels;

    // Allocating contiguous memory blocks
    this.XY = new Float32Array(planeSize).map(() => Math.random() * 0.1);
    this.XZ = new Float32Array(planeSize).map(() => Math.random() * 0.1);
    this.YZ = new Float32Array(planeSize).map(() => Math.random() * 0.1);
  }

  
  private samplePlane(plane: Float32Array, u: number, v: number): FeatureVector {
    const { resolution, channels } = this;
    
    // Map normalized coordinates [-1, 1] to continuous grid space [0, resolution - 1]
    const u_grid = ((u + 1) / 2) * (resolution - 1);
    const v_grid = ((v + 1) / 2) * (resolution - 1);

    const u0 = Math.floor(u_grid);
    const u1 = Math.min(u0 + 1, resolution - 1);
    const v0 = Math.floor(v_grid);
    const v1 = Math.min(v0 + 1, resolution - 1);

    const wu = u_grid - u0;
    const wv = v_grid - v0;

    const out = new Float32Array(channels);
    for (let c = 0; c < channels; c++) {
      const p00 = plane[(v0 * resolution + u0) * channels + c];
      const p10 = plane[(v0 * resolution + u1) * channels + c];
      const p01 = plane[(v1 * resolution + u0) * channels + c];
      const p11 = plane[(v1 * resolution + u1) * channels + c];

      // Interpolate along U, then V
      const interp_u0 = p00 * (1 - wu) + p10 * wu;
      const interp_u1 = p01 * (1 - wu) + p11 * wu;
      out[c] = interp_u0 * (1 - wv) + interp_u1 * wv;
    }
    return out;
  }

  public queryPoint(point: Coordinate3D): FeatureVector {
    const [x, y, z] = point;
    const fXY = this.samplePlane(this.XY, x, y);
    const fXZ = this.samplePlane(this.XZ, x, z);
    const fYZ = this.samplePlane(this.YZ, y, z);

    // Feature Aggregation: Element-wise addition (simulating \oplus)
    const aggregated = new Float32Array(this.channels);
    for (let i = 0; i < this.channels; i++) {
      aggregated[i] = fXY[i] + fXZ[i] + fYZ[i];
    }
    return aggregated;
  }
}

class SDFDecoderMLP {
  private readonly weights: Float32Array[];
  private readonly biases: Float32Array[];

  constructor(inputDim: number, hiddenDim: number = 64) {
    // 2-Layer SIREN Network (Sine Activation)
    this.weights = [
      new Float32Array(inputDim * hiddenDim).map(() => Math.random() * 0.1),
      new Float32Array(hiddenDim * 1).map(() => Math.random() * 0.1)
    ];
    this.biases = [
      new Float32Array(hiddenDim).fill(0),
      new Float32Array(1).fill(0)
    ];
  }

  public forward(features: FeatureVector): number {
    const hiddenDim = this.biases[0].length;
    const hidden = new Float32Array(hiddenDim);

    // Layer 1: Linear + Sine Activation
    for (let i = 0; i < hiddenDim; i++) {
      let sum = this.biases[0][i];
      for (let j = 0; j < features.length; j++) {
        sum += features[j] * this.weights[0][i * features.length + j];
      }
      hidden[i] = Math.sin(30.0 * sum); // Omega_0 = 30 for SIREN
    }

    // Layer 2: Linear Output (Regressing distance)
    let sdfValue = this.biases[1][0];
    for (let i = 0; i < hiddenDim; i++) {
      sdfValue += hidden[i] * this.weights[1][i];
    }

    return sdfValue;
  }
}


function executeSDFPipeline() {
  const CHANNELS = 32;
  const RESOLUTION = 256;

  console.log("[GPU_SIM] Allocating Triplane buffers...");
  const triplane = new TriplaneVolume(RESOLUTION, CHANNELS);
  const mlp = new SDFDecoderMLP(CHANNELS);

  console.log(`[GPU_SIM] Triplane Space Initialized: 3x [${RESOLUTION}x${RESOLUTION}x${CHANNELS}]`);
  console.log("[PIPELINE] Evaluating Signed Distance Field at target spatial coordinates...");

  
  const testPoints: Coordinate3D[] = [
    [0.0, 0.0, 0.0],   // Origin
    [0.5, -0.2, 0.8],  // Arbitrary surface point
    [0.99, 0.99, -0.99] // Bounding box edge
  ];

  for (let i = 0; i < testPoints.length; i++) {
    const tStart = performance.now();
    const pt = testPoints[i];
    
    // 1. Orthogonal Projection & Bilinear Sampling
    const features = triplane.queryPoint(pt);
    
    // 2. SDF Regression
    const distance = mlp.forward(features);
    const tEnd = performance.now();

    console.log(`\n  Coordinate [${pt[0].toFixed(2)}, ${pt[1].toFixed(2)}, ${pt[2].toFixed(2)}]`);
    console.log(`  ├── Feature Norm: ${Math.sqrt(features.reduce((a,b) => a + b*b, 0)).toFixed(4)}`);
    console.log(`  ├── Extracted SDF : ${distance > 0 ? '+' : ''}${distance.toFixed(6)}`);
    console.log(`  └── Forward Pass : ${(tEnd - tStart).toFixed(3)} ms`);
  }
}

executeSDFPipeline();