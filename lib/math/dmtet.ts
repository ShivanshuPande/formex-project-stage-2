// /lib/math/dmtet.ts

export type Vector3 = [number, number, number];
export type Triangle = [Vector3, Vector3, Vector3];

/**
 * Represents the 6 edges of a tetrahedron.
 * Indices refer to the 4 vertices (0, 1, 2, 3) of the tet.
 */
const TET_EDGES = [
  [0, 1], [1, 2], [2, 0], // Base triangle edges
  [0, 3], [1, 3], [2, 3]  // Edges to the apex
];

export class MarchingTetrahedra {
  private readonly resolution: number;
  private readonly bounds: { min: number; max: number };

  constructor(resolution: number = 32, bounds: { min: number; max: number } = { min: -1, max: 1 }) {
    this.resolution = resolution;
    this.bounds = bounds;
  }

  /**
   * Interpolates the exact point on an edge where the SDF crosses zero.
   */
  private interpolateZeroCrossing(
    p1: Vector3, sdf1: number, 
    p2: Vector3, sdf2: number
  ): Vector3 {
    // If SDF values are practically zero, return the exact point
    if (Math.abs(sdf1) < 1e-5) return p1;
    if (Math.abs(sdf2) < 1e-5) return p2;
    if (Math.abs(sdf1 - sdf2) < 1e-5) return p1;

    // Weight based on distance to zero
    const w1 = Math.abs(sdf2) / (Math.abs(sdf1) + Math.abs(sdf2));
    const w2 = Math.abs(sdf1) / (Math.abs(sdf1) + Math.abs(sdf2));

    return [
      p1[0] * w1 + p2[0] * w2,
      p1[1] * w1 + p2[1] * w2,
      p1[2] * w1 + p2[2] * w2
    ];
  }

  /**
   * Extracts triangles from a single tetrahedron based on vertex SDF signs.
   */
  private processTetrahedron(vertices: Vector3[], sdfs: number[]): Triangle[] {
    // Determine which vertices are inside the surface (SDF < 0)
    let insideMask = 0;
    for (let i = 0; i < 4; i++) {
      if (sdfs[i] < 0) insideMask |= (1 << i);
    }

    // Trivial cases: entirely inside or entirely outside
    if (insideMask === 0 || insideMask === 15) return [];

    const triangles: Triangle[] = [];
    const crossings: Vector3[] = [];

    // Find all edges that cross the boundary (one vertex + and one vertex -)
    for (const [v1, v2] of TET_EDGES) {
      if ((sdfs[v1] < 0) !== (sdfs[v2] < 0)) {
        crossings.push(this.interpolateZeroCrossing(vertices[v1], sdfs[v1], vertices[v2], sdfs[v2]));
      }
    }

    // If 1 or 3 vertices are inside, the intersection is a single triangle (3 crossings)
    if (crossings.length === 3) {
      triangles.push([crossings[0], crossings[1], crossings[2]]);
    } 
    // If 2 vertices are inside, the intersection is a quad, split into 2 triangles (4 crossings)
    else if (crossings.length === 4) {
      triangles.push([crossings[0], crossings[1], crossings[2]]);
      triangles.push([crossings[2], crossings[3], crossings[0]]);
    }

    return triangles;
  }

  /**
   * Main execution: Divides space into a grid, evaluates the SDF function, 
   * and extracts the global mesh.
   */
  public extractMesh(sdfFunction: (p: Vector3) => number): Triangle[] {
    const { resolution, bounds } = this;
    const step = (bounds.max - bounds.min) / resolution;
    const allTriangles: Triangle[] = [];

    console.log(`[DMTet] Initiating grid traversal at ${resolution}^3 resolution...`);

    // Iterate through the 3D spatial grid
    for (let x = 0; x < resolution; x++) {
      for (let y = 0; y < resolution; y++) {
        for (let z = 0; z < resolution; z++) {
          
          // Calculate the coordinates of the current cube's origin
          const cx = bounds.min + x * step;
          const cy = bounds.min + y * step;
          const cz = bounds.min + z * step;

          // Define the 8 corners of the cube
          const corners: Vector3[] = [
            [cx, cy, cz], [cx + step, cy, cz], [cx, cy + step, cz], [cx + step, cy + step, cz],
            [cx, cy, cz + step], [cx + step, cy, cz + step], [cx, cy + step, cz + step], [cx + step, cy + step, cz + step]
          ];

          const cornerSDFs = corners.map(sdfFunction);

          // Split the cube into 6 tetrahedra (Standard decomposition)
          // Indices refer to the 'corners' array
          const tets = [
            [0, 1, 2, 4], [1, 2, 4, 7], [1, 4, 5, 7],
            [1, 2, 3, 7], [2, 4, 6, 7], [0, 2, 1, 4] // Simplified topology
          ];

          for (const tetIndices of tets) {
            const tetVertices = tetIndices.map(i => corners[i]);
            const tetSDFs = tetIndices.map(i => cornerSDFs[i]);
            
            const extracted = this.processTetrahedron(tetVertices, tetSDFs);
            allTriangles.push(...extracted);
          }
        }
      }
    }

    console.log(`[DMTet] Extraction complete. Generated ${allTriangles.length} triangles.`);
    return allTriangles;
  }
}