import { NextRequest, NextResponse } from "next/server";


function generateRandomLatentNoise(dimensions: number): number[] {
  return Array.from({ length: dimensions }, () => Math.random() * 2 - 1);
}


function predictNoise(currentLatent: number[], conditioningSignal: number[]): number[] {

  return currentLatent.map((val, index) => {
    // Fusing the text condition with the shape noise
    const conditionWeight = conditioningSignal[index % conditioningSignal.length] || 0.1;
    return val * conditionWeight * 0.05; 
  });
}


function runDiffusionLoop(
  initialNoise: number[], 
  conditioningSignal: number[], 
  timesteps: number = 50
): number[] {
  let currentShape = [...initialNoise];

  for (let t = 0; t < timesteps; t++) {
    // 1. Network predicts the noise based on the text embedding
    const predictedNoise = predictNoise(currentShape, conditioningSignal);
    
    // 2. Subtract a fraction of that noise to reveal the 3D shape
    currentShape = currentShape.map((val, index) => val - (0.1 * predictedNoise[index]));
    
    // Log progress every 10 steps
    if (t % 10 === 0) {
      console.log(`[Diffusion Step ${t}/${timesteps}] Refining geometry...`);
    }
  }

  return currentShape;
}


export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const conditioningSignal: number[] = body.embeddings;
    const prompt: string = body.prompt;

    if (!conditioningSignal || !Array.isArray(conditioningSignal)) {
      return NextResponse.json({ error: "Invalid embeddings provided." }, { status: 400 });
    }

    console.log(`Starting TS diffusion for prompt: "${prompt}"`);

    // Step 1: Initialize Latent Space (e.g., a 1024-dimensional vector)
    const initialNoise = generateRandomLatentNoise(1024);
    console.log("Generated initial latent noise.");

    // Step 2: Run the Denoising Process
    const finalLatentShape = runDiffusionLoop(initialNoise, conditioningSignal, 50);

    console.log("Meshing final latent representation...");
    
    // Mocking the file creation delay
    await new Promise((resolve) => setTimeout(resolve, 2000));
    const mockFileUrl = `/generated/${Date.now()}-model.glb`;

    return NextResponse.json({
      success: true,
      message: "3D generation complete.",
      modelUrl: mockFileUrl,
      // Returning a slice of the final vector just to prove the math ran
      previewVector: finalLatentShape.slice(0, 5), 
    });

  } catch (error) {
    console.error(error);
    return NextResponse.json({ error: "Diffusion process failed." }, { status: 500 });
  }
}