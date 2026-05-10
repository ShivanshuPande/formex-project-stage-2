import { NextRequest, NextResponse } from "next/server";
import { Mistral } from "@mistralai/mistralai";

const mistral = new Mistral({ apiKey: process.env.MISTRAL_API_KEY });

export async function POST(request: NextRequest) {
  try {
    const { prompt } = await request.json();

    // 1. TOKENIZATION & EMBEDDING (Conditioning Signal)
    // Mistral converts your text into a high-dimensional vector
    const embeddingResponse = await mistral.embeddings.create({
      model: "mistral-embed",
      inputs: [prompt],
    });

    const conditioningSignal = embeddingResponse.data[0]?.embedding;
    if (!conditioningSignal) {
      throw new Error("Conditioning signal is undefined");
    }

    // 2. SEND TO DIFFUSION BACKEND
    // Replace with your Python server URL
    const gpuResponse = await fetch("http://your-gpu-server:8000/generate-3d", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ 
        embeddings: conditioningSignal,
        prompt: prompt 
      }),
    });

    const result = await gpuResponse.json();

    return NextResponse.json({
      success: true,
      modelUrl: result.url, // URL of the generated STL/GLB
      latentVector: conditioningSignal.slice(0, 5), // Preview of the latent space
    });

  } catch (error) {
    return NextResponse.json({ error: "Generation failed" }, { status: 500 });
  }
}