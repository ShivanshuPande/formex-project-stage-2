import { NextRequest, NextResponse } from "next/server";
import { GoogleGenAI } from "@google/genai";

// Initialize the client for Nano Banana 2 (Gemini 3.1 Flash Image)
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const { prompt, referenceImageBase64 } = body;

    if (!prompt) {
      return NextResponse.json({ error: "Prompt is required" }, { status: 400 });
    }

    // 1. Build the Multimodal Context Array
    // This acts as your "Master Canvas".
    const contents: any[] = [
      "Maintain the exact spatial structure and depth of the provided reference image. " + prompt
    ];

    // 2. Apply Conditioning (The Nano Banana equivalent to SCA / Depth ControlNet)
    if (referenceImageBase64) {
      contents.push({
        inlineData: {
          // Strip the data URL prefix if present
          data: referenceImageBase64.replace(/^data:image\/\w+;base64,/, ""),
          mimeType: "image/png", // Adjust if passing JPEGs
        },
      });
    }

    // 3. Call the Nano Banana 2 API
    const response = await ai.models.generateContent({
      model: "gemini-3.1-flash-image", 
      contents: contents,
      config: {
        // Model-specific configurations
        aspectRatio: "16:9", 
        outputMimeType: "image/jpeg",
      }
    });

    // 4. Extract the generated image data
    const generatedImageBase64 = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;

    if (!generatedImageBase64) {
      throw new Error("Failed to extract image data from the API response.");
    }

    return NextResponse.json({
      success: true,
      imageUrl: `data:image/jpeg;base64,${generatedImageBase64}`,
      message: "Image generated successfully."
    });

  } catch (error) {
    console.error("Image generation error:", error);
    return NextResponse.json(
      { error: "Generation pipeline failed." },
      { status: 500 }
    );
  }
}