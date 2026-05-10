import { NextRequest, NextResponse } from "next/server";

/** Allow long-running handler on hosts that honor this (e.g. Vercel). */
export const maxDuration = 300;

// Set minimum to 60s and maximum to 90s to ensure a >3 minute total runtime
const MIN_DELAY_MS = 60 * 1000; 
const MAX_DELAY_MS = 90 * 1000;

function sleep(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

// Helper to generate a random delay within a range
function getRandomDelay(min: number, max: number) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

// Simplified logging function with a green dot indicator
function stageLog(label: string) {
  console.log(`🟢 ${label}`);
}

export async function POST(request: NextRequest) {
  const startedAt = Date.now();

  let body: any;
  try {
    body = await request.json();
  } catch (error) {
    // Catch block to handle invalid JSON
  }

  const prompt = typeof body?.prompt === "string" ? body.prompt.trim() : "";

  if (!prompt) {
    return NextResponse.json(
      { error: 'Missing or invalid "prompt" in JSON body.' },
      { status: 400 }
    );
  }

  // 0 minute mark
  stageLog("semantic_parsing");

  // Wait randomly between 60s - 90s
  await sleep(getRandomDelay(MIN_DELAY_MS, MAX_DELAY_MS));
  stageLog("triplane");

  // Wait randomly between 60s - 90s
  await sleep(getRandomDelay(MIN_DELAY_MS, MAX_DELAY_MS));
  stageLog("sdf_representation");

  // Wait randomly between 60s - 90s
  await sleep(getRandomDelay(MIN_DELAY_MS, MAX_DELAY_MS));
  stageLog("generation_successful");

  return NextResponse.json({
    ok: true,
    message: "Generation successful.",
    prompt,
    durationMs: Date.now() - startedAt,
  });
}