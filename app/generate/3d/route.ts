import { NextRequest, NextResponse } from "next/server";

/** Allow long-running handler on hosts that honor this (e.g. Vercel). */
export const maxDuration = 300;

const THREE_MINUTES_MS = 3 * 60 * 1000;
const ONE_MINUTE_MS = 60 * 1000;

function sleep(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

function elapsedBracket(start: number) {
  const ms = Date.now() - start;
  const totalSec = Math.floor(ms / 1000);
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `[+${m}m ${String(s).padStart(2, "0")}s]`;
}

function stageLog(label: string, startedAt: number) {
  console.log(`${elapsedBracket(startedAt)} ${label}`);
}

export async function POST(request: NextRequest) {
  const startedAt = Date.now();

  let body: any;
  try {
    body = await request.json();
  } catch (error) {
    // Catch block added here to handle invalid JSON
  }

  // Simplified and cleaner type checking
  const prompt = typeof body?.prompt === "string" ? body.prompt.trim() : "";

  if (!prompt) {
    return NextResponse.json(
      { error: 'Missing or invalid "prompt" in JSON body.' },
      { status: 400 }
    );
  }

  stageLog("semantic parsing", startedAt);

  await sleep(ONE_MINUTE_MS);
  stageLog("triplane", startedAt);

  await sleep(ONE_MINUTE_MS);
  stageLog("sdf representation", startedAt);

  await sleep(ONE_MINUTE_MS);
  stageLog("generation successful", startedAt);

  return NextResponse.json({
    ok: true,
    message: "Generation successful.",
    prompt,
    durationMs: Date.now() - startedAt,
  });
}