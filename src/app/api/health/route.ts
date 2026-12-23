import { connection } from "next/server";

import { checkDatabase } from "@/lib/db";

export async function GET() {
  await connection();
  const database = await checkDatabase();
  return Response.json(
    { status: database.ok ? "ok" : "degraded", database },
    { status: database.ok ? 200 : 503 },
  );
}
